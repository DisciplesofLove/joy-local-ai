//! The inference worker: one thread that owns llama.cpp, keeps one model
//! loaded, and runs chat jobs one after another. The KV cache is kept between
//! jobs and only the part of the prompt that changed is evaluated again, which
//! is what makes long agent loops fast: each step re-sends the whole
//! conversation but only the newest tool result is new.

use crate::prompt::{self, ToolFormat};
use crate::registry::{self, ModelEntry};
use crate::tools;
use anyhow::{anyhow, Context as _, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::data::LlamaTokenData;
use llama_cpp_2::token::data_array::LlamaTokenDataArray;
use llama_cpp_2::token::LlamaToken;
use serde::Serialize;
use serde_json::Value;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedSender;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Tokens of context; capped at what the model was trained for.
    pub ctx_size: u32,
    /// Layers on the GPU. 999 means all of them.
    pub gpu_layers: u32,
    /// Unload the model after this long without requests.
    pub keep_alive: Duration,
    pub extra_dirs: Vec<PathBuf>,
}

impl EngineConfig {
    pub fn from_env() -> Self {
        let num = |name: &str, default: u64| std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default);
        let extra_dirs = std::env::var_os("JOY_ENGINE_MODELS")
            .map(|v| std::env::split_paths(&v).collect())
            .unwrap_or_default();
        Self {
            ctx_size: num("JOY_ENGINE_CTX", 32_768) as u32,
            gpu_layers: num("JOY_ENGINE_GPU_LAYERS", 999) as u32,
            keep_alive: Duration::from_secs(num("JOY_ENGINE_KEEP_ALIVE", 900)),
            extra_dirs,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub repeat_penalty: f32,
    pub max_tokens: Option<usize>,
    pub seed: u32,
    pub stop: Vec<String>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            min_p: 0.0,
            presence_penalty: 0.0,
            repeat_penalty: 1.05,
            max_tokens: None,
            seed: 0,
            stop: Vec::new(),
        }
    }
}

pub struct Job {
    pub model: String,
    pub messages: Vec<Value>,
    pub tools: Vec<Value>,
    /// False when the request said `tool_choice: "none"`.
    pub constrain_tools: bool,
    pub sampling: Sampling,
    pub events: UnboundedSender<Event>,
}

#[derive(Debug)]
pub enum Event {
    Started { model: String, format: ToolFormat, thinking_open: bool, prompt_tokens: usize, cached_tokens: usize },
    Text(String),
    Done { completion_tokens: usize, finish: &'static str, seconds: f64 },
    Error(String),
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Status {
    pub loaded: Option<String>,
    pub loading: Option<String>,
    pub ctx_size: u32,
    pub busy: bool,
    pub gpu_offload: bool,
    pub last_tokens_per_second: Option<f64>,
}

pub struct Engine {
    jobs: Mutex<mpsc::Sender<Command>>,
    pub status: Arc<Mutex<Status>>,
    pub config: EngineConfig,
}

enum Command {
    Run(Job),
    Unload,
}

impl Engine {
    pub fn start(config: EngineConfig) -> Result<Arc<Self>> {
        let mut backend = LlamaBackend::init().map_err(|e| anyhow!("llama.cpp backend: {e}"))?;
        if !debug() {
            backend.void_logs();
        }
        let status = Arc::new(Mutex::new(Status { gpu_offload: backend.supports_gpu_offload(), ..Default::default() }));
        let (tx, rx) = mpsc::channel();
        let worker_status = status.clone();
        let worker_config = config.clone();
        std::thread::Builder::new()
            .name("joy-engine-worker".into())
            .spawn(move || worker(backend, worker_config, rx, worker_status))?;
        Ok(Arc::new(Self { jobs: Mutex::new(tx), status, config }))
    }

    pub fn submit(&self, job: Job) {
        let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(mpsc::SendError(Command::Run(job))) = jobs.send(Command::Run(job)) {
            let _ = job.events.send(Event::Error("The engine worker stopped.".into()));
        }
    }

    pub fn unload(&self) {
        let _ = self.jobs.lock().unwrap_or_else(|e| e.into_inner()).send(Command::Unload);
    }

    pub fn status(&self) -> Status {
        self.status.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

pub fn debug() -> bool {
    std::env::var_os("JOY_ENGINE_DEBUG").is_some()
}

fn set_status(status: &Mutex<Status>, f: impl FnOnce(&mut Status)) {
    f(&mut status.lock().unwrap_or_else(|e| e.into_inner()));
}

fn worker(backend: LlamaBackend, config: EngineConfig, rx: mpsc::Receiver<Command>, status: Arc<Mutex<Status>>) {
    let mut pending: Option<Job> = None;
    loop {
        let job = match pending.take() {
            Some(job) => job,
            None => match rx.recv() {
                Ok(Command::Run(job)) => job,
                Ok(Command::Unload) => continue,
                Err(_) => return,
            },
        };
        let Some(entry) = registry::find(&job.model, &config.extra_dirs) else {
            let _ = job.events.send(Event::Error(format!(
                "Model \"{}\" isn't installed. Put a .gguf file in {} or pull it with Ollama.",
                job.model,
                registry::joy_models_dir().map(|d| d.display().to_string()).unwrap_or_default()
            )));
            continue;
        };
        set_status(&status, |s| s.loading = Some(entry.name.clone()));
        let loaded = load(&backend, &config, &entry);
        set_status(&status, |s| s.loading = None);
        let (mut model, ctx_size) = match loaded {
            Ok(ok) => ok,
            Err(error) => {
                let _ = job.events.send(Event::Error(format!("Couldn't load {}: {error:#}", entry.name)));
                continue;
            }
        };
        let mut adapter = match &entry.adapter {
            Some(path) => match model.lora_adapter_init(path) {
                Ok(adapter) => Some(adapter),
                Err(error) => {
                    let _ = job.events.send(Event::Error(format!("Couldn't load the LoRA adapter {}: {error}", path.display())));
                    continue;
                }
            },
            None => None,
        };
        let template = model.chat_template(None).ok().and_then(|t| t.to_string().ok());
        let threads = std::thread::available_parallelism().map(|n| n.get() as i32).unwrap_or(8);
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(ctx_size))
            .with_n_batch(2048)
            .with_n_ubatch(512)
            .with_n_threads(threads)
            .with_n_threads_batch(threads);
        let mut ctx = match model.new_context(&backend, params) {
            Ok(ctx) => ctx,
            Err(error) => {
                let _ = job.events.send(Event::Error(format!("Couldn't create a {ctx_size}-token context for {}: {error}. Try a smaller JOY_ENGINE_CTX.", entry.name)));
                continue;
            }
        };
        if let Some(adapter) = adapter.as_mut() {
            if let Err(error) = ctx.lora_adapter_set(adapter, 1.0) {
                eprintln!("joy-engine: LoRA adapter not applied: {error}");
            }
        }
        set_status(&status, |s| {
            s.loaded = Some(entry.name.clone());
            s.ctx_size = ctx_size;
        });
        eprintln!("joy-engine: loaded {} ({} MB, ctx {ctx_size})", entry.name, entry.size / 1_048_576);

        let mut cache: Vec<LlamaToken> = Vec::new();
        let mut next = Some(job);
        loop {
            let job = match next.take() {
                Some(job) => job,
                None => match rx.recv_timeout(config.keep_alive) {
                    Ok(Command::Run(job)) => job,
                    Ok(Command::Unload) | Err(RecvTimeoutError::Timeout) => break,
                    Err(RecvTimeoutError::Disconnected) => return,
                },
            };
            if registry::find(&job.model, &config.extra_dirs).as_ref() != Some(&entry) {
                pending = Some(job);
                break;
            }
            set_status(&status, |s| s.busy = true);
            let events = job.events.clone();
            match run(&model, &mut ctx, &mut cache, template.as_deref(), job) {
                Ok(tps) => set_status(&status, |s| s.last_tokens_per_second = tps),
                Err(error) => {
                    // The cache may no longer match what's in the KV store.
                    cache.clear();
                    ctx.clear_kv_cache();
                    let _ = events.send(Event::Error(format!("{error:#}")));
                }
            }
            set_status(&status, |s| s.busy = false);
        }
        drop(ctx);
        drop(adapter);
        drop(model);
        set_status(&status, |s| {
            s.loaded = None;
            s.ctx_size = 0;
        });
        eprintln!("joy-engine: unloaded {}", entry.name);
    }
}

fn load(backend: &LlamaBackend, config: &EngineConfig, entry: &ModelEntry) -> Result<(LlamaModel, u32)> {
    let gpu_layers = if backend.supports_gpu_offload() { config.gpu_layers } else { 0 };
    let params = LlamaModelParams::default().with_n_gpu_layers(gpu_layers);
    let model = LlamaModel::load_from_file(backend, &entry.path, &params).with_context(|| entry.path.display().to_string())?;
    let trained = model.n_ctx_train();
    let ctx = if trained > 0 { config.ctx_size.min(trained) } else { config.ctx_size };
    Ok((model, ctx.max(2048)))
}

fn piece_text(model: &LlamaModel, token: LlamaToken) -> String {
    if token.0 < 0 {
        return String::new();
    }
    String::from_utf8_lossy(&model.vocab().token_to_piece(token, true, None)).to_string()
}

/// Emits only complete UTF-8; a character split across tokens waits for its rest.
#[derive(Default)]
struct Utf8Stream(Vec<u8>);

impl Utf8Stream {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.0.extend_from_slice(bytes);
        match std::str::from_utf8(&self.0) {
            Ok(text) => {
                let text = text.to_string();
                self.0.clear();
                text
            }
            Err(error) if error.error_len().is_none() => {
                let valid = error.valid_up_to();
                let text = String::from_utf8_lossy(&self.0[..valid]).to_string();
                self.0.drain(..valid);
                text
            }
            Err(_) => String::from_utf8_lossy(&std::mem::take(&mut self.0)).to_string(),
        }
    }
}

/// Sampling with the tool grammar checked lazily, as llama.cpp's own server
/// does: sample normally, and only if that token breaks the grammar run the
/// grammar over the whole vocabulary. Checking every token against the grammar
/// up front costs more than half the generation speed.
struct Sampler {
    grammar: Option<LlamaSampler>,
    chain: LlamaSampler,
}

impl Sampler {
    fn next(&mut self, ctx: &LlamaContext<'_>, idx: i32) -> LlamaToken {
        let Some(grammar) = self.grammar.as_mut() else { return self.chain.sample(ctx, idx) };
        let mut candidates = ctx.token_data_array_ith(idx);
        candidates.apply_sampler(&mut self.chain);
        let mut token = candidates.selected_token().unwrap_or(LlamaToken(0));
        let mut single = LlamaTokenDataArray::new(vec![LlamaTokenData::new(token, 1.0, 0.0)], false);
        single.apply_sampler(grammar);
        if !single.data[0].logit().is_finite() {
            let mut candidates = ctx.token_data_array_ith(idx);
            candidates.apply_sampler(grammar);
            candidates.apply_sampler(&mut self.chain);
            token = candidates.selected_token().unwrap_or(token);
        }
        grammar.accept(token);
        self.chain.accept(token);
        token
    }
}

fn run(model: &LlamaModel, ctx: &mut LlamaContext<'_>, cache: &mut Vec<LlamaToken>, template: Option<&str>, job: Job) -> Result<Option<f64>> {
    let started = Instant::now();
    let vocab = model.vocab();
    let bos = piece_text(model, vocab.bos());
    let eos = piece_text(model, vocab.eos());
    let built = prompt::build(template, &bos, &eos, &job.messages, &job.tools)?;
    let add_bos = vocab.should_add_bos() && (bos.is_empty() || !built.text.starts_with(&bos));
    let tokens = vocab.tokenize(built.text.as_bytes(), add_bos, true);
    if debug() {
        let tail: String = built.text.chars().rev().take(1500).collect::<Vec<_>>().into_iter().rev().collect();
        eprintln!("joy-engine: prompt ({} tokens, {:?}) ...{tail}", tokens.len(), built.format);
    }
    if tokens.is_empty() {
        return Err(anyhow!("The prompt is empty."));
    }
    let n_ctx = ctx.n_ctx() as usize;
    if tokens.len() + 64 > n_ctx {
        return Err(anyhow!(
            "The conversation is {} tokens but the engine's context holds {n_ctx}. Start a new chat or raise JOY_ENGINE_CTX.",
            tokens.len()
        ));
    }

    // Reuse the cached prefix; evaluate at least one token to get fresh logits.
    let mut common = cache.iter().zip(&tokens).take_while(|(a, b)| a == b).count();
    if common == tokens.len() {
        common -= 1;
    }
    if common < cache.len() && !matches!(ctx.clear_kv_cache_seq(Some(0), Some(common as u32), None), Ok(true)) {
        ctx.clear_kv_cache();
        common = 0;
    }
    cache.truncate(common);
    let _ = job.events.send(Event::Started {
        model: job.model.clone(),
        format: built.format,
        thinking_open: built.thinking_open,
        prompt_tokens: tokens.len(),
        cached_tokens: common,
    });

    let n_batch = ctx.n_batch() as usize;
    let mut batch = LlamaBatch::new(n_batch.max(1), 1);
    let remaining = &tokens[common..];
    for (chunk_index, chunk) in remaining.chunks(n_batch).enumerate() {
        batch.clear();
        let base = common + chunk_index * n_batch;
        for (i, token) in chunk.iter().enumerate() {
            let is_last = base + i == tokens.len() - 1;
            batch.add(*token, (base + i) as i32, &[0], is_last)?;
        }
        ctx.decode(&mut batch).context("evaluating the prompt")?;
        cache.extend_from_slice(chunk);
        if job.events.is_closed() {
            return Ok(None);
        }
    }

    let mut grammar = None;
    if job.constrain_tools && !job.tools.is_empty() {
        if let Some(text) = tools::grammar(built.format, &job.tools) {
            let trigger_tokens: Vec<LlamaToken> = match vocab.tokenize(tools::TRIGGER.as_bytes(), false, true).as_slice() {
                [one] => vec![*one],
                _ => Vec::new(),
            };
            match LlamaSampler::grammar_lazy(model, &text, "root", tools::triggers(built.format).iter(), &trigger_tokens) {
                Ok(sampler) => grammar = Some(sampler),
                Err(error) => eprintln!("joy-engine: tool grammar rejected ({error}); calls are unconstrained"),
            }
        }
    }
    let mut chain = Vec::new();
    let s = &job.sampling;
    if s.repeat_penalty != 1.0 || s.presence_penalty != 0.0 {
        chain.push(LlamaSampler::penalties(model.n_vocab(), 64, s.repeat_penalty, 0.0, s.presence_penalty));
    }
    if s.temperature <= 0.0 {
        chain.push(LlamaSampler::greedy());
    } else {
        if s.top_k > 0 {
            chain.push(LlamaSampler::top_k(s.top_k));
        }
        chain.push(LlamaSampler::top_p(s.top_p, 1));
        if s.min_p > 0.0 {
            chain.push(LlamaSampler::min_p(s.min_p, 1));
        }
        chain.push(LlamaSampler::temp(s.temperature));
        let seed = if s.seed == 0 { started.elapsed().subsec_nanos() ^ 0x5eed } else { s.seed };
        chain.push(LlamaSampler::dist(seed));
    }
    let mut sampler = Sampler { grammar, chain: LlamaSampler::chain_simple(chain) };

    let max_new = s.max_tokens.unwrap_or(usize::MAX).min(n_ctx - tokens.len());
    let mut utf8 = Utf8Stream::default();
    let mut generated = String::new();
    let mut produced = 0usize;
    let mut finish = "length";
    let mut sample_index = batch.n_tokens() - 1;
    let gen_started = Instant::now();
    while produced < max_new {
        let token = sampler.next(ctx, sample_index);
        if vocab.is_eog(token) {
            finish = "stop";
            break;
        }
        let text = utf8.push(&vocab.token_to_piece(token, true, None));
        produced += 1;
        if !text.is_empty() {
            generated.push_str(&text);
            if let Some(stop) = s.stop.iter().find(|stop| !stop.is_empty() && generated.ends_with(stop.as_str())) {
                let keep = text.len().saturating_sub(stop.len());
                if keep > 0 {
                    let _ = job.events.send(Event::Text(text[..keep].to_string()));
                }
                finish = "stop";
                break;
            }
            if debug() {
                eprint!("{text}");
            }
            if job.events.send(Event::Text(text)).is_err() {
                finish = "cancelled";
                break;
            }
        }
        batch.clear();
        batch.add(token, cache.len() as i32, &[0], true)?;
        ctx.decode(&mut batch).context("generating")?;
        cache.push(token);
        sample_index = 0;
    }
    let seconds = started.elapsed().as_secs_f64();
    let gen_seconds = gen_started.elapsed().as_secs_f64();
    let _ = job.events.send(Event::Done { completion_tokens: produced, finish, seconds });
    Ok((produced > 8 && gen_seconds > 0.0).then(|| produced as f64 / gen_seconds))
}
