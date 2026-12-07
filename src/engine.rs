//! The model scheduler and inference workers.
//!
//! Each loaded model gets its own worker thread, so a chat model and an
//! embedding model (or two chat models) serve requests side by side. A worker
//! keeps its KV cache between chat requests and only evaluates the part of the
//! prompt that changed, which is what makes long agent loops fast. Workers
//! unload after their keep-alive, and the least recently used one makes room
//! when too many are loaded.

use crate::prompt::{self, ToolFormat};
use crate::registry::{self, ModelEntry};
use crate::tools;
use anyhow::{anyhow, Context as _, Result};
use llama_cpp_2::context::params::{LlamaContextParams, LlamaPoolingType};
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
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::oneshot;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Tokens of context; capped at what the model was trained for.
    pub ctx_size: u32,
    /// Layers on the GPU. 999 means all of them.
    pub gpu_layers: u32,
    /// Unload a model after this long without requests.
    pub keep_alive: Duration,
    /// Models kept loaded at once.
    pub max_loaded: usize,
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
            max_loaded: num("JOY_ENGINE_MAX_MODELS", 3).max(1) as usize,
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

/// What the model reads.
#[derive(Debug, Clone)]
pub enum ChatInput {
    /// OpenAI-format messages, rendered with the model's chat template.
    Messages(Vec<Value>),
    /// Text used exactly as given (completions, `raw` generate).
    Raw(String),
}

/// Structured output: the reply must be JSON, optionally matching a schema.
#[derive(Debug, Clone)]
pub enum OutputFormat {
    Json,
    Schema(Value),
}

pub struct ChatJob {
    pub model: String,
    pub input: ChatInput,
    pub tools: Vec<Value>,
    /// False when the request said `tool_choice: "none"`.
    pub constrain_tools: bool,
    pub format: Option<OutputFormat>,
    /// Extra chat-template variables, such as `enable_thinking`.
    pub template_vars: Map<String, Value>,
    pub sampling: Sampling,
    /// Overrides the engine's keep-alive for this model; zero unloads after the request.
    pub keep_alive: Option<Duration>,
    pub events: UnboundedSender<Event>,
}

pub struct EmbedJob {
    pub model: String,
    pub inputs: Vec<String>,
    pub keep_alive: Option<Duration>,
    pub reply: oneshot::Sender<Result<Embeddings>>,
}

#[derive(Debug, Clone)]
pub struct Embeddings {
    pub vectors: Vec<Vec<f32>>,
    pub tokens: usize,
    pub load_ms: u64,
}

#[derive(Debug)]
pub enum Event {
    Started { model: String, format: ToolFormat, thinking_open: bool, prompt_tokens: usize, cached_tokens: usize, load_ms: u64, prompt_ms: u64 },
    Text(String),
    /// `prompt_tokens` is for a reply whose prompt was counted somewhere
    /// else and only known at the end; a model run here says it at the start.
    Done { completion_tokens: usize, prompt_tokens: Option<usize>, finish: &'static str, seconds: f64, gen_seconds: f64 },
    Error(String),
}

enum Work {
    Chat(ChatJob),
    Embed(EmbedJob),
}

impl Work {
    fn keep_alive(&self) -> Option<Duration> {
        match self {
            Work::Chat(job) => job.keep_alive,
            Work::Embed(job) => job.keep_alive,
        }
    }

    fn fail(self, message: String) {
        match self {
            Work::Chat(job) => {
                let _ = job.events.send(Event::Error(message));
            }
            Work::Embed(job) => {
                let _ = job.reply.send(Err(anyhow!(message)));
            }
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct LoadedModel {
    pub name: String,
    pub path: PathBuf,
    pub size: u64,
    pub state: &'static str,
    pub ctx_size: u32,
    pub busy: bool,
    pub embedding_only: bool,
    pub adapter: Option<PathBuf>,
    pub architecture: String,
    pub loaded_at: u64,
    pub expires_at: u64,
    pub requests: u64,
    pub last_tokens_per_second: Option<f64>,
}

struct Handle {
    tx: mpsc::Sender<Work>,
    id: u64,
    last_used: Instant,
}

struct Shared {
    workers: Mutex<HashMap<String, Handle>>,
    status: Mutex<HashMap<String, LoadedModel>>,
}

pub struct Engine {
    backend: Arc<LlamaBackend>,
    shared: Arc<Shared>,
    pub config: EngineConfig,
    next_id: AtomicU64,
    pub started: Instant,
    /// MCP servers the engine runs tools on.
    pub mcp: crate::mcp::Hub,
}

pub fn debug() -> bool {
    std::env::var_os("JOY_ENGINE_DEBUG").is_some()
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Engine {
    pub fn start(config: EngineConfig) -> Result<Arc<Self>> {
        let mut backend = LlamaBackend::init().map_err(|e| anyhow!("llama.cpp backend: {e}"))?;
        if !debug() {
            backend.void_logs();
        }
        Ok(Arc::new(Self {
            backend: Arc::new(backend),
            shared: Arc::new(Shared { workers: Mutex::new(HashMap::new()), status: Mutex::new(HashMap::new()) }),
            config,
            next_id: AtomicU64::new(1),
            started: Instant::now(),
            mcp: crate::mcp::Hub::default(),
        }))
    }

    pub fn gpu_offload(&self) -> bool {
        self.backend.supports_gpu_offload()
    }

    pub fn find(&self, name: &str) -> Option<ModelEntry> {
        registry::find(name, &self.config.extra_dirs)
    }

    /// Bytes a model may take and still count as fitting: half the memory of
    /// the biggest device (system memory for the processor, the graphics card's
    /// own memory), as on Sovereign OS. `JOY_ENGINE_BUDGET_GB` overrides it.
    pub fn memory_budget(&self) -> u64 {
        if let Some(gb) = std::env::var("JOY_ENGINE_BUDGET_GB").ok().and_then(|v| v.trim().parse::<f64>().ok()) {
            return (gb * 1_073_741_824.0) as u64;
        }
        static BUDGET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *BUDGET.get_or_init(|| llama_cpp_2::list_llama_ggml_backend_devices().iter().map(|d| d.memory_total as u64).max().unwrap_or(0) / 2)
    }

    /// The model used when a request names none, and why.
    pub fn default_model(&self) -> Option<(ModelEntry, &'static str)> {
        registry::pick_default(&registry::discover(&self.config.extra_dirs), self.memory_budget(), registry::pinned_default().as_deref())
    }

    fn missing(&self, name: &str) -> String {
        format!(
            "Model \"{name}\" isn't installed. Pull it on the Engine page, put a .gguf file in {}, or pull it with Ollama.",
            registry::joy_models_dir().map(|d| d.display().to_string()).unwrap_or_default()
        )
    }

    pub fn chat(&self, job: ChatJob) {
        let model = job.model.clone();
        // A model that lives on a rented PC is asked there. One this machine
        // holds under the same name comes first.
        if self.find(&model).is_none() {
            if let Some(outside) = crate::outside::find(&model) {
                match tokio::runtime::Handle::try_current() {
                    Ok(runtime) => drop(runtime.spawn(crate::outside::chat(outside, job))),
                    Err(_) => drop(job.events.send(Event::Error("The engine can't reach outside models from here.".into()))),
                }
                return;
            }
        }
        self.dispatch(&model, Work::Chat(job));
    }

    pub fn embed(&self, job: EmbedJob) {
        let model = job.model.clone();
        if self.find(&model).is_none() && crate::outside::find(&model).is_some() {
            let _ = job.reply.send(Err(anyhow!("\"{model}\" is on a rented PC, which only answers chats. Use a model in this engine for embeddings.")));
            return;
        }
        self.dispatch(&model, Work::Embed(job));
    }

    fn dispatch(&self, name: &str, work: Work) {
        let Some(entry) = self.find(name) else {
            let message = self.missing(name);
            work.fail(message);
            return;
        };
        let key = entry.key();
        let work = apply_preset(&entry, work);
        let mut workers = lock(&self.shared.workers);
        let mut work = Some(work);
        if let Some(handle) = workers.get_mut(&key) {
            handle.last_used = Instant::now();
            match handle.tx.send(work.take().unwrap()) {
                Ok(()) => return,
                // The worker exited between our lookup and the send.
                Err(mpsc::SendError(back)) => {
                    work = Some(back);
                    workers.remove(&key);
                }
            }
        }
        // Make room: the least recently used idle model goes first.
        while workers.len() >= self.config.max_loaded {
            let status = lock(&self.shared.status);
            let victim = workers
                .iter()
                .filter(|(name, _)| !status.get(*name).is_some_and(|s| s.busy))
                .min_by_key(|(_, h)| h.last_used)
                .or_else(|| workers.iter().min_by_key(|(_, h)| h.last_used))
                .map(|(name, _)| name.clone());
            drop(status);
            match victim {
                Some(name) => {
                    eprintln!("joy-engine: unloading {name} to make room for {}", entry.name);
                    workers.remove(&name);
                }
                None => break,
            }
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel();
        let _ = tx.send(work.take().unwrap());
        workers.insert(key.clone(), Handle { tx, id, last_used: Instant::now() });
        drop(workers);
        let (backend, shared, config) = (self.backend.clone(), self.shared.clone(), self.config.clone());
        let spawned = std::thread::Builder::new()
            .name(format!("joy-engine-{}", entry.name))
            .spawn(move || worker(backend, config, entry, rx, shared, id));
        if let Err(error) = spawned {
            eprintln!("joy-engine: couldn't start a worker: {error}");
        }
    }

    /// Unloads one model, or all of them. Queued requests still finish.
    pub fn unload(&self, name: Option<&str>) {
        let mut workers = lock(&self.shared.workers);
        match name {
            Some(name) => {
                let key = self.find(name).map(|e| e.key()).unwrap_or_else(|| name.to_string());
                workers.remove(&key);
            }
            None => workers.clear(),
        }
    }

    pub fn loaded(&self) -> Vec<LoadedModel> {
        let mut list: Vec<LoadedModel> = lock(&self.shared.status).values().cloned().collect();
        list.sort_by(|a, b| a.name.cmp(&b.name));
        list
    }
}

/// A preset's (or an Ollama Modelfile's) system prompt goes first when the
/// conversation has none of its own.
fn apply_preset(entry: &ModelEntry, work: Work) -> Work {
    let Some(system) = entry.preset.as_ref().and_then(|p| p.system.clone()) else { return work };
    match work {
        Work::Chat(mut job) => {
            if let ChatInput::Messages(messages) = &mut job.input {
                if !messages.iter().any(|m| m["role"] == "system") {
                    messages.insert(0, serde_json::json!({ "role": "system", "content": system }));
                }
            }
            Work::Chat(job)
        }
        other => other,
    }
}

/// Architectures that only make embeddings (no chat).
const ENCODER_ONLY: &[&str] = &["bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3", "modern-bert", "neo-bert", "eurobert", "t5encoder"];

fn worker(backend: Arc<LlamaBackend>, config: EngineConfig, entry: ModelEntry, rx: mpsc::Receiver<Work>, shared: Arc<Shared>, id: u64) {
    let key = entry.key();
    let set = |f: &dyn Fn(&mut LoadedModel)| {
        if let Some(s) = lock(&shared.status).get_mut(&key) {
            f(s);
        }
    };
    lock(&shared.status).insert(
        key.clone(),
        LoadedModel {
            name: entry.name.clone(),
            path: entry.path.clone(),
            size: entry.size,
            state: "loading",
            ctx_size: 0,
            busy: true,
            embedding_only: false,
            adapter: entry.adapter.clone(),
            architecture: String::new(),
            loaded_at: unix_now(),
            expires_at: 0,
            requests: 0,
            last_tokens_per_second: None,
        },
    );
    let load_started = Instant::now();
    let loaded = load(&backend, &config, &entry);
    let load_ms = load_started.elapsed().as_millis() as u64;
    let (mut model, ctx_size) = match loaded {
        Ok(ok) => ok,
        Err(error) => {
            let message = format!("Couldn't load {}: {error:#}", entry.name);
            eprintln!("joy-engine: {message}");
            retire(&shared, &key, id);
            while let Ok(work) = rx.try_recv() {
                work.fail(message.clone());
            }
            return;
        }
    };
    let mut adapter = match &entry.adapter {
        Some(path) => match model.lora_adapter_init(path) {
            Ok(adapter) => Some(adapter),
            Err(error) => {
                eprintln!("joy-engine: LoRA adapter {} not loaded: {error}", path.display());
                None
            }
        },
        None => None,
    };
    let architecture = model.meta_val_str("general.architecture").unwrap_or_default().trim_matches(char::from(0)).trim().to_string();
    let embedding_only = ENCODER_ONLY.contains(&architecture.as_str());
    let template = model.chat_template(None).ok().and_then(|t| t.to_string().ok());
    let mut keep_alive = config.keep_alive;
    set(&|s| {
        s.state = "ready";
        s.busy = false;
        s.ctx_size = ctx_size;
        s.embedding_only = embedding_only;
        s.architecture = architecture.clone();
        s.expires_at = unix_now() + keep_alive.as_secs();
    });
    eprintln!("joy-engine: loaded {} ({} MB, {architecture:?}, embedding only: {embedding_only}, ctx {ctx_size}) in {load_ms} ms", entry.name, entry.size / 1_048_576);

    let mut chat_ctx: Option<LlamaContext<'_>> = None;
    let mut embed_ctx: Option<LlamaContext<'_>> = None;
    let mut cache: Vec<LlamaToken> = Vec::new();
    let mut first_load_ms = Some(load_ms);
    let mut retired = false;
    loop {
        let work = match rx.recv_timeout(keep_alive) {
            Ok(work) => work,
            Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => {
                // Leave the table first so no new work is sent, then finish what's queued.
                retire(&shared, &key, id);
                retired = true;
                match rx.try_recv() {
                    Ok(work) => work,
                    Err(_) => break,
                }
            }
        };
        if let Some(k) = work.keep_alive() {
            keep_alive = k;
        }
        set(&|s| {
            s.busy = true;
            s.requests += 1;
        });
        let load_ms = first_load_ms.take().unwrap_or(0);
        match work {
            Work::Chat(job) => {
                if embedding_only {
                    let _ = job.events.send(Event::Error(format!("{} is an embedding model and can't chat.", entry.name)));
                } else {
                    if chat_ctx.is_none() {
                        match new_chat_context(&model, &backend, ctx_size) {
                            Ok(mut ctx) => {
                                if let Some(adapter) = adapter.as_mut() {
                                    if let Err(error) = ctx.lora_adapter_set(adapter, 1.0) {
                                        eprintln!("joy-engine: LoRA adapter not applied: {error}");
                                    }
                                }
                                chat_ctx = Some(ctx);
                            }
                            Err(error) => {
                                let _ = job.events.send(Event::Error(format!("Couldn't create a {ctx_size}-token context for {}: {error}. Try a smaller JOY_ENGINE_CTX.", entry.name)));
                            }
                        }
                    }
                    if let Some(ctx) = chat_ctx.as_mut() {
                        let events = job.events.clone();
                        match run_chat(&model, ctx, &mut cache, template.as_deref(), job, load_ms) {
                            Ok(Some(tps)) => set(&|s| s.last_tokens_per_second = Some(tps)),
                            Ok(None) => {}
                            Err(error) => {
                                // The cache may no longer match what's in the KV store.
                                cache.clear();
                                ctx.clear_kv_cache();
                                let _ = events.send(Event::Error(format!("{error:#}")));
                            }
                        }
                    }
                }
            }
            Work::Embed(job) => {
                let result = (|| {
                    if embed_ctx.is_none() {
                        embed_ctx = Some(new_embed_context(&model, &backend, None)?);
                    }
                    let ctx = embed_ctx.as_mut().unwrap();
                    match run_embed(ctx, &model, embedding_only, &job.inputs) {
                        Ok(result) => Ok(result),
                        // Chat models have no pooling of their own: average the tokens.
                        Err(error) if !embedding_only => {
                            if debug() {
                                eprintln!("joy-engine: no pooled embeddings ({error:#}); retrying with mean pooling");
                            }
                            embed_ctx = Some(new_embed_context(&model, &backend, Some(LlamaPoolingType::Mean))?);
                            run_embed(embed_ctx.as_mut().unwrap(), &model, embedding_only, &job.inputs)
                        }
                        Err(error) => Err(error),
                    }
                })();
                let _ = job.reply.send(result.map(|(vectors, tokens)| Embeddings { vectors, tokens, load_ms }));
            }
        }
        set(&|s| {
            s.busy = false;
            s.expires_at = unix_now() + keep_alive.as_secs();
        });
        if retired {
            continue;
        }
        if keep_alive.is_zero() {
            retire(&shared, &key, id);
            retired = true;
        }
    }
    if !retired {
        retire(&shared, &key, id);
    }
    drop(chat_ctx);
    drop(embed_ctx);
    drop(adapter);
    drop(model);
    lock(&shared.status).remove(&key);
    eprintln!("joy-engine: unloaded {}", entry.name);
}

/// Removes this worker from the table if it's still the current one for the model.
fn retire(shared: &Shared, name: &str, id: u64) {
    let mut workers = lock(&shared.workers);
    if workers.get(name).is_some_and(|h| h.id == id) {
        workers.remove(name);
    }
}

fn load(backend: &LlamaBackend, config: &EngineConfig, entry: &ModelEntry) -> Result<(LlamaModel, u32)> {
    // BERT-style embedding models crash in llama.cpp's Vulkan encoder on this
    // driver; they are small enough that the CPU is quick anyway.
    let encoder_only = gguf_architecture(&entry.path).is_some_and(|a| ENCODER_ONLY.contains(&a.as_str()));
    let gpu_layers = if !backend.supports_gpu_offload() || (encoder_only && std::env::var_os("JOY_ENGINE_EMBED_GPU").is_none()) { 0 } else { config.gpu_layers };
    let params = LlamaModelParams::default().with_n_gpu_layers(gpu_layers);
    let model = LlamaModel::load_from_file(backend, &entry.path, &params).with_context(|| entry.path.display().to_string())?;
    let trained = model.n_ctx_train();
    let ctx = if trained > 0 { config.ctx_size.min(trained) } else { config.ctx_size };
    Ok((model, ctx.max(2048)))
}

pub fn gguf_architecture(path: &std::path::Path) -> Option<String> {
    let gguf = llama_cpp_2::gguf::GgufContext::from_file(path)?;
    let index = gguf.find_key("general.architecture");
    (index >= 0).then(|| gguf.val_str(index).map(String::from)).flatten()
}

fn threads() -> i32 {
    std::thread::available_parallelism().map(|n| n.get() as i32).unwrap_or(8)
}

fn new_chat_context<'a>(model: &'a LlamaModel, backend: &LlamaBackend, ctx_size: u32) -> Result<LlamaContext<'a>> {
    let params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(ctx_size))
        .with_n_batch(2048)
        .with_n_ubatch(512)
        .with_n_threads(threads())
        .with_n_threads_batch(threads());
    Ok(model.new_context(backend, params)?)
}

fn new_embed_context<'a>(model: &'a LlamaModel, backend: &LlamaBackend, pooling: Option<LlamaPoolingType>) -> Result<LlamaContext<'a>> {
    let trained = model.n_ctx_train();
    let n = if trained > 0 { trained.min(8192) } else { 8192 };
    let mut params = LlamaContextParams::default()
        .with_embeddings(true)
        .with_n_ctx(NonZeroU32::new(n))
        // Non-causal models must see a whole input in one micro-batch.
        .with_n_batch(n)
        .with_n_ubatch(n)
        .with_n_threads(threads())
        .with_n_threads_batch(threads());
    if let Some(pooling) = pooling {
        params = params.with_pooling_type(pooling);
    }
    Ok(model.new_context(backend, params)?)
}

fn run_embed(ctx: &mut LlamaContext<'_>, model: &LlamaModel, encoder: bool, inputs: &[String]) -> Result<(Vec<Vec<f32>>, usize)> {
    let n_ctx = ctx.n_ctx() as usize;
    let mut vectors = Vec::with_capacity(inputs.len());
    let mut total = 0;
    for input in inputs {
        let mut tokens = model.vocab().tokenize(input.as_bytes(), true, false);
        // Long inputs are cut, as Ollama does with `truncate: true`.
        tokens.truncate(n_ctx);
        if tokens.is_empty() {
            tokens.push(model.vocab().bos());
        }
        total += tokens.len();
        // Encoder-only models have no KV memory at all; clearing it would crash.
        if !encoder {
            ctx.clear_kv_cache();
        }
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        batch.add_sequence(&tokens, 0, true)?;
        if debug() {
            eprintln!("joy-engine: embedding {} tokens", tokens.len());
        }
        // Only T5-style encoders take `encode`; BERT-family models run through `decode`.
        if model.meta_val_str("general.architecture").is_ok_and(|a| a.trim_matches(char::from(0)) == "t5encoder") {
            ctx.encode(&mut batch).map_err(|e| anyhow!("embedding: {e}"))?;
        } else {
            ctx.decode(&mut batch).map_err(|e| anyhow!("embedding: {e}"))?;
        }
        if debug() {
            eprintln!("joy-engine: embedding evaluated");
        }
        let raw = ctx.embeddings_seq_ith(0).map_err(|_| anyhow!("This model has no pooled embeddings."))?;
        let norm = raw.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        vectors.push(raw.iter().map(|v| v / norm).collect());
    }
    Ok((vectors, total))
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

/// Sampling with a grammar checked lazily, as llama.cpp's own server does:
/// sample normally, and only if that token breaks the grammar run the grammar
/// over the whole vocabulary. Checking every token against the grammar up
/// front costs more than half the generation speed.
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

fn run_chat(model: &LlamaModel, ctx: &mut LlamaContext<'_>, cache: &mut Vec<LlamaToken>, template: Option<&str>, job: ChatJob, load_ms: u64) -> Result<Option<f64>> {
    let started = Instant::now();
    let vocab = model.vocab();
    let bos = piece_text(model, vocab.bos());
    let eos = piece_text(model, vocab.eos());
    let built = match &job.input {
        ChatInput::Messages(messages) => prompt::build(template, &bos, &eos, messages, &job.tools, &job.template_vars)?,
        ChatInput::Raw(text) => prompt::Prompt { text: text.clone(), format: ToolFormat::HermesJson, thinking_open: false },
    };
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

    let n_batch = ctx.n_batch() as usize;
    let mut batch = LlamaBatch::new(n_batch.max(1), 1);
    let remaining = &tokens[common..];
    let prompt_started = Instant::now();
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
    let _ = job.events.send(Event::Started {
        model: job.model.clone(),
        format: built.format,
        thinking_open: built.thinking_open,
        prompt_tokens: tokens.len(),
        cached_tokens: common,
        load_ms,
        prompt_ms: prompt_started.elapsed().as_millis() as u64,
    });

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
    } else if let Some(format) = &job.format {
        let text = tools::format_grammar(format);
        match LlamaSampler::grammar(model, &text, "root") {
            Ok(sampler) => grammar = Some(sampler),
            Err(error) => eprintln!("joy-engine: output grammar rejected ({error}); output is unconstrained"),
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
    let _ = job.events.send(Event::Done { completion_tokens: produced, prompt_tokens: None, finish, seconds, gen_seconds });
    Ok((produced > 8 && gen_seconds > 0.0).then(|| produced as f64 / gen_seconds))
}
