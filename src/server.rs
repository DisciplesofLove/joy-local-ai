//! HTTP front door: the OpenAI API (`/v1`), Ollama's API (`/api`), and the
//! engine's own control endpoints. Both chat APIs drive the same [`ChatRun`].

use crate::engine::{ChatInput, ChatJob, Engine, Event, OutputFormat, Sampling};
use crate::tools::{OutputParser, ParsedCall, Piece};
use crate::{ollama, openai};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Map, Value};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

/// A cap keeps a model that lost its way from filling the whole context.
pub const DEFAULT_MAX_TOKENS: usize = 16_384;

pub type AppState = Arc<Engine>;

pub fn router(engine: Arc<Engine>) -> Router {
    Router::new()
        .route("/", get(crate::studio::root))
        .route("/studio", get(crate::studio::page))
        .route("/health", get(|| async { Json(json!({ "status": "ok" })) }))
        .route("/v1/engine/status", get(status))
        .route("/v1/engine/unload", post(unload))
        .route("/v1/engine/search", get(search))
        .route("/v1/engine/files", get(files))
        .route("/v1/engine/pulls", get(pulls))
        .route("/v1/engine/presets", get(presets))
        .merge(openai::routes())
        .merge(ollama::routes())
        .merge(crate::mcp_server::routes())
        .merge(crate::a2a::routes())
        .merge(crate::outside::routes())
        .merge(crate::control::routes())
        // Agent conversations carry whole files.
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(engine)
}

async fn status(State(engine): State<AppState>) -> Json<Value> {
    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "uptime_secs": engine.started.elapsed().as_secs(),
        "gpu_offload": engine.gpu_offload(),
        "loaded": engine.loaded(),
        "default_model": engine.default_model().map(|(m, why)| json!({ "name": m.name, "why": why })),
        "config": {
            "ctx_size": engine.config.ctx_size,
            "gpu_layers": engine.config.gpu_layers,
            "keep_alive_secs": engine.config.keep_alive.as_secs(),
            "max_loaded": engine.config.max_loaded,
        },
    }))
}

async fn unload(State(engine): State<AppState>, body: Option<Json<Value>>) -> Json<Value> {
    let model = body.as_ref().and_then(|b| b["model"].as_str());
    engine.unload(model);
    Json(json!({ "ok": true }))
}

#[derive(serde::Deserialize)]
struct SearchQuery {
    #[serde(default)]
    q: String,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    repo: String,
}

/// Hugging Face GGUF repositories matching `q`.
async fn search(axum::extract::Query(query): axum::extract::Query<SearchQuery>) -> Response {
    match crate::hub::search(&query.q, query.limit.unwrap_or(20).min(100)).await {
        Ok(list) => Json(json!({ "models": list })).into_response(),
        Err(e) => error(StatusCode::BAD_GATEWAY, format!("{e:#}")),
    }
}

/// The GGUF files (one entry per quantization) in a Hugging Face repository.
async fn files(axum::extract::Query(query): axum::extract::Query<SearchQuery>) -> Response {
    match crate::hub::repo_files(&query.repo).await {
        Ok(list) => Json(json!({ "repo": query.repo, "files": list })).into_response(),
        Err(e) => error(StatusCode::BAD_GATEWAY, format!("{e:#}")),
    }
}

async fn pulls() -> Json<Value> {
    let list: Vec<crate::hub::PullStatus> = crate::hub::pulls().lock().unwrap_or_else(|e| e.into_inner()).values().cloned().collect();
    Json(json!({ "pulls": list }))
}

async fn presets() -> Json<Value> {
    Json(json!({ "presets": crate::registry::load_presets(), "models_dir": crate::registry::joy_models_dir() }))
}

pub fn error(code: StatusCode, message: impl Into<String>) -> Response {
    (code, Json(json!({ "error": { "message": message.into(), "type": "invalid_request_error" } }))).into_response()
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// UTC time in RFC 3339, as Ollama reports it.
pub fn rfc3339(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Civil-from-days (Howard Hinnant).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// `"5m"`, `"1h30m"`, `"300s"`, `300`, `0` (unload now) or a negative number (keep forever).
pub fn parse_keep_alive(value: &Value) -> Option<Duration> {
    let forever = Duration::from_secs(10 * 365 * 86_400);
    match value {
        Value::Number(n) => n.as_f64().map(|s| if s < 0.0 { forever } else { Duration::from_secs_f64(s) }),
        Value::String(s) => {
            let s = s.trim();
            if s.starts_with('-') {
                return Some(forever);
            }
            if let Ok(secs) = s.parse::<f64>() {
                return Some(Duration::from_secs_f64(secs));
            }
            let (mut total, mut number) = (0f64, String::new());
            for c in s.chars() {
                if c.is_ascii_digit() || c == '.' {
                    number.push(c);
                    continue;
                }
                let n: f64 = number.parse().ok()?;
                number.clear();
                total += n * match c {
                    'h' => 3600.0,
                    'm' => 60.0,
                    's' => 1.0,
                    _ => return None,
                };
            }
            Some(Duration::from_secs_f64(total))
        }
        _ => None,
    }
}

pub fn stop_list(value: &Value) -> Vec<String> {
    match value {
        Value::String(one) => vec![one.clone()],
        Value::Array(list) => list.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
        _ => Vec::new(),
    }
}

/// Defaults for a model: the engine's, then its preset's or Modelfile's options.
pub fn base_sampling(engine: &Engine, model: &str) -> Sampling {
    let mut s = Sampling { max_tokens: Some(DEFAULT_MAX_TOKENS), ..Default::default() };
    if let Some(preset) = engine.find(model).and_then(|e| e.preset) {
        apply_options(&mut s, &Value::Object(preset.options));
    }
    s
}

/// Ollama-style options (also used by presets): only the keys present change.
pub fn apply_options(s: &mut Sampling, options: &Value) {
    let f = |key: &str| options[key].as_f64().map(|v| v as f32);
    if let Some(v) = f("temperature") {
        s.temperature = v;
    }
    if let Some(v) = f("top_p") {
        s.top_p = v;
    }
    if let Some(v) = options["top_k"].as_i64() {
        s.top_k = v as i32;
    }
    if let Some(v) = f("min_p") {
        s.min_p = v;
    }
    if let Some(v) = f("repeat_penalty") {
        s.repeat_penalty = v;
    }
    if let Some(v) = f("presence_penalty") {
        s.presence_penalty = v;
    }
    match options["num_predict"].as_i64() {
        Some(n) if n >= 0 => s.max_tokens = Some(n as usize),
        Some(_) => s.max_tokens = None,
        None => {}
    }
    if let Some(seed) = options["seed"].as_u64() {
        s.seed = seed as u32;
    }
    let stop = stop_list(&options["stop"]);
    if !stop.is_empty() {
        s.stop = stop;
    }
}

pub fn format_of(value: &Value) -> Option<OutputFormat> {
    match value {
        Value::String(s) if s == "json" => Some(OutputFormat::Json),
        Value::Object(o) if !o.is_empty() => Some(OutputFormat::Schema(value.clone())),
        _ => None,
    }
}

/// What a chat API asks for, before it becomes an engine job.
pub struct ChatSpec {
    pub model: String,
    pub input: ChatInput,
    pub tools: Vec<Value>,
    pub format: Option<OutputFormat>,
    pub template_vars: Map<String, Value>,
    pub sampling: Sampling,
    pub keep_alive: Option<Duration>,
}

#[derive(Debug, Clone, Default)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub load_ms: u64,
    pub prompt_ms: u64,
    pub gen_seconds: f64,
    pub seconds: f64,
}

pub enum Out {
    Content(String),
    Reasoning(String),
    Calls(Vec<ParsedCall>),
    /// The engine is running an MCP tool the model called.
    ToolStart { name: String, arguments: Value },
    ToolResult { name: String, content: String, is_error: bool },
    Done { finish: &'static str, usage: Usage },
    Error(String),
}

/// A plain chat request, or one where the engine runs MCP tools itself.
pub enum Runner {
    Chat(ChatRun),
    Agent(crate::agent::AgentRun),
}

impl Runner {
    pub fn model(&self) -> String {
        match self {
            Runner::Chat(r) => r.model.clone(),
            Runner::Agent(r) => r.model.clone(),
        }
    }

    pub async fn next(&mut self) -> Option<Vec<Out>> {
        match self {
            Runner::Chat(r) => r.next().await,
            Runner::Agent(r) => r.next().await,
        }
    }

    pub async fn collect(self) -> Result<Collected, String> {
        match self {
            Runner::Chat(r) => r.collect().await,
            Runner::Agent(r) => r.collect().await,
        }
    }
}

/// One running chat request: engine events turned into reply text,
/// reasoning and tool calls.
pub struct ChatRun {
    rx: UnboundedReceiver<Event>,
    parser: Option<OutputParser>,
    pub model: String,
    usage: Usage,
    finished: bool,
}

impl ChatRun {
    /// Starts the job and waits until the prompt is evaluated, so problems
    /// (unknown model, prompt too long) come back as HTTP errors.
    pub async fn start(engine: &Engine, spec: ChatSpec) -> Result<Self, Response> {
        let (tx, mut rx) = unbounded_channel();
        let tools = spec.tools.clone();
        let model = spec.model.clone();
        engine.chat(ChatJob {
            model: spec.model,
            input: spec.input,
            tools: spec.tools,
            constrain_tools: true,
            format: spec.format,
            template_vars: spec.template_vars,
            sampling: spec.sampling,
            keep_alive: spec.keep_alive,
            events: tx,
        });
        match rx.recv().await {
            Some(Event::Started { format, thinking_open, prompt_tokens, load_ms, prompt_ms, .. }) => Ok(Self {
                rx,
                parser: Some(OutputParser::new(format, &tools, thinking_open)),
                model,
                usage: Usage { prompt_tokens, load_ms, prompt_ms, ..Default::default() },
                finished: false,
            }),
            Some(Event::Error(message)) => {
                let code = if message.contains("isn't installed") { StatusCode::NOT_FOUND } else { StatusCode::BAD_REQUEST };
                Err(error(code, message))
            }
            _ => Err(error(StatusCode::INTERNAL_SERVER_ERROR, "The engine stopped unexpectedly.")),
        }
    }

    /// The next batch of output; `None` once finished.
    pub async fn next(&mut self) -> Option<Vec<Out>> {
        if self.finished {
            return None;
        }
        let pieces = |pieces: Vec<Piece>| -> Vec<Out> {
            pieces
                .into_iter()
                .map(|p| match p {
                    Piece::Content(t) => Out::Content(t),
                    Piece::Reasoning(t) => Out::Reasoning(t),
                })
                .collect()
        };
        loop {
            match self.rx.recv().await {
                Some(Event::Text(text)) => {
                    let out = pieces(self.parser.as_mut().map(|p| p.feed(&text)).unwrap_or_default());
                    if !out.is_empty() {
                        return Some(out);
                    }
                }
                Some(Event::Started { .. }) => {}
                Some(Event::Error(message)) => {
                    self.finished = true;
                    return Some(vec![Out::Error(message)]);
                }
                done => {
                    self.finished = true;
                    let mut finish = "stop";
                    if let Some(Event::Done { completion_tokens, prompt_tokens, finish: f, seconds, gen_seconds }) = done {
                        finish = f;
                        if let Some(n) = prompt_tokens {
                            self.usage.prompt_tokens = n;
                        }
                        self.usage.completion_tokens = completion_tokens;
                        self.usage.seconds = seconds;
                        self.usage.gen_seconds = gen_seconds;
                    }
                    let (rest, calls) = self.parser.take().map(|p| p.finish()).unwrap_or_default();
                    let mut out = pieces(rest);
                    if !calls.is_empty() {
                        finish = "tool_calls";
                        out.push(Out::Calls(calls));
                    }
                    out.push(Out::Done { finish, usage: self.usage.clone() });
                    return Some(out);
                }
            }
        }
    }

    /// Runs to the end and gathers everything.
    pub async fn collect(mut self) -> Result<Collected, String> {
        let mut c = Collected::default();
        while let Some(batch) = self.next().await {
            for out in batch {
                match out {
                    Out::Content(t) => c.content.push_str(&t),
                    Out::Reasoning(t) => c.reasoning.push_str(&t),
                    Out::Calls(calls) => c.calls.extend(calls),
                    Out::Done { finish, usage } => {
                        c.finish = finish;
                        c.usage = usage;
                    }
                    Out::Error(message) => return Err(message),
                    Out::ToolStart { .. } | Out::ToolResult { .. } => {}
                }
            }
        }
        c.answer = c.content.clone();
        Ok(c)
    }
}

#[derive(Debug, Default)]
pub struct Collected {
    pub content: String,
    pub reasoning: String,
    pub calls: Vec<ParsedCall>,
    pub finish: &'static str,
    pub usage: Usage,
    /// MCP tools the engine ran, in order.
    pub tool_events: Vec<Value>,
    /// The conversation after the engine's own tool steps.
    pub messages: Vec<Value>,
    /// The last step's text (all of content for a plain chat).
    pub answer: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_alive_forms() {
        assert_eq!(parse_keep_alive(&json!("5m")), Some(Duration::from_secs(300)));
        assert_eq!(parse_keep_alive(&json!("1h30m")), Some(Duration::from_secs(5400)));
        assert_eq!(parse_keep_alive(&json!(0)), Some(Duration::ZERO));
        assert!(parse_keep_alive(&json!(-1)).unwrap() > Duration::from_secs(86_400 * 365));
        assert_eq!(parse_keep_alive(&json!("10")), Some(Duration::from_secs(10)));
    }

    #[test]
    fn rfc3339_dates() {
        assert_eq!(rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339(951_782_400), "2000-02-29T00:00:00Z");
    }
}
