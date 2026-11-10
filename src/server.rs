//! OpenAI-compatible HTTP API, so anything that talks to OpenAI, Ollama's
//! `/v1` or LM Studio can use the engine unchanged.

use crate::engine::{Engine, Event, Job, Sampling};
use crate::registry;
use crate::tools::{OutputParser, ParsedCall, Piece};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream, StreamExt};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

const DEFAULT_MAX_TOKENS: usize = 16_384;

pub fn router(engine: Arc<Engine>) -> Router {
    Router::new()
        .route("/", get(|| async { "joy-engine is running" }))
        .route("/health", get(|| async { Json(json!({ "status": "ok" })) }))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/engine/status", get(status))
        .route("/v1/engine/unload", post(unload))
        // Agent conversations carry whole files.
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(engine)
}

async fn models(State(engine): State<Arc<Engine>>) -> Json<Value> {
    let dirs = engine.config.extra_dirs.clone();
    let found = tokio::task::spawn_blocking(move || registry::discover(&dirs)).await.unwrap_or_default();
    let data: Vec<Value> = found
        .iter()
        .map(|m| json!({ "id": m.name, "object": "model", "owned_by": m.source, "size": m.size, "path": m.path, "adapter": m.adapter }))
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

async fn status(State(engine): State<Arc<Engine>>) -> Json<Value> {
    Json(json!({ "status": engine.status(), "config": { "ctx_size": engine.config.ctx_size, "gpu_layers": engine.config.gpu_layers, "keep_alive_secs": engine.config.keep_alive.as_secs() } }))
}

async fn unload(State(engine): State<Arc<Engine>>) -> Json<Value> {
    engine.unload();
    Json(json!({ "ok": true }))
}

fn error(code: StatusCode, message: impl Into<String>) -> Response {
    (code, Json(json!({ "error": { "message": message.into(), "type": "invalid_request_error" } }))).into_response()
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn sampling(body: &Value) -> Sampling {
    let mut s = Sampling::default();
    let f = |key: &str| body[key].as_f64().map(|v| v as f32);
    if let Some(v) = f("temperature") {
        s.temperature = v;
    }
    if let Some(v) = f("top_p") {
        s.top_p = v;
    }
    if let Some(v) = body["top_k"].as_i64() {
        s.top_k = v as i32;
    }
    if let Some(v) = f("min_p") {
        s.min_p = v;
    }
    if let Some(v) = f("presence_penalty") {
        s.presence_penalty = v;
    }
    if let Some(v) = f("repeat_penalty") {
        s.repeat_penalty = v;
    }
    // A cap keeps a model that lost its way from filling the whole context.
    s.max_tokens = Some(body["max_completion_tokens"].as_u64().or(body["max_tokens"].as_u64()).map_or(DEFAULT_MAX_TOKENS, |v| v as usize));
    s.seed = body["seed"].as_u64().unwrap_or(0) as u32;
    s.stop = match &body["stop"] {
        Value::String(one) => vec![one.clone()],
        Value::Array(list) => list.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
        _ => Vec::new(),
    };
    s
}

async fn chat(State(engine): State<Arc<Engine>>, Json(body): Json<Value>) -> Response {
    let Some(model) = body["model"].as_str().filter(|m| !m.trim().is_empty()).map(String::from) else {
        return error(StatusCode::BAD_REQUEST, "\"model\" is required.");
    };
    let Some(messages) = body["messages"].as_array().cloned() else {
        return error(StatusCode::BAD_REQUEST, "\"messages\" is required.");
    };
    let tool_choice_none = body["tool_choice"] == "none";
    let tools: Vec<Value> = if tool_choice_none { Vec::new() } else { body["tools"].as_array().cloned().unwrap_or_default() };
    let (tx, mut rx) = unbounded_channel();
    engine.submit(Job { model: model.clone(), messages, tools: tools.clone(), constrain_tools: true, sampling: sampling(&body), events: tx });

    // Wait for the prompt to be accepted so errors come back as HTTP errors.
    let (format, thinking_open, prompt_tokens) = match rx.recv().await {
        Some(Event::Started { format, thinking_open, prompt_tokens, .. }) => (format, thinking_open, prompt_tokens),
        Some(Event::Error(message)) => {
            let code = if message.contains("isn't installed") { StatusCode::NOT_FOUND } else { StatusCode::INTERNAL_SERVER_ERROR };
            return error(code, message);
        }
        _ => return error(StatusCode::INTERNAL_SERVER_ERROR, "The engine stopped unexpectedly."),
    };
    let parser = OutputParser::new(format, &tools, thinking_open);
    let id = format!("chatcmpl-joy{}", now());
    if body["stream"].as_bool().unwrap_or(false) {
        Sse::new(sse_stream(rx, parser, id, model, prompt_tokens)).into_response()
    } else {
        complete(rx, parser, id, model, prompt_tokens).await
    }
}

fn tool_calls_json(calls: &[ParsedCall], with_index: bool) -> Value {
    let stamp = now();
    calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut call = json!({ "id": format!("call_{stamp}_{i}"), "type": "function", "function": { "name": c.name, "arguments": c.arguments } });
            if with_index {
                call["index"] = json!(i);
            }
            call
        })
        .collect()
}

fn usage(prompt_tokens: usize, completion_tokens: usize) -> Value {
    json!({ "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens })
}

async fn complete(mut rx: UnboundedReceiver<Event>, mut parser: OutputParser, id: String, model: String, prompt_tokens: usize) -> Response {
    let (mut content, mut reasoning) = (String::new(), String::new());
    let take = |pieces: Vec<Piece>, content: &mut String, reasoning: &mut String| {
        for piece in pieces {
            match piece {
                Piece::Content(t) => content.push_str(&t),
                Piece::Reasoning(t) => reasoning.push_str(&t),
            }
        }
    };
    let mut done = None;
    while let Some(event) = rx.recv().await {
        match event {
            Event::Text(text) => take(parser.feed(&text), &mut content, &mut reasoning),
            Event::Done { completion_tokens, finish, .. } => {
                done = Some((completion_tokens, finish));
                break;
            }
            Event::Error(message) => return error(StatusCode::INTERNAL_SERVER_ERROR, message),
            Event::Started { .. } => {}
        }
    }
    let (completion_tokens, finish) = done.unwrap_or((0, "stop"));
    let (rest, calls) = parser.finish();
    take(rest, &mut content, &mut reasoning);
    let mut message = json!({ "role": "assistant", "content": content });
    if !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }
    if !calls.is_empty() {
        message["tool_calls"] = tool_calls_json(&calls, false);
    }
    let finish = if calls.is_empty() { finish } else { "tool_calls" };
    Json(json!({
        "id": id, "object": "chat.completion", "created": now(), "model": model,
        "choices": [{ "index": 0, "message": message, "finish_reason": finish }],
        "usage": usage(prompt_tokens, completion_tokens),
    }))
    .into_response()
}

struct StreamState {
    rx: UnboundedReceiver<Event>,
    parser: Option<OutputParser>,
    id: String,
    model: String,
    prompt_tokens: usize,
    queue: std::collections::VecDeque<String>,
    finished: bool,
}

impl StreamState {
    fn chunk(&self, delta: Value, finish: Option<&str>) -> String {
        json!({
            "id": self.id, "object": "chat.completion.chunk", "created": now(), "model": self.model,
            "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
        })
        .to_string()
    }

    fn push_pieces(&mut self, pieces: Vec<Piece>) {
        for piece in pieces {
            let delta = match piece {
                Piece::Content(t) => json!({ "content": t }),
                Piece::Reasoning(t) => json!({ "reasoning_content": t }),
            };
            let chunk = self.chunk(delta, None);
            self.queue.push_back(chunk);
        }
    }
}

fn sse_stream(rx: UnboundedReceiver<Event>, parser: OutputParser, id: String, model: String, prompt_tokens: usize) -> impl Stream<Item = Result<SseEvent, Infallible>> {
    let mut state = StreamState { rx, parser: Some(parser), id, model, prompt_tokens, queue: Default::default(), finished: false };
    let first = state.chunk(json!({ "role": "assistant", "content": "" }), None);
    state.queue.push_back(first);
    stream::unfold(state, |mut state| async move {
        loop {
            if let Some(data) = state.queue.pop_front() {
                return Some((Ok(SseEvent::default().data(data)), state));
            }
            if state.finished {
                return None;
            }
            match state.rx.recv().await {
                Some(Event::Text(text)) => {
                    let pieces = state.parser.as_mut().map(|p| p.feed(&text)).unwrap_or_default();
                    state.push_pieces(pieces);
                }
                Some(Event::Started { .. }) => {}
                Some(Event::Error(message)) => {
                    state.queue.push_back(json!({ "error": { "message": message } }).to_string());
                    state.queue.push_back("[DONE]".into());
                    state.finished = true;
                }
                done @ (Some(Event::Done { .. }) | None) => {
                    let (completion_tokens, finish) = match done {
                        Some(Event::Done { completion_tokens, finish, .. }) => (completion_tokens, finish),
                        _ => (0, "stop"),
                    };
                    let (rest, calls) = state.parser.take().map(|p| p.finish()).unwrap_or_default();
                    state.push_pieces(rest);
                    if !calls.is_empty() {
                        let chunk = state.chunk(json!({ "tool_calls": tool_calls_json(&calls, true) }), None);
                        state.queue.push_back(chunk);
                    }
                    let finish = if calls.is_empty() { finish } else { "tool_calls" };
                    let mut last: Value = serde_json::from_str(&state.chunk(json!({}), Some(finish))).unwrap_or_default();
                    last["usage"] = usage(state.prompt_tokens, completion_tokens);
                    state.queue.push_back(last.to_string());
                    state.queue.push_back("[DONE]".into());
                    state.finished = true;
                }
            }
        }
    })
    .boxed()
}
