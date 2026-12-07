//! The OpenAI API: chat completions (streaming, tools, structured output),
//! text completions, embeddings and the model list.

use crate::engine::{ChatInput, EmbedJob, OutputFormat, Sampling};

use crate::registry;
use crate::agent::{AgentRun, AgentSpec};
use crate::server::{base_sampling, Runner, error, format_of, now, parse_keep_alive, stop_list, AppState, ChatRun, ChatSpec, Out, Usage};
use crate::tools::ParsedCall;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, StreamExt};
use serde_json::{json, Map, Value};
use std::convert::Infallible;

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .route("/v1/embeddings", post(embeddings))
}

async fn models(State(engine): State<AppState>) -> Json<Value> {
    let dirs = engine.config.extra_dirs.clone();
    let found = tokio::task::spawn_blocking(move || registry::discover(&dirs)).await.unwrap_or_default();
    let mut data: Vec<Value> = found
        .iter()
        .map(|m| json!({ "id": m.name, "object": "model", "created": m.modified, "owned_by": m.source, "size": m.size, "path": m.path, "adapter": m.adapter }))
        .collect();
    // Models on rented PCs, unless this machine holds one by the same name.
    data.extend(crate::outside::all().into_iter().filter(|(name, _)| !found.iter().any(|m| &m.name == name)).map(|(name, m)| json!({ "id": name, "object": "model", "created": 0, "owned_by": "outside", "size": 0, "place": m.place })));
    Json(json!({ "object": "list", "data": data }))
}

fn sampling(engine: &AppState, model: &str, body: &Value) -> Sampling {
    let mut s = base_sampling(engine, model);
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
    if let Some(n) = body["max_completion_tokens"].as_u64().or(body["max_tokens"].as_u64()) {
        s.max_tokens = Some(n as usize);
    }
    if let Some(seed) = body["seed"].as_u64() {
        s.seed = seed as u32;
    }
    let stop = stop_list(&body["stop"]);
    if !stop.is_empty() {
        s.stop = stop;
    }
    s
}

fn response_format(body: &Value) -> Option<OutputFormat> {
    let rf = &body["response_format"];
    match rf["type"].as_str() {
        Some("json_object") => Some(OutputFormat::Json),
        Some("json_schema") => format_of(&rf["json_schema"]["schema"]).or(Some(OutputFormat::Json)),
        _ => None,
    }
}

fn required_model(body: &Value) -> Result<String, Response> {
    body["model"]
        .as_str()
        .filter(|m| !m.trim().is_empty())
        .map(String::from)
        .ok_or_else(|| error(StatusCode::BAD_REQUEST, "\"model\" is required."))
}

pub fn tool_calls_json(calls: &[ParsedCall], with_index: bool) -> Value {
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

fn usage_json(u: &Usage) -> Value {
    json!({ "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens, "total_tokens": u.prompt_tokens + u.completion_tokens })
}

async fn chat(State(engine): State<AppState>, Json(body): Json<Value>) -> Response {
    let model = match crate::control::model_or_default(&engine, &body) {
        Ok(m) => m,
        Err(r) => return r,
    };
    let Some(messages) = body["messages"].as_array().cloned() else {
        return error(StatusCode::BAD_REQUEST, "\"messages\" is required.");
    };
    let tools: Vec<Value> = if body["tool_choice"] == "none" { Vec::new() } else { body["tools"].as_array().cloned().unwrap_or_default() };
    let template_vars: Map<String, Value> = body["chat_template_kwargs"].as_object().cloned().unwrap_or_default();
    let (mcp, max_steps) = crate::agent::mcp_request(&body);
    let spec = AgentSpec {
        sampling: sampling(&engine, &model, &body),
        model,
        messages,
        client_tools: tools,
        mcp,
        format: response_format(&body),
        template_vars,
        keep_alive: parse_keep_alive(&body["keep_alive"]),
        max_steps,
    };
    let run = match AgentRun::start(engine.clone(), spec).await {
        Ok(run) => Runner::Agent(run),
        Err(response) => return response,
    };
    let id = format!("chatcmpl-joy{}", now());
    if body["stream"].as_bool().unwrap_or(false) {
        return stream_chat(run, id, "chat.completion.chunk").into_response();
    }
    let model = run.model();
    match run.collect().await {
        Ok(c) => {
            let mut message = json!({ "role": "assistant", "content": c.content });
            if !c.tool_events.is_empty() {
                message["joy_tool_events"] = json!(c.tool_events);
            }
            if !c.reasoning.is_empty() {
                message["reasoning_content"] = json!(c.reasoning);
            }
            if !c.calls.is_empty() {
                message["tool_calls"] = tool_calls_json(&c.calls, false);
            }
            Json(json!({
                "id": id, "object": "chat.completion", "created": now(), "model": model,
                "choices": [{ "index": 0, "message": message, "finish_reason": c.finish }],
                "usage": usage_json(&c.usage),
            }))
            .into_response()
        }
        Err(message) => error(StatusCode::INTERNAL_SERVER_ERROR, message),
    }
}

/// Server-sent events in OpenAI's chunk format. `object` is
/// `chat.completion.chunk` or `text_completion`.
fn stream_chat(run: Runner, id: String, object: &'static str) -> Sse<impl futures_util::Stream<Item = Result<SseEvent, Infallible>>> {
    let model = run.model();
    let chat = object != "text_completion";
    let chunk = move |delta: Value, finish: Option<&str>| -> String {
        let choice = if chat {
            json!({ "index": 0, "delta": delta, "finish_reason": finish })
        } else {
            json!({ "index": 0, "text": delta["content"].as_str().unwrap_or(""), "finish_reason": finish })
        };
        json!({ "id": id, "object": object, "created": now(), "model": model, "choices": [choice] }).to_string()
    };
    let first = if chat { vec![chunk(json!({ "role": "assistant", "content": "" }), None)] } else { Vec::new() };
    let state = (Some(run), std::collections::VecDeque::from(first), chunk);
    Sse::new(stream::unfold(state, |(mut run, mut queue, chunk)| async move {
        loop {
            if let Some(data) = queue.pop_front() {
                return Some((Ok(SseEvent::default().data(data)), (run, queue, chunk)));
            }
            let r = run.as_mut()?;
            match r.next().await {
                Some(batch) => {
                    for out in batch {
                        match out {
                            Out::Content(t) => queue.push_back(chunk(json!({ "content": t }), None)),
                            Out::Reasoning(t) => queue.push_back(chunk(json!({ "reasoning_content": t }), None)),
                            Out::Calls(calls) => queue.push_back(chunk(json!({ "tool_calls": tool_calls_json(&calls, true) }), None)),
                            // Extension fields: OpenAI clients ignore them, Joy shows them.
                            Out::ToolStart { name, arguments } => queue.push_back(chunk(json!({ "joy_tool": { "type": "call", "name": name, "arguments": arguments } }), None)),
                            Out::ToolResult { name, content, is_error } => queue.push_back(chunk(json!({ "joy_tool": { "type": "result", "name": name, "content": content, "is_error": is_error } }), None)),
                            Out::Done { finish, usage } => {
                                let mut last: Value = serde_json::from_str(&chunk(json!({}), Some(finish))).unwrap_or_default();
                                last["usage"] = usage_json(&usage);
                                queue.push_back(last.to_string());
                                queue.push_back("[DONE]".into());
                            }
                            Out::Error(message) => {
                                queue.push_back(json!({ "error": { "message": message } }).to_string());
                                queue.push_back("[DONE]".into());
                            }
                        }
                    }
                }
                None => run = None,
            }
        }
    })
    .boxed())
}

async fn completions(State(engine): State<AppState>, Json(body): Json<Value>) -> Response {
    let model = match crate::control::model_or_default(&engine, &body) {
        Ok(m) => m,
        Err(r) => return r,
    };
    let prompt = match &body["prompt"] {
        Value::String(s) => s.clone(),
        Value::Array(list) => list.iter().filter_map(|v| v.as_str()).collect::<Vec<_>>().join(""),
        _ => return error(StatusCode::BAD_REQUEST, "\"prompt\" is required."),
    };
    let model_name = model.clone();
    let spec = ChatSpec {
        model,
        input: ChatInput::Raw(prompt),
        tools: Vec::new(),
        format: response_format(&body),
        template_vars: Map::new(),
        sampling: sampling(&engine, &model_name, &body),
        keep_alive: parse_keep_alive(&body["keep_alive"]),
    };
    let run = match ChatRun::start(&engine, spec).await {
        Ok(run) => Runner::Chat(run),
        Err(response) => return response,
    };
    let id = format!("cmpl-joy{}", now());
    if body["stream"].as_bool().unwrap_or(false) {
        return stream_chat(run, id, "text_completion").into_response();
    }
    let model = run.model();
    match run.collect().await {
        Ok(c) => Json(json!({
            "id": id, "object": "text_completion", "created": now(), "model": model,
            "choices": [{ "index": 0, "text": format!("{}{}", c.reasoning, c.content), "finish_reason": c.finish }],
            "usage": usage_json(&c.usage),
        }))
        .into_response(),
        Err(message) => error(StatusCode::INTERNAL_SERVER_ERROR, message),
    }
}

pub fn embed_inputs(value: &Value) -> Option<Vec<String>> {
    match value {
        Value::String(s) => Some(vec![s.clone()]),
        Value::Array(list) if list.iter().all(|v| v.is_string()) => Some(list.iter().filter_map(|v| v.as_str().map(String::from)).collect()),
        _ => None,
    }
}

pub async fn run_embed(engine: &AppState, model: String, inputs: Vec<String>, keep_alive: Option<std::time::Duration>) -> Result<crate::engine::Embeddings, Response> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    engine.embed(EmbedJob { model, inputs, keep_alive, reply: tx });
    match rx.await {
        Ok(Ok(result)) => Ok(result),
        Ok(Err(e)) => {
            let message = format!("{e:#}");
            let code = if message.contains("isn't installed") { StatusCode::NOT_FOUND } else { StatusCode::BAD_REQUEST };
            Err(error(code, message))
        }
        Err(_) => Err(error(StatusCode::INTERNAL_SERVER_ERROR, "The engine stopped unexpectedly.")),
    }
}

async fn embeddings(State(engine): State<AppState>, Json(body): Json<Value>) -> Response {
    let model = match required_model(&body) {
        Ok(m) => m,
        Err(r) => return r,
    };
    let Some(inputs) = embed_inputs(&body["input"]) else {
        return error(StatusCode::BAD_REQUEST, "\"input\" must be a string or a list of strings.");
    };
    match run_embed(&engine, model.clone(), inputs, parse_keep_alive(&body["keep_alive"])).await {
        Ok(result) => {
            let data: Vec<Value> = result
                .vectors
                .iter()
                .enumerate()
                .map(|(i, v)| json!({ "object": "embedding", "index": i, "embedding": v }))
                .collect();
            Json(json!({ "object": "list", "data": data, "model": model, "usage": { "prompt_tokens": result.tokens, "total_tokens": result.tokens } })).into_response()
        }
        Err(response) => response,
    }
}
