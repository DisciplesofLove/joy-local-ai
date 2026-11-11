//! Ollama's API, so every Ollama client (Open WebUI, Continue, LangChain's
//! ChatOllama, the `ollama` libraries) can point at Joy Engine unchanged.
//! Replies stream as newline-delimited JSON, as Ollama's do.

use crate::engine::{ChatInput, Sampling};
use crate::openai::{embed_inputs, run_embed};
use crate::registry::{self, ModelEntry};
use crate::server::{error, format_of, now, parse_keep_alive, rfc3339, stop_list, AppState, ChatRun, ChatSpec, Out, Usage, DEFAULT_MAX_TOKENS};
use crate::tools::ParsedCall;
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, StreamExt};
use serde_json::{json, Map, Value};
use std::convert::Infallible;

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/api/version", get(|| async { Json(json!({ "version": concat!("0.13.0-joy-", env!("CARGO_PKG_VERSION")) })) }))
        .route("/api/tags", get(tags))
        .route("/api/ps", get(ps))
        .route("/api/show", post(show))
        .route("/api/chat", post(chat))
        .route("/api/generate", post(generate))
        .route("/api/embed", post(embed))
        .route("/api/embeddings", post(embeddings_legacy))
}

/// Size class and quantization guessed from the model's name and file.
fn details(m: &ModelEntry) -> Value {
    let lower = format!("{} {}", m.name, m.path.file_name().unwrap_or_default().to_string_lossy()).to_lowercase();
    let quant = ["q2_k", "q3_k_s", "q3_k_m", "q3_k_l", "q4_0", "q4_1", "q4_k_s", "q4_k_m", "q5_0", "q5_1", "q5_k_s", "q5_k_m", "q6_k", "q8_0", "f16", "bf16", "iq4_xs", "iq3_m", "mxfp4"]
        .iter()
        .find(|q| lower.contains(*q))
        .map(|q| q.to_uppercase())
        .unwrap_or_default();
    let size = regex::Regex::new(r"(\d+(?:\.\d+)?)b\b").ok().and_then(|r| r.captures(&lower)).map(|c| format!("{}B", &c[1])).unwrap_or_default();
    let family = m.name.rsplit('/').next().unwrap_or_default().split(':').next().unwrap_or_default().to_string();
    json!({ "format": "gguf", "family": family, "families": [family], "parameter_size": size, "quantization_level": quant, "parent_model": "" })
}

fn digest(m: &ModelEntry) -> String {
    m.digest.clone().unwrap_or_default()
}

async fn tags(State(engine): State<AppState>) -> Json<Value> {
    let dirs = engine.config.extra_dirs.clone();
    let found = tokio::task::spawn_blocking(move || registry::discover(&dirs)).await.unwrap_or_default();
    let models: Vec<Value> = found
        .iter()
        .map(|m| json!({ "name": m.name, "model": m.name, "modified_at": rfc3339(m.modified), "size": m.size, "digest": digest(m), "details": details(m) }))
        .collect();
    Json(json!({ "models": models }))
}

async fn ps(State(engine): State<AppState>) -> Json<Value> {
    let models: Vec<Value> = engine
        .loaded()
        .iter()
        .map(|l| {
            let entry = engine.find(&l.name);
            json!({
                "name": l.name, "model": l.name, "size": l.size, "size_vram": if engine.gpu_offload() { l.size } else { 0 },
                "digest": entry.as_ref().map(digest).unwrap_or_default(),
                "details": entry.as_ref().map(details).unwrap_or(json!({})),
                "expires_at": rfc3339(l.expires_at), "context_length": l.ctx_size,
            })
        })
        .collect();
    Json(json!({ "models": models }))
}

async fn show(State(engine): State<AppState>, Json(body): Json<Value>) -> Response {
    let name = body["model"].as_str().or(body["name"].as_str()).unwrap_or_default().to_string();
    let Some(m) = engine.find(&name) else {
        return error(StatusCode::NOT_FOUND, format!("model '{name}' not found"));
    };
    let embedding = m.name.contains("embed") || m.name.contains("bge") || m.name.contains("minilm");
    let capabilities = if embedding { json!(["embedding"]) } else { json!(["completion", "tools", "thinking"]) };
    Json(json!({
        "modelfile": format!("FROM {}\n", m.path.display()),
        "parameters": "", "template": "",
        "details": details(&m),
        "model_info": { "general.file": m.path, "joy.source": m.source, "joy.adapter": m.adapter },
        "capabilities": capabilities,
        "modified_at": rfc3339(m.modified),
    }))
    .into_response()
}

/// Ollama's `options` object.
fn sampling(options: &Value) -> Sampling {
    let mut s = Sampling::default();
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
    s.max_tokens = Some(match options["num_predict"].as_i64() {
        Some(n) if n >= 0 => n as usize,
        Some(_) => usize::MAX,
        None => DEFAULT_MAX_TOKENS,
    });
    s.seed = options["seed"].as_u64().unwrap_or(0) as u32;
    s.stop = stop_list(&options["stop"]);
    s
}

fn template_vars(body: &Value) -> Map<String, Value> {
    let mut vars = Map::new();
    if let Some(think) = body["think"].as_bool() {
        vars.insert("enable_thinking".into(), json!(think));
    }
    vars
}

/// Ollama sends tool-call arguments as objects; the engine works in OpenAI form.
fn to_openai_messages(messages: &[Value]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| {
            let mut m = m.clone();
            if let Some(calls) = m["tool_calls"].as_array_mut() {
                for (i, call) in calls.iter_mut().enumerate() {
                    if call["id"].is_null() {
                        call["id"] = json!(format!("call_{i}"));
                    }
                    call["type"] = json!("function");
                }
            }
            m
        })
        .collect()
}

fn ollama_calls(calls: &[ParsedCall]) -> Value {
    calls
        .iter()
        .map(|c| json!({ "function": { "name": c.name, "arguments": serde_json::from_str::<Value>(&c.arguments).unwrap_or(json!({})) } }))
        .collect()
}

fn ns(ms: f64) -> u64 {
    (ms * 1_000_000.0) as u64
}

fn timings(u: &Usage) -> Value {
    json!({
        "total_duration": ns(u.seconds * 1000.0 + u.load_ms as f64),
        "load_duration": ns(u.load_ms as f64),
        "prompt_eval_count": u.prompt_tokens,
        "prompt_eval_duration": ns(u.prompt_ms as f64),
        "eval_count": u.completion_tokens,
        "eval_duration": ns(u.gen_seconds * 1000.0),
    })
}

fn ndjson(stream: impl futures_util::Stream<Item = String> + Send + 'static) -> Response {
    let body = Body::from_stream(stream.map(|line| Ok::<_, Infallible>(format!("{line}\n"))));
    ([(header::CONTENT_TYPE, "application/x-ndjson")], body).into_response()
}

/// Drives a run as Ollama replies: `chat` puts text in `message`, `generate` in `response`.
async fn reply(run: ChatRun, chat: bool, stream: bool) -> Response {
    let model = run.model.clone();
    let line = move |content: &str, thinking: &str, calls: Option<&[ParsedCall]>, done: Option<(&str, &Usage)>| -> Value {
        let mut v = json!({ "model": model, "created_at": rfc3339(now()), "done": done.is_some() });
        if chat {
            let mut message = json!({ "role": "assistant", "content": content });
            if !thinking.is_empty() {
                message["thinking"] = json!(thinking);
            }
            if let Some(calls) = calls.filter(|c| !c.is_empty()) {
                message["tool_calls"] = ollama_calls(calls);
            }
            v["message"] = message;
        } else {
            v["response"] = json!(content);
            if !thinking.is_empty() {
                v["thinking"] = json!(thinking);
            }
        }
        if let Some((finish, usage)) = done {
            v["done_reason"] = json!(if finish == "tool_calls" { "stop" } else { finish });
            if let Value::Object(t) = timings(usage) {
                v.as_object_mut().unwrap().extend(t);
            }
        }
        v
    };
    if !stream {
        return match run.collect().await {
            Ok(c) => Json(line(&c.content, &c.reasoning, Some(&c.calls), Some((c.finish, &c.usage)))).into_response(),
            Err(message) => error(StatusCode::INTERNAL_SERVER_ERROR, message),
        };
    }
    let state = (Some(run), std::collections::VecDeque::<String>::new(), line);
    let s = stream::unfold(state, |(mut run, mut queue, line)| async move {
        loop {
            if let Some(next) = queue.pop_front() {
                return Some((next, (run, queue, line)));
            }
            let r = run.as_mut()?;
            match r.next().await {
                Some(batch) => {
                    for out in batch {
                        let v = match out {
                            Out::Content(t) => line(&t, "", None, None),
                            Out::Reasoning(t) => line("", &t, None, None),
                            Out::Calls(calls) => line("", "", Some(&calls), None),
                            Out::Done { finish, usage } => line("", "", None, Some((finish, &usage))),
                            Out::Error(message) => json!({ "error": message }),
                        };
                        queue.push_back(v.to_string());
                    }
                }
                None => run = None,
            }
        }
    });
    ndjson(s)
}

fn required_model(body: &Value) -> Result<String, Response> {
    body["model"]
        .as_str()
        .filter(|m| !m.trim().is_empty())
        .map(String::from)
        .ok_or_else(|| error(StatusCode::BAD_REQUEST, "model is required"))
}

/// An empty request only loads (or, with keep_alive 0, unloads) the model.
async fn load_only(engine: &AppState, model: String, body: &Value, chat: bool) -> Response {
    let keep_alive = parse_keep_alive(&body["keep_alive"]);
    if keep_alive == Some(std::time::Duration::ZERO) {
        engine.unload(Some(&model));
        let mut v = json!({ "model": model, "created_at": rfc3339(now()), "done": true, "done_reason": "unload" });
        v[if chat { "message" } else { "response" }] = if chat { json!({ "role": "assistant", "content": "" }) } else { json!("") };
        return Json(v).into_response();
    }
    let spec = ChatSpec {
        model: model.clone(),
        input: ChatInput::Raw("\n".into()),
        tools: Vec::new(),
        format: None,
        template_vars: Map::new(),
        sampling: Sampling { max_tokens: Some(0), ..Default::default() },
        keep_alive,
    };
    match ChatRun::start(engine, spec).await {
        Ok(run) => {
            let _ = run.collect().await;
            let mut v = json!({ "model": model, "created_at": rfc3339(now()), "done": true, "done_reason": "load" });
            v[if chat { "message" } else { "response" }] = if chat { json!({ "role": "assistant", "content": "" }) } else { json!("") };
            Json(v).into_response()
        }
        Err(response) => response,
    }
}

async fn chat(State(engine): State<AppState>, Json(body): Json<Value>) -> Response {
    let model = match required_model(&body) {
        Ok(m) => m,
        Err(r) => return r,
    };
    let messages = body["messages"].as_array().cloned().unwrap_or_default();
    if messages.is_empty() {
        return load_only(&engine, model, &body, true).await;
    }
    let spec = ChatSpec {
        model,
        input: ChatInput::Messages(to_openai_messages(&messages)),
        tools: body["tools"].as_array().cloned().unwrap_or_default(),
        format: format_of(&body["format"]),
        template_vars: template_vars(&body),
        sampling: sampling(&body["options"]),
        keep_alive: parse_keep_alive(&body["keep_alive"]),
    };
    match ChatRun::start(&engine, spec).await {
        Ok(run) => reply(run, true, body["stream"].as_bool().unwrap_or(true)).await,
        Err(response) => response,
    }
}

async fn generate(State(engine): State<AppState>, Json(body): Json<Value>) -> Response {
    let model = match required_model(&body) {
        Ok(m) => m,
        Err(r) => return r,
    };
    let prompt = body["prompt"].as_str().unwrap_or_default().to_string();
    if prompt.is_empty() {
        return load_only(&engine, model, &body, false).await;
    }
    let input = if body["raw"].as_bool().unwrap_or(false) {
        ChatInput::Raw(prompt)
    } else {
        let mut messages = Vec::new();
        if let Some(system) = body["system"].as_str().filter(|s| !s.is_empty()) {
            messages.push(json!({ "role": "system", "content": system }));
        }
        messages.push(json!({ "role": "user", "content": prompt }));
        ChatInput::Messages(messages)
    };
    let spec = ChatSpec {
        model,
        input,
        tools: Vec::new(),
        format: format_of(&body["format"]),
        template_vars: template_vars(&body),
        sampling: sampling(&body["options"]),
        keep_alive: parse_keep_alive(&body["keep_alive"]),
    };
    match ChatRun::start(&engine, spec).await {
        Ok(run) => reply(run, false, body["stream"].as_bool().unwrap_or(true)).await,
        Err(response) => response,
    }
}

async fn embed(State(engine): State<AppState>, Json(body): Json<Value>) -> Response {
    let model = match required_model(&body) {
        Ok(m) => m,
        Err(r) => return r,
    };
    let Some(inputs) = embed_inputs(&body["input"]) else {
        return error(StatusCode::BAD_REQUEST, "input must be a string or a list of strings");
    };
    let started = std::time::Instant::now();
    match run_embed(&engine, model.clone(), inputs, parse_keep_alive(&body["keep_alive"])).await {
        Ok(r) => Json(json!({
            "model": model, "embeddings": r.vectors,
            "total_duration": started.elapsed().as_nanos() as u64, "load_duration": r.load_ms * 1_000_000, "prompt_eval_count": r.tokens,
        }))
        .into_response(),
        Err(response) => response,
    }
}

async fn embeddings_legacy(State(engine): State<AppState>, Json(body): Json<Value>) -> Response {
    let model = match required_model(&body) {
        Ok(m) => m,
        Err(r) => return r,
    };
    let prompt = body["prompt"].as_str().unwrap_or_default().to_string();
    match run_embed(&engine, model, vec![prompt], parse_keep_alive(&body["keep_alive"])).await {
        Ok(r) => Json(json!({ "embedding": r.vectors.into_iter().next().unwrap_or_default() })).into_response(),
        Err(response) => response,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn details_from_names() {
        let m = ModelEntry {
            name: "qwen3-coder:30b".into(),
            path: PathBuf::from("blob"),
            adapter: None,
            size: 1,
            source: "ollama",
            modified: 0,
            digest: None,
        };
        let d = details(&m);
        assert_eq!(d["parameter_size"], "30B");
        assert_eq!(d["family"], "qwen3-coder");
        let gguf = ModelEntry { name: "Qwen2.5-0.5B-Instruct-Q4_K_M".into(), path: PathBuf::from("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"), ..m };
        assert_eq!(details(&gguf)["quantization_level"], "Q4_K_M");
        assert_eq!(details(&gguf)["parameter_size"], "0.5B");
    }
}
