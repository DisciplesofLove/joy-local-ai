//! The control requests Joy Engine shares with Sovereign OS's engine, so the
//! two answer JoyCreate the same way:
//!
//!   POST /v1/engine/load {model?, keep_alive?}  load a model now, before the first chat
//!   GET  /v1/engine/default                     the model used when a request names none, and why
//!   PUT  /v1/engine/default {model}             pin it ("" unpins)
//!   POST /v1/engine/bench {model?, tokens?}     speed test: read a fixed text, write tokens
//!   GET  /v1/engine/bench                       earlier speed tests, newest first

use crate::engine::{ChatInput, Engine, Sampling};
use crate::registry;
use crate::server::{error, now, parse_keep_alive, AppState, ChatRun, ChatSpec, Usage};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Map, Value};
use std::path::PathBuf;
use std::time::Instant;

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/v1/engine/load", post(load))
        .route("/v1/engine/default", get(default).put(set_default))
        .route("/v1/engine/bench", post(bench).get(benches))
}

/// The model a request named, else the engine's default.
pub fn model_or_default(engine: &Engine, body: &Value) -> Result<String, Response> {
    if let Some(m) = body["model"].as_str().filter(|m| !m.trim().is_empty()) {
        return Ok(m.to_string());
    }
    engine.default_model().map(|(m, _)| m.name).ok_or_else(|| error(StatusCode::NOT_FOUND, "No model is installed yet. Pull one on the Local AI page or put a .gguf file in the models folder."))
}

async fn load(State(engine): State<AppState>, body: Option<Json<Value>>) -> Response {
    let body = body.map(|b| b.0).unwrap_or_default();
    let model = match model_or_default(&engine, &body) {
        Ok(m) => m,
        Err(r) => return r,
    };
    let started = Instant::now();
    match preload(&engine, &model, parse_keep_alive(&body["keep_alive"])).await {
        Ok(()) => Json(json!({ "ok": true, "model": model, "load_ms": started.elapsed().as_millis() as u64 })).into_response(),
        Err(r) => r,
    }
}

/// Loads a model and returns once it is ready.
pub async fn preload(engine: &Engine, model: &str, keep_alive: Option<std::time::Duration>) -> Result<(), Response> {
    let spec = ChatSpec {
        model: model.to_string(),
        input: ChatInput::Raw("\n".into()),
        tools: Vec::new(),
        format: None,
        template_vars: Map::new(),
        sampling: Sampling { max_tokens: Some(0), ..Default::default() },
        keep_alive,
    };
    let run = ChatRun::start(engine, spec).await?;
    run.collect().await.map(|_| ()).map_err(|m| error(StatusCode::INTERNAL_SERVER_ERROR, m))
}

async fn default(State(engine): State<AppState>) -> Json<Value> {
    let picked = engine.default_model();
    Json(json!({
        "model": picked.as_ref().map(|(m, _)| m.name.clone()),
        "why": picked.as_ref().map(|(_, why)| *why),
        "size": picked.as_ref().map(|(m, _)| m.size),
        "pinned": registry::pinned_default(),
        "budget_bytes": engine.memory_budget(),
    }))
}

async fn set_default(State(engine): State<AppState>, Json(body): Json<Value>) -> Response {
    let name = body["model"].as_str().unwrap_or_default().trim().to_string();
    if !name.is_empty() && engine.find(&name).is_none() {
        return error(StatusCode::NOT_FOUND, format!("Model \"{name}\" isn't installed."));
    }
    match registry::set_pinned_default(&name) {
        Ok(()) => default(State(engine)).await.into_response(),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, format!("Couldn't save the default model: {e}")),
    }
}

/// About 400 tokens to read: enough for a steady reading speed. The same text
/// as Sovereign OS's `joy-engine bench`, so results can be compared.
pub const BENCH_TEXT: &str = "A small workshop sits at the end of a quiet street. Every morning the owner opens the \
shutters, sweeps the floor, and sets out the tools in the same order: saw, plane, chisel, square. \
People bring chairs with loose legs, drawers that stick, and doors that no longer close. Each job \
is written in a ledger with the date, the name, the fault, and the price agreed. ";

fn bench_prompt() -> String {
    format!("{}\nWrite a long story that continues this:\n", BENCH_TEXT.repeat(5))
}

pub fn bench_file() -> Option<PathBuf> {
    registry::joy_models_dir().map(|d| d.join("bench.json"))
}

/// What one speed test found.
pub fn bench_result(model: &str, u: &Usage, gpu: bool) -> Value {
    let per_sec = |n: usize, secs: f64| if secs > 0.0 { (n as f64 / secs * 10.0).round() / 10.0 } else { 0.0 };
    json!({
        "model": model,
        "at": now(),
        "gpu": gpu,
        "load_ms": u.load_ms,
        "read_tokens": u.prompt_tokens,
        "read_per_sec": per_sec(u.prompt_tokens, u.prompt_ms as f64 / 1000.0),
        "write_tokens": u.completion_tokens,
        "write_per_sec": per_sec(u.completion_tokens, u.gen_seconds),
    })
}

/// Runs the speed test on a model and keeps the result.
pub async fn run_bench(engine: &Engine, model: &str, tokens: usize) -> Result<Value, Response> {
    let spec = ChatSpec {
        model: model.to_string(),
        input: ChatInput::Raw(bench_prompt()),
        tools: Vec::new(),
        format: None,
        template_vars: Map::new(),
        sampling: Sampling { temperature: 0.0, max_tokens: Some(tokens.clamp(1, 1024)), ..Default::default() },
        keep_alive: None,
    };
    let run = ChatRun::start(engine, spec).await?;
    let done = run.collect().await.map_err(|m| error(StatusCode::INTERNAL_SERVER_ERROR, m))?;
    let result = bench_result(model, &done.usage, engine.gpu_offload());
    if let Some(path) = bench_file() {
        let mut all = read_benches();
        all.insert(0, result.clone());
        all.truncate(200);
        let _ = std::fs::write(path, serde_json::to_vec_pretty(&all).unwrap_or_default());
    }
    Ok(result)
}

pub fn read_benches() -> Vec<Value> {
    bench_file().and_then(|p| std::fs::read(p).ok()).and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

async fn bench(State(engine): State<AppState>, body: Option<Json<Value>>) -> Response {
    let body = body.map(|b| b.0).unwrap_or_default();
    let model = match model_or_default(&engine, &body) {
        Ok(m) => m,
        Err(r) => return r,
    };
    let tokens = body["tokens"].as_u64().unwrap_or(64) as usize;
    match run_bench(&engine, &model, tokens).await {
        Ok(v) => Json(v).into_response(),
        Err(r) => r,
    }
}

async fn benches() -> Json<Value> {
    Json(json!({ "results": read_benches() }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speeds_are_tokens_a_second() {
        let u = Usage { prompt_tokens: 400, prompt_ms: 2000, completion_tokens: 64, gen_seconds: 4.0, load_ms: 900, seconds: 6.0 };
        let r = bench_result("m", &u, true);
        assert_eq!(r["read_per_sec"], 200.0);
        assert_eq!(r["write_per_sec"], 16.0);
        assert_eq!(r["load_ms"], 900);
        let none = bench_result("m", &Usage::default(), false);
        assert_eq!(none["write_per_sec"], 0.0);
    }

    #[test]
    fn the_bench_text_is_long_enough() {
        // About four characters a token: several hundred tokens to read.
        assert!(bench_prompt().len() > 1500);
    }
}
