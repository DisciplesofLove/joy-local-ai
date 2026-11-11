//! The engine as an MCP server (Streamable HTTP at `POST /mcp`, plain JSON
//! replies), plus the endpoints that manage the engine's own MCP servers.
//!
//! Claude Code: `claude mcp add --transport http joy http://127.0.0.1:33090/mcp`

use crate::agent::{AgentRun, AgentSpec, DEFAULT_MAX_STEPS};
use crate::mcp::{ServerConfig, PROTOCOL_VERSION};
use crate::openai::{embed_inputs, run_embed};
use crate::registry;
use crate::server::{base_sampling, error, AppState};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use serde_json::{json, Map, Value};

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/mcp", post(rpc).get(|| async { StatusCode::METHOD_NOT_ALLOWED }))
        .route("/v1/mcp/servers", get(list_servers))
        .route("/v1/mcp/servers/{name}", put(put_server).delete(delete_server))
        .route("/v1/mcp/servers/{name}/test", post(test_server))
}

async fn list_servers(State(engine): State<AppState>) -> Json<Value> {
    Json(json!({ "servers": engine.mcp.status().await, "config": crate::mcp::config_dir().join("mcp.json") }))
}

async fn put_server(State(engine): State<AppState>, Path(name): Path<String>, Json(config): Json<ServerConfig>) -> Response {
    match engine.mcp.set(&name, Some(config)).await {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => error(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

async fn delete_server(State(engine): State<AppState>, Path(name): Path<String>) -> Response {
    match engine.mcp.set(&name, None).await {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => error(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

async fn test_server(State(engine): State<AppState>, Path(name): Path<String>) -> Response {
    match engine.mcp.test(&name).await {
        Ok(tools) => Json(json!({ "ok": true, "tools": tools })).into_response(),
        Err(e) => error(StatusCode::BAD_GATEWAY, format!("{e:#}")),
    }
}

fn tool_list() -> Value {
    let mut tools = vec![
        json!({
            "name": "list_models",
            "description": "List the local models Joy Engine can run (chat and embedding models).",
            "inputSchema": { "type": "object", "properties": {} },
        }),
        json!({
            "name": "chat",
            "description": "Ask a local model. Runs on this computer; nothing leaves it. Optionally lets the model use the engine's MCP servers.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": { "type": "string", "description": "Model name from list_models" },
                    "prompt": { "type": "string" },
                    "system": { "type": "string" },
                    "mcp_servers": { "type": "array", "items": { "type": "string" }, "description": "MCP servers the model may use; [\"*\"] for all" },
                },
                "required": ["model", "prompt"],
            },
        }),
        json!({
            "name": "embed",
            "description": "Turn text into embedding vectors with a local embedding model.",
            "inputSchema": {
                "type": "object",
                "properties": { "model": { "type": "string" }, "input": { "type": "array", "items": { "type": "string" } } },
                "required": ["model", "input"],
            },
        }),
    ];
    tools.extend(crate::a2a::mcp_tools());
    Value::Array(tools)
}

fn text_result(text: impl Into<String>, is_error: bool) -> Value {
    json!({ "content": [{ "type": "text", "text": text.into() }], "isError": is_error })
}

async fn call_tool(engine: &AppState, name: &str, args: &Value) -> Value {
    match name {
        "list_models" => {
            let dirs = engine.config.extra_dirs.clone();
            let models = tokio::task::spawn_blocking(move || registry::discover(&dirs)).await.unwrap_or_default();
            let lines: Vec<String> = models.iter().map(|m| format!("{} ({} MB, {})", m.name, m.size / 1_048_576, m.source)).collect();
            text_result(lines.join("\n"), false)
        }
        "chat" => {
            let model = args["model"].as_str().unwrap_or_default().to_string();
            let mut messages = Vec::new();
            if let Some(system) = args["system"].as_str() {
                messages.push(json!({ "role": "system", "content": system }));
            }
            messages.push(json!({ "role": "user", "content": args["prompt"].as_str().unwrap_or_default() }));
            let spec = AgentSpec {
                sampling: base_sampling(engine, &model),
                model,
                messages,
                client_tools: Vec::new(),
                mcp: args["mcp_servers"].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default(),
                format: None,
                template_vars: Map::new(),
                keep_alive: None,
                max_steps: DEFAULT_MAX_STEPS,
            };
            match AgentRun::start(engine.clone(), spec).await {
                Ok(run) => match run.collect().await {
                    Ok(c) => text_result(c.answer, false),
                    Err(e) => text_result(e, true),
                },
                Err(response) => text_result(response_message(response).await, true),
            }
        }
        "embed" => {
            let model = args["model"].as_str().unwrap_or_default().to_string();
            let Some(inputs) = embed_inputs(&args["input"]) else { return text_result("input must be a list of strings", true) };
            match run_embed(engine, model, inputs, None).await {
                Ok(r) => json!({ "content": [{ "type": "text", "text": serde_json::to_string(&r.vectors).unwrap_or_default() }], "structuredContent": { "embeddings": r.vectors }, "isError": false }),
                Err(response) => text_result(response_message(response).await, true),
            }
        }
        other => match crate::a2a::call_mcp_tool(engine, other, args).await {
            Some(result) => result,
            None => text_result(format!("Unknown tool {other}"), true),
        },
    }
}

pub async fn response_message(response: Response) -> String {
    let body = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap_or_default();
    serde_json::from_slice::<Value>(&body).ok().and_then(|v| v["error"]["message"].as_str().map(String::from)).unwrap_or_else(|| String::from_utf8_lossy(&body).to_string())
}

async fn handle(engine: &AppState, message: &Value) -> Option<Value> {
    let id = message.get("id").cloned()?;
    let params = &message["params"];
    let result = match message["method"].as_str().unwrap_or_default() {
        "initialize" => json!({
            "protocolVersion": params["protocolVersion"].as_str().unwrap_or(PROTOCOL_VERSION),
            "capabilities": { "tools": { "listChanged": false } },
            "serverInfo": { "name": "joy-engine", "title": "Joy Engine", "version": env!("CARGO_PKG_VERSION") },
            "instructions": "Local models and agents running on this computer through Joy Engine.",
        }),
        "ping" => json!({}),
        "tools/list" => json!({ "tools": tool_list() }),
        "tools/call" => call_tool(engine, params["name"].as_str().unwrap_or_default(), &params["arguments"]).await,
        method => return Some(json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32601, "message": format!("Method not found: {method}") } })),
    };
    Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }))
}

async fn rpc(State(engine): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    let session = headers.get("mcp-session-id").and_then(|v| v.to_str().ok()).map(String::from).unwrap_or_else(|| format!("joy-{}", crate::server::now()));
    let reply = match &body {
        Value::Array(batch) => {
            let mut out = Vec::new();
            for m in batch {
                if let Some(r) = handle(&engine, m).await {
                    out.push(r);
                }
            }
            if out.is_empty() { None } else { Some(Value::Array(out)) }
        }
        single => handle(&engine, single).await,
    };
    match reply {
        Some(r) => ([("mcp-session-id", session)], Json(r)).into_response(),
        // Notifications get no body.
        None => StatusCode::ACCEPTED.into_response(),
    }
}
