//! Agents and the Agent2Agent (A2A) protocol.
//!
//! An agent is a model plus instructions, MCP servers and other agents it may
//! hand work to, kept in `agents.json`. Each one is published as an A2A
//! server: an agent card at `/a2a/<name>/.well-known/agent-card.json` and
//! JSON-RPC at `/a2a/<name>` (`message/send`, `message/stream`, `tasks/get`,
//! `tasks/cancel`). Conversations continue by `contextId`.
//!
//! Remote A2A agents can be added too; agents call them (and each other) as
//! tools named `ask_<agent>`.

use crate::agent::{AgentRun, AgentSpec, DEFAULT_MAX_STEPS};
use crate::mcp::{clean, config_dir, Tool};
use crate::server::{base_sampling, error, now, rfc3339, AppState, Out};
use anyhow::{anyhow, bail, Result};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use futures_util::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;
use std::sync::{Mutex, OnceLock};

pub const A2A_VERSION: &str = "0.3.0";
/// Tool calls between agents may nest this deep.
const MAX_DEPTH: usize = 3;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Skill {
    pub id: String,
    pub name: String,
    pub description: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub examples: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentDef {
    pub model: String,
    pub description: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub system: String,
    /// MCP servers it may use; `"*"` for all.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub mcp: Vec<String>,
    /// Other agents (local or remote) it may hand work to.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub agents: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub skills: Vec<Skill>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RemoteAgent {
    /// Its A2A endpoint, or the address of its agent card.
    pub url: String,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub description: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentsFile {
    pub agents: BTreeMap<String, AgentDef>,
    pub remote: BTreeMap<String, RemoteAgent>,
}

fn agents_path() -> std::path::PathBuf {
    config_dir().join("agents.json")
}

pub fn load() -> AgentsFile {
    let mut file: AgentsFile = std::fs::read_to_string(agents_path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    if file.agents.is_empty() && !agents_path().exists() {
        // A starting point: a general assistant on the best local coder model.
        file.agents.insert(
            "joy".into(),
            AgentDef {
                model: "qwen3-coder:30b".into(),
                description: "Joy's general local assistant. Answers questions and does tasks with the tools it is given.".into(),
                system: "You are Joy, a helpful assistant running entirely on the user's own computer. Be concise and accurate. Use tools when they help.".into(),
                ..Default::default()
            },
        );
    }
    file
}

fn save(file: &AgentsFile) -> Result<()> {
    std::fs::create_dir_all(config_dir())?;
    std::fs::write(agents_path(), serde_json::to_string_pretty(file)?)?;
    Ok(())
}

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/.well-known/agent-card.json", get(root_card))
        .route("/.well-known/agent.json", get(root_card))
        .route("/a2a", get(directory))
        .route("/a2a/{agent}", post(rpc))
        .route("/a2a/{agent}/.well-known/agent-card.json", get(card))
        .route("/a2a/{agent}/.well-known/agent.json", get(card))
        .route("/v1/agents", get(list))
        .route("/v1/agents/{name}", put(put_agent).delete(delete_agent))
        .route("/v1/agents/{name}/run", post(run_simple))
        .route("/v1/agents/remote/{name}", put(put_remote).delete(delete_remote))
}

// ---------- Cards ----------

fn base_url(headers: &HeaderMap) -> String {
    let host = headers.get("host").and_then(|h| h.to_str().ok()).unwrap_or("127.0.0.1:33090");
    format!("http://{host}")
}

pub fn agent_card(name: &str, def: &AgentDef, base: &str) -> Value {
    let mut skills: Vec<Value> = def.skills.iter().map(|s| json!(s)).collect();
    if skills.is_empty() {
        skills.push(json!({ "id": "general", "name": name, "description": def.description, "tags": ["local"] }));
    }
    json!({
        "protocolVersion": A2A_VERSION,
        "name": name,
        "description": def.description,
        "url": format!("{base}/a2a/{name}"),
        "preferredTransport": "JSONRPC",
        "version": env!("CARGO_PKG_VERSION"),
        "provider": { "organization": "Joy Create", "url": base },
        "capabilities": { "streaming": true, "pushNotifications": false, "stateTransitionHistory": true },
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain"],
        "skills": skills,
        "metadata": { "model": def.model, "mcp": def.mcp, "agents": def.agents },
    })
}

async fn root_card(headers: HeaderMap) -> Response {
    let file = load();
    match file.agents.iter().next() {
        Some((name, def)) => Json(agent_card(name, def, &base_url(&headers))).into_response(),
        None => error(StatusCode::NOT_FOUND, "No agents yet."),
    }
}

async fn card(Path(agent): Path<String>, headers: HeaderMap) -> Response {
    match load().agents.get(&agent) {
        Some(def) => Json(agent_card(&agent, def, &base_url(&headers))).into_response(),
        None => error(StatusCode::NOT_FOUND, format!("No agent named {agent}.")),
    }
}

async fn directory(headers: HeaderMap) -> Json<Value> {
    let base = base_url(&headers);
    let cards: Vec<Value> = load().agents.iter().map(|(n, d)| agent_card(n, d, &base)).collect();
    Json(json!({ "agents": cards }))
}

// ---------- Management ----------

async fn list() -> Json<Value> {
    let file = load();
    Json(json!({ "agents": file.agents, "remote": file.remote, "file": agents_path() }))
}

fn valid_name(name: &str) -> Result<()> {
    if name.is_empty() || clean(name) != name || name.len() > 48 {
        bail!("Agent names may use letters, digits, - and _.");
    }
    Ok(())
}

async fn put_agent(Path(name): Path<String>, Json(def): Json<AgentDef>) -> Response {
    let result = (|| {
        valid_name(&name)?;
        if def.model.trim().is_empty() {
            bail!("Choose a model for the agent.");
        }
        let mut file = load();
        file.agents.insert(name.clone(), def);
        save(&file)
    })();
    match result {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => error(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

async fn delete_agent(Path(name): Path<String>) -> Response {
    let mut file = load();
    file.agents.remove(&name);
    match save(&file) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
    }
}

async fn put_remote(Path(name): Path<String>, Json(remote): Json<RemoteAgent>) -> Response {
    let result = async {
        valid_name(&name)?;
        // Check it answers, and fill in its description from its card.
        let mut remote = remote;
        let card = fetch_card(&remote).await?;
        if remote.description.is_empty() {
            remote.description = card["description"].as_str().unwrap_or_default().to_string();
        }
        let mut file = load();
        file.remote.insert(name.clone(), remote);
        save(&file)?;
        Ok::<Value, anyhow::Error>(card)
    }
    .await;
    match result {
        Ok(card) => Json(json!({ "ok": true, "card": card })).into_response(),
        Err(e) => error(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

async fn delete_remote(Path(name): Path<String>) -> Response {
    let mut file = load();
    file.remote.remove(&name);
    match save(&file) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
    }
}

/// `{"message": "...", "context_id": "..."}` → `{"reply", "context_id", "tools"}`.
async fn run_simple(State(engine): State<AppState>, Path(name): Path<String>, Json(body): Json<Value>) -> Response {
    let text = body["message"].as_str().unwrap_or_default().to_string();
    let context = body["context_id"].as_str().map(String::from).unwrap_or_else(new_id);
    match ask_local(&engine, &name, &text, &context, 0).await {
        Ok((reply, events)) => Json(json!({ "reply": reply, "context_id": context, "tools": events })).into_response(),
        Err(e) => error(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

// ---------- Running agents ----------

fn new_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(1);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    format!("{:x}-{:x}", nanos, N.fetch_add(1, Ordering::Relaxed))
}

/// Conversation history per A2A context, and tasks by id.
struct Memory {
    contexts: HashMap<String, Vec<Value>>,
    tasks: HashMap<String, Value>,
}

fn memory() -> &'static Mutex<Memory> {
    static M: OnceLock<Mutex<Memory>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(Memory { contexts: HashMap::new(), tasks: HashMap::new() }))
}

fn mem() -> std::sync::MutexGuard<'static, Memory> {
    memory().lock().unwrap_or_else(|e| e.into_inner())
}

/// Tools that hand work to other agents.
fn delegate_tools(def: &AgentDef, file: &AgentsFile) -> Vec<Tool> {
    def.agents
        .iter()
        .filter_map(|name| {
            let description = file.agents.get(name).map(|a| a.description.clone()).or_else(|| file.remote.get(name).map(|r| r.description.clone()))?;
            Some(Tool {
                server: "@a2a".into(),
                name: name.clone(),
                exposed: format!("ask_{}", clean(name)),
                description: format!("Hand a task to the {name} agent and get its answer. {description}"),
                schema: json!({ "type": "object", "properties": { "message": { "type": "string", "description": "What you want the agent to do, with everything it needs to know" } }, "required": ["message"] }),
            })
        })
        .collect()
}

/// Builds the run for one turn of a local agent.
async fn start_agent(engine: &AppState, name: &str, history: Vec<Value>, depth: usize) -> Result<AgentRun> {
    let file = load();
    let def = file.agents.get(name).cloned().ok_or_else(|| anyhow!("No agent named {name}."))?;
    let mut messages = Vec::new();
    if !def.system.is_empty() {
        messages.push(json!({ "role": "system", "content": def.system }));
    }
    messages.extend(history);
    let mut sampling = base_sampling(engine, &def.model);
    if let Some(t) = def.temperature {
        sampling.temperature = t;
    }
    let spec = AgentSpec {
        model: def.model.clone(),
        messages,
        client_tools: Vec::new(),
        mcp: def.mcp.clone(),
        format: None,
        template_vars: Map::new(),
        sampling,
        keep_alive: None,
        max_steps: def.max_steps.unwrap_or(DEFAULT_MAX_STEPS),
    };
    let delegates = if depth < MAX_DEPTH { delegate_tools(&def, &file) } else { Vec::new() };
    match AgentRun::start_with(engine.clone(), spec, delegates, depth).await {
        Ok(run) => Ok(run),
        Err(response) => Err(anyhow!(crate::mcp_server::response_message(response).await)),
    }
}

/// One turn with a local agent: the reply text and the tools it ran.
pub async fn ask_local(engine: &AppState, name: &str, text: &str, context: &str, depth: usize) -> Result<(String, Vec<Value>)> {
    let mut history = mem().contexts.get(context).cloned().unwrap_or_default();
    history.push(json!({ "role": "user", "content": text }));
    let run = start_agent(engine, name, history.clone(), depth).await?;
    let c = run.collect().await.map_err(|e| anyhow!(e))?;
    history.push(json!({ "role": "assistant", "content": c.answer }));
    mem().contexts.insert(context.to_string(), history);
    Ok((c.answer, c.tool_events))
}

/// Runs an `ask_<agent>` tool: a local agent, or a remote one over A2A.
/// Agents can call agents, so this returns a boxed future with a named type:
/// that breaks the async recursion (and lets the compiler see it is `Send`).
pub fn delegate(engine: &AppState, agent: &str, arguments: &Value, depth: usize) -> std::pin::Pin<Box<dyn std::future::Future<Output = (String, bool)> + Send + 'static>> {
    let message = arguments["message"].as_str().unwrap_or_default().to_string();
    let (engine, agent) = (engine.clone(), agent.to_string());
    Box::pin(async move {
        let file = load();
        let result = if file.agents.contains_key(&agent) {
            ask_local(&engine, &agent, &message, &new_id(), depth + 1).await.map(|(reply, _)| reply)
        } else if let Some(remote) = file.remote.get(&agent) {
            send_remote(remote, &message).await
        } else {
            Err(anyhow!("No agent named {agent}."))
        };
        match result {
            Ok(reply) => (reply, false),
            Err(e) => (format!("{agent} couldn't help: {e:#}"), true),
        }
    })
}

// ---------- A2A client ----------

fn http() -> &'static reqwest::Client {
    static C: OnceLock<reqwest::Client> = OnceLock::new();
    C.get_or_init(|| reqwest::Client::builder().connect_timeout(std::time::Duration::from_secs(15)).timeout(std::time::Duration::from_secs(600)).build().unwrap_or_default())
}

fn with_headers(mut request: reqwest::RequestBuilder, remote: &RemoteAgent) -> reqwest::RequestBuilder {
    for (k, v) in &remote.headers {
        request = request.header(k.as_str(), v.as_str());
    }
    request
}

async fn fetch_card(remote: &RemoteAgent) -> Result<Value> {
    let url = remote.url.trim_end_matches('/');
    let candidates = if url.ends_with(".json") {
        vec![url.to_string()]
    } else {
        vec![format!("{url}/.well-known/agent-card.json"), format!("{url}/.well-known/agent.json")]
    };
    for candidate in candidates {
        if let Ok(response) = with_headers(http().get(&candidate), remote).send().await {
            if response.status().is_success() {
                if let Ok(card) = response.json::<Value>().await {
                    return Ok(card);
                }
            }
        }
    }
    bail!("No A2A agent card at {url}.")
}

/// Text from a Task or Message result.
pub fn result_text(result: &Value) -> String {
    let parts_text = |parts: &Value| -> String { parts.as_array().into_iter().flatten().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("") };
    if result["kind"] == "message" {
        return parts_text(&result["parts"]);
    }
    let artifacts: String = result["artifacts"].as_array().into_iter().flatten().map(|a| parts_text(&a["parts"])).collect::<Vec<_>>().join("\n");
    if !artifacts.trim().is_empty() {
        return artifacts;
    }
    parts_text(&result["status"]["message"]["parts"])
}

async fn send_remote(remote: &RemoteAgent, text: &str) -> Result<String> {
    let card = fetch_card(remote).await?;
    let endpoint = card["url"].as_str().map(String::from).unwrap_or_else(|| remote.url.clone());
    let request = json!({
        "jsonrpc": "2.0", "id": 1, "method": "message/send",
        "params": { "message": { "kind": "message", "role": "user", "messageId": new_id(), "parts": [{ "kind": "text", "text": text }] }, "configuration": { "blocking": true } },
    });
    let reply: Value = with_headers(http().post(&endpoint).json(&request), remote).send().await?.error_for_status()?.json().await?;
    if let Some(e) = reply.get("error") {
        bail!("{}", e["message"].as_str().unwrap_or("A2A error"));
    }
    Ok(result_text(&reply["result"]))
}

// ---------- A2A server ----------

fn text_of_message(message: &Value) -> String {
    message["parts"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| match p["kind"].as_str().or(p["type"].as_str()) {
            Some("text") | None => p["text"].as_str().map(String::from),
            Some("data") => Some(p["data"].to_string()),
            Some("file") => p["file"]["name"].as_str().map(|n| format!("[file: {n}]")),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn status(state: &str, message: Option<Value>) -> Value {
    let mut s = json!({ "state": state, "timestamp": rfc3339(now()) });
    if let Some(m) = message {
        s["message"] = m;
    }
    s
}

fn agent_message(text: &str, context: &str, task: &str) -> Value {
    json!({ "kind": "message", "role": "agent", "messageId": new_id(), "parts": [{ "kind": "text", "text": text }], "contextId": context, "taskId": task })
}

fn rpc_ok(id: &Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn rpc_err(id: &Value, code: i64, message: impl Into<String>) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message.into() } })
}

async fn rpc(State(engine): State<AppState>, Path(agent): Path<String>, Json(body): Json<Value>) -> Response {
    let id = body["id"].clone();
    let params = &body["params"];
    if !load().agents.contains_key(&agent) {
        return Json(rpc_err(&id, -32001, format!("No agent named {agent}."))).into_response();
    }
    match body["method"].as_str().unwrap_or_default() {
        "message/send" | "message/stream" => {
            let message = params["message"].clone();
            let text = text_of_message(&message);
            if text.trim().is_empty() {
                return Json(rpc_err(&id, -32602, "The message has no text.")).into_response();
            }
            let context = message["contextId"].as_str().map(String::from).unwrap_or_else(new_id);
            let task_id = new_id();
            let mut history = mem().contexts.get(&context).cloned().unwrap_or_default();
            history.push(json!({ "role": "user", "content": text }));
            let user_message = { let mut m = message.clone(); m["contextId"] = json!(context); m["taskId"] = json!(task_id); m };
            let task = json!({ "kind": "task", "id": task_id, "contextId": context, "status": status("working", None), "history": [user_message], "artifacts": [] });
            mem().tasks.insert(task_id.clone(), task.clone());
            let run = match start_agent(&engine, &agent, history.clone(), 0).await {
                Ok(run) => run,
                Err(e) => return Json(rpc_err(&id, -32603, format!("{e:#}"))).into_response(),
            };
            if body["method"] == "message/send" {
                let result = run.collect().await;
                let task = finish_task(&task_id, &context, history, result);
                return Json(rpc_ok(&id, task)).into_response();
            }
            stream_task(run, id, task, history).into_response()
        }
        "tasks/get" => match mem().tasks.get(params["id"].as_str().unwrap_or_default()) {
            Some(task) => Json(rpc_ok(&id, task.clone())).into_response(),
            None => Json(rpc_err(&id, -32001, "Task not found")).into_response(),
        },
        "tasks/cancel" => {
            let task_id = params["id"].as_str().unwrap_or_default().to_string();
            let mut m = mem();
            match m.tasks.get_mut(&task_id) {
                Some(task) if task["status"]["state"] == "working" => {
                    task["status"] = status("canceled", None);
                    Json(rpc_ok(&id, task.clone())).into_response()
                }
                Some(_) => Json(rpc_err(&id, -32002, "Task cannot be canceled")).into_response(),
                None => Json(rpc_err(&id, -32001, "Task not found")).into_response(),
            }
        }
        method => Json(rpc_err(&id, -32601, format!("Method not found: {method}"))).into_response(),
    }
}

/// Stores the finished task and the context's history; returns the task.
fn finish_task(task_id: &str, context: &str, mut history: Vec<Value>, result: Result<crate::server::Collected, String>) -> Value {
    let mut m = mem();
    let mut task = m.tasks.get(task_id).cloned().unwrap_or_else(|| json!({ "kind": "task", "id": task_id, "contextId": context, "history": [] }));
    if task["status"]["state"] == "canceled" {
        return task;
    }
    match result {
        Ok(c) => {
            let reply = agent_message(&c.answer, context, task_id);
            task["artifacts"] = json!([{ "artifactId": new_id(), "name": "answer", "parts": [{ "kind": "text", "text": c.answer }] }]);
            if let Some(h) = task["history"].as_array_mut() {
                h.push(reply.clone());
            }
            task["status"] = status("completed", Some(reply));
            if !c.tool_events.is_empty() {
                task["metadata"] = json!({ "joy_tool_events": c.tool_events });
            }
            history.push(json!({ "role": "assistant", "content": c.answer }));
            m.contexts.insert(context.to_string(), history);
        }
        Err(e) => task["status"] = status("failed", Some(agent_message(&e, context, task_id))),
    }
    m.tasks.insert(task_id.to_string(), task.clone());
    task
}

/// `message/stream`: the task, then text as it is written (artifact updates),
/// tool use as status updates, and a final status.
fn stream_task(run: AgentRun, id: Value, task: Value, history: Vec<Value>) -> Sse<impl futures_util::Stream<Item = Result<SseEvent, Infallible>>> {
    let task_id = task["id"].as_str().unwrap_or_default().to_string();
    let context = task["contextId"].as_str().unwrap_or_default().to_string();
    let artifact = new_id();
    let first = vec![rpc_ok(&id, task)];
    struct S {
        run: Option<AgentRun>,
        queue: std::collections::VecDeque<Value>,
        id: Value,
        task_id: String,
        context: String,
        artifact: String,
        content: String,
        history: Vec<Value>,
        started: bool,
    }
    let state = S { run: Some(run), queue: first.into(), id, task_id, context, artifact, content: String::new(), history, started: false };
    Sse::new(
        stream::unfold(state, |mut s| async move {
            loop {
                if let Some(v) = s.queue.pop_front() {
                    return Some((Ok(SseEvent::default().data(v.to_string())), s));
                }
                let run = s.run.as_mut()?;
                match run.next().await {
                    Some(batch) => {
                        for out in batch {
                            let update = |s: &S, state: &str, text: &str, last: bool| {
                                rpc_ok(&s.id, json!({ "kind": "status-update", "taskId": s.task_id, "contextId": s.context, "status": status(state, (!text.is_empty()).then(|| agent_message(text, &s.context, &s.task_id))), "final": last }))
                            };
                            match out {
                                Out::Content(t) => {
                                    s.content.push_str(&t);
                                    let v = rpc_ok(&s.id, json!({ "kind": "artifact-update", "taskId": s.task_id, "contextId": s.context, "artifact": { "artifactId": s.artifact, "name": "answer", "parts": [{ "kind": "text", "text": t }] }, "append": s.started, "lastChunk": false }));
                                    s.started = true;
                                    s.queue.push_back(v);
                                }
                                Out::ToolStart { name, .. } => {
                                    let v = update(&s, "working", &format!("Using {name}"), false);
                                    s.queue.push_back(v);
                                }
                                Out::Done { .. } => {
                                    let answer = s.run.as_ref().map(|r| r.answer().to_string()).unwrap_or_else(|| s.content.clone());
                                    let collected = crate::server::Collected { content: s.content.clone(), answer, ..Default::default() };
                                    finish_task(&s.task_id, &s.context, s.history.clone(), Ok(collected));
                                    let v = update(&s, "completed", "", true);
                                    s.queue.push_back(v);
                                }
                                Out::Error(e) => {
                                    finish_task(&s.task_id, &s.context, s.history.clone(), Err(e.clone()));
                                    let v = update(&s, "failed", &e, true);
                                    s.queue.push_back(v);
                                }
                                _ => {}
                            }
                        }
                    }
                    None => s.run = None,
                }
            }
        })
        .boxed(),
    )
}

// ---------- As MCP tools ----------

pub fn mcp_tools() -> Vec<Value> {
    let names: Vec<String> = load().agents.keys().cloned().collect();
    vec![
        json!({ "name": "list_agents", "description": "List Joy's local agents and what each is for.", "inputSchema": { "type": "object", "properties": {} } }),
        json!({
            "name": "ask_agent",
            "description": "Give a task to one of Joy's local agents (they run on this computer and may use their own tools). Pass context_id from an earlier answer to continue that conversation.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent": { "type": "string", "enum": names },
                    "message": { "type": "string" },
                    "context_id": { "type": "string" },
                },
                "required": ["agent", "message"],
            },
        }),
    ]
}

pub async fn call_mcp_tool(engine: &AppState, name: &str, args: &Value) -> Option<Value> {
    let text = |t: String, e: bool| json!({ "content": [{ "type": "text", "text": t }], "isError": e });
    Some(match name {
        "list_agents" => {
            let file = load();
            let mut lines: Vec<String> = file.agents.iter().map(|(n, a)| format!("{n} ({}): {}", a.model, a.description)).collect();
            lines.extend(file.remote.iter().map(|(n, r)| format!("{n} (remote A2A): {}", r.description)));
            text(lines.join("\n"), false)
        }
        "ask_agent" => {
            let agent = args["agent"].as_str().unwrap_or_default();
            let context = args["context_id"].as_str().map(String::from).unwrap_or_else(new_id);
            match ask_local(engine, agent, args["message"].as_str().unwrap_or_default(), &context, 0).await {
                Ok((reply, _)) => json!({ "content": [{ "type": "text", "text": reply }], "structuredContent": { "reply": reply, "context_id": context }, "isError": false }),
                Err(e) => text(format!("{e:#}"), true),
            }
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_shape() {
        let def = AgentDef { model: "m".into(), description: "Writes code".into(), ..Default::default() };
        let card = agent_card("coder", &def, "http://127.0.0.1:33090");
        assert_eq!(card["url"], "http://127.0.0.1:33090/a2a/coder");
        assert_eq!(card["capabilities"]["streaming"], true);
        assert_eq!(card["skills"][0]["description"], "Writes code");
    }

    #[test]
    fn reads_task_and_message_text() {
        let task = json!({ "kind": "task", "artifacts": [{ "parts": [{ "kind": "text", "text": "done" }] }] });
        assert_eq!(result_text(&task), "done");
        let message = json!({ "kind": "message", "parts": [{ "kind": "text", "text": "hi" }] });
        assert_eq!(result_text(&message), "hi");
        let status_only = json!({ "kind": "task", "artifacts": [], "status": { "message": { "parts": [{ "kind": "text", "text": "ok" }] } } });
        assert_eq!(result_text(&status_only), "ok");
    }
}
