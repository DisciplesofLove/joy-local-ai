//! MCP, both ways.
//!
//! **Client.** The engine connects to MCP servers listed in `mcp.json` (the
//! same `{"mcpServers": {...}}` format Claude Desktop uses) over stdio,
//! Streamable HTTP or the older SSE transport, and keeps the connections
//! open. Chat requests that name servers get their tools, and the agent loop
//! ([`crate::agent`]) runs those tools inside the engine.
//!
//! **Server.** `POST /mcp` speaks Streamable HTTP, so Claude Code or any MCP
//! client can use local models and Joy's agents as tools.

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::Mutex;

pub const PROTOCOL_VERSION: &str = "2025-06-18";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
const START_TIMEOUT: Duration = Duration::from_secs(90);
const MAX_RESULT_CHARS: usize = 24_000;

/// One entry of `mcpServers`: a command to run, or an address.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub disabled: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ConfigFile {
    #[serde(rename = "mcpServers", default)]
    pub servers: BTreeMap<String, ServerConfig>,
}

/// The engine's own settings folder (MCP servers, agents).
pub fn config_dir() -> PathBuf {
    std::env::var_os("JOY_ENGINE_CONFIG_DIR")
        .map(PathBuf::from)
        .or_else(|| dirs::data_dir().map(|d| d.join("joycreate-rust").join("engine")))
        .unwrap_or_else(|| PathBuf::from("joy-engine"))
}

fn config_path() -> PathBuf {
    config_dir().join("mcp.json")
}

pub fn load_config() -> ConfigFile {
    std::fs::read_to_string(config_path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}

fn save_config(config: &ConfigFile) -> Result<()> {
    std::fs::create_dir_all(config_dir())?;
    std::fs::write(config_path(), serde_json::to_string_pretty(config)?)?;
    Ok(())
}

#[derive(Debug, Clone, Serialize)]
pub struct Tool {
    pub server: String,
    pub name: String,
    /// `server__tool`, the name the model sees.
    pub exposed: String,
    pub description: String,
    pub schema: Value,
}

impl Tool {
    /// As an OpenAI tool definition.
    pub fn openai(&self) -> Value {
        json!({ "type": "function", "function": { "name": self.exposed, "description": self.description, "parameters": self.schema } })
    }
}

/// Only characters model APIs accept in tool names.
pub fn clean(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect()
}

pub fn exposed_name(server: &str, tool: &str) -> String {
    let mut name = format!("{}__{}", clean(server), clean(tool));
    name.truncate(64);
    name
}

// ---------- Client ----------

enum Transport {
    /// The child is kept so it lives (and is killed on drop) with the connection.
    Stdio { _child: Child, stdin: ChildStdin, stdout: Lines<BufReader<ChildStdout>> },
    Http { client: reqwest::Client, url: String, headers: Vec<(String, String)>, session: Option<String> },
    Sse { client: reqwest::Client, post_url: String, headers: Vec<(String, String)>, pending: Pending, reader: tokio::task::JoinHandle<()> },
}

type Pending = Arc<std::sync::Mutex<HashMap<u64, tokio::sync::oneshot::Sender<Value>>>>;

/// On Windows `npx` and friends are `.cmd` shims, which need their extension.
fn program(command: &str) -> String {
    if !cfg!(windows) || command.contains(['/', '\\']) || command.contains('.') {
        return command.to_string();
    }
    let dirs: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    for ext in [".exe", ".cmd", ".bat"] {
        let name = format!("{command}{ext}");
        if dirs.iter().any(|d| d.join(&name).is_file()) {
            return name;
        }
    }
    command.to_string()
}

fn reply_from_body(body: &str, id: u64) -> Option<Value> {
    let candidates: Vec<Value> = if body.trim_start().starts_with('{') || body.trim_start().starts_with('[') {
        match serde_json::from_str::<Value>(body) {
            Ok(Value::Array(items)) => items,
            Ok(value) => vec![value],
            Err(_) => Vec::new(),
        }
    } else {
        body.lines().filter_map(|l| l.strip_prefix("data:")).filter_map(|d| serde_json::from_str::<Value>(d.trim()).ok()).collect()
    };
    candidates.into_iter().find(|v| v["id"].as_u64() == Some(id))
}

async fn open_sse(url: &str, headers: &[(String, String)]) -> Result<(String, Pending, tokio::task::JoinHandle<()>)> {
    use futures_util::StreamExt;
    let streaming = reqwest::Client::builder().connect_timeout(Duration::from_secs(20)).build()?;
    let mut request = streaming.get(url).header("Accept", "text/event-stream");
    for (k, v) in headers {
        request = request.header(k.as_str(), v.as_str());
    }
    let response = request.send().await?;
    if !response.status().is_success() {
        bail!("{url} answered {}", response.status());
    }
    let base = reqwest::Url::parse(url)?;
    let pending: Pending = Default::default();
    let (endpoint_tx, endpoint_rx) = tokio::sync::oneshot::channel::<String>();
    let routes = pending.clone();
    let reader = tokio::spawn(async move {
        let mut endpoint_tx = Some(endpoint_tx);
        let mut stream = response.bytes_stream();
        let mut buffer = String::new();
        while let Some(Ok(chunk)) = stream.next().await {
            buffer.push_str(&String::from_utf8_lossy(&chunk).replace("\r\n", "\n"));
            while let Some(end) = buffer.find("\n\n") {
                let block: String = buffer.drain(..end + 2).collect();
                let mut kind = "message";
                let mut data = String::new();
                for line in block.lines() {
                    if let Some(v) = line.strip_prefix("event:") {
                        kind = if v.trim() == "endpoint" { "endpoint" } else { "message" };
                    } else if let Some(v) = line.strip_prefix("data:") {
                        data.push_str(v.trim_start());
                    }
                }
                if kind == "endpoint" {
                    if let (Some(tx), Ok(joined)) = (endpoint_tx.take(), base.join(data.trim())) {
                        let _ = tx.send(joined.to_string());
                    }
                } else if let Ok(value) = serde_json::from_str::<Value>(&data) {
                    if let Some(id) = value["id"].as_u64() {
                        if let Some(waiter) = routes.lock().unwrap_or_else(|e| e.into_inner()).remove(&id) {
                            let _ = waiter.send(value);
                        }
                    }
                }
            }
        }
    });
    let post_url = tokio::time::timeout(START_TIMEOUT, endpoint_rx)
        .await
        .map_err(|_| anyhow!("{url} never said where to send requests"))?
        .map_err(|_| anyhow!("{url} closed the event stream"))?;
    Ok((post_url, pending, reader))
}

pub struct Client {
    pub name: String,
    transport: Mutex<Transport>,
    next_id: AtomicU64,
    tools: Vec<Tool>,
}

impl Client {
    pub async fn connect(name: &str, config: &ServerConfig) -> Result<Self> {
        let transport = if let Some(command) = config.command.as_deref().filter(|c| !c.trim().is_empty()) {
            let mut cmd = tokio::process::Command::new(program(command.trim()));
            cmd.args(&config.args).envs(&config.env).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).kill_on_drop(true);
            if let Some(cwd) = config.cwd.as_deref().filter(|c| !c.is_empty()) {
                cmd.current_dir(cwd);
            }
            #[cfg(windows)]
            cmd.creation_flags(0x0800_0000);
            let mut child = cmd.spawn().with_context(|| format!("Could not start {command}"))?;
            let stdin = child.stdin.take().expect("stdin is piped");
            let stdout = BufReader::new(child.stdout.take().expect("stdout is piped")).lines();
            Transport::Stdio { _child: child, stdin, stdout }
        } else if let Some(url) = config.url.clone().filter(|u| u.starts_with("http")) {
            let headers: Vec<(String, String)> = config.headers.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            let client = reqwest::Client::builder().timeout(REQUEST_TIMEOUT).build()?;
            if url.split('?').next().unwrap_or("").trim_end_matches('/').ends_with("/sse") {
                let (post_url, pending, reader) = open_sse(&url, &headers).await?;
                Transport::Sse { client, post_url, headers, pending, reader }
            } else {
                Transport::Http { client, url, headers, session: None }
            }
        } else {
            bail!("{name} needs a command or a url.");
        };
        let mut client = Self { name: name.to_string(), transport: Mutex::new(transport), next_id: AtomicU64::new(1), tools: Vec::new() };
        tokio::time::timeout(
            START_TIMEOUT,
            client.request("initialize", json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": { "name": "Joy Engine", "version": env!("CARGO_PKG_VERSION") },
            })),
        )
        .await
        .map_err(|_| anyhow!("{name} did not start in time."))??;
        client.notify("notifications/initialized").await?;
        client.tools = client.list_tools().await?;
        Ok(client)
    }

    async fn notify(&self, method: &str) -> Result<()> {
        let message = json!({ "jsonrpc": "2.0", "method": method });
        let mut transport = self.transport.lock().await;
        match &mut *transport {
            Transport::Stdio { stdin, .. } => {
                stdin.write_all(format!("{message}\n").as_bytes()).await?;
                stdin.flush().await?;
            }
            Transport::Http { client, url, headers, session } => {
                let mut request = client.post(url.as_str()).header("Accept", "application/json, text/event-stream").json(&message);
                for (k, v) in headers.iter() {
                    request = request.header(k.as_str(), v.as_str());
                }
                if let Some(s) = session {
                    request = request.header("Mcp-Session-Id", s.as_str());
                }
                let _ = request.send().await?;
            }
            Transport::Sse { client, post_url, headers, .. } => {
                let mut request = client.post(post_url.as_str()).json(&message);
                for (k, v) in headers.iter() {
                    request = request.header(k.as_str(), v.as_str());
                }
                let _ = request.send().await?;
            }
        }
        Ok(())
    }

    async fn request(&self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let message = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        let mut transport = self.transport.lock().await;
        let reply = match &mut *transport {
            Transport::Stdio { stdin, stdout, .. } => {
                stdin.write_all(format!("{message}\n").as_bytes()).await?;
                stdin.flush().await?;
                let read = async {
                    loop {
                        let Some(line) = stdout.next_line().await? else { bail!("The server closed") };
                        if let Ok(value) = serde_json::from_str::<Value>(&line) {
                            if value["id"].as_u64() == Some(id) {
                                return Ok::<Value, anyhow::Error>(value);
                            }
                        }
                    }
                };
                tokio::time::timeout(REQUEST_TIMEOUT, read).await.map_err(|_| anyhow!("{method} timed out"))??
            }
            Transport::Http { client, url, headers, session } => {
                let mut request = client.post(url.as_str()).header("Accept", "application/json, text/event-stream").json(&message);
                for (k, v) in headers.iter() {
                    request = request.header(k.as_str(), v.as_str());
                }
                if let Some(s) = session.as_deref() {
                    request = request.header("Mcp-Session-Id", s);
                }
                let response = request.send().await?;
                if let Some(s) = response.headers().get("mcp-session-id").and_then(|v| v.to_str().ok()) {
                    *session = Some(s.to_string());
                }
                let status = response.status();
                let body = response.text().await?;
                if !status.is_success() {
                    bail!("{url} answered {status}");
                }
                reply_from_body(&body, id).ok_or_else(|| anyhow!("No reply to {method}"))?
            }
            Transport::Sse { client, post_url, headers, pending, .. } => {
                let (waiter, answer) = tokio::sync::oneshot::channel();
                pending.lock().unwrap_or_else(|e| e.into_inner()).insert(id, waiter);
                let mut request = client.post(post_url.as_str()).json(&message);
                for (k, v) in headers.iter() {
                    request = request.header(k.as_str(), v.as_str());
                }
                let response = request.send().await?;
                if !response.status().is_success() {
                    pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
                    bail!("{post_url} answered {}", response.status());
                }
                match tokio::time::timeout(REQUEST_TIMEOUT, answer).await {
                    Ok(Ok(value)) => value,
                    _ => {
                        pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
                        bail!("{method} got no reply")
                    }
                }
            }
        };
        if let Some(error) = reply.get("error") {
            bail!("{}", error["message"].as_str().unwrap_or("MCP error"));
        }
        Ok(reply["result"].clone())
    }

    async fn list_tools(&self) -> Result<Vec<Tool>> {
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        loop {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let result = self.request("tools/list", params).await?;
            for tool in result["tools"].as_array().into_iter().flatten() {
                let Some(name) = tool["name"].as_str() else { continue };
                tools.push(Tool {
                    server: self.name.clone(),
                    name: name.to_string(),
                    exposed: exposed_name(&self.name, name),
                    description: tool["description"].as_str().unwrap_or("").to_string(),
                    schema: if tool["inputSchema"].is_object() { tool["inputSchema"].clone() } else { json!({ "type": "object" }) },
                });
            }
            match result["nextCursor"].as_str() {
                Some(next) if tools.len() < 500 => cursor = Some(next.to_string()),
                _ => return Ok(tools),
            }
        }
    }

    /// Calls a tool and returns its text, and whether the server called it an error.
    pub async fn call(&self, tool: &str, arguments: Value) -> Result<(String, bool)> {
        let result = self.request("tools/call", json!({ "name": tool, "arguments": arguments })).await?;
        let mut text = String::new();
        for item in result["content"].as_array().into_iter().flatten() {
            match item["type"].as_str() {
                Some("text") => text.push_str(item["text"].as_str().unwrap_or("")),
                Some("resource") => text.push_str(item["resource"]["text"].as_str().unwrap_or("[resource]")),
                Some(kind) => text.push_str(&format!("[{kind} content]")),
                None => {}
            }
            text.push('\n');
        }
        if text.trim().is_empty() && !result["structuredContent"].is_null() {
            text = result["structuredContent"].to_string();
        }
        let text: String = text.trim().chars().take(MAX_RESULT_CHARS).collect();
        Ok((text, result["isError"].as_bool().unwrap_or(false)))
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        if let Transport::Sse { reader, .. } = self.transport.get_mut() {
            reader.abort();
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ServerStatus {
    pub name: String,
    pub config: ServerConfig,
    pub connected: bool,
    pub error: Option<String>,
    pub tools: Vec<Tool>,
}

/// The engine's MCP connections, opened on first use and kept.
#[derive(Default)]
pub struct Hub {
    clients: Mutex<HashMap<String, Arc<Client>>>,
    errors: Mutex<HashMap<String, String>>,
}

impl Hub {
    pub fn servers(&self) -> BTreeMap<String, ServerConfig> {
        load_config().servers
    }

    async fn client(&self, name: &str) -> Result<Arc<Client>> {
        if let Some(c) = self.clients.lock().await.get(name) {
            return Ok(c.clone());
        }
        let config = self.servers().get(name).cloned().ok_or_else(|| anyhow!("No MCP server named {name}. Add it on the Engine page or in mcp.json."))?;
        if config.disabled {
            bail!("The MCP server {name} is turned off.");
        }
        match Client::connect(name, &config).await {
            Ok(client) => {
                let client = Arc::new(client);
                self.clients.lock().await.insert(name.to_string(), client.clone());
                self.errors.lock().await.remove(name);
                Ok(client)
            }
            Err(error) => {
                self.errors.lock().await.insert(name.to_string(), format!("{error:#}"));
                Err(error)
            }
        }
    }

    /// Tools of the named servers; `["*"]` means every enabled server.
    /// Servers that can't be reached are skipped and reported.
    pub async fn tools(&self, names: &[String]) -> (Vec<Tool>, Vec<String>) {
        let wanted: Vec<String> = if names.iter().any(|n| n == "*") {
            self.servers().into_iter().filter(|(_, c)| !c.disabled).map(|(n, _)| n).collect()
        } else {
            names.to_vec()
        };
        let mut tools = Vec::new();
        let mut problems = Vec::new();
        for name in wanted {
            match self.client(&name).await {
                Ok(client) => tools.extend(client.tools.iter().cloned()),
                Err(error) => problems.push(format!("{name}: {error:#}")),
            }
        }
        (tools, problems)
    }

    /// Runs a tool by its exposed name. A broken connection is reopened once.
    pub async fn call(&self, tool: &Tool, arguments: Value) -> Result<(String, bool)> {
        let client = self.client(&tool.server).await?;
        match client.call(&tool.name, arguments.clone()).await {
            Ok(result) => Ok(result),
            Err(_) => {
                self.clients.lock().await.remove(&tool.server);
                self.client(&tool.server).await?.call(&tool.name, arguments).await
            }
        }
    }

    pub async fn status(&self) -> Vec<ServerStatus> {
        let clients = self.clients.lock().await;
        let errors = self.errors.lock().await;
        self.servers()
            .into_iter()
            .map(|(name, config)| ServerStatus {
                connected: clients.contains_key(&name),
                error: errors.get(&name).cloned(),
                tools: clients.get(&name).map(|c| c.tools.clone()).unwrap_or_default(),
                name,
                config,
            })
            .collect()
    }

    pub async fn set(&self, name: &str, config: Option<ServerConfig>) -> Result<()> {
        let name = name.trim();
        if name.is_empty() || clean(name) != name {
            bail!("Server names may use letters, digits, - and _.");
        }
        let mut file = load_config();
        match config {
            Some(c) => {
                file.servers.insert(name.to_string(), c);
            }
            None => {
                file.servers.remove(name);
            }
        }
        save_config(&file)?;
        // Reconnect with the new settings next time.
        self.clients.lock().await.remove(name);
        self.errors.lock().await.remove(name);
        Ok(())
    }

    /// Connects (or reconnects) now and reports what happened.
    pub async fn test(&self, name: &str) -> Result<Vec<Tool>> {
        self.clients.lock().await.remove(name);
        Ok(self.client(name).await?.tools.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claude_desktop_config_reads() {
        let file: ConfigFile = serde_json::from_str(r#"{"mcpServers":{"fs":{"command":"npx","args":["-y","@modelcontextprotocol/server-filesystem","C:/x"]},"web":{"url":"http://127.0.0.1:9/mcp","headers":{"Authorization":"Bearer t"}}}}"#).unwrap();
        assert_eq!(file.servers["fs"].args.len(), 3);
        assert_eq!(file.servers["web"].headers["Authorization"], "Bearer t");
        assert_eq!(exposed_name("my server", "read.file"), "my_server__read_file");
    }
}
