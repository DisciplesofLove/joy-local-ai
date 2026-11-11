//! The engine's own agent loop. A chat request that names MCP servers gets
//! their tools next to its own; when the model calls an MCP tool the engine
//! runs it, adds the result to the conversation and lets the model continue,
//! up to `max_steps` times. Calls to the client's own tools still come back
//! to the client, as in any OpenAI or Ollama chat.

use crate::engine::{ChatInput, Engine, OutputFormat, Sampling};
use crate::mcp::Tool;
use crate::server::{ChatRun, ChatSpec, Out, Usage};
use axum::response::Response;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

pub const DEFAULT_MAX_STEPS: usize = 12;

pub struct AgentSpec {
    pub model: String,
    pub messages: Vec<Value>,
    /// Tools the client runs itself (OpenAI format).
    pub client_tools: Vec<Value>,
    /// MCP servers whose tools the engine runs; `"*"` means all.
    pub mcp: Vec<String>,
    pub format: Option<OutputFormat>,
    pub template_vars: Map<String, Value>,
    pub sampling: Sampling,
    pub keep_alive: Option<Duration>,
    pub max_steps: usize,
}

/// Reads `mcp` / `mcp_servers` and `max_steps` from a chat request body.
pub fn mcp_request(body: &Value) -> (Vec<String>, usize) {
    let field = if body["mcp_servers"].is_null() { &body["mcp"] } else { &body["mcp_servers"] };
    let servers = match field {
        Value::Bool(true) => vec!["*".to_string()],
        Value::String(s) if !s.is_empty() => vec![s.clone()],
        Value::Array(list) => list.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
        _ => Vec::new(),
    };
    let steps = body["max_steps"].as_u64().map(|n| n.clamp(1, 50) as usize).unwrap_or(DEFAULT_MAX_STEPS);
    (servers, steps)
}

pub struct AgentRun {
    engine: Arc<Engine>,
    spec: AgentSpec,
    mcp_tools: Vec<Tool>,
    /// `ask_<agent>` tools that hand work to other agents.
    delegates: Vec<Tool>,
    depth: usize,
    current: Option<ChatRun>,
    step: usize,
    usage: Usage,
    step_content: String,
    queue: VecDeque<Out>,
    finished: bool,
    pub model: String,
    /// MCP servers that couldn't be reached.
    pub problems: Vec<String>,
}

impl AgentRun {
    pub async fn start(engine: Arc<Engine>, spec: AgentSpec) -> Result<Self, Response> {
        Self::start_with(engine, spec, Vec::new(), 0).await
    }

    pub async fn start_with(engine: Arc<Engine>, spec: AgentSpec, delegates: Vec<Tool>, depth: usize) -> Result<Self, Response> {
        let (mcp_tools, problems) = if spec.mcp.is_empty() { (Vec::new(), Vec::new()) } else { engine.mcp.tools(&spec.mcp).await };
        for p in &problems {
            eprintln!("joy-engine: MCP server unavailable: {p}");
        }
        let mut run = Self {
            model: spec.model.clone(),
            engine,
            spec,
            mcp_tools,
            delegates,
            depth,
            current: None,
            step: 0,
            usage: Usage::default(),
            step_content: String::new(),
            queue: VecDeque::new(),
            finished: false,
            problems,
        };
        run.current = Some(run.start_step().await?);
        Ok(run)
    }

    fn all_tools(&self) -> Vec<Value> {
        let mut tools = self.spec.client_tools.clone();
        tools.extend(self.mcp_tools.iter().chain(&self.delegates).map(Tool::openai));
        tools
    }

    async fn start_step(&mut self) -> Result<ChatRun, Response> {
        self.step += 1;
        self.step_content.clear();
        let spec = ChatSpec {
            model: self.spec.model.clone(),
            input: ChatInput::Messages(self.spec.messages.clone()),
            tools: self.all_tools(),
            format: self.spec.format.clone(),
            template_vars: self.spec.template_vars.clone(),
            sampling: self.spec.sampling.clone(),
            keep_alive: self.spec.keep_alive,
        };
        ChatRun::start(&self.engine, spec).await
    }

    /// What the model wrote in its last step: the answer, without the
    /// narration of earlier tool steps.
    pub fn answer(&self) -> &str {
        &self.step_content
    }

    /// The conversation so far, including tool calls the engine ran.
    pub fn messages(&self) -> &[Value] {
        &self.spec.messages
    }

    pub async fn next(&mut self) -> Option<Vec<Out>> {
        loop {
            if !self.queue.is_empty() {
                return Some(self.queue.drain(..).collect());
            }
            if self.finished {
                return None;
            }
            let Some(current) = self.current.as_mut() else {
                self.finished = true;
                continue;
            };
            let Some(batch) = current.next().await else {
                self.finished = true;
                continue;
            };
            let mut calls = Vec::new();
            let mut done = None;
            for out in batch {
                match out {
                    Out::Content(t) => {
                        self.step_content.push_str(&t);
                        self.queue.push_back(Out::Content(t));
                    }
                    Out::Calls(c) => calls = c,
                    Out::Done { finish, usage } => done = Some((finish, usage)),
                    Out::Error(e) => {
                        self.finished = true;
                        self.queue.push_back(Out::Error(e));
                    }
                    other => self.queue.push_back(other),
                }
            }
            let Some((finish, usage)) = done else { continue };
            self.usage.prompt_tokens = usage.prompt_tokens;
            self.usage.completion_tokens += usage.completion_tokens;
            self.usage.load_ms += usage.load_ms;
            self.usage.prompt_ms += usage.prompt_ms;
            self.usage.gen_seconds += usage.gen_seconds;
            self.usage.seconds += usage.seconds;
            let ours: Vec<Option<Tool>> = calls.iter().map(|c| self.mcp_tools.iter().chain(&self.delegates).find(|t| t.exposed == c.name).cloned()).collect();
            let all_ours = !calls.is_empty() && ours.iter().all(Option::is_some);
            if !all_ours || self.step >= self.spec.max_steps {
                if !calls.is_empty() {
                    self.queue.push_back(Out::Calls(calls));
                }
                let finish = if all_ours && self.step >= self.spec.max_steps { "max_steps" } else { finish };
                self.queue.push_back(Out::Done { finish, usage: self.usage.clone() });
                self.finished = true;
                continue;
            }
            // Run the MCP tools here and let the model carry on.
            let stamp = crate::server::now();
            let wire: Vec<Value> = calls
                .iter()
                .enumerate()
                .map(|(i, c)| json!({ "id": format!("call_{stamp}_{}_{i}", self.step), "type": "function", "function": { "name": c.name, "arguments": c.arguments } }))
                .collect();
            self.spec.messages.push(json!({ "role": "assistant", "content": self.step_content, "tool_calls": wire }));
            for ((call, tool), wire_call) in calls.iter().zip(ours).zip(&wire) {
                let tool = tool.expect("checked above");
                let arguments: Value = serde_json::from_str(&call.arguments).unwrap_or(json!({}));
                self.queue.push_back(Out::ToolStart { name: call.name.clone(), arguments: arguments.clone() });
                let (content, is_error) = if tool.server == "@a2a" {
                    crate::a2a::delegate(&self.engine, &tool.name, &arguments, self.depth).await
                } else {
                    match self.engine.mcp.call(&tool, arguments).await {
                        Ok(result) => result,
                        Err(error) => (format!("The tool failed: {error:#}"), true),
                    }
                };
                self.queue.push_back(Out::ToolResult { name: call.name.clone(), content: content.clone(), is_error });
                self.spec.messages.push(json!({ "role": "tool", "tool_call_id": wire_call["id"], "name": call.name, "content": content }));
            }
            match self.start_step().await {
                Ok(run) => self.current = Some(run),
                Err(response) => {
                    let body = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap_or_default();
                    let message = serde_json::from_slice::<Value>(&body).ok().and_then(|v| v["error"]["message"].as_str().map(String::from)).unwrap_or_else(|| "The next step failed.".into());
                    self.queue.push_back(Out::Error(message));
                    self.finished = true;
                }
            }
        }
    }

    pub async fn collect(mut self) -> Result<crate::server::Collected, String> {
        let mut c = crate::server::Collected::default();
        while let Some(batch) = self.next().await {
            for out in batch {
                match out {
                    Out::Content(t) => c.content.push_str(&t),
                    Out::Reasoning(t) => c.reasoning.push_str(&t),
                    Out::Calls(calls) => c.calls.extend(calls),
                    Out::ToolStart { name, arguments } => c.tool_events.push(json!({ "type": "call", "name": name, "arguments": arguments })),
                    Out::ToolResult { name, content, is_error } => c.tool_events.push(json!({ "type": "result", "name": name, "content": content, "is_error": is_error })),
                    Out::Done { finish, usage } => {
                        c.finish = finish;
                        c.usage = usage;
                    }
                    Out::Error(message) => return Err(message),
                }
            }
        }
        c.messages = self.spec.messages.clone();
        c.answer = self.step_content.clone();
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_fields() {
        assert_eq!(mcp_request(&json!({ "mcp": true })).0, vec!["*"]);
        assert_eq!(mcp_request(&json!({ "mcp_servers": ["fs", "web"], "max_steps": 99 })), (vec!["fs".to_string(), "web".to_string()], 50));
        assert!(mcp_request(&json!({})).0.is_empty());
    }
}
