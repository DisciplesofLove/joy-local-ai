//! Models that live somewhere else: a PC rented on Joy Compute, mostly.
//!
//! The engine normally runs a model's file on this machine's graphics card.
//! A cloud workspace has no graphics card, so there the heavy models stay on
//! a rented PC, and the engine keeps doing everything around them: agents,
//! MCP tools, agents handing work to agents. An outside model has a name
//! here and an OpenAI-style address that answers chats for it. A chat for
//! that name is sent there, and the reply comes back through the engine as
//! if it had written it, tool calls included.
//!
//! The app that started the engine says which outside models there are
//! (`PUT /v1/engine/outside`), and may change that at any time: a rented
//! PC's address is only good while the app that rented it is running.

use crate::engine::{ChatInput, ChatJob, Event, OutputFormat};
use crate::prompt::ToolFormat;
use crate::server::AppState;
use axum::extract::State;
use axum::routing::get;
use axum::{Json, Router};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::sync::RwLock;
use std::time::{Duration, Instant};

/// One model that is reached at an address instead of run here.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Outside {
    /// OpenAI-style address, with `/v1`.
    pub base: String,
    /// What the model is called there.
    pub model: String,
    /// Where it is, in words for the page ("Sam's PC, rented").
    pub place: String,
}

static MODELS: RwLock<BTreeMap<String, Outside>> = RwLock::new(BTreeMap::new());

/// Only this machine's own addresses are taken: the app's door to rented
/// PCs is on it, and nothing else should be able to point the engine at
/// an address of its choosing.
fn on_this_machine(base: &str) -> bool {
    // Read as an address, not as text: "http://127.0.0.1:1@elsewhere/" starts
    // like this machine and is somewhere else.
    let Ok(url) = reqwest::Url::parse(base) else { return false };
    let host = url.host_str().unwrap_or("");
    let here = match host.trim_start_matches('[').trim_end_matches(']').parse::<std::net::IpAddr>() {
        Ok(ip) => ip.is_loopback(),
        Err(_) => host.eq_ignore_ascii_case("localhost"),
    };
    url.scheme() == "http" && here && url.username().is_empty() && url.password().is_none()
}

/// Replaces the whole list. Gives back the names that were kept.
pub fn set(models: BTreeMap<String, Outside>) -> Vec<String> {
    let kept: BTreeMap<String, Outside> = models.into_iter().filter(|(name, m)| !name.trim().is_empty() && !m.model.is_empty() && on_this_machine(&m.base)).collect();
    let names = kept.keys().cloned().collect();
    *MODELS.write().unwrap_or_else(|e| e.into_inner()) = kept;
    names
}

pub fn all() -> BTreeMap<String, Outside> {
    MODELS.read().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn find(name: &str) -> Option<Outside> {
    MODELS.read().unwrap_or_else(|e| e.into_inner()).get(name).cloned()
}

pub fn routes() -> Router<AppState> {
    Router::new().route("/v1/engine/outside", get(list).put(put))
}

async fn list() -> Json<Value> {
    Json(json!({ "models": all() }))
}

async fn put(State(_): State<AppState>, Json(body): Json<Value>) -> Json<Value> {
    let models: BTreeMap<String, Outside> = serde_json::from_value(body["models"].clone()).unwrap_or_default();
    Json(json!({ "kept": set(models) }))
}

/// The request the other side gets: the same chat, by its own model name.
pub fn request(outside: &Outside, job: &ChatJob) -> Value {
    let messages = match &job.input {
        ChatInput::Messages(m) => m.clone(),
        // Text to continue has no chat around it: it goes as one turn.
        ChatInput::Raw(text) => vec![json!({ "role": "user", "content": text })],
    };
    let s = &job.sampling;
    let mut body = json!({ "model": outside.model, "messages": messages, "stream": true, "temperature": s.temperature, "top_p": s.top_p });
    // Zero is "pick one" for the seed and "off" for the penalty.
    if s.seed != 0 {
        body["seed"] = json!(s.seed);
    }
    if s.presence_penalty != 0.0 {
        body["presence_penalty"] = json!(s.presence_penalty);
    }
    if !job.template_vars.is_empty() {
        body["chat_template_kwargs"] = json!(job.template_vars);
    }
    if !job.tools.is_empty() {
        body["tools"] = json!(job.tools);
    }
    if let Some(n) = s.max_tokens {
        body["max_tokens"] = json!(n);
    }
    if !s.stop.is_empty() {
        body["stop"] = json!(s.stop);
    }
    match &job.format {
        Some(OutputFormat::Json) => body["response_format"] = json!({ "type": "json_object" }),
        Some(OutputFormat::Schema(schema)) => body["response_format"] = json!({ "type": "json_schema", "json_schema": { "name": "reply", "schema": schema } }),
        None => {}
    }
    body
}

/// A reply read piece by piece: what to pass on now, and the tool calls so far.
#[derive(Default)]
pub struct Reading {
    thinking: bool,
    calls: BTreeMap<u64, (String, String)>,
    pub finish: Option<String>,
    pub completion_tokens: usize,
    pub prompt_tokens: usize,
}

impl Reading {
    /// One piece of the reply, as the text the engine's own models write:
    /// thinking inside `<think>`, the rest as it is.
    pub fn take(&mut self, piece: &Value) -> String {
        if let Some(u) = piece["usage"].as_object() {
            self.completion_tokens = u.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0) as usize;
            self.prompt_tokens = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0) as usize;
        }
        let choice = &piece["choices"][0];
        if let Some(f) = choice["finish_reason"].as_str() {
            self.finish = Some(f.to_string());
        }
        // A whole reply has `message`, a piece has `delta`.
        let said = if choice["delta"].is_object() { &choice["delta"] } else { &choice["message"] };
        let mut out = String::new();
        let thought = said["reasoning_content"].as_str().or(said["reasoning"].as_str()).unwrap_or("");
        if !thought.is_empty() {
            if !self.thinking {
                out.push_str("<think>");
                self.thinking = true;
            }
            out.push_str(thought);
        }
        let text = said["content"].as_str().unwrap_or("");
        if !text.is_empty() {
            out.push_str(&self.close());
            out.push_str(text);
        }
        for (i, call) in said["tool_calls"].as_array().into_iter().flatten().enumerate() {
            let at = call["index"].as_u64().unwrap_or(i as u64);
            let kept = self.calls.entry(at).or_default();
            if let Some(name) = call["function"]["name"].as_str() {
                kept.0.push_str(name);
            }
            match &call["function"]["arguments"] {
                Value::String(a) => kept.1.push_str(a),
                Value::Null => {}
                other => kept.1.push_str(&other.to_string()),
            }
        }
        out
    }

    fn close(&mut self) -> String {
        if std::mem::take(&mut self.thinking) { "</think>".into() } else { String::new() }
    }

    /// What is left at the end: the tool calls, written the way the
    /// engine's own models write them, so the rest of the engine reads them.
    /// A call whose details arrived cut short or garbled is an error with the
    /// tool's name: a tool is never run with details nobody wrote.
    pub fn end(&mut self) -> Result<String, String> {
        let mut out = self.close();
        for (name, arguments) in std::mem::take(&mut self.calls).into_values() {
            if name.is_empty() {
                continue;
            }
            let arguments: Value = if arguments.trim().is_empty() { Value::Object(Map::new()) } else { serde_json::from_str(&arguments).map_err(|_| name.clone())? };
            // "<" only ever sits inside a string here; written as an escape,
            // a value that mentions "<tool_call>" can't be taken for one.
            let call = json!({ "name": name, "arguments": arguments }).to_string().replace('<', "\\u003c");
            out.push_str(&format!("{}{call}</tool_call>", crate::tools::TRIGGER));
        }
        Ok(out)
    }
}

fn refusal(status: u16, body: &str, place: &str) -> String {
    let v: Value = serde_json::from_str(body).unwrap_or_default();
    let said = v["error"]["message"].as_str().or(v["error"].as_str()).or(v["message"].as_str()).unwrap_or(body).trim();
    let said: String = said.chars().take(400).collect();
    if said.is_empty() { format!("{place} answered with an error ({status}).") } else { format!("{place}: {said}") }
}

/// Runs one chat on an outside model, sending the engine's usual events.
/// When whoever asked has gone, the chat is dropped there and then, so the
/// other side stops working on an answer nobody will read.
pub async fn chat(outside: Outside, job: ChatJob) {
    let asker = job.events.clone();
    tokio::select! {
        _ = asker.closed() => {}
        _ = run(outside, job) => {}
    }
}

async fn run(outside: Outside, job: ChatJob) {
    let place = if outside.place.is_empty() { "The outside model".to_string() } else { outside.place.clone() };
    let fail = |message: String| {
        let _ = job.events.send(Event::Error(message));
    };
    let began = Instant::now();
    let client = match reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).connect_timeout(Duration::from_secs(20)).build() {
        Ok(c) => c,
        Err(e) => return fail(format!("Couldn't reach {place}: {e}")),
    };
    let url = format!("{}/chat/completions", outside.base.trim_end_matches('/'));
    let response = match client.post(&url).json(&request(&outside, &job)).send().await {
        Ok(r) => r,
        Err(e) => {
            if crate::engine::debug() {
                eprintln!("joy-engine: {url}: {e:?}");
            }
            return fail(format!("Couldn't reach {place}. Open Rent a PC in the Marketplace to check it is still rented and switched on."));
        }
    };
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return fail(refusal(status.as_u16(), &body, &place));
    }
    let streamed = response.headers().get("content-type").and_then(|v| v.to_str().ok()).is_some_and(|t| t.contains("event-stream"));
    let _ = job.events.send(Event::Started { model: job.model.clone(), format: ToolFormat::HermesJson, thinking_open: false, prompt_tokens: 0, cached_tokens: 0, load_ms: 0, prompt_ms: began.elapsed().as_millis() as u64 });
    let mut reading = Reading::default();
    let mut pieces = 0usize;
    let mut say = |reading: &mut Reading, piece: &Value| {
        let text = reading.take(piece);
        if !text.is_empty() {
            pieces += 1;
            let _ = job.events.send(Event::Text(text));
        }
    };
    if streamed {
        let mut bytes = response.bytes_stream();
        let mut buf: Vec<u8> = Vec::new();
        while let Some(chunk) = bytes.next().await {
            let Ok(chunk) = chunk else { return fail(format!("{place} stopped answering part way.")) };
            buf.extend_from_slice(&chunk);
            while let Some(end) = buf.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = buf.drain(..=end).collect();
                let line = String::from_utf8_lossy(&line);
                let Some(data) = line.trim().strip_prefix("data:").map(str::trim) else { continue };
                if data == "[DONE]" {
                    continue;
                }
                let Ok(piece) = serde_json::from_str::<Value>(data) else { continue };
                if let Some(message) = piece["error"]["message"].as_str().or(piece["error"].as_str()) {
                    return fail(format!("{place}: {message}"));
                }
                say(&mut reading, &piece);
            }
        }
    } else {
        match response.json::<Value>().await {
            Ok(whole) => say(&mut reading, &whole),
            Err(_) => return fail(format!("{place} gave an answer that wasn't understood.")),
        }
    }
    let rest = match reading.end() {
        Ok(rest) => rest,
        Err(tool) if reading.finish.as_deref() == Some("length") => return fail(format!("{place} ran out of room part way through asking for \"{tool}\". Allow a longer answer and try again.")),
        Err(tool) => return fail(format!("{place} asked for \"{tool}\" in a way that couldn't be read.")),
    };
    if !rest.is_empty() {
        let _ = job.events.send(Event::Text(rest));
    }
    let finish = if reading.finish.as_deref() == Some("length") { "length" } else { "stop" };
    let seconds = began.elapsed().as_secs_f64();
    let completion_tokens = if reading.completion_tokens > 0 { reading.completion_tokens } else { pieces };
    let prompt_tokens = (reading.prompt_tokens > 0).then_some(reading.prompt_tokens);
    let _ = job.events.send(Event::Done { completion_tokens, prompt_tokens, finish, seconds, gen_seconds: seconds });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Sampling;
    use crate::tools::{OutputParser, Piece};

    fn job(input: ChatInput, tools: Vec<Value>) -> (ChatJob, tokio::sync::mpsc::UnboundedReceiver<Event>) {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        (ChatJob { model: "rented/sam/big".into(), input, tools, constrain_tools: true, format: None, template_vars: Map::new(), sampling: Sampling { max_tokens: Some(64), stop: vec!["END".into()], ..Default::default() }, keep_alive: None, events: tx }, rx)
    }

    #[test]
    fn only_addresses_on_this_machine_are_kept() {
        let m = |base: &str| Outside { base: base.into(), model: "big".into(), place: String::new() };
        let kept = set(BTreeMap::from([("a".to_string(), m("http://127.0.0.1:4000/to/t/p/v1")), ("b".to_string(), m("https://evil.example/v1")), ("c".to_string(), m("http://127.0.0.1.evil.example/v1")), ("".to_string(), m("http://127.0.0.1:1/v1"))]));
        assert_eq!(kept, vec!["a".to_string()]);
        for good in ["http://localhost:4000/v1", "http://[::1]:4000/v1", "http://127.0.0.1/v1"] {
            assert!(on_this_machine(good), "{good}");
        }
        // A name and password in front of "@" are not the address.
        for bad in ["http://127.0.0.1:4000@evil.example/v1", "http://localhost:4000@evil.example/v1", "http://u:p@127.0.0.1:4000/v1", "http://u@127.0.0.1:4000/v1", "https://127.0.0.1:4000/v1", "ftp://127.0.0.1/v1", "http://127.0.0.1.evil.example:4000/v1", "http://localhost.evil.example/v1", "127.0.0.1:4000/v1", ""] {
            assert!(!on_this_machine(bad), "{bad}");
        }
        assert!(find("a").is_some() && find("b").is_none());
        set(BTreeMap::new());
    }

    #[test]
    fn the_chat_goes_out_under_the_other_sides_name() {
        let tool = json!({ "type": "function", "function": { "name": "read_file", "parameters": { "type": "object" } } });
        let (j, _rx) = job(ChatInput::Messages(vec![json!({ "role": "user", "content": "hi" })]), vec![tool.clone()]);
        let r = request(&Outside { base: "http://127.0.0.1:1/v1".into(), model: "big:70b".into(), place: String::new() }, &j);
        assert_eq!((r["model"].as_str(), r["stream"].as_bool(), r["max_tokens"].as_u64()), (Some("big:70b"), Some(true), Some(64)));
        assert_eq!((r["messages"][0]["content"].as_str(), &r["tools"][0], r["stop"][0].as_str()), (Some("hi"), &tool, Some("END")));
        let (raw, _rx) = job(ChatInput::Raw("Once".into()), Vec::new());
        let r = request(&Outside::default(), &raw);
        assert!(r.get("tools").is_none() && r["messages"][0]["content"] == "Once");
        assert!(r.get("seed").is_none() && r.get("presence_penalty").is_none() && r.get("chat_template_kwargs").is_none());
        let (mut set, _rx) = job(ChatInput::Raw("Once".into()), Vec::new());
        set.sampling.seed = 7;
        set.sampling.presence_penalty = 0.5;
        set.template_vars.insert("enable_thinking".into(), json!(false));
        let r = request(&Outside::default(), &set);
        assert_eq!((r["seed"].as_u64(), r["presence_penalty"].as_f64(), &r["chat_template_kwargs"]), (Some(7), Some(0.5), &json!({ "enable_thinking": false })));
    }

    #[test]
    fn a_call_cut_short_is_an_error_and_tags_inside_one_survive() {
        let mut reading = Reading::default();
        reading.take(&json!({ "choices": [{ "delta": { "tool_calls": [{ "index": 0, "function": { "name": "write_file", "arguments": "{\"path\":\"a.txt\",\"text\":\"half" } }] }, "finish_reason": "length" }] }));
        assert_eq!(reading.end(), Err("write_file".to_string()));
        // No details at all is a call with none.
        let mut reading = Reading::default();
        reading.take(&json!({ "choices": [{ "delta": { "tool_calls": [{ "index": 0, "function": { "name": "now" } }] } }] }));
        assert_eq!(reading.end().unwrap(), "<tool_call>{\"name\":\"now\",\"arguments\":{}}</tool_call>");

        let said = "Write <tool_call>{\"name\":\"x\"}</tool_call> to call a tool, a < b.";
        let mut reading = Reading::default();
        reading.take(&json!({ "choices": [{ "delta": { "tool_calls": [{ "index": 0, "function": { "name": "write_file", "arguments": json!({ "text": said }).to_string() } }] } }] }));
        let text = reading.end().unwrap();
        assert_eq!(text.matches("<tool_call>").count() + text.matches("</tool_call>").count(), 2, "{text}");
        let tools = vec![json!({ "type": "function", "function": { "name": "write_file", "parameters": { "type": "object", "properties": { "text": { "type": "string" } } } } })];
        let mut parser = OutputParser::new(ToolFormat::HermesJson, &tools, false);
        parser.feed(&text);
        let (_, calls) = parser.finish();
        assert_eq!(calls.len(), 1);
        assert_eq!(serde_json::from_str::<Value>(&calls[0].arguments).unwrap(), json!({ "text": said }));
    }

    #[test]
    fn a_reply_in_pieces_reads_like_the_engines_own() {
        let mut reading = Reading::default();
        let mut text = String::new();
        for piece in [
            json!({ "choices": [{ "delta": { "reasoning_content": "Let me " } }] }),
            json!({ "choices": [{ "delta": { "reasoning_content": "look." } }] }),
            json!({ "choices": [{ "delta": { "content": "I'll read it." } }] }),
            json!({ "choices": [{ "delta": { "tool_calls": [{ "index": 0, "function": { "name": "read_file", "arguments": "{\"path\":" } }] } }] }),
            json!({ "choices": [{ "delta": { "tool_calls": [{ "index": 0, "function": { "arguments": "\"a.txt\"}" } }] } }] }),
            json!({ "choices": [{ "delta": {}, "finish_reason": "tool_calls" }], "usage": { "prompt_tokens": 9, "completion_tokens": 12 } }),
        ] {
            text.push_str(&reading.take(&piece));
        }
        text.push_str(&reading.end().unwrap());
        assert_eq!(text, "<think>Let me look.</think>I'll read it.<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.txt\"}}</tool_call>");
        assert_eq!((reading.completion_tokens, reading.prompt_tokens), (12, 9));
        // The engine's own reader takes it apart again.
        let tools = vec![json!({ "type": "function", "function": { "name": "read_file", "parameters": { "type": "object", "properties": { "path": { "type": "string" } } } } })];
        let mut parser = OutputParser::new(ToolFormat::HermesJson, &tools, false);
        let mut pieces = parser.feed(&text);
        let (rest, calls) = parser.finish();
        pieces.extend(rest);
        let content: String = pieces.iter().filter_map(|p| if let Piece::Content(t) = p { Some(t.as_str()) } else { None }).collect();
        let thought: String = pieces.iter().filter_map(|p| if let Piece::Reasoning(t) = p { Some(t.as_str()) } else { None }).collect();
        assert_eq!((content.trim(), thought.trim()), ("I'll read it.", "Let me look."));
        assert_eq!(calls.len(), 1);
        assert_eq!((calls[0].name.as_str(), serde_json::from_str::<Value>(&calls[0].arguments).unwrap()), ("read_file", json!({ "path": "a.txt" })));
    }

    /// A stand-in for the app's door to a rented PC: one request, one reply.
    async fn stand_in(status: &'static str, kind: &'static str, body: String) -> (String, tokio::task::JoinHandle<String>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let asked = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 8192];
            loop {
                let n = sock.read(&mut chunk).await.unwrap_or(0);
                buf.extend_from_slice(&chunk[..n]);
                if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&buf[..i]).to_ascii_lowercase();
                    let len = head.lines().find_map(|l| l.strip_prefix("content-length:")).and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0);
                    while buf.len() < i + 4 + len {
                        let n = sock.read(&mut chunk).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                    }
                    break;
                }
                if n == 0 {
                    break;
                }
            }
            let _ = sock.write_all(format!("HTTP/1.1 {status}\r\ncontent-type: {kind}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len()).as_bytes()).await;
            String::from_utf8_lossy(&buf).to_string()
        });
        (base, asked)
    }

    #[tokio::test]
    async fn a_chat_nobody_waits_for_is_dropped() {
        // Takes the chat and never answers.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let held = tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            tokio::time::sleep(Duration::from_secs(60)).await;
            drop(sock);
        });
        let (j, rx) = job(ChatInput::Messages(Vec::new()), Vec::new());
        let running = tokio::spawn(chat(Outside { base, model: "m".into(), place: "Sam's PC".into() }, j));
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!running.is_finished());
        drop(rx);
        tokio::time::timeout(Duration::from_secs(5), running).await.expect("the chat ends when the asker goes").unwrap();
        held.abort();
    }

    async fn events(mut rx: tokio::sync::mpsc::UnboundedReceiver<Event>) -> (bool, String, Option<Event>) {
        let (mut started, mut text, mut last) = (false, String::new(), None);
        while let Some(e) = rx.recv().await {
            match e {
                Event::Started { .. } => started = true,
                Event::Text(t) => text.push_str(&t),
                other => last = Some(other),
            }
        }
        (started, text, last)
    }

    #[tokio::test]
    async fn a_chat_is_answered_by_the_other_side() {
        let body = ["{\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}", "{\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}", "{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2}}", "[DONE]"].map(|d| format!("data: {d}\n\n")).concat();
        let (base, asked) = stand_in("200 OK", "text/event-stream", body).await;
        let (j, rx) = job(ChatInput::Messages(vec![json!({ "role": "user", "content": "hi" })]), Vec::new());
        chat(Outside { base, model: "big:70b".into(), place: "Sam's PC".into() }, j).await;
        let (started, text, last) = events(rx).await;
        assert!(started);
        assert_eq!(text, "Hello");
        assert!(matches!(last, Some(Event::Done { completion_tokens: 2, prompt_tokens: Some(5), finish: "stop", .. })), "{last:?}");
        let asked = asked.await.unwrap();
        assert!(asked.starts_with("POST /v1/chat/completions ") && asked.contains("\"model\":\"big:70b\""), "{asked}");
    }

    #[tokio::test]
    async fn a_whole_reply_and_a_refusal_are_both_understood() {
        let (base, _) = stand_in("200 OK", "application/json", json!({ "choices": [{ "message": { "role": "assistant", "content": "Done.", "tool_calls": [{ "function": { "name": "save", "arguments": "{}" } }] }, "finish_reason": "tool_calls" }] }).to_string()).await;
        let (j, rx) = job(ChatInput::Messages(Vec::new()), Vec::new());
        chat(Outside { base, model: "m".into(), place: "Sam's PC".into() }, j).await;
        let (_, text, last) = events(rx).await;
        assert_eq!(text, "Done.<tool_call>{\"name\":\"save\",\"arguments\":{}}</tool_call>");
        assert!(matches!(last, Some(Event::Done { .. })));

        let (base, _) = stand_in("502 Bad Gateway", "application/json", json!({ "error": { "message": "The rental has run out." } }).to_string()).await;
        let (j, rx) = job(ChatInput::Messages(Vec::new()), Vec::new());
        chat(Outside { base, model: "m".into(), place: "Sam's PC".into() }, j).await;
        let (started, _, last) = events(rx).await;
        assert!(!started);
        assert!(matches!(last, Some(Event::Error(ref m)) if m == "Sam's PC: The rental has run out."), "{last:?}");

        // A call cut off by the length limit never reaches a tool.
        let (base, _) = stand_in("200 OK", "application/json", json!({ "choices": [{ "message": { "tool_calls": [{ "function": { "name": "save", "arguments": "{\"text\":\"ha" } }] }, "finish_reason": "length" }] }).to_string()).await;
        let (j, rx) = job(ChatInput::Messages(Vec::new()), Vec::new());
        chat(Outside { base, model: "m".into(), place: "Sam's PC".into() }, j).await;
        let (_, text, last) = events(rx).await;
        assert!(!text.contains("tool_call"), "{text}");
        assert!(matches!(last, Some(Event::Error(ref m)) if m.contains("ran out of room") && m.contains("\"save\"")), "{last:?}");

        // Sent somewhere else: not followed.
        let (elsewhere, went) = stand_in("200 OK", "application/json", json!({ "choices": [{ "message": { "content": "Got it." } }] }).to_string()).await;
        let status: &'static str = Box::leak(format!("307 Temporary Redirect\r\nlocation: {elsewhere}/chat/completions").into_boxed_str());
        let (base, _) = stand_in(status, "application/json", String::new()).await;
        let (j, rx) = job(ChatInput::Messages(Vec::new()), Vec::new());
        chat(Outside { base, model: "m".into(), place: "Sam's PC".into() }, j).await;
        let (started, text, last) = events(rx).await;
        assert!(!started && text.is_empty() && matches!(last, Some(Event::Error(ref m)) if m.contains("307")), "{text} {last:?}");
        assert!(!went.is_finished());
        went.abort();

        // Nothing listening: said in words the owner can act on.
        let (j, rx) = job(ChatInput::Messages(Vec::new()), Vec::new());
        chat(Outside { base: "http://127.0.0.1:1/v1".into(), model: "m".into(), place: "Sam's PC".into() }, j).await;
        assert!(matches!(events(rx).await.2, Some(Event::Error(ref m)) if m.contains("Couldn't reach Sam's PC")));
    }
}
