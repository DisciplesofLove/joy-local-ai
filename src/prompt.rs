//! Turns an OpenAI chat request into the model's own prompt text, using the
//! Jinja chat template stored in the GGUF file (as llama-server `--jinja` and
//! Ollama do), and decides how tool calls will look in the model's output.

use anyhow::{anyhow, Result};
use serde_json::{json, Map, Value};

/// How a model writes tool calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolFormat {
    /// `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` (Qwen 2.5/3, Hermes).
    HermesJson,
    /// `<tool_call><function=name><parameter=p>value</parameter></function></tool_call>` (Qwen3-Coder).
    XmlFunctions,
}

#[derive(Debug, Clone)]
pub struct Prompt {
    pub text: String,
    pub format: ToolFormat,
    /// The template already opened a `<think>` block for the reply.
    pub thinking_open: bool,
}

pub fn detect_format(template: &str) -> (ToolFormat, bool) {
    let native = template.contains("tools");
    if template.contains("<function=") && template.contains("<parameter=") {
        (ToolFormat::XmlFunctions, native)
    } else if template.contains("<tool_call>") {
        (ToolFormat::HermesJson, native)
    } else {
        // The template can't show tools: describe them ourselves in Hermes style.
        (ToolFormat::HermesJson, false)
    }
}

const CHATML: &str = "{%- for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}{%- if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

/// `messages` and `tools` are in OpenAI wire format.
pub fn build(template: Option<&str>, bos: &str, eos: &str, messages: &[Value], tools: &[Value], vars: &Map<String, Value>) -> Result<Prompt> {
    let template = template.filter(|t| !t.trim().is_empty()).unwrap_or(CHATML);
    let (format, native) = detect_format(template);
    let normalized = normalize(messages);
    let inlined = || if tools.is_empty() { normalized.clone() } else { inline_tools(normalized.clone(), tools) };
    let attempt = if native && !tools.is_empty() {
        render(template, bos, eos, &normalized, &Value::Array(tools.to_vec()), vars)
    } else {
        render(template, bos, eos, &inlined(), &Value::Null, vars)
    };
    let (text, format) = match attempt {
        Ok(text) => (text, format),
        // Some templates use Jinja features we lack; ChatML keeps the model usable.
        Err(error) if template != CHATML => {
            eprintln!("joy-engine: chat template failed ({error:#}); falling back to ChatML");
            (render(CHATML, bos, eos, &inlined(), &Value::Null, vars)?, ToolFormat::HermesJson)
        }
        Err(error) => return Err(error),
    };
    let thinking_open = text.trim_end().ends_with("<think>");
    Ok(Prompt { text, format, thinking_open })
}

fn render(template: &str, bos: &str, eos: &str, messages: &[Value], tools: &Value, vars: &Map<String, Value>) -> Result<String> {
    let mut env = minijinja::Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |message: String| -> Result<String, minijinja::Error> {
        Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, message))
    });
    env.add_function("strftime_now", |format: String| -> String {
        let _ = format;
        "10 Nov 2026".to_string()
    });
    env.add_template("chat", template).map_err(|e| anyhow!("template: {e}"))?;
    let tmpl = env.get_template("chat")?;
    let mut ctx = json!({
        "messages": messages,
        "add_generation_prompt": true,
        "bos_token": bos,
        "eos_token": eos,
    });
    if !tools.is_null() {
        ctx["tools"] = tools.clone();
    }
    for (key, value) in vars {
        ctx[key] = value.clone();
    }
    tmpl.render(minijinja::Value::from_serialize(&ctx)).map_err(|e| anyhow!("{e:#}"))
}

/// Templates expect tool-call arguments as objects and content as text.
fn normalize(messages: &[Value]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| {
            let mut m = m.clone();
            if let Some(parts) = m["content"].as_array() {
                let text: Vec<&str> = parts.iter().filter_map(|p| p["text"].as_str()).collect();
                m["content"] = Value::String(text.join("\n"));
            }
            if m["content"].is_null() {
                m["content"] = Value::String(String::new());
            }
            if let Some(calls) = m["tool_calls"].as_array_mut() {
                for call in calls {
                    let args = &mut call["function"]["arguments"];
                    if let Some(raw) = args.as_str() {
                        *args = serde_json::from_str(raw).unwrap_or_else(|_| json!({}));
                    }
                }
            }
            m
        })
        .collect()
}

/// For templates with no tool support: describe tools in the system prompt and
/// turn tool traffic into ordinary text turns.
fn inline_tools(messages: Vec<Value>, tools: &[Value]) -> Vec<Value> {
    let mut listing = String::new();
    for tool in tools {
        listing.push_str(&serde_json::to_string(tool).unwrap_or_default());
        listing.push('\n');
    }
    let instructions = format!(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{listing}</tools>\n\n\
         For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
         <tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>"
    );
    let mut out: Vec<Value> = Vec::new();
    let mut has_system = false;
    for m in messages {
        let role = m["role"].as_str().unwrap_or("user").to_string();
        let content = m["content"].as_str().unwrap_or("").to_string();
        match role.as_str() {
            "system" if !has_system => {
                has_system = true;
                out.push(json!({ "role": "system", "content": format!("{content}\n\n{instructions}") }));
            }
            "assistant" => {
                let mut text = content;
                for call in m["tool_calls"].as_array().into_iter().flatten() {
                    let body = json!({ "name": call["function"]["name"], "arguments": call["function"]["arguments"] });
                    text.push_str(&format!("\n<tool_call>\n{body}\n</tool_call>"));
                }
                out.push(json!({ "role": "assistant", "content": text.trim_start() }));
            }
            "tool" => {
                let block = format!("<tool_response>\n{content}\n</tool_response>");
                // Consecutive results share one user turn, as in Qwen's template.
                match out.last_mut() {
                    Some(last) if last["role"] == "user" && last["content"].as_str().is_some_and(|c| c.ends_with("</tool_response>")) => {
                        let joined = format!("{}\n{block}", last["content"].as_str().unwrap_or(""));
                        last["content"] = Value::String(joined);
                    }
                    _ => out.push(json!({ "role": "user", "content": block })),
                }
            }
            _ => out.push(json!({ "role": role, "content": content })),
        }
    }
    if !has_system {
        out.insert(0, json!({ "role": "system", "content": instructions }));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN_LIKE: &str = r#"{%- if tools %}<|im_start|>system
{{ messages[0].content }}
<tools>{% for tool in tools %}
{{ tool | tojson }}{% endfor %}
</tools> use <tool_call></tool_call><|im_end|>
{%- endif %}
{%- for message in messages %}{%- if message.role == "system" and tools %}{%- else %}
<|im_start|>{{ message.role }}
{{ message.content }}{%- if message.tool_calls %}{%- for tc in message.tool_calls %}
<tool_call>{"name": "{{ tc.function.name }}", "arguments": {{ tc.function.arguments | tojson }}}</tool_call>{%- endfor %}{%- endif %}<|im_end|>{%- endif %}{%- endfor %}
<|im_start|>assistant
"#;

    fn tool() -> Value {
        json!({"type":"function","function":{"name":"read_file","description":"Read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}})
    }

    #[test]
    fn native_template_gets_tools_and_object_arguments() {
        let messages = vec![
            json!({"role":"system","content":"sys"}),
            json!({"role":"user","content":"hi"}),
            json!({"role":"assistant","content":null,"tool_calls":[{"id":"1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"a\"}"}}]}),
        ];
        let p = build(Some(QWEN_LIKE), "", "", &messages, &[tool()], &Map::new()).unwrap();
        assert_eq!(p.format, ToolFormat::HermesJson);
        assert!(p.text.contains("\"name\":\"read_file\""), "{}", p.text);
        assert!(p.text.contains(r#""arguments": {"path":"a"}"#), "{}", p.text);
    }

    #[test]
    fn plain_template_gets_tools_inlined() {
        let messages = vec![json!({"role":"user","content":"hi"}), json!({"role":"tool","tool_call_id":"1","content":"ok"})];
        let p = build(None, "", "", &messages, &[tool()], &Map::new()).unwrap();
        assert!(p.text.contains("<tools>"));
        assert!(p.text.contains("<tool_response>\nok\n</tool_response>"));
        assert!(p.text.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn detects_qwen3_coder_xml_format() {
        let t = "{% if tools %}<tool_call>\n<function=x>\n<parameter=y>{% endif %}";
        assert_eq!(detect_format(t).0, ToolFormat::XmlFunctions);
    }
}
