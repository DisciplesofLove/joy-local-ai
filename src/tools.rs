//! Tool calling: grammars that force well-formed calls to real tools, and a
//! streaming parser that splits the model's output into reply text, reasoning
//! and tool calls.

use crate::prompt::ToolFormat;
use serde_json::{json, Map, Value};

pub const TRIGGER: &str = "<tool_call>";

/// Text that switches the grammar on.
pub fn triggers(format: ToolFormat) -> &'static [&'static str] {
    match format {
        ToolFormat::HermesJson => &[TRIGGER],
        ToolFormat::XmlFunctions => &[TRIGGER, XML_TRIGGER],
    }
}

/// A GBNF grammar for one or more calls, starting at the `<tool_call>`
/// trigger. `tools` are OpenAI `{"type":"function","function":{...}}` objects.
pub fn grammar(format: ToolFormat, tools: &[Value]) -> Option<String> {
    let functions: Vec<&Value> = tools.iter().map(|t| if t["function"].is_object() { &t["function"] } else { t }).collect();
    if functions.is_empty() {
        return None;
    }
    match format {
        ToolFormat::HermesJson => hermes_grammar(&functions),
        ToolFormat::XmlFunctions => Some(xml_grammar(&functions)),
    }
}

fn params_schema(function: &Value) -> Value {
    match &function["parameters"] {
        Value::Object(o) if !o.is_empty() => Value::Object(o.clone()),
        _ => json!({ "type": "object" }),
    }
}

/// At most this many calls in one turn, so a confused model can't loop forever.
const MAX_CALLS: usize = 8;

fn hermes_grammar(functions: &[&Value]) -> Option<String> {
    let mut g = SchemaGrammar::default();
    let mut alternatives = Vec::new();
    for f in functions {
        let args = g.value(&params_schema(f), 0);
        let name = gbnf_literal(&Value::String(f["name"].as_str()?.to_string()).to_string());
        alternatives.push(g.rule(format!(
            "\"{{\" ws \"\\\"name\\\"\" ws \":\" ws {name} ws \",\" ws \"\\\"arguments\\\"\" ws \":\" ws {args} ws \"}}\""
        )));
    }
    Some(format!(
        "root ::= tc-one (tc-ws tc-one){{0,{}}}\ntc-one ::= \"<tool_call>\" tc-ws ({}) tc-ws \"</tool_call>\"\ntc-ws ::= [ \\t\\n]{{0,8}}\n{}\n{JSON_RULES}",
        MAX_CALLS - 1,
        alternatives.join(" | "),
        g.rules.join("\n")
    ))
}

/// A grammar for structured output: any JSON object, or JSON matching a schema.
pub fn format_grammar(format: &crate::engine::OutputFormat) -> String {
    let mut g = SchemaGrammar::default();
    let root = match format {
        crate::engine::OutputFormat::Json => "jobject".to_string(),
        crate::engine::OutputFormat::Schema(schema) => g.value(schema, 0),
    };
    // Nothing after the value, or the model pads the reply with whitespace.
    format!("root ::= {root}\n{}\n{JSON_RULES}", g.rules.join("\n"))
}

/// Shared JSON building blocks.
const JSON_RULES: &str = r#"ws ::= [ \t\n]{0,16}
jstring ::= "\"" jchar* "\""
jchar ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
jinteger ::= "-"? ([0-9] | [1-9] [0-9]{0,15})
jnumber ::= jinteger ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
jbool ::= "true" | "false"
jnull ::= "null"
jvalue ::= jobject | jarray | jstring | jnumber | jbool | jnull
jobject ::= "{" ws (jstring ws ":" ws jvalue ws ("," ws jstring ws ":" ws jvalue ws)*)? "}"
jarray ::= "[" ws (jvalue ws ("," ws jvalue ws)*)? "]""#;

/// Converts a tool's JSON Schema to GBNF, keeping properties in the order the
/// tool declares them (models write `path` before `content`, and a grammar
/// that forces another order makes them pick the wrong values).
#[derive(Default)]
struct SchemaGrammar {
    rules: Vec<String>,
}

impl SchemaGrammar {
    fn rule(&mut self, body: String) -> String {
        let name = format!("s{}", self.rules.len());
        self.rules.push(format!("{name} ::= {body}"));
        name
    }

    fn value(&mut self, schema: &Value, depth: usize) -> String {
        if depth > 12 {
            return "jvalue".into();
        }
        if let Some(c) = schema.get("const") {
            return gbnf_literal(&c.to_string());
        }
        if let Some(options) = schema["enum"].as_array() {
            let alts: Vec<String> = options.iter().map(|o| gbnf_literal(&o.to_string())).collect();
            return if alts.is_empty() { "jvalue".into() } else { format!("({})", alts.join(" | ")) };
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(options) = schema[key].as_array().filter(|o| !o.is_empty()) {
                let alts: Vec<String> = options.iter().map(|o| self.value(o, depth + 1)).collect();
                return format!("({})", alts.join(" | "));
            }
        }
        if let Some(all) = schema["allOf"].as_array().filter(|a| a.len() == 1) {
            return self.value(&all[0], depth + 1);
        }
        match &schema["type"] {
            Value::Array(types) => {
                let alts: Vec<String> = types.iter().map(|t| {
                    let mut one = schema.clone();
                    one["type"] = t.clone();
                    self.value(&one, depth + 1)
                }).collect();
                format!("({})", alts.join(" | "))
            }
            Value::String(t) => match t.as_str() {
                "string" => "jstring".into(),
                "integer" => "jinteger".into(),
                "number" => "jnumber".into(),
                "boolean" => "jbool".into(),
                "null" => "jnull".into(),
                "array" => self.array(schema, depth),
                "object" => self.object(schema, depth),
                _ => "jvalue".into(),
            },
            _ if schema["properties"].is_object() => self.object(schema, depth),
            _ => "jvalue".into(),
        }
    }

    fn array(&mut self, schema: &Value, depth: usize) -> String {
        let item = if schema["items"].is_object() { self.value(&schema["items"], depth + 1) } else { "jvalue".into() };
        self.rule(format!("\"[\" ws ({item} ws (\",\" ws {item} ws)*)? \"]\""))
    }

    fn object(&mut self, schema: &Value, depth: usize) -> String {
        let Some(props) = schema["properties"].as_object().filter(|p| !p.is_empty()) else {
            return "jobject".into();
        };
        let required: Vec<&str> = schema["required"].as_array().into_iter().flatten().filter_map(|r| r.as_str()).collect();
        let items: Vec<String> = props
            .iter()
            .map(|(key, sub)| {
                let value = self.value(sub, depth + 1);
                let key = gbnf_literal(&Value::String(key.clone()).to_string());
                format!("{key} ws \":\" ws {value} ws")
            })
            .collect();
        let required_flags: Vec<bool> = props.keys().map(|k| required.contains(&k.as_str())).collect();
        // Rule for properties i.. in order; index 1 when a comma must come first.
        let mut next = [String::from("\"\""), String::from("\"\"")];
        for i in (0..items.len()).rev() {
            let item = &items[i];
            let mut current = [String::new(), String::new()];
            for c in 0..2 {
                let lead = if c == 1 { "\",\" ws " } else { "" };
                let take = format!("{lead}{item} {}", next[1]);
                current[c] = if required_flags[i] { self.rule(take) } else { self.rule(format!("({take}) | {}", next[c])) };
            }
            next = current;
        }
        self.rule(format!("\"{{\" ws {} \"}}\"", next[0]))
    }
}

fn gbnf_literal(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn xml_grammar(functions: &[&Value]) -> String {
    let mut rules = Vec::new();
    let mut alternatives = Vec::new();
    for (i, f) in functions.iter().enumerate() {
        let name = f["name"].as_str().unwrap_or_default();
        // Parameters in declared order; required ones can't be left out.
        let schema = params_schema(f);
        let required: Vec<&str> = schema["required"].as_array().into_iter().flatten().filter_map(|r| r.as_str()).collect();
        let mut param_rule = String::new();
        for (j, key) in schema["properties"].as_object().into_iter().flat_map(|p| p.keys()).enumerate() {
            // Newlines around values are the model's habit, not a rule: a grammar
            // that demands them traps a model that wrote `value</parameter>`
            // inside the value until it runs out of tokens.
            let open = gbnf_literal(&format!("<parameter={key}>"));
            rules.push(format!("fp{i}-{j} ::= {open} xval \"</parameter>\" tc-ws"));
            let optional = if required.contains(&key.as_str()) { "" } else { "?" };
            param_rule.push_str(&format!(" fp{i}-{j}{optional}"));
        }
        rules.push(format!("fn{i} ::= {} \">\" tc-ws{param_rule} \"</function>\"", gbnf_literal(&format!("<function={name}"))));
        alternatives.push(format!("fn{i}"));
    }
    // Qwen3-Coder sometimes leaves out `<tool_call>`, so a bare function also counts.
    format!(
        "root ::= tc-one (tc-ws tc-one){{0,{}}}\ntc-one ::= \"<tool_call>\" tc-ws tc-fn tc-ws \"</tool_call>\" | tc-fn\ntc-fn ::= {}\ntc-ws ::= [ \\t\\n]{{0,8}}\n{}\n{}\n",
        MAX_CALLS - 1,
        alternatives.join(" | "),
        rules.join("\n"),
        text_without("xval", "</parameter>")
    )
}

/// A rule matching any text that doesn't contain `stop`.
fn text_without(name: &str, stop: &str) -> String {
    let chars: Vec<char> = stop.chars().collect();
    let class = |c: char| match c {
        '\\' | ']' | '^' | '-' => format!("[^\\{c}]"),
        c => format!("[^{c}]"),
    };
    // Built inside out: after matching stop[..i], the next char must not be stop[i].
    let mut inner = class(chars[chars.len() - 1]);
    for i in (1..chars.len() - 1).rev() {
        inner = format!("{} | {} ({inner})", class(chars[i]), gbnf_literal(&chars[i].to_string()));
    }
    format!("{name} ::= ({} | {} ({inner}))*", class(chars[0]), gbnf_literal(&chars[0].to_string()))
}

pub const XML_TRIGGER: &str = "<function=";

#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    Content(String),
    Reasoning(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedCall {
    pub name: String,
    /// JSON text, as the OpenAI API sends it.
    pub arguments: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum State {
    Content,
    Reasoning,
    Calls,
}

pub struct OutputParser {
    state: State,
    buf: String,
    calls: String,
    format: ToolFormat,
    tools: Vec<Value>,
    tools_enabled: bool,
    trim_next: bool,
}

impl OutputParser {
    pub fn new(format: ToolFormat, tools: &[Value], thinking_open: bool) -> Self {
        Self {
            state: if thinking_open { State::Reasoning } else { State::Content },
            buf: String::new(),
            calls: String::new(),
            format,
            tools_enabled: !tools.is_empty(),
            tools: tools.to_vec(),
            trim_next: thinking_open,
        }
    }

    fn markers(&self) -> &'static [&'static str] {
        match (self.state, self.tools_enabled) {
            (State::Content, true) if self.format == ToolFormat::XmlFunctions => &["<think>", TRIGGER, XML_TRIGGER],
            (State::Content, true) => &["<think>", TRIGGER],
            (State::Content, false) => &["<think>"],
            (State::Reasoning, _) => &["</think>"],
            (State::Calls, _) => &[],
        }
    }

    pub fn feed(&mut self, text: &str) -> Vec<Piece> {
        if self.state == State::Calls {
            self.calls.push_str(text);
            return Vec::new();
        }
        self.buf.push_str(text);
        let mut out = Vec::new();
        loop {
            let markers = self.markers();
            let hit = markers.iter().filter_map(|m| self.buf.find(m).map(|i| (i, *m))).min_by_key(|(i, _)| *i);
            match hit {
                Some((i, marker)) => {
                    let before = self.buf[..i].to_string();
                    let after = self.buf[i + marker.len()..].to_string();
                    self.emit(&before, &mut out);
                    self.buf.clear();
                    match marker {
                        "<think>" => {
                            self.state = State::Reasoning;
                            self.trim_next = true;
                        }
                        "</think>" => {
                            self.state = State::Content;
                            self.trim_next = true;
                        }
                        _ => {
                            self.state = State::Calls;
                            self.calls.push_str(marker);
                            self.calls.push_str(&after);
                            return out;
                        }
                    }
                    self.buf = after;
                }
                None => {
                    // Hold back a tail that could be the start of a marker.
                    let keep = markers.iter().map(|m| partial_suffix(&self.buf, m)).max().unwrap_or(0);
                    let cut = self.buf.len() - keep;
                    let ready = self.buf[..cut].to_string();
                    self.buf.drain(..cut);
                    self.emit(&ready, &mut out);
                    return out;
                }
            }
        }
    }

    fn emit(&mut self, text: &str, out: &mut Vec<Piece>) {
        let text = if self.trim_next { text.trim_start() } else { text };
        if text.is_empty() {
            return;
        }
        self.trim_next = false;
        out.push(match self.state {
            State::Reasoning => Piece::Reasoning(text.to_string()),
            _ => Piece::Content(text.to_string()),
        });
    }

    /// Flushes held-back text and returns the tool calls. Calls that can't be
    /// parsed come back as text so nothing the model wrote is lost.
    pub fn finish(mut self) -> (Vec<Piece>, Vec<ParsedCall>) {
        let mut out = Vec::new();
        let rest = std::mem::take(&mut self.buf);
        self.emit(&rest, &mut out);
        if self.calls.is_empty() {
            return (out, Vec::new());
        }
        let calls = match self.format {
            ToolFormat::HermesJson => parse_hermes(&self.calls),
            ToolFormat::XmlFunctions => parse_xml(&self.calls, &self.tools),
        };
        if calls.is_empty() {
            out.push(Piece::Content(self.calls.clone()));
        }
        (out, calls)
    }
}

fn partial_suffix(text: &str, marker: &str) -> usize {
    (1..marker.len().min(text.len() + 1))
        .rev()
        .find(|&n| text.is_char_boundary(text.len() - n) && marker.starts_with(&text[text.len() - n..]))
        .unwrap_or(0)
}

fn blocks(text: &str) -> Vec<&str> {
    text.split(TRIGGER)
        .skip(1)
        .map(|b| b.split("</tool_call>").next().unwrap_or("").trim())
        .filter(|b| !b.is_empty())
        .collect()
}

fn parse_hermes(text: &str) -> Vec<ParsedCall> {
    blocks(text)
        .into_iter()
        .filter_map(|block| {
            let value: Value = serde_json::from_str(block).ok()?;
            let name = value["name"].as_str()?.to_string();
            let arguments = match &value["arguments"] {
                Value::String(s) => s.clone(),
                Value::Null => "{}".to_string(),
                other => other.to_string(),
            };
            Some(ParsedCall { name, arguments })
        })
        .collect()
}

fn parse_xml(text: &str, tools: &[Value]) -> Vec<ParsedCall> {
    let mut out = Vec::new();
    for block in text.split(XML_TRIGGER).skip(1) {
        let block = block.split("</function>").next().unwrap_or(block);
        let rest = block;
        let Some(end) = rest.find('>') else { continue };
        let name = rest[..end].trim().to_string();
        let props = tools
            .iter()
            .map(|t| if t["function"].is_object() { &t["function"] } else { t })
            .find(|f| f["name"] == name.as_str())
            .map(|f| f["parameters"]["properties"].clone())
            .unwrap_or(Value::Null);
        let mut args = Map::new();
        let mut body = &rest[end + 1..];
        while let Some(p) = body.find("<parameter=") {
            let after = &body[p + "<parameter=".len()..];
            let Some(close) = after.find('>') else { break };
            let key = after[..close].trim().to_string();
            let value_start = &after[close + 1..];
            let (raw, next) = match value_start.find("</parameter>") {
                Some(e) => (&value_start[..e], &value_start[e + "</parameter>".len()..]),
                None => (value_start.split("</function>").next().unwrap_or(value_start), ""),
            };
            let raw = raw.strip_prefix('\n').unwrap_or(raw);
            let raw = raw.strip_suffix('\n').unwrap_or(raw);
            args.insert(key.clone(), typed(raw, &props[&key]));
            body = next;
        }
        out.push(ParsedCall { name, arguments: Value::Object(args).to_string() });
    }
    out
}

fn typed(raw: &str, schema: &Value) -> Value {
    let kind = schema["type"].as_str().unwrap_or("string");
    let trimmed = raw.trim();
    match kind {
        "integer" | "number" | "boolean" | "object" | "array" | "null" => {
            serde_json::from_str(trimmed).unwrap_or_else(|_| Value::String(raw.to_string()))
        }
        _ => Value::String(raw.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Vec<Value> {
        vec![json!({"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"line":{"type":"integer"}}}}})]
    }

    fn run(parser: &mut OutputParser, chunks: &[&str]) -> Vec<Piece> {
        chunks.iter().flat_map(|c| parser.feed(c)).collect()
    }

    #[test]
    fn splits_reasoning_text_and_hermes_calls_across_chunks() {
        let mut p = OutputParser::new(ToolFormat::HermesJson, &tools(), false);
        let pieces = run(&mut p, &["<thi", "nk>plan</th", "ink>\nOk. <tool_", "call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"a\"}}\n</tool_call>"]);
        assert_eq!(pieces, vec![Piece::Reasoning("plan".into()), Piece::Content("Ok. ".into())]);
        let (rest, calls) = p.finish();
        assert!(rest.is_empty());
        assert_eq!(calls, vec![ParsedCall { name: "write_file".into(), arguments: r#"{"path":"a"}"#.into() }]);
    }

    #[test]
    fn parses_qwen3_coder_xml_calls_with_types() {
        let mut p = OutputParser::new(ToolFormat::XmlFunctions, &tools(), false);
        run(&mut p, &["<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/a.tsx\n</parameter>\n<parameter=content>\n<div></div>\n</parameter>\n<parameter=line>\n3\n</parameter>\n</function>\n</tool_call>"]);
        let (_, calls) = p.finish();
        let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args, json!({"path":"src/a.tsx","content":"<div></div>","line":3}));
    }

    #[test]
    fn xml_call_without_tool_call_tag_still_parses() {
        let mut p = OutputParser::new(ToolFormat::XmlFunctions, &tools(), false);
        let pieces = run(&mut p, &["Sure.\n\n<funct", "ion=write_file>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>"]);
        assert_eq!(pieces, vec![Piece::Content("Sure.\n\n".into())]);
        let (_, calls) = p.finish();
        assert_eq!(calls, vec![ParsedCall { name: "write_file".into(), arguments: r#"{"path":"a"}"#.into() }]);
    }

    #[test]
    fn text_without_builds_balanced_rule() {
        let rule = text_without("x", "</p>");
        assert_eq!(rule, r#"x ::= ([^<] | "<" ([^/] | "/" ([^p] | "p" ([^>]))))*"#);
        assert_eq!(rule.matches('(').count(), rule.matches(')').count());
    }

    #[test]
    fn hermes_grammar_keeps_name_first_and_property_order() {
        let g = grammar(ToolFormat::HermesJson, &tools()).unwrap();
        let name = g.find("\\\"name\\\"").unwrap();
        let args = g.find("\\\"arguments\\\"").unwrap();
        assert!(name < args);
        // Rules are built inside out: `path` leads and is followed by the `content` rule.
        assert!(g.contains(r#"s4 ::= ("\"path\"" ws ":" ws jstring ws s3) | s2"#), "{g}");
        assert!(g.contains(r#"s3 ::= ("," ws "\"content\"" ws ":" ws jstring ws s1) | s1"#), "{g}");
    }

    #[test]
    fn without_tools_the_trigger_is_plain_text() {
        let mut p = OutputParser::new(ToolFormat::HermesJson, &[], false);
        let pieces = run(&mut p, &["say <tool_call> literally"]);
        let (rest, calls) = p.finish();
        let all: String = pieces.into_iter().chain(rest).map(|p| match p { Piece::Content(s) | Piece::Reasoning(s) => s }).collect();
        assert_eq!(all, "say <tool_call> literally");
        assert!(calls.is_empty());
    }

    #[test]
    fn xml_grammar_lists_functions_and_params() {
        let g = grammar(ToolFormat::XmlFunctions, &tools()).unwrap();
        assert!(g.contains("\"<function=write_file\""));
        assert!(g.contains(r#"fn0 ::= "<function=write_file" ">" tc-ws fp0-0? fp0-1? fp0-2? "</function>""#), "{g}");
        let required = vec![json!({"type":"function","function":{"name":"set_chat_summary","parameters":{"type":"object","properties":{"summary":{"type":"string"}},"required":["summary"]}}})];
        assert!(grammar(ToolFormat::XmlFunctions, &required).unwrap().contains(r#"">" tc-ws fp0-0 "</function>"#));
    }
}
