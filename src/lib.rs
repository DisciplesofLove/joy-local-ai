//! Joy Engine: Joy Create's own local model runtime. llama.cpp (Vulkan on AMD,
//! CPU elsewhere) behind an OpenAI-compatible API with native tool calling
//! enforced by grammar, so small local models still produce valid tool calls.

pub mod a2a;
pub mod agent;
pub mod control;
pub mod engine;
pub mod hub;
pub mod mcp;
pub mod mcp_server;
pub mod ollama;
pub mod openai;
pub mod outside;
pub mod prompt;
pub mod registry;
pub mod server;
pub mod tools;

pub const DEFAULT_PORT: u16 = 33090;
