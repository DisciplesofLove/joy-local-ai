//! Joy Engine: Joy Create's own local model runtime. llama.cpp (Vulkan on AMD,
//! CPU elsewhere) behind an OpenAI-compatible API with native tool calling
//! enforced by grammar, so small local models still produce valid tool calls.

pub mod engine;
pub mod hub;
pub mod ollama;
pub mod openai;
pub mod prompt;
pub mod registry;
pub mod server;
pub mod tools;

pub const DEFAULT_PORT: u16 = 33090;
