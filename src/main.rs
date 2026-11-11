//! joy-engine serve [--host 127.0.0.1] [--port 33090] [--ctx 32768] [--gpu-layers 999] [--models DIR]...
//! joy-engine list
//! joy-engine devices
//! joy-engine mcp            (stdio MCP bridge to a running engine)

use anyhow::{bail, Result};
use joy_engine::engine::{Engine, EngineConfig};
use joy_engine::{registry, server, DEFAULT_PORT};

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let command = if args.first().is_some_and(|a| !a.starts_with("--")) { args.remove(0) } else { "serve".to_string() };
    let mut config = EngineConfig::from_env();
    let mut host = "127.0.0.1".to_string();
    let mut port = std::env::var("JOY_ENGINE_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(DEFAULT_PORT);
    let mut iter = args.into_iter();
    while let Some(flag) = iter.next() {
        let mut value = || iter.next().ok_or_else(|| anyhow::anyhow!("{flag} needs a value"));
        match flag.as_str() {
            "--host" => host = value()?,
            "--port" => port = value()?.parse()?,
            "--ctx" => config.ctx_size = value()?.parse()?,
            "--gpu-layers" => config.gpu_layers = value()?.parse()?,
            "--keep-alive" => config.keep_alive = std::time::Duration::from_secs(value()?.parse()?),
            "--models" => config.extra_dirs.push(value()?.into()),
            other => bail!("Unknown option {other}"),
        }
    }
    match command.as_str() {
        "list" => {
            for m in registry::discover(&config.extra_dirs) {
                println!("{:<48} {:>8} MB  {:<6} {}", m.name, m.size / 1_048_576, m.source, m.path.display());
            }
            Ok(())
        }
        // stdio MCP for clients that only start programs: forwards to the running engine.
        "mcp" => {
            let runtime = tokio::runtime::Runtime::new()?;
            runtime.block_on(async move {
                use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
                let url = format!("http://{host}:{port}/mcp");
                let client = reqwest::Client::new();
                let mut lines = tokio::io::BufReader::new(tokio::io::stdin()).lines();
                let mut stdout = tokio::io::stdout();
                while let Some(line) = lines.next_line().await? {
                    if line.trim().is_empty() {
                        continue;
                    }
                    let reply = match client.post(&url).header("content-type", "application/json").body(line.clone()).send().await {
                        Ok(r) if r.status() == reqwest::StatusCode::ACCEPTED => continue,
                        Ok(r) => r.text().await.unwrap_or_default(),
                        Err(e) => {
                            let id = serde_json::from_str::<serde_json::Value>(&line).ok().map(|v| v["id"].clone()).unwrap_or_default();
                            serde_json::json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32000, "message": format!("Joy Engine is not running at {url}: {e}") } }).to_string()
                        }
                    };
                    stdout.write_all(format!("{}\n", reply.trim()).as_bytes()).await?;
                    stdout.flush().await?;
                }
                Ok(())
            })
        }
        "devices" => {
            let _backend = llama_cpp_2::llama_backend::LlamaBackend::init()?;
            for d in llama_cpp_2::list_llama_ggml_backend_devices() {
                println!("{} {} [{}] {} MB free of {} MB", d.index, d.description, d.backend, d.memory_free / 1_048_576, d.memory_total / 1_048_576);
            }
            Ok(())
        }
        "serve" => {
            let engine = Engine::start(config)?;
            let runtime = tokio::runtime::Runtime::new()?;
            runtime.block_on(async move {
                let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await?;
                eprintln!("joy-engine listening on http://{host}:{port}/v1");
                axum::serve(listener, server::router(engine)).await?;
                Ok(())
            })
        }
        other => bail!("Unknown command {other}. Use serve, list or devices."),
    }
}
