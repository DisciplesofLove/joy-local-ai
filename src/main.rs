//! joy-engine serve [--host 127.0.0.1] [--port 33090] [--ctx 32768] [--gpu-layers 999] [--models DIR]...
//! joy-engine list
//! joy-engine model          (the model used when a request names none, and why)
//! joy-engine use NAME       (always use NAME when a request names none; "" to stop)
//! joy-engine bench [--model NAME] [--tokens 64]   (speed test)
//! joy-engine devices
//! joy-engine mcp            (stdio MCP bridge to a running engine)

use anyhow::{bail, Result};
use joy_engine::engine::{Engine, EngineConfig};
use joy_engine::{registry, server, DEFAULT_PORT, OLLAMA_PORT};

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let command = if args.first().is_some_and(|a| !a.starts_with("--")) { args.remove(0) } else { "serve".to_string() };
    let mut config = EngineConfig::from_env();
    let mut host = "127.0.0.1".to_string();
    let mut port = std::env::var("JOY_ENGINE_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(DEFAULT_PORT);
    let mut iter = args.into_iter();
    let mut positional: Vec<String> = Vec::new();
    let mut bench_model = String::new();
    let mut bench_tokens = 64usize;
    while let Some(flag) = iter.next() {
        let mut value = || iter.next().ok_or_else(|| anyhow::anyhow!("{flag} needs a value"));
        match flag.as_str() {
            "--host" => host = value()?,
            "--port" => port = value()?.parse()?,
            "--ctx" => config.ctx_size = value()?.parse()?,
            "--gpu-layers" => config.gpu_layers = value()?.parse()?,
            "--keep-alive" => config.keep_alive = std::time::Duration::from_secs(value()?.parse()?),
            "--models" => config.extra_dirs.push(value()?.into()),
            "--model" => bench_model = value()?,
            "--tokens" => bench_tokens = value()?.parse()?,
            other if !other.starts_with("--") => positional.push(other.to_string()),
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
        "model" => {
            let engine = Engine::start(config)?;
            match engine.default_model() {
                Some((m, why)) => println!("{} ({} MB, {why}) {}", m.name, m.size / 1_048_576, m.path.display()),
                None => println!("No model is installed."),
            }
            println!("Fits: models up to {} MB (half the memory)", engine.memory_budget() / 1_048_576);
            Ok(())
        }
        "use" => {
            let name = positional.first().cloned().unwrap_or_default();
            if !name.is_empty() && registry::find(&name, &config.extra_dirs).is_none() {
                bail!("Model \"{name}\" isn't installed. See joy-engine list.");
            }
            registry::set_pinned_default(&name)?;
            println!("{}", if name.is_empty() { "No model pinned: the biggest that fits is used.".to_string() } else { format!("{name} is used when a request names no model.") });
            Ok(())
        }
        "bench" => {
            let engine = Engine::start(config)?;
            let model = if bench_model.is_empty() { engine.default_model().map(|(m, _)| m.name).ok_or_else(|| anyhow::anyhow!("No model is installed."))? } else { bench_model };
            let runtime = tokio::runtime::Runtime::new()?;
            runtime.block_on(async move {
                eprintln!("joy-engine: speed test of {model} (reads about 400 tokens, writes {bench_tokens})");
                match joy_engine::control::run_bench(&engine, &model, bench_tokens).await {
                    Ok(r) => {
                        println!("{model}: loads in {:.1} s, reads {} tokens/s, writes {} tokens/s{}", r["load_ms"].as_f64().unwrap_or(0.0) / 1000.0, r["read_per_sec"], r["write_per_sec"], if r["gpu"] == true { " (graphics card)" } else { " (processor)" });
                        Ok(())
                    }
                    Err(_) => bail!("The speed test failed. Run with JOY_ENGINE_DEBUG=1 to see why."),
                }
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
                eprintln!("joy-engine listening on http://{host}:{port}/v1 (studio at http://{host}:{port}/)");
                // Stand in for Ollama on its own port when nothing else holds it.
                // JOY_ENGINE_OLLAMA_PORT=0 turns this off; another number moves it.
                let ollama_port = std::env::var("JOY_ENGINE_OLLAMA_PORT").ok().and_then(|p| p.trim().parse::<u16>().ok()).unwrap_or(OLLAMA_PORT);
                if ollama_port != 0 && ollama_port != port {
                    match tokio::net::TcpListener::bind((host.as_str(), ollama_port)).await {
                        Ok(second) => {
                            eprintln!("joy-engine also answering as Ollama on http://{host}:{ollama_port}");
                            let router = server::router(engine.clone());
                            tokio::spawn(async move {
                                let _ = axum::serve(second, router).await;
                            });
                        }
                        Err(_) => eprintln!("joy-engine: port {ollama_port} is taken (Ollama is running?), so only port {port} is used"),
                    }
                }
                axum::serve(listener, server::router(engine)).await?;
                Ok(())
            })
        }
        other => bail!("Unknown command {other}. Use serve, list, model, use, bench, devices or mcp."),
    }
}
