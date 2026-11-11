//! Getting models: search Hugging Face, list a repo's GGUF files, and pull
//! from Hugging Face (`hf.co/owner/repo:Q4_K_M`) or the Ollama library
//! (`llama3.2:3b`), with resumable downloads, progress and sha256 checks.
//! Also deleting pulled models and managing presets.

use crate::registry::{self, sidecar_path, ModelEntry, Preset, Sidecar};
use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

const HF: &str = "https://huggingface.co";
const OLLAMA_REGISTRY: &str = "https://registry.ollama.ai";
const USER_AGENT: &str = concat!("joy-engine/", env!("CARGO_PKG_VERSION"));

fn http() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .connect_timeout(Duration::from_secs(20))
            .build()
            .unwrap_or_default()
    })
}

fn hf_request(url: &str) -> reqwest::RequestBuilder {
    let mut request = http().get(url);
    // Gated repos need a token; HF_TOKEN is Hugging Face's own convention.
    if let Ok(token) = std::env::var("HF_TOKEN") {
        request = request.bearer_auth(token);
    }
    request
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct PullStatus {
    pub name: String,
    pub status: String,
    pub completed: u64,
    pub total: u64,
    pub done: bool,
    pub error: Option<String>,
}

/// Pulls in progress and recently finished, for the Engine page.
pub fn pulls() -> &'static Mutex<HashMap<String, PullStatus>> {
    static PULLS: OnceLock<Mutex<HashMap<String, PullStatus>>> = OnceLock::new();
    PULLS.get_or_init(Default::default)
}

fn report(status: &PullStatus) {
    pulls().lock().unwrap_or_else(|e| e.into_inner()).insert(status.name.clone(), status.clone());
}

// ---------- Hugging Face ----------

pub async fn search(query: &str, limit: usize) -> Result<Vec<Value>> {
    let url = format!("{HF}/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit={limit}", urlencode(query));
    let list: Vec<Value> = hf_request(&url).send().await?.error_for_status()?.json().await?;
    Ok(list
        .into_iter()
        .map(|m| json!({ "id": m["id"], "downloads": m["downloads"], "likes": m["likes"], "updated": m["lastModified"], "pull": format!("hf.co/{}", m["id"].as_str().unwrap_or_default()) }))
        .collect())
}

fn urlencode(text: &str) -> String {
    text.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

#[derive(Debug, Clone, Serialize)]
pub struct HfModelFile {
    /// Quantization such as `Q4_K_M`, or the file name when there is none.
    pub quant: String,
    /// Every shard, first one first.
    pub files: Vec<String>,
    pub size: u64,
}

pub fn quant_of(file: &str) -> Option<String> {
    let re = regex::Regex::new(r"(?i)(IQ\d_[A-Z]+|Q\d_K_[SMLX]L?|Q\d_K|Q\d_[01]|BF16|F16|F32|MXFP4|TQ\d_0)").ok()?;
    re.captures_iter(file).last().map(|c| c[1].to_uppercase())
}

pub async fn repo_files(repo: &str) -> Result<Vec<HfModelFile>> {
    let url = format!("{HF}/api/models/{repo}/tree/main?recursive=true");
    let response = hf_request(&url).send().await?;
    if response.status() == reqwest::StatusCode::UNAUTHORIZED || response.status() == reqwest::StatusCode::FORBIDDEN {
        bail!("{repo} is gated or private. Accept its terms on huggingface.co and set HF_TOKEN.");
    }
    if response.status() == reqwest::StatusCode::NOT_FOUND {
        bail!("Hugging Face has no repository named {repo}.");
    }
    let tree: Vec<Value> = response.error_for_status()?.json().await?;
    let mut groups: Vec<HfModelFile> = Vec::new();
    for item in &tree {
        let Some(path) = item["path"].as_str() else { continue };
        let lower = path.to_lowercase();
        if item["type"] != "file" || !lower.ends_with(".gguf") || lower.contains("mmproj") {
            continue;
        }
        let size = item["lfs"]["size"].as_u64().or(item["size"].as_u64()).unwrap_or(0);
        let base = regex::Regex::new(r"-\d{5}-of-\d{5}\.gguf$").ok().map(|r| r.replace(path, "").to_string()).unwrap_or(path.to_string());
        let quant = quant_of(path).unwrap_or_else(|| base.trim_end_matches(".gguf").to_string());
        match groups.iter_mut().find(|g| g.files.first().is_some_and(|f| f.starts_with(&base)) && g.quant == quant) {
            Some(g) => {
                g.files.push(path.to_string());
                g.files.sort();
                g.size += size;
            }
            None => groups.push(HfModelFile { quant, files: vec![path.to_string()], size }),
        }
    }
    groups.sort_by_key(|g| g.size);
    Ok(groups)
}

/// Q4_K_M is the usual best trade-off, as Ollama picks by default.
fn pick<'a>(groups: &'a [HfModelFile], wanted: Option<&str>) -> Option<&'a HfModelFile> {
    if let Some(w) = wanted {
        return groups.iter().find(|g| g.quant.eq_ignore_ascii_case(w) || g.files[0].eq_ignore_ascii_case(w));
    }
    for q in ["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q4_0", "Q8_0", "Q6_K"] {
        if let Some(g) = groups.iter().find(|g| g.quant == q) {
            return Some(g);
        }
    }
    groups.first()
}

// ---------- Pulling ----------

pub enum Source {
    /// `hf.co/owner/repo[:quant]`
    Hf { repo: String, quant: Option<String> },
    /// `[namespace/]model[:tag]` from the Ollama library.
    Library { namespace: String, model: String, tag: String },
}

pub fn parse_name(name: &str) -> Result<Source> {
    let name = name.trim();
    for prefix in ["hf.co/", "huggingface.co/", "https://huggingface.co/"] {
        if let Some(rest) = name.strip_prefix(prefix) {
            let (repo, quant) = match rest.split_once(':') {
                Some((r, q)) if !q.is_empty() && q != "latest" => (r, Some(q.to_string())),
                Some((r, _)) => (r, None),
                None => (rest, None),
            };
            if repo.split('/').count() != 2 {
                bail!("Use hf.co/owner/repo, optionally followed by :QUANT.");
            }
            return Ok(Source::Hf { repo: repo.to_string(), quant });
        }
    }
    let (path, tag) = name.split_once(':').unwrap_or((name, "latest"));
    let (namespace, model) = path.split_once('/').unwrap_or(("library", path));
    let ok = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
    if !ok(namespace) || !ok(model) || !ok(tag) {
        bail!("\"{name}\" isn't a model name.");
    }
    Ok(Source::Library { namespace: namespace.into(), model: model.into(), tag: tag.into() })
}

/// The name a pulled model is listed under.
pub fn canonical_name(source: &Source, quant: &str) -> String {
    match source {
        Source::Hf { repo, .. } => format!("hf.co/{repo}:{quant}"),
        Source::Library { namespace, model, tag } if namespace == "library" => format!("{model}:{tag}"),
        Source::Library { namespace, model, tag } => format!("{namespace}/{model}:{tag}"),
    }
}

/// Downloads a model, calling `progress` as it goes. Already present: no download.
pub async fn pull(name: &str, extra_dirs: &[PathBuf], progress: &(dyn Fn(PullStatus) + Send + Sync)) -> Result<String> {
    let dir = registry::joy_models_dir().ok_or_else(|| anyhow!("No folder for models."))?;
    let source = parse_name(name)?;
    let mut status = PullStatus { name: name.to_string(), status: "pulling manifest".into(), ..Default::default() };
    let emit = |s: &PullStatus| {
        report(s);
        progress(s.clone());
    };
    emit(&status);
    let result = async {
        match &source {
            Source::Hf { repo, quant } => {
                let groups = repo_files(repo).await?;
                let chosen = pick(&groups, quant.as_deref()).ok_or_else(|| match quant {
                    Some(q) => anyhow!("{repo} has no {q} file. It has: {}", groups.iter().map(|g| g.quant.as_str()).collect::<Vec<_>>().join(", ")),
                    None => anyhow!("{repo} has no GGUF files."),
                })?;
                let final_name = canonical_name(&source, &chosen.quant);
                if let Some(existing) = registry::find(&final_name, extra_dirs) {
                    return Ok(existing.name);
                }
                let target_dir = dir.join("hf").join(repo.replace('/', std::path::MAIN_SEPARATOR_STR));
                status.total = chosen.size;
                for file in &chosen.files {
                    let url = format!("{HF}/{repo}/resolve/main/{file}");
                    let dest = target_dir.join(Path::new(file).file_name().unwrap_or_default());
                    status.status = format!("pulling {file}");
                    download(&url, &dest, None, &mut status, &emit, true).await?;
                }
                let first = target_dir.join(Path::new(&chosen.files[0]).file_name().unwrap_or_default());
                write_sidecar(&first, &Sidecar { name: final_name.clone(), source: format!("hf.co/{repo}"), ..Default::default() })?;
                Ok(final_name)
            }
            Source::Library { namespace, model, tag } => {
                let final_name = canonical_name(&source, tag);
                if let Some(existing) = registry::find(&final_name, extra_dirs) {
                    return Ok(existing.name);
                }
                let base = format!("{OLLAMA_REGISTRY}/v2/{namespace}/{model}");
                let response = http()
                    .get(format!("{base}/manifests/{tag}"))
                    .header("Accept", "application/vnd.docker.distribution.manifest.v2+json")
                    .send()
                    .await?;
                if response.status() == reqwest::StatusCode::NOT_FOUND {
                    bail!("The Ollama library has no model named {final_name}.");
                }
                let manifest: Value = response.error_for_status()?.json().await?;
                let layers = manifest["layers"].as_array().cloned().unwrap_or_default();
                let layer = |media: &str| layers.iter().find(|l| l["mediaType"] == media).cloned();
                let weights = layer("application/vnd.ollama.image.model").ok_or_else(|| anyhow!("{final_name} has no weights to download (it may be a cloud model)."))?;
                let digest = weights["digest"].as_str().unwrap_or_default().to_string();
                let target_dir = dir.join("library").join(namespace).join(model);
                let dest = target_dir.join(format!("{tag}.gguf"));
                status.total = weights["size"].as_u64().unwrap_or(0);
                let hex = digest.trim_start_matches("sha256:");
                status.status = format!("pulling {}", &hex[..hex.len().min(12)]);
                download(&format!("{base}/blobs/{digest}"), &dest, Some(digest.trim_start_matches("sha256:")), &mut status, &emit, false).await?;
                // The Modelfile's SYSTEM and PARAMETER lines become the model's defaults.
                let system = small_blob(&base, layer("application/vnd.ollama.image.system")).await.filter(|s| !s.trim().is_empty());
                let options = small_blob(&base, layer("application/vnd.ollama.image.params")).await.and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
                let adapter = match layer("application/vnd.ollama.image.adapter") {
                    Some(l) => {
                        let d = l["digest"].as_str().unwrap_or_default().to_string();
                        let path = target_dir.join(format!("{tag}.adapter.gguf"));
                        status.status = "pulling adapter".into();
                        download(&format!("{base}/blobs/{d}"), &path, Some(d.trim_start_matches("sha256:")), &mut status, &emit, false).await?;
                        Some(path)
                    }
                    None => None,
                };
                write_sidecar(
                    &dest,
                    &Sidecar {
                        name: final_name.clone(),
                        source: format!("ollama.com/{namespace}/{model}:{tag}"),
                        digest: Some(digest.trim_start_matches("sha256:").to_string()),
                        preset: Preset { system, options, adapter, ..Default::default() },
                    },
                )?;
                Ok(final_name)
            }
        }
    }
    .await;
    match &result {
        Ok(_) => {
            status.status = "success".into();
            status.done = true;
            status.completed = status.total;
        }
        Err(error) => {
            status.status = "error".into();
            status.done = true;
            status.error = Some(format!("{error:#}"));
        }
    }
    emit(&status);
    result
}

async fn small_blob(base: &str, layer: Option<Value>) -> Option<String> {
    let digest = layer?["digest"].as_str()?.to_string();
    http().get(format!("{base}/blobs/{digest}")).send().await.ok()?.text().await.ok()
}

fn write_sidecar(model: &Path, sidecar: &Sidecar) -> Result<()> {
    std::fs::write(sidecar_path(model), serde_json::to_string_pretty(sidecar)?)?;
    Ok(())
}

/// Resumable download into `<dest>.partial`, renamed when complete.
async fn download(url: &str, dest: &Path, sha256: Option<&str>, status: &mut PullStatus, emit: &(dyn Fn(&PullStatus) + Send + Sync), hf: bool) -> Result<()> {
    if dest.exists() {
        status.completed += std::fs::metadata(dest)?.len();
        emit(status);
        return Ok(());
    }
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    }
    let partial = dest.with_extension(format!("{}.partial", dest.extension().and_then(|e| e.to_str()).unwrap_or("bin")));
    let mut have = std::fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
    let mut request = if hf { hf_request(url) } else { http().get(url) };
    if have > 0 {
        request = request.header("Range", format!("bytes={have}-"));
    }
    let response = request.send().await?;
    if response.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        // The partial file is already complete.
    } else {
        let response = response.error_for_status()?;
        let resumed = response.status() == reqwest::StatusCode::PARTIAL_CONTENT;
        if !resumed {
            have = 0;
        }
        let mut file = std::fs::OpenOptions::new().create(true).write(true).append(resumed).truncate(!resumed).open(&partial)?;
        let base = status.completed;
        let mut stream = response.bytes_stream();
        let mut last = std::time::Instant::now();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("download interrupted; pull again to resume")?;
            file.write_all(&chunk)?;
            have += chunk.len() as u64;
            if last.elapsed() > Duration::from_millis(250) {
                status.completed = base + have;
                emit(status);
                last = std::time::Instant::now();
            }
        }
        file.flush()?;
        status.completed = base + have;
        emit(status);
    }
    if let Some(expected) = sha256 {
        status.status = "verifying sha256 digest".into();
        emit(status);
        let path = partial.clone();
        let actual = tokio::task::spawn_blocking(move || -> Result<String> {
            let mut file = std::fs::File::open(&path)?;
            let mut hasher = Sha256::new();
            std::io::copy(&mut file, &mut hasher)?;
            Ok(format!("{:x}", hasher.finalize()))
        })
        .await??;
        if actual != expected {
            let _ = std::fs::remove_file(&partial);
            bail!("The download was corrupted (digest mismatch). Pull again.");
        }
    }
    std::fs::rename(&partial, dest)?;
    Ok(())
}

// ---------- Deleting, presets ----------

pub fn delete(entry: &ModelEntry) -> Result<()> {
    match entry.source {
        "preset" => {
            let mut presets = registry::load_presets();
            presets.remove(&entry.name);
            registry::save_presets(&presets)?;
            Ok(())
        }
        "joy" | "gguf" => {
            let file = entry.path.file_name().unwrap_or_default().to_string_lossy().to_string();
            let dir = entry.path.parent().unwrap_or(Path::new("."));
            // All shards of a split model.
            let prefix = file.find("-00001-of-").map(|i| file[..i].to_string());
            for e in std::fs::read_dir(dir)?.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                let shard = prefix.as_ref().is_some_and(|p| n.starts_with(p.as_str()) && n.contains("-of-"));
                if n == file || shard || n == format!("{file}.joy.json") {
                    std::fs::remove_file(e.path())?;
                }
            }
            let _ = std::fs::remove_file(sidecar_path(&entry.path));
            Ok(())
        }
        _ => bail!("{} belongs to Ollama; remove it with `ollama rm {}`.", entry.name, entry.name),
    }
}

/// Creates or replaces a preset: `from` plus a system prompt, options or adapter.
pub fn create_preset(name: &str, preset: Preset, extra_dirs: &[PathBuf]) -> Result<()> {
    let name = name.trim();
    if name.is_empty() || name.contains(['\\', '"']) {
        bail!("Give the preset a name.");
    }
    if registry::find(&preset.from, extra_dirs).is_none() {
        bail!("There is no model named {} to base the preset on.", preset.from);
    }
    let mut presets = registry::load_presets();
    presets.insert(name.to_string(), preset);
    registry::save_presets(&presets)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert!(matches!(parse_name("hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q8_0").unwrap(), Source::Hf { quant: Some(q), .. } if q == "Q8_0"));
        assert!(matches!(parse_name("llama3.2").unwrap(), Source::Library { namespace, tag, .. } if namespace == "library" && tag == "latest"));
        assert!(matches!(parse_name("someone/model:7b").unwrap(), Source::Library { namespace, .. } if namespace == "someone"));
        assert!(parse_name("bad name!").is_err());
        assert_eq!(canonical_name(&parse_name("llama3.2:3b").unwrap(), "3b"), "llama3.2:3b");
    }

    #[test]
    fn quants_and_picking() {
        assert_eq!(quant_of("qwen2.5-0.5b-instruct-q4_k_m.gguf").as_deref(), Some("Q4_K_M"));
        assert_eq!(quant_of("Model-IQ4_XS.gguf").as_deref(), Some("IQ4_XS"));
        assert_eq!(quant_of("model-f16-00001-of-00002.gguf").as_deref(), Some("F16"));
        let groups = vec![
            HfModelFile { quant: "Q8_0".into(), files: vec!["a-q8_0.gguf".into()], size: 2 },
            HfModelFile { quant: "Q4_K_M".into(), files: vec!["a-q4_k_m.gguf".into()], size: 1 },
        ];
        assert_eq!(pick(&groups, None).unwrap().quant, "Q4_K_M");
        assert_eq!(pick(&groups, Some("q8_0")).unwrap().quant, "Q8_0");
    }
}
