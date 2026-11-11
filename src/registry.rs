//! Finds models on disk: GGUF files in Joy's own models folder and any extra
//! folders, plus every model already pulled into Ollama (its blobs are plain
//! GGUF files, so nothing has to be downloaded twice).

use serde_json::Value;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub struct ModelEntry {
    /// The id clients send, such as `qwen3-coder:30b` or `my-model`.
    pub name: String,
    pub path: PathBuf,
    /// A LoRA adapter applied on load (from an Ollama `ADAPTER` line or a
    /// `<model>.lora.gguf` file beside a GGUF).
    pub adapter: Option<PathBuf>,
    pub size: u64,
    pub source: &'static str,
    /// Unix seconds.
    pub modified: u64,
    /// Ollama's sha256 digest of the weights.
    pub digest: Option<String>,
}

pub fn joy_models_dir() -> Option<PathBuf> {
    dirs::data_dir().map(|d| d.join("joycreate-rust").join("models"))
}

fn ollama_dir() -> Option<PathBuf> {
    match std::env::var_os("OLLAMA_MODELS") {
        Some(dir) => Some(PathBuf::from(dir)),
        None => dirs::home_dir().map(|h| h.join(".ollama").join("models")),
    }
}

/// Every model this engine can serve, Joy's own files first.
pub fn discover(extra_dirs: &[PathBuf]) -> Vec<ModelEntry> {
    let mut out = Vec::new();
    let mut dirs: Vec<PathBuf> = joy_models_dir().into_iter().collect();
    dirs.extend(extra_dirs.iter().cloned());
    for dir in dirs {
        scan_gguf_dir(&dir, &mut out, 0);
    }
    if let Some(dir) = ollama_dir() {
        scan_ollama(&dir, &mut out);
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|m| seen.insert(m.name.clone()));
    out
}

pub fn find(name: &str, extra_dirs: &[PathBuf]) -> Option<ModelEntry> {
    let all = discover(extra_dirs);
    let wanted = name.trim();
    all.iter()
        .find(|m| m.name == wanted)
        .or_else(|| {
            // `qwen3-coder` means `qwen3-coder:latest`, as in Ollama.
            let with_latest = format!("{wanted}:latest");
            all.iter().find(|m| m.name == with_latest)
        })
        .or_else(|| all.iter().find(|m| m.name.eq_ignore_ascii_case(wanted)))
        .cloned()
}

fn scan_gguf_dir(dir: &Path, out: &mut Vec<ModelEntry>, depth: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            if depth < 3 {
                scan_gguf_dir(&path, out, depth + 1);
            }
            continue;
        }
        let file = entry.file_name().to_string_lossy().to_lowercase();
        if !file.ends_with(".gguf") || file.contains("mmproj") || file.ends_with(".lora.gguf") {
            continue;
        }
        // Split models load from their first shard.
        if let Some(i) = file.find("-of-") {
            if !file[..i].ends_with("-00001") {
                continue;
            }
        }
        let stem = path.file_stem().unwrap_or_default().to_string_lossy().to_string();
        let name = match stem.find("-00001-of-") {
            Some(i) => stem[..i].to_string(),
            None => stem.clone(),
        };
        let adapter = path.with_file_name(format!("{stem}.lora.gguf"));
        out.push(ModelEntry {
            name,
            size: entry.metadata().map(|m| m.len()).unwrap_or(0),
            adapter: adapter.exists().then_some(adapter),
            modified: modified(&path),
            path,
            source: "gguf",
            digest: None,
        });
    }
}

/// Ollama keeps `manifests/<host>/<namespace>/<model>/<tag>` JSON files that
/// point at `blobs/sha256-<digest>`.
fn scan_ollama(root: &Path, out: &mut Vec<ModelEntry>) {
    let manifests = root.join("manifests");
    let blobs = root.join("blobs");
    let Ok(hosts) = std::fs::read_dir(&manifests) else { return };
    let mut found = Vec::new();
    for host in hosts.flatten() {
        let host_name = host.file_name().to_string_lossy().to_string();
        for ns in read_dirs(&host.path()) {
            let ns_name = ns.file_name().unwrap_or_default().to_string_lossy().to_string();
            for model in read_dirs(&ns) {
                let model_name = model.file_name().unwrap_or_default().to_string_lossy().to_string();
                let Ok(tags) = std::fs::read_dir(&model) else { continue };
                for tag in tags.flatten().filter(|t| t.path().is_file()) {
                    let tag_name = tag.file_name().to_string_lossy().to_string();
                    let prefix = match (host_name.as_str(), ns_name.as_str()) {
                        ("registry.ollama.ai", "library") => String::new(),
                        ("registry.ollama.ai", ns) => format!("{ns}/"),
                        (host, ns) => format!("{host}/{ns}/"),
                    };
                    let name = format!("{prefix}{model_name}:{tag_name}");
                    if let Some(entry) = ollama_entry(&tag.path(), &blobs, name) {
                        found.push(entry);
                    }
                }
            }
        }
    }
    found.sort_by(|a: &ModelEntry, b| a.name.cmp(&b.name));
    out.extend(found);
}

fn read_dirs(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect()
}

fn ollama_entry(manifest: &Path, blobs: &Path, name: String) -> Option<ModelEntry> {
    let text = std::fs::read_to_string(manifest).ok()?;
    let value: Value = serde_json::from_str(&text).ok()?;
    let layers = value["layers"].as_array()?;
    let blob = |media: &str| {
        layers.iter().find(|l| l["mediaType"] == media).and_then(|l| {
            let digest = l["digest"].as_str()?.replace(':', "-");
            let path = blobs.join(digest);
            path.exists().then(|| (path, l["size"].as_u64().unwrap_or(0)))
        })
    };
    // Cloud models have no weights on disk.
    let (path, size) = blob("application/vnd.ollama.image.model")?;
    if !is_gguf(&path) {
        return None;
    }
    Some(ModelEntry {
        name,
        path,
        adapter: blob("application/vnd.ollama.image.adapter").map(|(p, _)| p),
        size,
        source: "ollama",
        modified: modified(manifest),
        digest: value["config"]["digest"].as_str().map(|d| d.trim_start_matches("sha256:").to_string()),
    })
}

fn modified(path: &Path) -> u64 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs())
}

fn is_gguf(path: &Path) -> bool {
    use std::io::Read;
    let mut magic = [0u8; 4];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut magic)).is_ok() && &magic == b"GGUF"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_ollama_manifests_and_skips_cloud_models() {
        let dir = std::env::temp_dir().join(format!("joy-engine-reg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lib = dir.join("manifests/registry.ollama.ai/library");
        std::fs::create_dir_all(lib.join("tiny")).unwrap();
        std::fs::create_dir_all(lib.join("cloudy")).unwrap();
        std::fs::create_dir_all(dir.join("blobs")).unwrap();
        std::fs::write(dir.join("blobs/sha256-abc"), b"GGUF....").unwrap();
        std::fs::write(
            lib.join("tiny/1b"),
            r#"{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:abc","size":8}]}"#,
        )
        .unwrap();
        std::fs::write(lib.join("cloudy/cloud"), r#"{"layers":[]}"#).unwrap();
        let mut out = Vec::new();
        scan_ollama(&dir, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].name, "tiny:1b");
        assert_eq!(out[0].source, "ollama");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
