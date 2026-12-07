//! Finds models on disk: GGUF files in Joy's models folder (including ones the
//! engine pulled), any extra folders, every model already pulled into Ollama
//! (its blobs are plain GGUF files, so nothing is downloaded twice), and
//! presets: named variants of a model with their own system prompt, settings
//! or LoRA adapter, like Ollama's Modelfiles.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Defaults a preset (or an Ollama model's own Modelfile) lays over a model.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Preset {
    /// The model this preset is based on (for presets the user created).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub from: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    /// Ollama-style options: temperature, top_p, top_k, num_predict, stop...
    #[serde(skip_serializing_if = "Map::is_empty")]
    pub options: Map<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelEntry {
    /// The id clients send, such as `qwen3-coder:30b` or `my-model`.
    pub name: String,
    pub path: PathBuf,
    /// A LoRA adapter applied on load (an Ollama `ADAPTER` layer, a
    /// `<model>.lora.gguf` file beside a GGUF, or a preset's adapter).
    pub adapter: Option<PathBuf>,
    pub size: u64,
    /// `joy` (pulled by the engine), `gguf` (a file you added), `ollama`, or `preset`.
    pub source: &'static str,
    /// Unix seconds.
    pub modified: u64,
    /// sha256 of the weights, where known.
    pub digest: Option<String>,
    pub preset: Option<Preset>,
}

impl ModelEntry {
    /// What a loaded copy is keyed by: presets of one model share its weights.
    pub fn key(&self) -> String {
        format!("{}|{}", self.path.display(), self.adapter.as_ref().map(|a| a.display().to_string()).unwrap_or_default())
    }
}

/// Sidecar written next to each model the engine downloads.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Sidecar {
    pub name: String,
    pub source: String,
    pub digest: Option<String>,
    #[serde(flatten)]
    pub preset: Preset,
}

pub fn sidecar_path(model: &Path) -> PathBuf {
    let mut name = model.file_name().unwrap_or_default().to_os_string();
    name.push(".joy.json");
    model.with_file_name(name)
}

fn legacy_models_dir() -> Option<PathBuf> {
    dirs::data_dir().map(|d| d.join("joycreate-rust").join("models"))
}

/// Where pulled models go: `JOY_ENGINE_MODELS_DIR`, else `D:\JoyModels` when
/// there is a D: drive, else the app's data folder.
pub fn joy_models_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("JOY_ENGINE_MODELS_DIR") {
        return Some(PathBuf::from(dir));
    }
    if cfg!(windows) && Path::new("D:\\").exists() {
        return Some(PathBuf::from("D:\\JoyModels"));
    }
    legacy_models_dir()
}

/// The pinned default model's name lives in `<models dir>/.default`, as on
/// Sovereign OS's engine (`joy-engine use NAME`).
pub fn default_file() -> Option<PathBuf> {
    joy_models_dir().map(|d| d.join(".default"))
}

pub fn pinned_default() -> Option<String> {
    let text = std::fs::read_to_string(default_file()?).ok()?;
    Some(text.trim().to_string()).filter(|t| !t.is_empty())
}

/// Pins (or with "" unpins) the model used when a request names none.
pub fn set_pinned_default(name: &str) -> std::io::Result<()> {
    let Some(path) = default_file() else { return Ok(()) };
    if name.trim().is_empty() {
        return match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        };
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, name.trim())
}

/// Models that only make embeddings can't answer a chat.
pub fn looks_like_embedding(m: &ModelEntry) -> bool {
    let n = m.name.to_ascii_lowercase();
    n.contains("embed") || n.contains("bge-") || n.contains("minilm") || n.contains("rerank")
}

/// The model used when a request names none, and why: `$JOY_MODEL`, else the
/// pinned one, else the biggest chat model that fits in `budget` bytes (half
/// the memory), else the smallest. The same rule as Sovereign OS's engine.
pub fn pick_default(all: &[ModelEntry], budget: u64, pinned: Option<&str>) -> Option<(ModelEntry, &'static str)> {
    if let Some(wanted) = std::env::var("JOY_MODEL").ok().filter(|w| !w.trim().is_empty()) {
        if let Some(m) = lookup(all, &wanted) {
            return Some((m.clone(), "JOY_MODEL"));
        }
    }
    if let Some(m) = pinned.and_then(|p| lookup(all, p)) {
        return Some((m.clone(), "pinned"));
    }
    let chat: Vec<&ModelEntry> = all.iter().filter(|m| m.source != "preset" && !looks_like_embedding(m) && m.size > 0).collect();
    if let Some(m) = chat.iter().filter(|m| budget == 0 || m.size <= budget).max_by_key(|m| (m.size, std::cmp::Reverse(m.name.clone()))) {
        return Some(((*m).clone(), "biggest that fits"));
    }
    chat.iter().min_by_key(|m| m.size).map(|m| ((*m).clone(), "smallest (none fits)"))
}

pub fn presets_file() -> Option<PathBuf> {
    joy_models_dir().map(|d| d.join("presets.json"))
}

pub fn load_presets() -> BTreeMap<String, Preset> {
    presets_file()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

pub fn save_presets(presets: &BTreeMap<String, Preset>) -> std::io::Result<()> {
    let Some(path) = presets_file() else { return Ok(()) };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(presets).unwrap_or_default())
}

fn ollama_dir() -> Option<PathBuf> {
    match std::env::var_os("OLLAMA_MODELS") {
        Some(dir) => Some(PathBuf::from(dir)),
        None => dirs::home_dir().map(|h| h.join(".ollama").join("models")),
    }
}

/// Every model this engine can serve: Joy's own files first, then Ollama's,
/// then presets.
pub fn discover(extra_dirs: &[PathBuf]) -> Vec<ModelEntry> {
    let mut out = Vec::new();
    let mut dirs: Vec<PathBuf> = joy_models_dir().into_iter().collect();
    if let Some(legacy) = legacy_models_dir().filter(|l| !dirs.contains(l)) {
        dirs.push(legacy);
    }
    dirs.extend(extra_dirs.iter().cloned());
    for dir in dirs {
        scan_gguf_dir(&dir, &mut out, 0);
    }
    if let Some(dir) = ollama_dir() {
        scan_ollama(&dir, &mut out);
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|m| seen.insert(m.name.clone()));
    for (name, preset) in load_presets() {
        if seen.contains(&name) {
            continue;
        }
        if let Some(base) = lookup(&out, &preset.from) {
            let mut entry = base.clone();
            // The preset's own settings win over its base model's.
            let mut merged = base.preset.clone().unwrap_or_default();
            merged.from = preset.from.clone();
            if preset.system.is_some() {
                merged.system = preset.system.clone();
            }
            merged.options.extend(preset.options.clone());
            if preset.adapter.is_some() {
                entry.adapter = preset.adapter.clone();
            }
            merged.description = preset.description.clone();
            entry.name = name;
            entry.source = "preset";
            entry.preset = Some(merged);
            out.push(entry);
        }
    }
    out
}

fn lookup<'a>(all: &'a [ModelEntry], name: &str) -> Option<&'a ModelEntry> {
    let wanted = name.trim();
    all.iter()
        .find(|m| m.name == wanted)
        // `qwen3-coder` means `qwen3-coder:latest`, as in Ollama.
        .or_else(|| all.iter().find(|m| m.name == format!("{wanted}:latest")))
        .or_else(|| all.iter().find(|m| m.name.eq_ignore_ascii_case(wanted)))
}

pub fn find(name: &str, extra_dirs: &[PathBuf]) -> Option<ModelEntry> {
    lookup(&discover(extra_dirs), name).cloned()
}

fn scan_gguf_dir(dir: &Path, out: &mut Vec<ModelEntry>, depth: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            if depth < 5 {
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
        let sidecar: Option<Sidecar> = std::fs::read_to_string(sidecar_path(&path)).ok().and_then(|t| serde_json::from_str(&t).ok());
        let name = match &sidecar {
            Some(s) if !s.name.is_empty() => s.name.clone(),
            _ => match stem.find("-00001-of-") {
                Some(i) => stem[..i].to_string(),
                None => stem.clone(),
            },
        };
        let lora = path.with_file_name(format!("{stem}.lora.gguf"));
        let preset = sidecar.as_ref().map(|s| s.preset.clone()).filter(|p| *p != Preset::default());
        out.push(ModelEntry {
            name,
            size: shard_size(&path),
            adapter: preset.as_ref().and_then(|p| p.adapter.clone()).or(lora.exists().then_some(lora)),
            modified: modified(&path),
            source: if sidecar.is_some() { "joy" } else { "gguf" },
            digest: sidecar.and_then(|s| s.digest),
            preset,
            path,
        });
    }
}

/// Total size of a model, all shards included.
fn shard_size(first: &Path) -> u64 {
    let file = first.file_name().unwrap_or_default().to_string_lossy().to_string();
    let len = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    let Some(i) = file.find("-00001-of-") else { return len(first) };
    let prefix = &file[..i];
    std::fs::read_dir(first.parent().unwrap_or(Path::new(".")))
        .map(|entries| {
            entries
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with(prefix) && e.file_name().to_string_lossy().contains("-of-"))
                .map(|e| len(&e.path()))
                .sum()
        })
        .unwrap_or_else(|_| len(first))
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
    // The model's own Modelfile: SYSTEM and PARAMETER lines.
    let small = |media: &str| blob(media).filter(|(_, s)| *s < 1_000_000).and_then(|(p, _)| std::fs::read_to_string(p).ok());
    let preset = Preset {
        system: small("application/vnd.ollama.image.system").filter(|s| !s.trim().is_empty()),
        options: small("application/vnd.ollama.image.params").and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default(),
        ..Default::default()
    };
    Some(ModelEntry {
        name,
        path,
        adapter: blob("application/vnd.ollama.image.adapter").map(|(p, _)| p),
        size,
        source: "ollama",
        modified: modified(manifest),
        digest: value["config"]["digest"].as_str().map(|d| d.trim_start_matches("sha256:").to_string()),
        preset: (preset != Preset::default()).then_some(preset),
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
    fn picks_the_biggest_chat_model_that_fits() {
        let e = |name: &str, gb: u64, source: &'static str| ModelEntry { name: name.into(), path: PathBuf::from(name), adapter: None, size: gb << 30, source, modified: 0, digest: None, preset: None };
        let all = vec![e("small:1b", 1, "gguf"), e("mid:8b", 5, "ollama"), e("big:70b", 42, "ollama"), e("nomic-embed-text", 1, "ollama"), e("mid-preset", 5, "preset")];
        assert_eq!(pick_default(&all, 16 << 30, None).unwrap().0.name, "mid:8b");
        assert_eq!(pick_default(&all, 64 << 30, None).unwrap().0.name, "big:70b");
        assert_eq!(pick_default(&all, 512 << 20, None).unwrap(), (all[0].clone(), "smallest (none fits)"));
        assert_eq!(pick_default(&all, 16 << 30, Some("big:70b")).unwrap().1, "pinned");
        assert_eq!(pick_default(&all, 16 << 30, Some("gone")).unwrap().0.name, "mid:8b");
        assert!(pick_default(&[], 16 << 30, None).is_none());
    }

    #[test]
    fn reads_ollama_manifests_system_and_params() {
        let dir = std::env::temp_dir().join(format!("joy-engine-reg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lib = dir.join("manifests/registry.ollama.ai/library");
        std::fs::create_dir_all(lib.join("tiny")).unwrap();
        std::fs::create_dir_all(lib.join("cloudy")).unwrap();
        std::fs::create_dir_all(dir.join("blobs")).unwrap();
        std::fs::write(dir.join("blobs/sha256-abc"), b"GGUF....").unwrap();
        std::fs::write(dir.join("blobs/sha256-sys"), b"You are KJV.").unwrap();
        std::fs::write(dir.join("blobs/sha256-par"), br#"{"temperature":0.2,"stop":["<|x|>"]}"#).unwrap();
        std::fs::write(
            lib.join("tiny/1b"),
            r#"{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:abc","size":8},
            {"mediaType":"application/vnd.ollama.image.system","digest":"sha256:sys","size":12},
            {"mediaType":"application/vnd.ollama.image.params","digest":"sha256:par","size":40}]}"#,
        )
        .unwrap();
        std::fs::write(lib.join("cloudy/cloud"), r#"{"layers":[]}"#).unwrap();
        let mut out = Vec::new();
        scan_ollama(&dir, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].name, "tiny:1b");
        let preset = out[0].preset.as_ref().unwrap();
        assert_eq!(preset.system.as_deref(), Some("You are KJV."));
        assert_eq!(preset.options["temperature"], 0.2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecar_names_a_pulled_model() {
        let dir = std::env::temp_dir().join(format!("joy-engine-side-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf");
        std::fs::write(&file, b"GGUF").unwrap();
        std::fs::write(sidecar_path(&file), r#"{"name":"hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M","source":"hf"}"#).unwrap();
        let mut out = Vec::new();
        scan_gguf_dir(&dir, &mut out, 0);
        assert_eq!(out[0].name, "hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M");
        assert_eq!(out[0].source, "joy");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
