use crate::events::{EventHub, NativeEvent};
use crate::{CancellationToken, NativeError};
use notify::{Config, Event, RecommendedWatcher, RecursiveMode, Watcher};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use walkdir::WalkDir;

const SKIP_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    "__pycache__",
    ".venv",
    "venv",
    "experiments",
    ".pytest_cache",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub path: String,
    pub match_type: String,
    pub snippet: Option<String>,
}

pub fn search_files(
    root: &str,
    query: &str,
    max_results: usize,
    include_content: bool,
    cancel: &CancellationToken,
) -> Result<Vec<SearchHit>, NativeError> {
    let root_path = Path::new(root);
    if !root_path.exists() {
        return Err(NativeError::NotFound(format!("Search root not found: {root}")));
    }
    let q_lower = query.trim().to_lowercase();
    if q_lower.is_empty() {
        return Err(NativeError::InvalidInput("query must be non-empty".into()));
    }

    let limit = max_results.clamp(1, 200);
    let mut hits = Vec::new();

    let walker = WalkDir::new(root_path).into_iter().filter_entry(|e| {
        if e.file_type().is_dir() {
            let name = e.file_name().to_string_lossy();
            return !SKIP_DIRS.iter().any(|s| s.eq_ignore_ascii_case(&name));
        }
        true
    });

    for entry in walker.flatten() {
        if cancel.is_cancelled() || hits.len() >= limit {
            break;
        }
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let name_lower = entry.file_name().to_string_lossy().to_lowercase();
        if name_lower.contains(&q_lower) {
            hits.push(SearchHit {
                path: path.to_string_lossy().into_owned(),
                match_type: "filename".to_string(),
                snippet: None,
            });
            continue;
        }
        if include_content {
            if let Ok(meta) = entry.metadata() {
                if meta.len() <= 512 * 1024 {
                    if let Ok(text) = fs::read_to_string(path) {
                        if let Some(pos) = text.to_lowercase().find(&q_lower) {
                            let start = pos.saturating_sub(40);
                            let end = (pos + q_lower.len() + 80).min(text.len());
                            let snippet = text.get(start..end).unwrap_or("").replace('\n', " ");
                            hits.push(SearchHit {
                                path: path.to_string_lossy().into_owned(),
                                match_type: "content".to_string(),
                                snippet: Some(snippet),
                            });
                        }
                    }
                }
            }
        }
    }

    Ok(hits)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FsChangePayload {
    kind: String,
    paths: Vec<String>,
}

pub struct FsWatcherHandle {
    pub root: String,
    _watcher: RecommendedWatcher,
}

pub fn start_fs_watcher(root: &str, hub: EventHub) -> Result<FsWatcherHandle, NativeError> {
    let root_path = Path::new(root);
    if !root_path.is_dir() {
        return Err(NativeError::NotFound(format!("Watch directory not found: {root}")));
    }

    let mut watcher = RecommendedWatcher::new(
        move |res: Result<Event, notify::Error>| {
            if let Ok(ev) = res {
                let paths: Vec<String> = ev
                    .paths
                    .iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect();
                if paths.is_empty() {
                    return;
                }
                let payload = FsChangePayload {
                    kind: format!("{:?}", ev.kind),
                    paths,
                };
                hub.emit(NativeEvent::new("fs.changed", "sam_native.fs_watcher", &payload));
            }
        },
        Config::default(),
    )
    .map_err(|e| NativeError::Io(format!("Failed to create FS watcher: {e}")))?;

    watcher
        .watch(root_path, RecursiveMode::Recursive)
        .map_err(|e| NativeError::Io(format!("Failed to watch '{root}': {e}")))?;

    Ok(FsWatcherHandle {
        root: root.to_string(),
        _watcher: watcher,
    })
}
