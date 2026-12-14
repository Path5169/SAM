pub mod clipboard;
pub mod events;
pub mod fs_ops;
pub mod process_mgr;
pub mod runtime;
pub mod system_info;
pub mod window_awareness;

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub enum NativeError {
    Io(String),
    WindowsApi(String),
    PermissionDenied(String),
    NotFound(String),
    InvalidInput(String),
    Unsupported(String),
}

impl fmt::Display for NativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NativeError::Io(s) => write!(f, "I/O error: {s}"),
            NativeError::WindowsApi(s) => write!(f, "Windows API error: {s}"),
            NativeError::PermissionDenied(s) => write!(f, "Permission denied: {s}"),
            NativeError::NotFound(s) => write!(f, "Not found: {s}"),
            NativeError::InvalidInput(s) => write!(f, "Invalid input: {s}"),
            NativeError::Unsupported(s) => write!(f, "Unsupported: {s}"),
        }
    }
}

impl std::error::Error for NativeError {}

#[derive(Clone, Default)]
pub struct CancellationToken {
    flag: Arc<AtomicBool>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn system_health_reports_cores_and_ram() {
        let snap = system_info::collect_system_health();
        assert!(snap.cpu_cores >= 1);
        assert!(snap.ram_total_gb > 0.0);
        assert!(!snap.disks.is_empty());
    }

    #[test]
    fn process_list_and_protected_pid_guard() {
        let procs = process_mgr::list_processes(10, "ram");
        assert!(!procs.is_empty());
        let self_pid = std::process::id();
        assert!(process_mgr::inspect_process(self_pid).is_some());
        assert!(matches!(
            process_mgr::terminate_process(self_pid),
            Err(NativeError::PermissionDenied(_))
        ));
        assert!(matches!(
            process_mgr::terminate_process(0),
            Err(NativeError::PermissionDenied(_))
        ));
    }

    #[test]
    fn cancellable_command_runs_and_cancels() {
        let token = CancellationToken::new();
        let out = process_mgr::run_command_cancellable(
            "cmd",
            &["/C".into(), "echo".into(), "SAM_RUST_OK".into()],
            None,
            5000,
            &token,
        )
        .unwrap();
        assert_eq!(out.exit_code, 0);
        assert!(out.stdout.contains("SAM_RUST_OK"));
        assert!(!out.cancelled);
        assert!(!out.timed_out);
    }

    #[test]
    fn window_awareness_enumerates_windows() {
        let wins = window_awareness::list_visible_windows(20);
        // On interactive Windows desktop there is at least one visible window
        let _active = window_awareness::get_active_window();
        assert!(wins.len() <= 20);
    }

    #[test]
    fn fs_search_and_native_runtime_lifecycle() {
        let tmp = std::env::temp_dir().join(format!("sam_native_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let file = tmp.join("hello_sam.txt");
        std::fs::write(&file, "rust native runtime test content").unwrap();

        let token = CancellationToken::new();
        let hits = fs_ops::search_files(tmp.to_str().unwrap(), "hello_sam", 10, false, &token).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].match_type, "filename");

        let rt = runtime::NativeRuntime::new(64);
        rt.start(250).unwrap();
        rt.watch_directory(tmp.to_str().unwrap()).unwrap();
        std::fs::write(tmp.join("watched.txt"), "trigger fs event").unwrap();
        std::thread::sleep(Duration::from_millis(350));
        let events = rt.drain_events(64);
        assert!(events.iter().any(|e| e.kind == "runtime.started"));
        assert!(events.iter().any(|e| e.kind == "fs.changed"));

        rt.stop();
        assert!(!rt.status().running);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
