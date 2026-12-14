use crate::events::{EventHub, NativeEvent};
use crate::fs_ops::{start_fs_watcher, FsWatcherHandle};
use crate::window_awareness::get_active_window;
use crate::NativeError;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use sysinfo::System;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeStatus {
    pub running: bool,
    pub watched_dirs: Vec<String>,
    pub pending_events: usize,
    pub dropped_events: u64,
    pub panic_recoveries: u64,
}

pub struct NativeRuntime {
    hub: EventHub,
    stop_flag: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    panic_recoveries: Arc<AtomicU64>,
    watchers: Mutex<HashMap<String, FsWatcherHandle>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl NativeRuntime {
    pub fn new(event_capacity: usize) -> Self {
        Self {
            hub: EventHub::new(event_capacity),
            stop_flag: Arc::new(AtomicBool::new(false)),
            running: Arc::new(AtomicBool::new(false)),
            panic_recoveries: Arc::new(AtomicU64::new(0)),
            watchers: Mutex::new(HashMap::new()),
            worker: Mutex::new(None),
        }
    }

    pub fn hub(&self) -> EventHub {
        self.hub.clone()
    }

    pub fn start(&self, poll_interval_ms: u64) -> Result<(), NativeError> {
        let mut guard = self.worker.lock().map_err(|_| NativeError::Io("worker lock poisoned".into()))?;
        if guard.is_some() {
            return Ok(());
        }
        self.stop_flag.store(false, Ordering::SeqCst);
        self.running.store(true, Ordering::SeqCst);

        let hub = self.hub.clone();
        let stop_flag = self.stop_flag.clone();
        let running = self.running.clone();
        let panics = self.panic_recoveries.clone();
        let interval = Duration::from_millis(poll_interval_ms.clamp(250, 30_000));

        hub.emit(NativeEvent::new(
            "runtime.started",
            "sam_native.runtime",
            &serde_json::json!({"poll_interval_ms": interval.as_millis() as u64}),
        ));

        let handle = thread::Builder::new()
            .name("sam-native-monitor".to_string())
            .spawn(move || {
                let mut last_hwnd: isize = 0;
                let mut last_title = String::new();
                let mut sys = System::new();
                let mut tick: u64 = 0;

                while !stop_flag.load(Ordering::SeqCst) {
                    let res = catch_unwind(AssertUnwindSafe(|| {
                        if let Some(win) = get_active_window() {
                            if win.hwnd != last_hwnd || win.title != last_title {
                                last_hwnd = win.hwnd;
                                last_title = win.title.clone();
                                hub.emit(NativeEvent::new("window.changed", "sam_native.window", &win));
                            }
                        }

                        if tick % 10 == 0 {
                            sys.refresh_memory();
                            let total = sys.total_memory() as f64;
                            let used = sys.used_memory() as f64;
                            if total > 0.0 {
                                let pct = (used / total) * 100.0;
                                if pct >= 92.0 {
                                    hub.emit(NativeEvent::new(
                                        "system.resource_alert",
                                        "sam_native.monitor",
                                        &serde_json::json!({"resource": "ram", "used_percent": (pct * 10.0).round() / 10.0}),
                                    ));
                                }
                            }
                        }
                        tick = tick.wrapping_add(1);
                    }));

                    if res.is_err() {
                        panics.fetch_add(1, Ordering::Relaxed);
                        hub.emit(NativeEvent::new(
                            "runtime.panic_recovered",
                            "sam_native.runtime",
                            &serde_json::json!({"recovered": true}),
                        ));
                    }

                    // Sleep in small slices so stop_flag responds promptly
                    let slices = (interval.as_millis() / 100).max(1);
                    for _ in 0..slices {
                        if stop_flag.load(Ordering::SeqCst) {
                            break;
                        }
                        thread::sleep(Duration::from_millis(100));
                    }
                }

                running.store(false, Ordering::SeqCst);
                hub.emit(NativeEvent::new(
                    "runtime.stopped",
                    "sam_native.runtime",
                    &serde_json::json!({"clean": true}),
                ));
            })
            .map_err(|e| NativeError::Io(format!("Failed to spawn monitor thread: {e}")))?;

        *guard = Some(handle);
        Ok(())
    }

    pub fn stop(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
        if let Ok(mut w) = self.watchers.lock() {
            w.clear();
        }
        self.running.store(false, Ordering::SeqCst);
    }

    pub fn watch_directory(&self, path: &str) -> Result<(), NativeError> {
        let handle = start_fs_watcher(path, self.hub.clone())?;
        let mut w = self.watchers.lock().map_err(|_| NativeError::Io("watcher lock poisoned".into()))?;
        w.insert(path.to_string(), handle);
        Ok(())
    }

    pub fn unwatch_directory(&self, path: &str) -> bool {
        if let Ok(mut w) = self.watchers.lock() {
            return w.remove(path).is_some();
        }
        false
    }

    pub fn drain_events(&self, max_items: usize) -> Vec<NativeEvent> {
        self.hub.drain(max_items)
    }

    pub fn status(&self) -> RuntimeStatus {
        let watched_dirs = self
            .watchers
            .lock()
            .map(|w| w.keys().cloned().collect())
            .unwrap_or_default();
        RuntimeStatus {
            running: self.running.load(Ordering::SeqCst),
            watched_dirs,
            pending_events: self.hub.pending_count(),
            dropped_events: self.hub.dropped_count(),
            panic_recoveries: self.panic_recoveries.load(Ordering::Relaxed),
        }
    }
}

impl Drop for NativeRuntime {
    fn drop(&mut self) {
        self.stop();
    }
}
