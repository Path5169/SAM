use crossbeam_channel::{bounded, Receiver, Sender, TryRecvError, TrySendError};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeEvent {
    pub kind: String,
    pub source: String,
    pub timestamp_ms: u64,
    pub payload_json: String,
}

impl NativeEvent {
    pub fn new(kind: impl Into<String>, source: impl Into<String>, payload: &impl Serialize) -> Self {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let payload_json = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());
        Self {
            kind: kind.into(),
            source: source.into(),
            timestamp_ms: now_ms,
            payload_json,
        }
    }
}

#[derive(Clone)]
pub struct EventHub {
    tx: Sender<NativeEvent>,
    rx: Receiver<NativeEvent>,
    dropped: std::sync::Arc<AtomicU64>,
}

impl EventHub {
    pub fn new(capacity: usize) -> Self {
        let (tx, rx) = bounded(capacity.max(16));
        Self {
            tx,
            rx,
            dropped: std::sync::Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn emit(&self, event: NativeEvent) {
        if let Err(TrySendError::Full(_)) = self.tx.try_send(event) {
            // Drain one oldest event to keep latest telemetry flowing
            let _ = self.rx.try_recv();
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn drain(&self, max_items: usize) -> Vec<NativeEvent> {
        let mut out = Vec::with_capacity(max_items.min(128));
        for _ in 0..max_items {
            match self.rx.try_recv() {
                Ok(ev) => out.push(ev),
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
            }
        }
        out
    }

    pub fn pending_count(&self) -> usize {
        self.rx.len()
    }

    pub fn dropped_count(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}
