use pyo3::exceptions::{PyFileNotFoundError, PyOSError, PyPermissionError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use sam_native_core::clipboard;
use sam_native_core::fs_ops;
use sam_native_core::process_mgr;
use sam_native_core::runtime::NativeRuntime;
use sam_native_core::system_info;
use sam_native_core::window_awareness;
use sam_native_core::{CancellationToken, NativeError};

fn to_py_err(err: NativeError) -> PyErr {
    match err {
        NativeError::PermissionDenied(s) => PyPermissionError::new_err(s),
        NativeError::NotFound(s) => PyFileNotFoundError::new_err(s),
        NativeError::InvalidInput(s) => PyValueError::new_err(s),
        NativeError::Io(s) => PyOSError::new_err(s),
        NativeError::WindowsApi(s) | NativeError::Unsupported(s) => PyRuntimeError::new_err(s),
    }
}

#[pyclass(name = "CancellationToken")]
#[derive(Clone)]
struct PyCancellationToken {
    inner: CancellationToken,
}

#[pymethods]
impl PyCancellationToken {
    #[new]
    fn new() -> Self {
        Self {
            inner: CancellationToken::new(),
        }
    }

    fn cancel(&self) {
        self.inner.cancel();
    }

    fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }
}

#[pyclass(name = "NativeRuntime")]
struct PyNativeRuntime {
    inner: NativeRuntime,
}

#[pymethods]
impl PyNativeRuntime {
    #[new]
    #[pyo3(signature = (event_capacity=256))]
    fn new(event_capacity: usize) -> Self {
        Self {
            inner: NativeRuntime::new(event_capacity),
        }
    }

    #[pyo3(signature = (poll_interval_ms=1000))]
    fn start(&self, py: Python<'_>, poll_interval_ms: u64) -> PyResult<()> {
        py.allow_threads(|| self.inner.start(poll_interval_ms))
            .map_err(to_py_err)
    }

    fn stop(&self, py: Python<'_>) {
        py.allow_threads(|| self.inner.stop());
    }

    fn watch_directory(&self, py: Python<'_>, path: String) -> PyResult<()> {
        py.allow_threads(|| self.inner.watch_directory(&path))
            .map_err(to_py_err)
    }

    fn unwatch_directory(&self, py: Python<'_>, path: String) -> bool {
        py.allow_threads(|| self.inner.unwatch_directory(&path))
    }

    #[pyo3(signature = (max_items=64))]
    fn drain_events_json(&self, py: Python<'_>, max_items: usize) -> PyResult<String> {
        let events = py.allow_threads(|| self.inner.drain_events(max_items));
        serde_json::to_string(&events).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn status_json(&self, py: Python<'_>) -> PyResult<String> {
        let st = py.allow_threads(|| self.inner.status());
        serde_json::to_string(&st).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

#[pyfunction]
fn system_health_json(py: Python<'_>) -> PyResult<String> {
    let snap = py.allow_threads(system_info::collect_system_health);
    serde_json::to_string(&snap).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (limit=20, sort_by="ram"))]
fn list_processes_json(py: Python<'_>, limit: usize, sort_by: &str) -> PyResult<String> {
    let sb = sort_by.to_string();
    let procs = py.allow_threads(move || process_mgr::list_processes(limit, &sb));
    serde_json::to_string(&procs).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn inspect_process_json(py: Python<'_>, pid: u32) -> PyResult<Option<String>> {
    let info = py.allow_threads(move || process_mgr::inspect_process(pid));
    match info {
        Some(p) => serde_json::to_string(&p)
            .map(Some)
            .map_err(|e| PyRuntimeError::new_err(e.to_string())),
        None => Ok(None),
    }
}

#[pyfunction]
fn terminate_process(py: Python<'_>, pid: u32) -> PyResult<bool> {
    py.allow_threads(move || process_mgr::terminate_process(pid))
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (program, args, cwd=None, timeout_ms=15000, cancel_token=None))]
fn run_command_json(
    py: Python<'_>,
    program: String,
    args: Vec<String>,
    cwd: Option<String>,
    timeout_ms: u64,
    cancel_token: Option<&PyCancellationToken>,
) -> PyResult<String> {
    let tok = cancel_token
        .map(|t| t.inner.clone())
        .unwrap_or_else(CancellationToken::new);
    let out = py
        .allow_threads(move || {
            process_mgr::run_command_cancellable(&program, &args, cwd.as_deref(), timeout_ms, &tok)
        })
        .map_err(to_py_err)?;
    serde_json::to_string(&out).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn active_window_json(py: Python<'_>) -> PyResult<Option<String>> {
    let win = py.allow_threads(window_awareness::get_active_window);
    match win {
        Some(w) => serde_json::to_string(&w)
            .map(Some)
            .map_err(|e| PyRuntimeError::new_err(e.to_string())),
        None => Ok(None),
    }
}

#[pyfunction]
#[pyo3(signature = (limit=25))]
fn list_windows_json(py: Python<'_>, limit: usize) -> PyResult<String> {
    let wins = py.allow_threads(move || window_awareness::list_visible_windows(limit));
    serde_json::to_string(&wins).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (root, query, max_results=30, include_content=false, cancel_token=None))]
fn search_files_json(
    py: Python<'_>,
    root: String,
    query: String,
    max_results: usize,
    include_content: bool,
    cancel_token: Option<&PyCancellationToken>,
) -> PyResult<String> {
    let tok = cancel_token
        .map(|t| t.inner.clone())
        .unwrap_or_else(CancellationToken::new);
    let hits = py
        .allow_threads(move || fs_ops::search_files(&root, &query, max_results, include_content, &tok))
        .map_err(to_py_err)?;
    serde_json::to_string(&hits).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn read_clipboard_text(py: Python<'_>) -> PyResult<String> {
    py.allow_threads(clipboard::read_clipboard_text)
        .map_err(to_py_err)
}

#[pyfunction]
fn write_clipboard_text(py: Python<'_>, text: String) -> PyResult<()> {
    py.allow_threads(move || clipboard::write_clipboard_text(&text))
        .map_err(to_py_err)
}

#[pymodule]
fn sam_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCancellationToken>()?;
    m.add_class::<PyNativeRuntime>()?;
    m.add_function(wrap_pyfunction!(system_health_json, m)?)?;
    m.add_function(wrap_pyfunction!(list_processes_json, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_process_json, m)?)?;
    m.add_function(wrap_pyfunction!(terminate_process, m)?)?;
    m.add_function(wrap_pyfunction!(run_command_json, m)?)?;
    m.add_function(wrap_pyfunction!(active_window_json, m)?)?;
    m.add_function(wrap_pyfunction!(list_windows_json, m)?)?;
    m.add_function(wrap_pyfunction!(search_files_json, m)?)?;
    m.add_function(wrap_pyfunction!(read_clipboard_text, m)?)?;
    m.add_function(wrap_pyfunction!(write_clipboard_text, m)?)?;
    Ok(())
}
