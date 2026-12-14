use crate::{CancellationToken, NativeError};
use serde::{Deserialize, Serialize};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, Signal, System};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessInfo {
    pub pid: u32,
    pub name: String,
    pub cpu_percent: f32,
    pub ram_mb: f64,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub cancelled: bool,
    pub duration_ms: u64,
}

pub fn list_processes(limit: usize, sort_by: &str) -> Vec<ProcessInfo> {
    let mut sys = System::new();
    sys.refresh_processes_specifics(
        ProcessesToUpdate::All,
        true,
        ProcessRefreshKind::new().with_memory().with_cpu(),
    );
    let mut list: Vec<ProcessInfo> = sys
        .processes()
        .iter()
        .map(|(pid, proc_)| ProcessInfo {
            pid: pid.as_u32(),
            name: proc_.name().to_string_lossy().into_owned(),
            cpu_percent: (proc_.cpu_usage() * 10.0).round() / 10.0,
            ram_mb: ((proc_.memory() as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
            status: format!("{:?}", proc_.status()),
        })
        .collect();

    if sort_by.eq_ignore_ascii_case("cpu") {
        list.sort_by(|a, b| b.cpu_percent.partial_cmp(&a.cpu_percent).unwrap_or(std::cmp::Ordering::Equal));
    } else {
        list.sort_by(|a, b| b.ram_mb.partial_cmp(&a.ram_mb).unwrap_or(std::cmp::Ordering::Equal));
    }
    list.truncate(limit.max(1));
    list
}

pub fn inspect_process(pid: u32) -> Option<ProcessInfo> {
    let mut sys = System::new();
    let sys_pid = Pid::from_u32(pid);
    sys.refresh_processes_specifics(
        ProcessesToUpdate::Some(&[sys_pid]),
        true,
        ProcessRefreshKind::new().with_memory().with_cpu(),
    );
    sys.process(sys_pid).map(|proc_| ProcessInfo {
        pid,
        name: proc_.name().to_string_lossy().into_owned(),
        cpu_percent: (proc_.cpu_usage() * 10.0).round() / 10.0,
        ram_mb: ((proc_.memory() as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
        status: format!("{:?}", proc_.status()),
    })
}

pub fn terminate_process(pid: u32) -> Result<bool, NativeError> {
    if pid == 0 || pid == 4 || pid == std::process::id() {
        return Err(NativeError::PermissionDenied(format!(
            "Refusing to terminate protected/self PID {pid}"
        )));
    }
    let mut sys = System::new();
    let sys_pid = Pid::from_u32(pid);
    sys.refresh_processes_specifics(ProcessesToUpdate::Some(&[sys_pid]), true, ProcessRefreshKind::new());
    let proc_ = sys
        .process(sys_pid)
        .ok_or_else(|| NativeError::NotFound(format!("Process {pid} not found")))?;
    Ok(proc_.kill_with(Signal::Term).unwrap_or_else(|| proc_.kill()))
}

pub fn run_command_cancellable(
    program: &str,
    args: &[String],
    cwd: Option<&str>,
    timeout_ms: u64,
    cancel: &CancellationToken,
) -> Result<CommandOutput, NativeError> {
    let t0 = Instant::now();
    let mut cmd = Command::new(program);
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| NativeError::Io(format!("Failed to spawn '{program}': {e}")))?;

    let deadline = Duration::from_millis(timeout_ms.max(50));
    loop {
        if cancel.is_cancelled() {
            let _ = child.kill();
            let out = child.wait_with_output().ok();
            return Ok(CommandOutput {
                exit_code: -1,
                stdout: out.as_ref().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default(),
                stderr: out.as_ref().map(|o| String::from_utf8_lossy(&o.stderr).into_owned()).unwrap_or_default(),
                timed_out: false,
                cancelled: true,
                duration_ms: t0.elapsed().as_millis() as u64,
            });
        }
        match child.try_wait() {
            Ok(Some(_status)) => {
                let out = child
                    .wait_with_output()
                    .map_err(|e| NativeError::Io(format!("wait_with_output failed: {e}")))?;
                return Ok(CommandOutput {
                    exit_code: out.status.code().unwrap_or(-1),
                    stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
                    stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
                    timed_out: false,
                    cancelled: false,
                    duration_ms: t0.elapsed().as_millis() as u64,
                });
            }
            Ok(None) => {
                if t0.elapsed() >= deadline {
                    let _ = child.kill();
                    let out = child.wait_with_output().ok();
                    return Ok(CommandOutput {
                        exit_code: -1,
                        stdout: out.as_ref().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default(),
                        stderr: out.as_ref().map(|o| String::from_utf8_lossy(&o.stderr).into_owned()).unwrap_or_default(),
                        timed_out: true,
                        cancelled: false,
                        duration_ms: t0.elapsed().as_millis() as u64,
                    });
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                let _ = child.kill();
                return Err(NativeError::Io(format!("try_wait failed: {e}")));
            }
        }
    }
}
