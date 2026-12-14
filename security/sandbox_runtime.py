"""Conservative process sandbox for agent commands.

Uses shell=False, an allowlist of development executables, isolated cwd, sanitized
environment, timeout and optional POSIX resource limits. It intentionally does not
claim kernel-level isolation; production-hard isolation should use containers/VMs.
"""
from __future__ import annotations
import os, shlex, subprocess, sys
from dataclasses import dataclass
from pathlib import Path
try:
    import resource
except ImportError:
    resource = None

@dataclass(frozen=True)
class SandboxResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False

class SandboxViolation(PermissionError): pass

class SafeProcessSandbox:
    DEFAULT_ALLOWLIST = frozenset({"python","python3","pytest","git","node","npm","npx","pip","pip3","ruff","mypy","pytest"})
    def __init__(self, *, allowed_commands=None, timeout=30.0, memory_bytes=1024*1024*1024, cpu_seconds=20):
        self.allowed_commands=frozenset(allowed_commands or self.DEFAULT_ALLOWLIST); self.timeout=timeout; self.memory_bytes=memory_bytes; self.cpu_seconds=cpu_seconds
    def run(self, command: str | list[str], cwd: str | os.PathLike[str]) -> SandboxResult:
        args = shlex.split(command, posix=(os.name != "nt")) if isinstance(command,str) else list(command)
        if not args: raise SandboxViolation("empty command")
        exe=Path(args[0]).name.lower()
        if exe not in self.allowed_commands: raise SandboxViolation(f"command {exe!r} is not allowed in safe sandbox")
        root=Path(cwd).resolve()
        if not root.is_dir(): raise SandboxViolation("sandbox cwd must be an existing directory")
        env={k:v for k,v in os.environ.items() if k in {"PATH","SystemRoot","WINDIR","TEMP","TMP","HOME","USERPROFILE","LANG","LC_ALL"}}
        env["SAM_SANDBOX"]="1"; env["NO_PROXY"]="*"; env["no_proxy"]="*"
        def limits():
            if resource:
                try: resource.setrlimit(resource.RLIMIT_CPU,(self.cpu_seconds,self.cpu_seconds))
                except Exception: pass
                try: resource.setrlimit(resource.RLIMIT_AS,(self.memory_bytes,self.memory_bytes))
                except Exception: pass
        try:
            p=subprocess.run(args,cwd=root,env=env,capture_output=True,text=True,timeout=self.timeout,shell=False,preexec_fn=limits if resource and os.name!="nt" else None)
            return SandboxResult(p.returncode,p.stdout[:50000],p.stderr[:50000])
        except subprocess.TimeoutExpired as exc:
            return SandboxResult(-1,(exc.stdout or "")[:50000] if isinstance(exc.stdout,str) else "", "sandbox timeout", True)
