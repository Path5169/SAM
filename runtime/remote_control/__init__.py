"""Remote laptop execution controller gated by PermissionEngine and WorkspacePolicy."""
from .executor import RemoteExecutionResult, RemoteLaptopExecutor

__all__ = ["RemoteExecutionResult", "RemoteLaptopExecutor"]
