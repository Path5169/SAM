"""Per-request record of the model actually invoked by RoutingLLMCaller."""
from contextvars import ContextVar

_trace = ContextVar("sam_model_trace", default=None)

def set_model_trace(model: str, route: str) -> None:
    _trace.set((model, route))

def get_model_trace():
    return _trace.get()

def clear_model_trace():
    return _trace.set(None)

def reset_model_trace(token):
    _trace.reset(token)
