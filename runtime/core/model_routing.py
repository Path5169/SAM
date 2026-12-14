"""runtime.core.model_routing: the seam that lets ChatRuntime's actual
user-turn text (not Executive's own internal planner prompts -- see
this module's design note below) influence which registered text model
Brain's one stable LLMCaller reference actually calls, without Brain,
Executive, or agent_system needing a new reference or a constructor
change.

Design note -- why classification happens in ChatRuntime but selection
happens here, at call time:

  ChatRuntime._handle_input() sees the real user turn once per turn.
  Brain.think() may call its `llm` more than once per turn (planning,
  reflection, ...) via Executive/Planner -- classifying THOSE calls'
  own scaffolding text would misroute (a reflection prompt that
  happens to mention "refactor" must not send a reflection call to the
  coding model). So classification runs exactly once, in ChatRuntime,
  against the real turn text; the TaskType it produces is stashed in
  a contextvar for the duration of that turn's brain.think() call.
  RoutingLLMCaller (below) reads that contextvar on every call it
  receives during the turn and re-runs TaskRouter.route() itself each
  time, rather than caching a resolved model_id, because resource fit
  (VRAM/lifecycle state) can change between two calls in the same
  turn and a routing decision should reflect the moment of the call,
  not the moment of classification.

  contextvars.ContextVar (not a plain attribute on the caller) is
  required here, not just nice-to-have: ChatRuntime instances are
  shared across concurrent sessions (see runtime.chat.runtime.ChatRuntime,
  constructed once and handed every session), and asyncio interleaves
  turns from different sessions on the same event loop. A ContextVar
  is copied into each asyncio Task's context, so two concurrent turns
  never see each other's task type -- a plain attribute would race.
"""
from __future__ import annotations

import logging
from contextvars import ContextVar, Token
from typing import Any, Awaitable, Callable, Optional

_log = logging.getLogger("runtime.core.model_routing")

LLMCaller = Callable[[str, "list[dict]"], Awaitable[str]]

_active_task_type: "ContextVar[Optional[Any]]" = ContextVar(
    "sam_chat_active_task_type", default=None
)


def set_active_task_type(task_type: Optional[Any]) -> Token:
    """Called once per turn by ChatRuntime, before invoking Brain.
    Returns a Token that MUST be passed to reset_active_task_type() in
    a `finally`, so a turn's task type never leaks into whatever runs
    next on this context (a later turn, or a non-turn Brain call)."""
    return _active_task_type.set(task_type)


def reset_active_task_type(token: Token) -> None:
    _active_task_type.reset(token)


def get_active_task_type() -> Optional[Any]:
    return _active_task_type.get()


class RoutingLLMCaller:
    """Drop-in replacement for the plain lifecycle-tracked LLMCaller
    that used to be `ns._llm_caller` in compose_tiers.py. Same
    `async fn(system, messages) -> str` contract, so it substitutes
    1:1 wherever that caller was handed out (Brain(llm=...),
    ModelGateway.register_callers(chat=...)) -- see this class's
    construction site in compose_tiers.py for exactly what changed
    and what didn't.

    Guarantee this class exists to keep: a bug in routing (a bad
    classification, a TaskRouter exception, a model_id with no
    registered caller) must never be a NEW way for "can Brain talk to
    an LLM at all" to break. Every failure in the DECISION step
    (get_active_task_type -> TaskRouter.route -> caller lookup) is
    caught and falls back to `default_caller` -- the exact caller SAM
    used before this class existed. A failure DURING the selected
    model's own call is different: that's a real backend failure
    (the model is down, the request itself is bad) and is allowed to
    propagate exactly as it always has, un-silenced -- swallowing it
    into a silent fallback would hide a real problem behind a
    different model's answer.
    """

    def __init__(
        self,
        *,
        task_router: Any,
        default_caller: LLMCaller,
        default_task_type: Any,
        callers_by_model_id: "dict[str, LLMCaller]",
        hot_swap_target: Any = None,
        event_sink: "Callable[[str, dict], None] | None" = None,
    ) -> None:
        self._task_router = task_router
        self._default_caller = default_caller
        self._default_task_type = default_task_type
        self._callers_by_model_id = dict(callers_by_model_id)
        self._event_sink = event_sink
        # Deliberately NOT necessarily default_caller. In practice
        # default_caller is a ModelLifecycleManager.wrap_as_llm_caller()
        # result -- a bare `async fn(system, messages)` closure with no
        # .set_active()/.describe() of its own (see that method's own
        # docstring: it returns a plain function, on purpose, so it
        # substitutes 1:1 for Brain's LLMCaller contract). The object
        # that actually owns hot-swap state is the underlying LLMRouter
        # (brain/llm_bridge.py) -- callers that want switch_chat_model
        # to keep working should pass that in explicitly. Falling back
        # to default_caller when it's not given keeps this class usable
        # standalone/in tests without requiring a third object.
        self._hot_swap_target = hot_swap_target if hot_swap_target is not None else default_caller

    # -- LLMRouter-compatible passthroughs ---------------------------------
    # switch_chat_model (ui_bridge/connection.py -> ModelGateway) and
    # anything else that calls .set_active()/.describe() on "the live
    # chat caller" keeps meaning exactly what it always meant: the
    # general-purpose backend. Delegating rather than reimplementing
    # keeps LLMRouter (brain/llm_bridge.py) the single place that
    # actually owns hot-swap state.

    def set_active(self, backend: str, **kwargs) -> None:
        if not hasattr(self._hot_swap_target, "set_active"):
            raise AttributeError(
                "RoutingLLMCaller.set_active(): the hot_swap_target "
                f"({type(self._hot_swap_target).__name__}) is not hot-swappable "
                "-- expected an LLMRouter or something exposing the same API."
            )
        return self._hot_swap_target.set_active(backend, **kwargs)

    def set_coding_model(self, model: str | None) -> None:
        return self._hot_swap_target.set_coding_model(model)

    @property
    def current_backend(self) -> Optional[str]:
        return getattr(self._hot_swap_target, "current_backend", None)

    @property
    def current_kwargs(self) -> dict:
        return getattr(self._hot_swap_target, "current_kwargs", {})

    def describe(self) -> dict:
        if hasattr(self._hot_swap_target, "describe"):
            return self._hot_swap_target.describe()
        return {}

    # -- the actual call path ---------------------------------------------

    def _record_model(self, model: str, route: str) -> None:
        from .turn_model_trace import set_model_trace
        set_model_trace(model, route)

    async def __call__(self, system: str, messages: "list[dict]") -> str:
        task_type = get_active_task_type()

        if (getattr(task_type, "value", None) == "coding_llm"
                and getattr(self._hot_swap_target, "coding_model", None)):
            self._record_model(self._hot_swap_target.coding_model, "coding")
            return await self._hot_swap_target.call_coding(system, messages)

        if task_type is None or task_type == self._default_task_type:
            # No turn-scoped classification in effect (voice path,
            # agent_system, an internal Brain call outside a chat
            # turn), or it resolved to the default anyway -- identical
            # to pre-routing behavior.
            self._record_model(self.describe().get("model", "unknown"), "chat")
            return await self._default_caller(system, messages)

        caller = self._select_caller(task_type)
        if caller is None:
            self._record_model(self.describe().get("model", "unknown"), "chat")
            return await self._default_caller(system, messages)

        self._record_model(self._hot_swap_target.coding_model if getattr(task_type, "value", "") == "coding_llm" else self.describe().get("model", "unknown"), getattr(task_type, "value", "task"))
        return await caller(system, messages)

    def _select_caller(self, task_type: Any) -> Optional[LLMCaller]:
        """The DECISION step -- everything in here is caught and
        degrades to None (meaning: caller falls back to default), per
        this class's docstring. Never let a routing-decision failure
        propagate out of here."""
        try:
            decision = self._task_router.route(task_type=task_type)
        except Exception as exc:  # pragma: no cover - defensive only
            _log.warning(
                "RoutingLLMCaller: task_router.route(task_type=%r) raised "
                "(falling back to default caller): %r", task_type, exc,
            )
            return None

        if decision.selected_model_id is None:
            _log.debug(
                "RoutingLLMCaller: no model available for %s (%s) -- "
                "falling back to default caller.",
                getattr(task_type, "value", task_type), decision.reason,
            )
            return None

        caller = self._callers_by_model_id.get(decision.selected_model_id)
        if caller is None:
            # Routed to a real, registered ModelDescriptor that this
            # caller was never given a callable for (e.g. a
            # non-text-generation task type, or a model registered by
            # some other slice). Not an error in TaskRouter -- just not
            # something this caller can execute -- so fall back, same
            # as "no candidate" above.
            _log.debug(
                "RoutingLLMCaller: TaskRouter selected %r for %s but no "
                "LLMCaller is registered for that model_id here -- "
                "falling back to default caller.",
                decision.selected_model_id, getattr(task_type, "value", task_type),
            )
            return None

        return caller
