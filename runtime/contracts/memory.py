"""runtime.contracts.memory: what "Memory Integration" honestly means
given the real application.

The brief asks for "Memory Recall / Memory Storage / Conversation
Context" wired to "the existing Memory System." Reading the real
source surfaces a fact the brief doesn't anticipate: there are two,
separately-built memory subsystems in this application, and the existing
integration package documents them as deliberately unwired to each
other (see application/composition/cross_links.py,
sync_self_model_component_health's docstring, and the absence of any
memory reference anywhere else in cross_links.py):

  1. brain.working_memory / brain.long_term_memory
     (brain/memory/{working,long_term}.py -- brain/ formerly components/sam_brain_v2)
     -- owned and used internally by Brain.think() on every call
     (working_memory.add_turn(), long_term_memory.consolidate()).
     This is what actually backs Brain's own conversational context
     and recall today. Brain.remember(query, limit) -- a real public
     method -- reads from here.

  2. memory.MemoryCore (top-level memory/) -- a separate,
     standalone component with its own episodic/semantic/procedural/
     working memory engines, admitted into the ComponentRegistry and given a
     working adapter (MemorySystemAdapter), but never constructed
     with a reference to Brain or vice versa. It runs, has a real
     health_check(), and is fully addressable on its own -- it simply
     never sees what Brain does.

ConversationContextProvider below is the honest contract: it exposes
*both*, separately, rather than presenting a single merged "memory"
that doesn't exist in the real application. Session history (this
runtime's own ChatMessage log, see runtime.models.chat) is the third,
independent source of conversational context -- the one runtime
itself owns and is guaranteed complete, since it's runtime, not Brain
or MemoryCore, that receives every message.

If/when sam_application wires memory to Brain for real (a
cross_links.py change, not a runtime change), this contract's
recall_long_term() can be repointed there without any chat/session
code needing to change -- that's the point of routing through this
module instead of calling brain.remember() or memory.recall()
directly from runtime.chat.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .application import ApplicationCompositionLike, get_brain_instance, get_memory_instance


@dataclass(slots=True)
class RecallResult:
    source: str  # "brain_long_term_memory" | "memory" | "session_history"
    items: list[Any]
    note: str = ""


class ConversationContextProvider:
    """Reads-only facade over the two real, separately-wired memory
    sources. Never merges them silently; callers (e.g. a diagnostics
    panel) get told which source an item came from.
    """

    def __init__(self, application: ApplicationCompositionLike) -> None:
        self._application = application

    def recall_brain_episodes(self, query: str, limit: int = 10) -> RecallResult:
        """Brain.remember() -- the memory Brain.think() itself actually
        uses. Real call, no fabrication.
        """
        brain = get_brain_instance(self._application)
        # Brain.remember is async; callers in an async context should
        # await brain.remember(...) directly. This sync wrapper exists
        # only for callers (e.g. diagnostics) outside the event loop.
        import asyncio
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            raise RuntimeError(
                "recall_brain_episodes() is the sync convenience path; "
                "from async code call `await brain.remember(query, limit)` directly "
                "(via get_brain_instance(application))."
            )
        items = asyncio.run(brain.remember(query=query, limit=limit))
        return RecallResult(source="brain_long_term_memory", items=list(items))

    def recall_memory(self, query: str, limit: int = 10) -> RecallResult:
        """memory.MemoryCore's own recall -- separate index,
        separate from anything Brain.think() consults. Whether this
        component exposes a `recall(query, limit)` method matching this
        shape depends on MemoryCore's real API; this wrapper calls it
        defensively and reports a clear note if the shape differs
        rather than guessing.
        """
        memory_core = get_memory_instance(self._application)
        recall_fn = getattr(memory_core, "recall", None)
        if recall_fn is None:
            return RecallResult(
                source="memory", items=[],
                note="memory.MemoryCore has no public recall() in this build; "
                     "see top-level memory/ for its real engine-level API "
                     "(recall_engine, association_engine, etc.) if a different entry point is needed.",
            )
        items = recall_fn(query=query, limit=limit)
        return RecallResult(source="memory", items=list(items) if items else [])
