"""Registry mapping an intake domain to the adapter responsible for it, and
the inbound queue Digestive Core drains each cycle. Registering a new
domain or replacing an adapter never requires touching IngestionPipeline.
"""
from collections import deque
from .intake_models import RawIntake, IntakeDomain
from .intake_adapters import IntakeAdapter, TextIntakeAdapter, StructuredRecordIntakeAdapter


class IntakeRegistry:
    def __init__(self):
        self._adapters: dict[IntakeDomain, IntakeAdapter] = {
            IntakeDomain.DOCUMENT: TextIntakeAdapter(IntakeDomain.DOCUMENT, "text/plain"),
            IntakeDomain.KNOWLEDGE_ARCHIVE: TextIntakeAdapter(IntakeDomain.KNOWLEDGE_ARCHIVE, "text/markdown"),
            IntakeDomain.CODE: TextIntakeAdapter(IntakeDomain.CODE, "text/code"),
            IntakeDomain.CONVERSATION: TextIntakeAdapter(IntakeDomain.CONVERSATION, "text/plain"),
            IntakeDomain.EXPERIENCE_STREAM: StructuredRecordIntakeAdapter(IntakeDomain.EXPERIENCE_STREAM),
        }
        self._queue: deque[RawIntake] = deque()

    def register_adapter(self, domain: IntakeDomain, adapter: IntakeAdapter) -> None:
        self._adapters[domain] = adapter

    def submit(self, domain: IntakeDomain, identifier: str, raw: object, current_tick: int) -> None:
        adapter = self._adapters.get(domain)
        if adapter is None:
            raise ValueError(f"no intake adapter registered for domain {domain}")
        self._queue.append(adapter.adapt(identifier, raw, current_tick))

    def submit_raw_intake(self, raw_intake: RawIntake) -> None:
        """Bypass adapters entirely when the caller already has a RawIntake."""
        self._queue.append(raw_intake)

    def drain(self, max_items: int) -> list[RawIntake]:
        items = []
        while self._queue and len(items) < max_items:
            items.append(self._queue.popleft())
        return items

    def __len__(self) -> int:
        return len(self._queue)
