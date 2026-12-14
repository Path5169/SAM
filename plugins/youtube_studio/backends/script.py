from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Script:
    hook: str
    body: str
    outro: str

    @property
    def text(self) -> str:
        return f"{self.hook}\n\n{self.body}\n\n{self.outro}"


class LocalScriptBackend:
    """Dependency-free baseline script backend.

    It is intentionally deterministic. A future LLM-backed implementation can replace
    this adapter without changing YouTube Studio's job/pipeline contract.
    """
    def generate(self, *, topic: str, brief: str) -> Script:
        topic = " ".join(topic.split()).strip()
        brief = " ".join(brief.split()).strip()
        if not topic and not brief:
            raise ValueError("topic or brief is required")
        subject = topic or brief[:120]
        hook = f"Here is what you need to know about {subject}."
        body = brief or f"This video explains the key ideas, context, and practical takeaways around {subject}."
        outro = "That is the core takeaway. Check the sources and context before acting on the information."
        return Script(hook=hook, body=body, outro=outro)
