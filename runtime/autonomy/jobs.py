"""A small durable request-to-result queue over SAM's existing chat/agent path.

Only explicit /work goals run. Interrupted jobs are marked interrupted after
restart rather than replaying side effects. One job runs at a time on a local
model, and the normal Brain tool permission checks remain authoritative.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from pathlib import Path

from ..models.events import RuntimeEvent, RuntimeEventKind


class BackgroundWork:
    def __init__(self, chat, router, directory: Path, research_engine=None) -> None:
        self.chat, self.router = chat, router
        self.research_engine = research_engine
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self._lock = asyncio.Lock()
        for path in self.directory.glob("job-*.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
                if job["state"] in {"queued", "running"}:
                    job["state"] = "interrupted"
                    job["detail"] = "SAM restarted before this task finished. Review it before retrying."
                    self._write(job)
                self.jobs[job["id"]] = job
            except (ValueError, KeyError, OSError):
                continue

    def _write(self, job: dict) -> None:
        destination = self.directory / f"{job['id']}.json"
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, destination)

    def start(self, session_id: str, goal: str) -> dict:
        if not goal.strip():
            raise ValueError("Give SAM a goal after /work")
        if len(goal) > 2000:
            raise ValueError("The goal is too long")
        job = {"id": "job-" + uuid.uuid4().hex[:10], "session_id": session_id,
               "goal": goal.strip(), "state": "queued", "created_at": time.time(),
               "detail": "Waiting for the local model", "result": ""}
        self.jobs[job["id"]] = job
        self._write(job)
        task = asyncio.create_task(self._run(job), name=job["id"])
        self.tasks[job["id"]] = task
        task.add_done_callback(lambda done: self.tasks.pop(job["id"], None))
        return dict(job)

    def start_research(self, session_id: str, query: str) -> dict:
        if self.research_engine is None:
            raise ValueError("Internet research is not configured in this SAM runtime")
        query = query.strip()
        if not query:
            raise ValueError("Give SAM a research question after /research")
        if len(query) > 1200:
            raise ValueError("The research question is too long")
        job = {"id": "research-" + uuid.uuid4().hex[:10], "session_id": session_id,
               "goal": query, "kind": "research", "state": "queued", "created_at": time.time(),
               "detail": "Waiting to search the web", "result": "", "sources": []}
        self.jobs[job["id"]] = job
        self._write(job)
        task = asyncio.create_task(self._run(job), name=job["id"])
        self.tasks[job["id"]] = task
        task.add_done_callback(lambda done: self.tasks.pop(job["id"], None))
        return dict(job)

    async def _run(self, job: dict) -> None:
        try:
            async with self._lock:
                if job["state"] == "cancelled":
                    return
                job["state"] = "running"
                job["detail"] = ("Searching and fetching sources" if job.get("kind") == "research"
                                  else "Working through SAM's normal tool path")
                self._write(job)
                if job.get("kind") == "research":
                    job["result"] = await self._run_research(job)
                else:
                    output = await self.chat.handle_text(job["session_id"], job["goal"])
                    job["result"] = output.text or ""
                # A produced reply is a result, not proof that every goal
                # succeeded. The user can inspect what SAM actually did.
                job["state"] = "needs_review"
                job["detail"] = "SAM returned a result. Check it before treating the goal as complete."
        except asyncio.CancelledError:
            job["state"] = "cancelled"
            job["detail"] = "Cancelled by user or runtime shutdown"
            raise
        except Exception as exc:
            job["state"] = "failed"
            job["detail"] = f"{type(exc).__name__}: {exc}"[:350]
        finally:
            self._write(job)
            await self.router.publish(RuntimeEvent(
                kind=RuntimeEventKind.NOTICE, session_id=job["session_id"],
                payload={"activity": "work", "job_id": job["id"],
                         "state": job["state"], "summary": job["detail"]},
            ))

    async def _run_research(self, job: dict) -> str:
        from brain.knowledge_acquisition_mastery.models import KnowledgeDomain, LearningGoal
        query = job["goal"]
        goal = LearningGoal(raw_input=query, topic=query, domain=KnowledgeDomain.GENERAL)
        job["detail"] = "Searching the web"
        self._write(job)
        sources = await self.research_engine.search(
            query, goal, max_results=8,
            on_progress=lambda text: self._research_progress(job, text),
        )
        fetched = []
        for source in sources[:6]:
            content = await self.research_engine.fetch_content(source)
            if content.body.strip():
                fetched.append((source, content))
        job["sources"] = [{"title": source.title, "url": source.url,
                           "words": content.word_count,
                           "provenance": source.metadata.get("fetch_provenance", "real_web")}
                          for source, content in fetched]
        if not fetched:
            return "No readable web sources were found. SAM did not invent a conclusion."
        lines = [f"Research pass completed for: {query}", "", "Sources consulted:"]
        for index, (source, content) in enumerate(fetched, start=1):
            lines.append(f"{index}. [{source.title or source.domain}]({source.url}) — {content.word_count} words")
        lines.append("\nThis is a source-gathering result. Ask SAM to summarize these sources in chat before treating a claim as verified.")
        return "\n".join(lines)

    def _research_progress(self, job: dict, text: str) -> None:
        job["detail"] = text[:350]
        self._write(job)

    def status(self, job_id: str = "") -> list[dict] | dict:
        if job_id:
            return dict(self.jobs[job_id]) if job_id in self.jobs else {"error": "Task not found"}
        return [dict(job) for job in sorted(self.jobs.values(), key=lambda j: j["created_at"], reverse=True)[:15]]

    async def cancel(self, job_id: str) -> bool:
        task = self.tasks.get(job_id)
        if task is None or task.done():
            return False
        job = self.jobs[job_id]
        job["state"] = "cancelled"
        job["detail"] = "Cancelled before completion"
        self._write(job)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return True

    async def stop(self) -> None:
        for job_id in tuple(self.tasks):
            await self.cancel(job_id)
