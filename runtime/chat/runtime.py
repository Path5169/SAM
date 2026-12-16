"""Handle chat sessions, route requests, and publish replies to the UI."""
from __future__ import annotations

import asyncio
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

from ..contracts.application import (
    ApplicationCompositionLike, RuntimeComponentMissingError,
    get_brain_instance, get_model_gateway, get_presentation_push_api,
)
from ..events.router import EventRouter
from ..interaction.input_processing import InputEvent, normalize_text
from ..interaction.output_processing import (
    OutputEvent, from_brain_response, from_image_generation,
    image_generation_failed, notification, status_update,
)
from ..models.chat import ChatMessage, MessageStatus
from ..models.events import RuntimeEvent, RuntimeEventKind
from ..models.identifiers import InputModality
from ..session.manager import SessionManager

logger = logging.getLogger("runtime.chat")


@dataclass
class PendingAction:
    """Structured approval record; never reconstructed from chat prose."""
    task_id: str
    planned_steps: list[dict[str, Any]]
    affected_resources: list[str]
    risk: str
    approval_required: bool
    resume: Callable[[], Awaitable[str]]


_APPROVAL_RE = re.compile(r"^\s*(?:yes|y|i\s+confirm(?:\s+it)?|go\s+ahead|execute|proceed|approve)\s*[.!]*\s*$", re.I)
_SESSION_APPROVAL_RE = re.compile(r"^\s*(?:always|always\s+allow|allow\s+for\s+this\s+session)\s*[.!]*\s*$", re.I)
_REJECTION_RE = re.compile(r"^\s*(?:no|n|cancel|stop|deny|decline)\s*[.!]*\s*$", re.I)

# Deferred import, same reason as _get_cache() below: runtime.core's
# __init__.py eagerly imports RuntimeOrchestrator ->
# runtime.orchestrator.bootstrap -> ChatRuntime (this very class) --
# importing runtime.core.model_routing at module load time here would
# be a circular import. model_routing.py itself has no such chain
# (stdlib-only), so importing it lazily, at call time, is enough to
# break the cycle without touching runtime.core's own layout.
def _get_model_routing():
    from ..core.model_routing import reset_active_task_type, set_active_task_type
    return set_active_task_type, reset_active_task_type

# Phase 7: response cache (import deferred to avoid circular at module init)
def _get_cache():
    try:
        from ..core.response_cache import get_cache
        return get_cache()
    except Exception:
        return None


def _recent_complete_turns(messages: list[ChatMessage]) -> tuple[tuple[str, str], ...]:
    """Return the newest complete turns that fit a local chat prompt."""
    chosen = []
    remaining = 20000
    for message in reversed(messages):
        if (message.status != MessageStatus.COMPLETE
                or message.role.value not in {"user", "assistant"}
                or not message.content):
            continue
        content = message.content[-min(len(message.content), 6000, remaining):]
        if not content:
            break
        chosen.append((message.role.value, content))
        remaining -= len(content)
        if remaining == 0:
            break
    return tuple(reversed(chosen))


from brain.executive.request_shape import is_multi_step_request as _is_multi_step_request

def _requests_desktop_listing(text: str, previous: list[ChatMessage]) -> bool:
    words = text.lower()
    wants_list = bool(re.search(r"\b(list|show|display)\b", words)
                      and re.search(r"\b(files?|folders?|contents?|items?)\b", words))
    if not wants_list:
        return False
    if re.search(r"\b(don't|do not|never)\s+(?:\w+\s+){0,3}(list|show|display)\b", words):
        return False
    if re.search(r"\b(?:my|the)?\s*desktop\b", words):
        # Do not hijack requests that merely reference a subdirectory under Desktop/
        # (e.g. "list files in C:/Users/me/Desktop/SAM/training").
        if re.search(r"desktop[/\\][^\s]", words):
            return False
        return True
    # A short confirmation may refer to the last Desktop request.
    if not re.search(r"\b(yes|okay|ok|sure|now|please)\b", words):
        return False
    recent_users = [m.content.lower() for m in previous if m.role.value == "user"]
    return any(re.search(r"\bdesktop\b", message) for message in recent_users[-4:])


def _desktop_create_request(text: str) -> tuple[str, str] | None:
    """Recognize explicit, named Desktop file/folder requests."""
    # Speech transcription and hurried typing commonly produce `craete` or
    # `cretae`. Keep this narrow so ordinary conversation still reaches Brain.
    if not re.search(r"\b(?:create|craete|cretae|make|write)\b", text, re.I):
        return None
    if re.search(r"\b(?:don't|do not|never)\s+(?:create|make)\b", text, re.I):
        return None
    match = re.search(r"\b(?:named?|called)\s+(.+?)\s+(?:on|in)\s+(?:my|the)\s+desktop\b", text, re.I)
    if not match:
        return None
    kinds = re.findall(r"\b(file|filed|folder|directory)\b", text[:match.start()], re.I)
    if not kinds:
        return None
    name = match.group(1).strip(" .?!\"'")
    return ("folder" if kinds[-1].lower() in {"folder", "directory"} else "file", name)


def _desktop_file_with_content_request(text: str, previous: list[ChatMessage] | None = None) -> tuple[str, str] | None:
    """Recognize a named Desktop text-file request with inline content."""
    if not re.search(r"\b(?:create|craete|cretae|make|write)\b", text, re.I):
        return None
    if not re.search(r"\b(?:file|txt|text)\b", text, re.I):
        return None
    named = re.search(r"\b(?:named|called)\s+[\"']?([A-Za-z0-9][A-Za-z0-9_. -]*?)[\"']?"
                      r"(?=\s+(?:on|in|from)\s+(?:my|the)\s+desktop\b|\s*,?\s*(?:and|inside|with|containing)\b|\s*,\s*from\b|\s*$)", text, re.I)
    if not named:
        return None
    content_match = re.search(r"\b(?:inside|containing|with)\s+(?:the\s+)?(?:txt|text|file)(?:\s+file)?\s*(?:inside\s+it\s+)?(?:write|put|saying|the text)\s*:?\s*(.+?)\s*$",
                              text, re.I)
    if not content_match:
        content_match = re.search(r"\b(?:inside|containing|with)\s+(?:it\s+)?(?:write|put|saying|the text)\s*:?\s*(.+?)\s*$",
                                  text, re.I)
    if not content_match:
        content_match = re.search(r"\band\s+inside\s+(?:the\s+)?(?:txt|text|file)(?:\s+file)?\s+(?:write|put|saying)\s*:?\s*(.+?)\s*$",
                                  text, re.I)
    if not content_match:
        content_match = re.search(r"\band\s+(?:inside|in it)\s+(?:write|put)\s+(.+?)\s*$",
                                  text, re.I)
    if not content_match:
        return None
    name = named.group(1).strip(" .?!\"'")
    # For an explicit create-file command, Desktop is the user-facing
    # default even when speech/typing omitted the destination. The direct
    # handler below resolves the actual Desktop path; Brain never gets a
    # chance to invent a relative SAM-working-directory path.
    if not name.lower().endswith((".txt", ".text")):
        name += ".txt"
    raw_content = content_match.group(1).strip()
    if (raw_content.startswith('"') and raw_content.endswith('"')) or (raw_content.startswith("'") and raw_content.endswith("'")):
        content = raw_content[1:-1]
    else:
        content = raw_content.strip(" .?!\"'")
    return (name, content) if name and content else None


def _is_autonomous_task_request(text: str) -> tuple[bool, str]:
    """Detect explicit task directives or autonomous development objectives."""
    clean = text.strip()
    match = re.match(r"^/(?:task|objective)\s+(.+)", clean, re.I)
    if match:
        return True, match.group(1).strip()
    match = re.match(r"^(?:task|objective):\s*(.+)", clean, re.I)
    if match:
        return True, match.group(1).strip()
    dev_patterns = [
        r"^(?:please\s+)?prepare\s+(?:my\s+)?development\s+environment",
        r"^(?:please\s+)?fix\s+(?:the\s+)?failing\s+test",
        r"^(?:please\s+)?diagnose\s+and\s+(?:fix|repair)",
        r"^(?:please\s+)?investigate\s+and\s+(?:fix|repair|resolve)",
        r"\b(?:inspect|examine|analyze|check)\s+(?:this\s+)?(?:project|folder|directory|repo)\b",
        r"[A-Za-z]:\\[^\n]+\b(?:inspect|insapect|examine|analyze|audit|summarize)\b",
        r"\b(?:inspect|insapect|examine|analyze|audit|summarize)\b[^\n]*[A-Za-z]:\\",
        r"\b(?:why\s+(?:its\s+|the\s+)?tests?\s+are\s+failing|failing\s+tests?)\b",
        r"\b(?:fix|repair)\s+(?:the\s+)?(?:underlying\s+)?issue\b",
    ]
    for pat in dev_patterns:
        if re.search(pat, clean, re.I):
            return True, clean

    # Compound request involving development, testing, file ops, or autonomous workflows
    if _is_multi_step_request(clean):
        auto_keywords = (
            "pytest", "repo", "repository",
            "failing", "bug", "bugs", "fix", "repair", "debug",
            "refactor", "diagnose", "investigate", "environment",
            "automate", "workflow",
            "file", "folder", "directory", "verify", "script",
        )
        clean_lower = clean.lower()
        if any(re.search(rf"\b{re.escape(kw)}\b", clean_lower) for kw in auto_keywords):
            return True, clean

    return False, clean


def _desktop_inspection_request(text: str) -> str | None:
    """Recognize a named Desktop entry, without routing a real file task to chat."""
    if not re.search(r"\b(?:see|check|inspect|analyse|analyze|read|find|locate)\b", text, re.I):
        return None
    if not re.search(r"\b(?:my|the)\s+desktop\b", text, re.I):
        return None
    match = re.search(r"\b(?:file|folder|directory)\s+(?:named|called)\s+[\"']?([\w .-]+?)"
                      r"[\"']?\s+(?:on|in)\s+(?:my|the)\s+desktop\b", text, re.I)
    if match is None:
        match = re.search(r"\b([\w.-]+)\s+(?:on|in)\s+(?:my|the)\s+desktop\b", text, re.I)
    if match is None:
        return None
    name = match.group(1).strip(" .\"'")
    return name if name and name not in {".", ".."} and not any(c in name for c in "<>:/\\|?*") else None


def _desktop_code_request(text: str) -> str | None:
    """Explicit coding request with a single named Desktop source file."""
    if not re.search(r"\b(?:code|program|script|app|website|html|python|javascript)\b", text, re.I):
        return None
    if not re.search(r"\b(?:create|make|write|build|save)\b", text, re.I):
        return None
    if not re.search(r"\b(?:my|the)\s+desktop\b", text, re.I):
        return None
    match = re.search(r"\b(?:named|called|as)\s+([\w.-]+\.(?:py|js|html|css|c|cpp|java|bat|txt))\b", text, re.I)
    return match.group(1) if match else None


def _screen_request(text: str) -> bool:
    """Route explicit screen questions to real pixels, never generic chat."""
    return bool(re.search(
        r"\b(?:my|the)\s+screen\b|\b(?:this|the)\s+(?:window|desktop)\b",
        text, re.I,
    ) and re.search(r"\b(?:see|look|read|describe|show|what|explain|help)\b", text, re.I))


_FAKE_PERMISSION_RE = re.compile(
    r"(?:would you like (?:me )?to proceed with this action|"
    r"i(?:'ll| will) need to access .{0,60} would you like|"
    r"since i currently don't have direct access)",
    re.I,
)


def _system_introspection_request(text: str) -> tuple[str, dict[str, Any]] | None:
    """Detect explicit local OS/browser introspection requests and map to registered system.* tools."""
    t = text.strip()
    if not t:
        return None
    if re.search(r"\b(?:chrome|edge|brave|browser)\s+extensions?\b|\bextensions?\s+(?:installed|working|enabled)\b", t, re.I):
        browser = "all"
        if re.search(r"\bchrome\b", t, re.I) and not re.search(r"\bedge\b|\bbrave\b", t, re.I):
            browser = "chrome"
        elif re.search(r"\bedge\b", t, re.I) and not re.search(r"\bchrome\b|\bbrave\b", t, re.I):
            browser = "edge"
        elif re.search(r"\bbrave\b", t, re.I):
            browser = "brave"
        return ("system.chrome_extensions", {"browser": browser})

    if re.search(r"\b(?:system\s+health|cpu\s+usage|ram\s+usage|memory\s+usage|vram|gpu\s+(?:usage|status|temp)|battery\s+(?:level|status)|disk\s+space)\b", t, re.I):
        return ("system.health", {})

    if re.search(r"\b(?:running\s+processes|top\s+processes|list\s+processes|what\s+processes\s+are\s+running)\b", t, re.I):
        sort_by = "cpu" if re.search(r"\bcpu\b", t, re.I) else "memory"
        return ("system.processes", {"sort_by": sort_by, "limit": 15})

    if re.search(r"\b(?:installed\s+apps|installed\s+applications|installed\s+programs|list\s+apps)\b", t, re.I):
        return ("system.installed_apps", {"limit": 40})

    if re.search(r"\b(?:listening\s+ports|open\s+ports|network\s+interfaces|my\s+ip\s+address)\b", t, re.I):
        return ("system.network_info", {})

    return None


class ChatRuntime:
    def __init__(self, application: ApplicationCompositionLike, sessions: SessionManager, router: EventRouter) -> None:
        self._application = application
        self._sessions = sessions
        self._router = router
        self.screen_awareness = None  # attached by runtime bootstrap
        self.background_work = None
        self.ambient_jarvis = None
        self.task_engine = None
        self.cognitive_coordinator = None
        self.permission_engine = None
        self.memory_manager = None
        self.effort_policy = None
        self._pending_actions: dict[str, PendingAction] = {}
        from brain.identity.personality import CompanionPersonality
        self._personality = CompanionPersonality()

    def get_effort_profile(self):
        """Return the active EffortProfile (defaults to Balanced level 2)."""
        from ..autonomy.effort_policy import EFFORT_PROFILES, EffortPolicyManager
        if self.effort_policy is None:
            self.effort_policy = EffortPolicyManager()
        if hasattr(self.effort_policy, "get_profile"):
            return self.effort_policy.get_profile()
        return EFFORT_PROFILES[2]

    @staticmethod
    def classify_conversational_intent(text: str) -> str:
        """Distinguish casual chat, thinking aloud, frustration, project continuation, and instructions."""
        t = (text or "").strip().lower()
        if re.search(r"\b(?:continue\s+what\s+we\s+were\s+doing|pick\s+up\s+where\s+we\s+left|resume\s+(?:our|the)\s+project|from\s+yesterday)\b", t):
            return "project_continuation"
        if re.search(r"\b(?:just\s+thinking\s+aloud|wondering\s+if|what\s+if\s+we|brainstorming|an\s+idea)\b", t):
            return "idea_discussion"
        if re.search(r"\b(?:frustrated|annoying|ugh|stuck\s+on\s+this|drives\s+me\s+crazy)\b", t):
            return "frustration"
        if re.search(r"^(?:create|make|write|run|execute|fix|delete|list|check|install|deploy|open|search)\b", t):
            return "instruction"
        return "casual_question"

    def set_pending_action(self, session_id: str, action: PendingAction) -> None:
        """Store the exact plan awaiting approval for this session."""
        self._pending_actions[session_id] = action

    def get_pending_action(self, session_id: str) -> PendingAction | None:
        return self._pending_actions.get(session_id)

    def clear_pending_action(self, session_id: str) -> None:
        self._pending_actions.pop(session_id, None)

    async def handle_text(self, session_id: str, raw_text: str, attachments: list | None = None) -> OutputEvent:
        """The spec's primary capability:
            User: "Hi SAM" -> Brain -> Response -> Chat UI
        """
        input_event = normalize_text(session_id, raw_text)
        return await self._handle_input(input_event, attachments=attachments)

    async def handle_voice_transcript(self, session_id: str, input_event: InputEvent) -> OutputEvent:
        """Same pipeline as handle_text, entered from runtime.voice
        once a transcript is finalized -- chat and voice share one
        Brain-calling path rather than two, so conversation history
        and Brain's own working_memory stay consistent regardless of
        which modality produced the turn.
        """
        return await self._handle_input(input_event)

    async def _handle_input(self, input_event: InputEvent, attachments: list | None = None) -> OutputEvent:
        session = self._sessions.require(input_event.session_id)
        session.touch()

        if input_event.is_command:
            user_msg = ChatMessage.user_message(session.id, input_event.raw)
            self._sessions.append_message(session.id, user_msg)
            await self._router.publish(RuntimeEvent(
                kind=RuntimeEventKind.MESSAGE_CREATED, session_id=session.id,
                payload={"message": user_msg.to_dict()},
            ))

            if input_event.raw.strip().lower() in {"/permissions reset", "/approval reset"}:
                components = getattr(self._application, "agent_system_components", None) or {}
                registry = components.get("registry") if isinstance(components, dict) else None
                policy = getattr(registry, "_execution_policy", None)
                if policy is not None:
                    policy.reset_session_approval()
                if self.permission_engine is not None:
                    self.permission_engine.revoke_approvals()

            output = await self._handle_runtime_command(input_event)
            reply_text = output.text if (output and output.text) else "Command executed."
            asst_msg = ChatMessage.assistant_message(session.id, reply_text)
            self._sessions.append_message(session.id, asst_msg)
            await self._router.publish(RuntimeEvent(
                kind=RuntimeEventKind.MESSAGE_CREATED, session_id=session.id,
                payload={"message": asst_msg.to_dict()},
            ))
            return output

        from ..diagnostics.tracer import (
            trace_input, trace_routing, trace_brain_start,
            trace_brain_complete, trace_brain_error, trace_response, trace_output
        )
        import time as _time

        trace_input(input_event.raw, session.id, modality=input_event.modality.value if hasattr(input_event.modality, 'value') else str(input_event.modality))
        logger.debug("[INPUT] session=%s raw=%r modality=%s", session.id, input_event.raw[:80], input_event.modality)

        user_message = ChatMessage.user_message(session.id, input_event.raw, modality=input_event.modality)
        user_message.attachments = attachments or []
        self._sessions.append_message(session.id, user_message)
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE_CREATED, session_id=session.id,
            payload={"message": user_message.to_dict()},
        ))

        placeholder = ChatMessage.assistant_placeholder(session.id)
        self._sessions.append_message(session.id, placeholder)
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.THOUGHT_STARTED, session_id=session.id,
            payload={"message": placeholder.to_dict()},
        ))
        await self._push_voice_phase(session.id, "processing")

        # Approval replies are resolved against the structured pending record,
        # never sent back through the model to reconstruct what "yes" meant.
        pending = self._pending_actions.get(session.id)
        if pending is not None and (_APPROVAL_RE.match(input_event.raw) or _REJECTION_RE.match(input_event.raw)
                                    or _SESSION_APPROVAL_RE.match(input_event.raw)):
            if _REJECTION_RE.match(input_event.raw):
                self.clear_pending_action(session.id)
                return await self._finish_direct(session, input_event, placeholder,
                                                 "The pending action was cancelled.")
            self.clear_pending_action(session.id)
            try:
                if _SESSION_APPROVAL_RE.match(input_event.raw):
                    components = getattr(self._application, "agent_system_components", None) or {}
                    registry = components.get("registry") if isinstance(components, dict) else None
                    policy = getattr(registry, "_execution_policy", None)
                    if policy is not None:
                        policy.allow_for_session()
                    if self.permission_engine is not None:
                        for step in (pending.planned_steps or []):
                            tool_name = step.get("tool") if isinstance(step, dict) else None
                            if isinstance(tool_name, str) and tool_name.strip():
                                params = step.get("parameters") or step.get("params") or step.get("args") or {}
                                try:
                                    from agent_system.registry import arguments_hash
                                    params_hash = arguments_hash(params if isinstance(params, dict) else {})
                                except Exception:
                                    params_hash = None
                                self.permission_engine.grant_session_approval(
                                    tool_name.strip(), params_hash=params_hash
                                )
                answer = await pending.resume()
            except Exception as exc:
                from agent_system.execution_policy import ApprovalRequired
                if isinstance(exc, ApprovalRequired):
                    return await self._request_tool_approval(session, input_event, placeholder, exc)
                answer = f"I could not execute the approved action: {exc}"
            return await self._finish_direct(session, input_event, placeholder, answer)

        work = self.background_work
        command = input_event.raw.strip()
        if work is not None and command.lower().startswith("/work "):
            goal = command[6:].strip()
            if goal.lower().startswith("/work"):
                return await self._finish_direct(session, input_event, placeholder,
                                                 "Give me one goal after /work.")
            try:
                job = work.start(session.id, goal)
                answer = f"Started {job['id']}: {job['goal']}. Use /tasks to see progress."
            except ValueError as exc:
                answer = str(exc)
            return await self._finish_direct(session, input_event, placeholder, answer)
        if work is not None and command.lower().startswith("/research "):
            query = command[10:].strip()
            try:
                job = work.start_research(session.id, query)
                answer = (f"Started background research {job['id']}: {job['goal']}. "
                          "Use /tasks to see progress and /task JOB_ID to read the sources.")
            except ValueError as exc:
                answer = str(exc)
            return await self._finish_direct(session, input_event, placeholder, answer)
        # Layer 4 Unified TaskEngine Promotion & Commands
        if self.task_engine is not None:
            raw_stripped = input_event.raw.strip()
            raw_lower = raw_stripped.lower()

            if raw_lower in {"/tasks", "/task list"}:
                lines = []
                tasks = self.task_engine.store.list_tasks(limit=15)
                if tasks:
                    lines.append("**Autonomous Tasks:**")
                    for t in tasks:
                        lines.append(f"- `[{t.task_id}]` ({t.status.value}) — {t.objective[:80]}")
                if self.background_work is not None:
                    jobs = self.background_work.status()
                    if jobs:
                        lines.append("**Background Jobs:**")
                        for job in jobs[:15]:
                            lines.append(f"- `[{job['id']}]` ({job['state']}) — {job['goal'][:80]}")
                msg = "\n".join(lines) if lines else "No autonomous tasks or background jobs recorded yet."
                return await self._finish_direct(session, input_event, placeholder, msg)

            if raw_lower.startswith("/task stop ") or raw_lower.startswith("/task cancel "):
                tid = raw_stripped.split()[-1]
                stopped = self.task_engine.cancel_task(tid)
                if not stopped and self.background_work is not None:
                    stopped = await self.background_work.cancel(tid)
                msg = f"Task `[{tid}]` cancelled." if stopped else f"Could not cancel task `[{tid}]`."
                return await self._finish_direct(session, input_event, placeholder, msg)

            if raw_lower.startswith("/task approve "):
                tid = raw_stripped.split()[-1]
                try:
                    target_task = self.task_engine.store.get_task(tid)
                    pending_meta = (target_task.metadata.get("pending_approval") if target_task else None) or {}
                    tool_to_approve = pending_meta.get("tool")
                    self.task_engine.approve_task(tid, tool_name=tool_to_approve, approver=f"chat_{session.id}")
                    resumed = await self.task_engine.execute_task(tid)
                    msg_lines = [
                        f"### Autonomous Task [{resumed.task_id}] — Approved & {resumed.status.value.upper()}",
                    ]
                    if resumed.observed_result:
                        msg_lines.append(f"**Result:**\n```\n{resumed.observed_result}\n```")
                    if resumed.error:
                        msg_lines.append(f"**Notice / Error:** {resumed.error}")

                    from autonomy.task_engine.models import TaskState
                    if resumed.status == TaskState.AWAITING_APPROVAL or str(resumed.status.value).upper() == "AWAITING_APPROVAL":
                        self._arm_task_approval(session, resumed)
                        next_meta = resumed.metadata.get("pending_approval") or {}
                        next_tool = next_meta.get("tool", "consequential_tool")
                        msg_lines.append(f"> **Authorization Required:** Reply **'yes'** or run `/task approve {resumed.task_id}` to authorize `{next_tool}`.")
                    msg = "\n\n".join(msg_lines)
                except Exception as exc:
                    msg = f"Failed to approve task `[{tid}]`: {exc}"
                return await self._finish_direct(session, input_event, placeholder, msg)

            if raw_lower.startswith("/task deny "):
                tid = raw_stripped.split()[-1]
                try:
                    self.task_engine.deny_task(tid, reason="Denied by user")
                    msg = f"Task `[{tid}]` has been denied and cancelled."
                except Exception as exc:
                    msg = f"Failed to deny task `[{tid}]`: {exc}"
                return await self._finish_direct(session, input_event, placeholder, msg)

            if raw_lower.startswith("/task status ") or (raw_lower.startswith("/task ") and len(raw_stripped.split()) == 2 and raw_stripped.split()[1].startswith("task_")):
                tid = raw_stripped.split()[-1]
                t = self.task_engine.store.get_task(tid)
                if not t:
                    msg = f"Task `[{tid}]` not found."
                else:
                    msg = f"**Task [{t.task_id}]**\nStatus: `{t.status.value}`\nObjective: {t.objective}\nRisk: `{t.risk_level}`"
                return await self._finish_direct(session, input_event, placeholder, msg)

            is_task, clean_objective = _is_autonomous_task_request(input_event.raw)
            if is_task:
                return await self._handle_autonomous_task(session, input_event, placeholder, clean_objective)

        if work is not None and command.lower() == "/tasks":
            jobs = work.status()
            answer = ("No background tasks yet." if not jobs else "Recent tasks:\n" +
                      "\n".join(f"{job['id']}: {job['state']} — {job['goal'][:85]}"
                                for job in jobs))
            return await self._finish_direct(session, input_event, placeholder, answer)
        if work is not None and command.lower().startswith("/task "):
            parts = command.split()
            if len(parts) == 3 and parts[1].lower() == "stop":
                answer = ("Stopping task." if await work.cancel(parts[2]) else
                          "That task is not running.")
            elif len(parts) == 2:
                job = work.status(parts[1])
                answer = (f"{job['id']}: {job['state']}. {job['detail']}\n"
                          f"Result: {job['result'][:1200]}" if "id" in job else "Task not found.")
            else:
                answer = "Use /task JOB_ID or /task stop JOB_ID."
            return await self._finish_direct(session, input_event, placeholder, answer)

        jarvis = self.ambient_jarvis
        raw_cmd = input_event.raw.strip().lower()
        if jarvis is not None:
            if raw_cmd in {"/autonomy", "/autonomy status", "/jarvis", "/jarvis status"}:
                st = jarvis.status()
                lines = [
                    f"SAM Autonomy: {st['mode']}",
                    f"Proactive Running: {st.get('proactive_running')} | Event Listener Active: {st.get('event_listener_active')}",
                    f"Operational State: {st.get('operational_state')} | Channel Available: {st.get('communication_channel_available')}",
                    f"TTS Operational: {st.get('tts_operational')}" + (f" (error: {st['tts_last_error']})" if st.get('tts_last_error') else ""),
                    f"Quiet Mode: {st.get('quiet_mode')} | Focus Mode: {st.get('focus_mode')}",
                    f"Last Decision: {st.get('last_decision')} ({st.get('last_decision_reason') or 'none'})",
                    f"Policy: {st['policy']}",
                    f"Voice Announcements: {'Enabled' if st['voice_announcements'] else 'Disabled'}",
                ]
                if st.get('battery_percent') is not None:
                    plugged = "plugged in" if st.get('battery_plugged') else "on battery"
                    lines.append(f"Battery: {st['battery_percent']}% ({plugged})")
                if st.get('ram_used_percent') is not None:
                    lines.append(f"RAM Utilization: {st['ram_used_percent']}%")
                return await self._finish_direct(session, input_event, placeholder, "\n".join(lines))
            elif raw_cmd in {"/briefing", "/brief", "/jarvis brief", "/jarvis briefing"}:
                brief = jarvis.generate_briefing()
                await jarvis.notify_and_speak(brief, title="Jarvis Briefing", session_id=session.id, speak=jarvis.voice_enabled)
                return await self._finish_direct(session, input_event, placeholder, brief)
            elif raw_cmd in {"/focus on", "/focus off"}:
                enabled = raw_cmd.endswith("on")
                jarvis.proactive.policy.focus_mode = enabled
                jarvis.proactive._save()
                msg = "Focus mode enabled, Sir. Non-urgent suggestions will wait for a natural pause." if enabled else "Focus mode disabled."
                return await self._finish_direct(session, input_event, placeholder, msg)
            elif raw_cmd in {"/quiet on", "/quiet off"}:
                enabled = raw_cmd.endswith("on")
                jarvis.proactive.policy.quiet_mode = enabled
                jarvis.proactive._save()
                msg = "Quiet mode enabled. Proactive voice/chat interruptions are muted except urgent alerts." if enabled else "Quiet mode disabled."
                return await self._finish_direct(session, input_event, placeholder, msg)

        screen = self.screen_awareness
        if screen is not None:
            command = input_event.raw.strip().lower()
            remote = session.client_meta.get("remote")
            address = remote[0] if isinstance(remote, (tuple, list)) and remote else remote
            local = address in {None, "127.0.0.1", "::1", "localhost"}
            if command == "/screen cancel":
                screen.cancel_clicks(session.id)
                return await self._finish_direct(session, input_event, placeholder,
                                                 "Pending visual clicks cancelled.")
            if command.startswith("/screen confirm "):
                answer = (await screen.confirm_click(session.id, command.split()[-1])
                          if local else "Visual actions require a local connection.")
                return await self._finish_direct(session, input_event, placeholder, answer)
            match = re.match(r"/screen click\s+(.+)", input_event.raw, re.I)
            if match is None:
                match = re.match(r"(?:please\s+)?click\s+(.+?)\s+on\s+(?:my|the)\s+screen[.?!]*$",
                                 input_event.raw, re.I)
            if match is not None:
                answer = (await screen.propose_click(session.id, match.group(1))
                          if local else "Visual actions require a local connection.")
                return await self._finish_direct(session, input_event, placeholder, answer)
            if command in {"/screen on", "/screen off", "/screen status"}:
                if not local:
                    return await self._finish_direct(session, input_event, placeholder,
                                                     "Screen controls require a local connection.")
                if command != "/screen status":
                    await screen.set_enabled(command == "/screen on")
                state = screen.status()
                answer = (f"Screen awareness is {'on' if state['enabled'] else 'off'}. "
                          f"Active window: {state['window'] or 'unknown'}. "
                          f"Local visual understanding: {'configured' if state['vision_ready'] else 'unavailable'}.")
                return await self._finish_direct(session, input_event, placeholder, answer)
            if _screen_request(input_event.raw):
                answer = (await screen.describe(input_event.raw) if local else
                          "Screen viewing requires a local connection.")
                return await self._finish_direct(session, input_event, placeholder, answer)

        # Rating-based curation commands (/rate <1-5> [note], /curate [stats|export])
        rate_match = re.match(r"^/rate\s+([1-5])(?:\s+(.+))?$", input_event.raw.strip(), re.I)
        if rate_match:
            from training.curation import get_default_curation_store
            rating = int(rate_match.group(1))
            note = (rate_match.group(2) or "").strip()
            msgs = list(getattr(session.conversation, "messages", []) or [])
            last_asst = None
            last_user = None
            for idx in range(len(msgs) - 1, -1, -1):
                m = msgs[idx]
                if m.id == placeholder.id or m.status != MessageStatus.COMPLETE:
                    continue
                if m.role.value == "assistant" and (m.content or "").strip() and last_asst is None:
                    last_asst = m
                    for j in range(idx - 1, -1, -1):
                        if msgs[j].role.value == "user" and (msgs[j].content or "").strip():
                            last_user = msgs[j]
                            break
                    break
            if last_user is None or last_asst is None:
                return await self._finish_direct(
                    session, input_event, placeholder,
                    "No completed user/assistant turn found in this session to rate yet.",
                )
            store = get_default_curation_store()
            entry = store.record_rating(
                user_prompt=last_user.content,
                assistant_response=last_asst.content,
                rating=rating,
                session_id=session.id,
                message_id=last_asst.id,
                feedback_note=note,
            )
            stats = store.stats()
            curated_label = "curated for fine-tuning" if entry.curated else "saved (not curated)"
            return await self._finish_direct(
                session, input_event, placeholder,
                f"Rated {entry.rating}/5 ({curated_label}, id=`{entry.entry_id}`). "
                f"Dataset now has {stats['curated']} curated / {stats['total']} total rated turns (avg {stats['avg_rating']}/5).",
            )

        curate_match = re.match(r"^/curate(?:\s+(stats|export(?:\s+dpo)?))?$", input_event.raw.strip(), re.I)
        if curate_match:
            from training.curation import get_default_curation_store
            sub = (curate_match.group(1) or "stats").strip().lower()
            store = get_default_curation_store()
            if sub.startswith("export"):
                if "dpo" in sub:
                    res = store.export_dpo_pairs()
                    return await self._finish_direct(
                        session, input_event, placeholder,
                        f"Exported {res['count']} DPO preference pair(s) to `{res['output_path']}`.",
                    )
                res = store.export_sft_jsonl(min_rating=4, include_previously_exported=True)
                return await self._finish_direct(
                    session, input_event, placeholder,
                    f"Exported {res['count']} curated SFT example(s) (rating >= 4) to `{res['output_path']}`.",
                )
            stats = store.stats()
            return await self._finish_direct(
                session, input_event, placeholder,
                f"Curation stats: {stats['curated']} curated / {stats['total']} total rated turns, "
                f"avg rating {stats['avg_rating']}/5, total exports {stats['total_exports']}. "
                f"DB: `{stats['db_path']}`.",
            )

        # Explicit ephemeral clipboard trigger ("look at what I just copied", "check my clipboard")
        if re.search(r"\b(?:what\s+i\s+(?:just\s+)?copied|check\s+(?:my\s+)?clipboard|look\s+at\s+(?:my\s+)?clipboard)\b", input_event.raw, re.I):
            try:
                from perception.ephemeral_input import read_clipboard_on_request
                cap = read_clipboard_on_request(explicit_trigger=True)
                preview = cap.text[:1500] if cap.text else "(clipboard is empty)"
                note = f" (redacted {cap.redaction_count} secret(s))" if cap.redaction_count else ""
                return await self._finish_direct(
                    session, input_event, placeholder,
                    f"**Clipboard (`{cap.content_type}`){note}:**\n```\n{preview}\n```",
                )
            except Exception as exc:
                return await self._finish_direct(
                    session, input_event, placeholder,
                    f"Could not read clipboard: {exc}",
                )

        # Compound requests skip every single-intent shortcut below and go to
        # Brain's AgentLoop (see _is_multi_step_request).
        _compound = _is_multi_step_request(input_event.raw)

        sys_req = None if _compound else _system_introspection_request(input_event.raw)
        if sys_req is not None:
            components = getattr(self._application, "agent_system_components", None) or {}
            registry = components.get("registry") if isinstance(components, dict) else None
            if registry is not None and registry.get(sys_req[0]) is not None:
                return await self._handle_system_introspection(
                    session, input_event, placeholder, registry, sys_req[0], sys_req[1],
                )

        inspect_name = None if _compound else _desktop_inspection_request(input_event.raw)
        if inspect_name is not None:
            return await self._inspect_desktop_entry(session, input_event, placeholder, inspect_name)

        if not _compound and _requests_desktop_listing(input_event.raw, session.conversation.messages[:-2]):
            return await self._list_desktop(session, input_event, placeholder)
        code_name = None if _compound else _desktop_code_request(input_event.raw)
        if code_name is not None:
            return await self._create_code_file_on_desktop(session, input_event, placeholder, code_name)
        content_request = None if _compound else _desktop_file_with_content_request(
            input_event.raw, session.conversation.messages[:-2],
        )
        if content_request is not None:
            return await self._create_text_file_on_desktop(
                session, input_event, placeholder, *content_request,
            )
        create_request = None if _compound else _desktop_create_request(input_event.raw)
        if create_request is not None:
            return await self._create_on_desktop(session, input_event, placeholder, *create_request)

        image_attachments = [
            att for att in (attachments or [])
            if isinstance(att, dict) and att.get("type") == "image" and att.get("data_b64")
        ]
        if image_attachments:
            return await self._handle_image_analysis(session, input_event, placeholder, image_attachments)

        # Model-orchestrator routing: classify the turn ONCE, against the
        # real user text (see this module's docstring for why classifying
        # here, not inside the LLM caller, is load-bearing). Any failure
        # here (model_orchestrator not composed, no router, a classifier
        # bug) is swallowed and chat proceeds exactly as it did before
        # this feature existed -- routing is additive, never a new way
        # for ordinary chat to break.
        task_type = None
        _task_type_enum = None
        gateway = None
        try:
            from model_orchestrator import TaskType as _task_type_enum
            gateway = get_model_gateway(self._application)
            task_router = getattr(gateway, "router", None) if gateway is not None else None
            if task_router is not None:
                classification = task_router.classify(input_event.raw)
                task_type = classification.task_type
                trace_routing(
                    f"task_router classified as "
                    f"{getattr(task_type, 'value', task_type)} ({classification.reason})",
                    session.id,
                )
        except Exception as exc:
            logger.debug("chat model routing classification skipped (non-fatal): %r", exc)
            task_type = None

        # TaskType.IMAGE_GENERATION is text-in/image-out -- not
        # LLMCaller-shaped (brain.llm is text-in/text-out) -- so it never
        # reaches brain.think() at all; it dispatches straight to
        # ModelGateway.generate_image(). TaskType.VISION (image-in) is
        # deliberately NOT handled here: ChatMessage/InputModality have
        # no way for an image to reach this method today (see
        # runtime.models.chat.ChatMessage's attachments field docstring)
        # -- that's separate, larger work, not a gap in this branch.
        if (task_type is not None and gateway is not None
                and _task_type_enum is not None and task_type == _task_type_enum.IMAGE_GENERATION):
            return await self._handle_image_generation(session, input_event, placeholder, gateway)

        try:
            brain = get_brain_instance(self._application)
        except RuntimeComponentMissingError as exc:
            trace_brain_error(exc, session.id)
            return await self._fail_placeholder(session.id, placeholder, str(exc))

        trace_routing(f"brain.think({input_event.raw[:40]!r})", session.id)
        trace_brain_start(session.id)
        _t0 = _time.monotonic()
        from ..core.turn_model_trace import clear_model_trace, get_model_trace
        clear_model_trace()

        # Only complete turns from this session belong in the prompt.
        # The current user message and thinking placeholder are already in
        # the conversation, so leave them out of the history slice.
        from brain.executive.turn_context import set_recent_turns, reset_recent_turns
        prior_turns = _recent_complete_turns(session.conversation.messages[:-2])
        complete_messages = [m for m in session.conversation.messages[:-2]
                             if m.status == MessageStatus.COMPLETE and m.content
                             and m.role.value in {"user", "assistant"}]
        if len(complete_messages) > len(prior_turns):
            memory = getattr(brain, "long_term_memory", None)
            if memory is not None and hasattr(memory, "recall_chat_turns"):
                try:
                    query = " ".join([m.content for m in complete_messages[-4:]
                                      if m.role.value == "user"] + [input_event.raw])
                    recalled = await asyncio.to_thread(
                        memory.recall_chat_turns, session.id,
                        session.conversation.id, query, limit=4,
                    )
                    recent = set(prior_turns)
                    older = []
                    for user, assistant in recalled:
                        if ("user", user) in recent and ("assistant", assistant) in recent:
                            continue
                        older.extend((("user", user[-350:]), ("assistant", assistant[-350:])))
                    prior_turns = tuple(older) + prior_turns
                except Exception:
                    logger.warning("conversation memory recall failed", exc_info=True)

        # Cross-session / post-restart long-term memory recall via MemoryManager
        _mem_mgr = getattr(self, "memory_manager", None)
        if _mem_mgr is not None and hasattr(_mem_mgr, "recall"):
            try:
                ltm_res = await asyncio.to_thread(_mem_mgr.recall, input_event.raw, limit=4)
                ltm_items = getattr(ltm_res, "items", None) or []
                existing_text = "\n".join(c for _, c in prior_turns)
                recalled_notes = []
                for item in ltm_items:
                    content = str(getattr(item, "content", "") or "").strip()
                    if content and content not in existing_text:
                        recalled_notes.append(("assistant", f"[Recalled long-term memory ({item.source_tier})]: {content[:400]}"))
                if recalled_notes:
                    prior_turns = tuple(recalled_notes) + prior_turns
            except Exception:
                logger.debug("MemoryManager recall skipped (non-fatal)", exc_info=True)

        # Cached text from a previous turn has no conversational context.
        # Use it only when this session has no earlier messages.
        _cache = _get_cache()
        _cached_response = _cache.lookup(session.id, input_event.raw) if _cache and not prior_turns else None
        if _cached_response:
            logger.debug("[CACHE HIT] session=%s query_len=%d", session.id, len(input_event.raw))
            response_text = _cached_response
        else:
            initial_step = {
                "type": "task_phase",
                "phase": "reasoning",
                "status": "running",
                "detail": "Analyzing objective and planning next verified action...",
            }
            placeholder.thought_steps.append(initial_step)
            await self._router.publish(RuntimeEvent(
                kind=RuntimeEventKind.THOUGHT_PROGRESS,
                session_id=session.id,
                payload={"message_id": placeholder.id, "step": initial_step},
                source="brain",
            ))

            try:
                response_text = await self._run_brain_with_context(
                    session, input_event, placeholder, brain, task_type, prior_turns,
                )
            except Exception as exc:  # Brain.think() raising is real application data, not a runtime bug to hide
                from agent_system.execution_policy import ApprovalRequired
                if isinstance(exc, ApprovalRequired):
                    logger.info("Tool approval required for session=%s: %s", session.id, exc)
                    return await self._request_tool_approval(
                        session, input_event, placeholder, exc,
                        task_type=task_type, prior_turns=prior_turns,
                    )
                trace_brain_error(exc, session.id)
                logger.exception("brain.think() raised for session=%s", session.id)
                return await self._fail_placeholder(session.id, placeholder, f"Brain.think() raised: {exc!r}")
            # Store in cache (best-effort, non-conversational queries only; never cache fake permission prose)
            if _cache and response_text and not prior_turns and not _FAKE_PERMISSION_RE.search(response_text):
                _cache.store(session.id, input_event.raw, response_text)

        _dur = _time.monotonic() - _t0
        placeholder.duration_s = round(_dur, 2)
        trace_brain_complete(response_text, session.id, _dur)

        # Phase 6: mark followup in experience consolidator (best-effort)
        try:
            ec = getattr(brain, "experience_consolidator", None)
            if ec is not None:
                ec.mark_followup(session.id)
        except Exception:
            pass

        # KG population bridge: grow the knowledge graph from this turn
        # Uses think_with_kg_sync if available (added in brain maturation),
        # otherwise the response text is already produced by think().
        _kg_sync_fn = getattr(brain, "think_with_kg_sync", None)
        if _kg_sync_fn is not None and response_text:
            try:
                kg_svc = getattr(brain, "knowledge_graph_service", None)
                if kg_svc is not None:
                    # Extract likely topic from input for KG seeding
                    words = input_event.raw.split()
                    skip = {"what","how","why","when","where","is","are","the","a","an",
                            "write","explain","describe","tell","me","about","can","you","please"}
                    topic_words = [w.strip(".,?!") for w in words if w.strip(".,?!").lower() not in skip and len(w) > 3]
                    if topic_words:
                        topic = " ".join(topic_words[:3]).title()
                        kg_svc.populate_from_thought(topic, domain="conversation",
                                                      summary=input_event.raw[:120])
            except Exception:
                pass  # KG population is best-effort

        # Progress event: let UI know response is ready
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.THOUGHT_PROGRESS, session_id=session.id,
            payload={"text": response_text, "complete": True, "duration_s": round(_dur, 3)},
        ))

        used_model = get_model_trace()
        voice_mode = input_event.modality == InputModality.VOICE
        ctx_kind = self._personality.classify_context(input_event.raw)
        formatted_text = self._personality.format_message(
            response_text, context=ctx_kind, voice_mode=voice_mode,
        )
        output = from_brain_response(session.id, formatted_text, voice=voice_mode)
        trace_response(output.text, session.id, kind=output.kind.value)

        placeholder.content = output.text
        placeholder.status = MessageStatus.COMPLETE
        memory = getattr(brain, "long_term_memory", None)
        if memory is not None and hasattr(memory, "remember_chat_turn"):
            try:
                import asyncio as _asyncio
                await _asyncio.to_thread(
                    memory.remember_chat_turn, session.id, session.conversation.id,
                    input_event.raw, output.text,
                )
            except Exception:
                logger.warning("conversation memory write failed", exc_info=True)
        elif getattr(self, "memory_manager", None) is not None:
            try:
                import asyncio as _asyncio
                meta = {"session_id": session.id, "conversation_id": session.conversation.id}
                await _asyncio.to_thread(self.memory_manager.remember_turn, "user", input_event.raw, meta)
                await _asyncio.to_thread(self.memory_manager.remember_turn, "assistant", output.text, meta)
            except Exception:
                logger.warning("MemoryManager turn persistence failed", exc_info=True)
        await self._maybe_learn_from_turn(brain, input_event.raw)
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.THOUGHT_COMPLETE, session_id=session.id,
            payload={"message": placeholder.to_dict()},
        ))
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE_UPDATED, session_id=session.id,
            payload={"message": placeholder.to_dict()},
        ))
        await self._push_voice_phase(session.id, "idle")
        trace_output("EventRouter → WebSocket", session.id)

        return output

    async def _run_brain_with_context(self, session, input_event: InputEvent,
                                      placeholder: ChatMessage, brain,
                                      task_type, prior_turns) -> str:
        """Run brain.think() with turn_context, model_routing, progress, and screen_tool_allowed bound."""
        from brain.executive.turn_context import (
            set_recent_turns, reset_recent_turns,
            set_progress_callback, reset_progress_callback,
        )
        from ..awareness.service import screen_tool_allowed

        history_token = set_recent_turns(prior_turns)
        set_active_task_type, reset_active_task_type = _get_model_routing()
        routing_token = set_active_task_type(task_type)

        def _handle_agent_progress(payload: dict) -> None:
            if isinstance(payload, dict):
                placeholder.thought_steps.append(payload)
            self._router.publish_soon(RuntimeEvent(
                kind=RuntimeEventKind.THOUGHT_PROGRESS,
                session_id=session.id,
                payload={"message_id": placeholder.id, "step": payload},
                source="agent_loop",
            ))

        progress_token = set_progress_callback(_handle_agent_progress)
        remote = session.client_meta.get("remote")
        address = remote[0] if isinstance(remote, (tuple, list)) and remote else remote
        screen_token = screen_tool_allowed.set(address in {None, "127.0.0.1", "::1", "localhost"})
        try:
            self._sync_live_self_model(brain)
            prompt_text = input_event.raw
            project_id = None
            if self.classify_conversational_intent(prompt_text) == "project_continuation" and self.memory_manager is not None:
                proj = self.memory_manager.resolve_project_continuation()
                if proj is not None:
                    project_id = proj.get("project_id")
                    self.memory_manager.set_focus(f"Continuing project {proj.get('name', proj.get('project_id'))}")
                    issues = ", ".join(proj.get("issues") or []) or "none recorded"
                    features = ", ".join(proj.get("features") or []) or "none recorded"
                    prompt_text = (
                        f"[Verified Project Context: {proj.get('name')} ({proj.get('project_id')}) | "
                        f"Status: {proj.get('status')} | Features: {features} | Open issues: {issues}]\n"
                        f"{prompt_text}"
                    )
            try:
                from agent_system.registry import invocation_scope
                from security.permission_engine import DataTrustLevel
                scope = invocation_scope(project_id=project_id, trust_level=DataTrustLevel.USER)
            except Exception:
                from contextlib import nullcontext
                scope = nullcontext()
            with scope:
                return await brain.think(prompt_text, role="user")
        finally:
            screen_tool_allowed.reset(screen_token)
            reset_progress_callback(progress_token)
            reset_active_task_type(routing_token)
            reset_recent_turns(history_token)

    def _sync_live_self_model(self, brain) -> None:
        """Populate Brain.self_model with SAM's live operational state before deliberation."""
        sm = getattr(brain, "self_model", None)
        if sm is None or not hasattr(sm, "update_operational_state"):
            return
        try:
            components = getattr(self._application, "agent_system_components", None) or {}
            registry = components.get("registry") if isinstance(components, dict) else None
            all_tools = [s.name for s in registry.all()] if registry and hasattr(registry, "all") else []
            families = sorted({n.split(".")[0] for n in all_tools if "." in n or n == "execute_app_action"})

            pe = self.permission_engine
            autonomy_mode = getattr(getattr(pe, "autonomy_mode", None), "value", "auto") if pe else "auto"
            emergency_stopped = bool(getattr(pe, "emergency_stopped", False)) if pe else False

            connected_ints: list[str] = []
            disconnected_ints: list[str] = []
            integration_feed_summary: list[str] = []
            try:
                im = getattr(self._application, "integration_manager", None)
                if im is not None:
                    _exec = getattr(brain, "executive", None)
                    _planner = getattr(_exec, "_planner", None) or getattr(_exec, "planner", None) or getattr(brain, "_planner", None)
                    if _planner is not None and getattr(_planner, "_integration_manager", None) is None:
                        _planner._integration_manager = im
                    if hasattr(im, "list_integrations"):
                        for item in im.list_integrations():
                            label = item.get("name") or item.get("id") or ""
                            if item.get("connected"):
                                acct = str(item.get("account_label") or "").strip()
                                if item.get("id") == "sam_mailbox" and acct:
                                    label = f"{label} - SAM's OWN mailbox <{acct}> (sam_mail.* tools)"
                                elif item.get("id") == "gmail" and acct:
                                    label = f"{label} <{acct}> (gmail.* tools)"
                                connected_ints.append(label)
                            else:
                                disconnected_ints.append(label)
                    if hasattr(im, "get_context_summary"):
                        integration_feed_summary = im.get_context_summary(limit=8)
            except Exception:
                pass

            active_tasks = 0
            awaiting_approval = 0
            if self.task_engine is not None and hasattr(self.task_engine, "store"):
                try:
                    for t in self.task_engine.store.list_tasks(limit=20):
                        st = getattr(t.status, "value", str(t.status))
                        if st == "AWAITING_APPROVAL":
                            awaiting_approval += 1
                        elif st not in {"COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED", "VERIFICATION_FAILED", "INTERRUPTED"}:
                            active_tasks += 1
                except Exception:
                    pass

            ambient_obs: list[str] = []
            if self.ambient_jarvis is not None and hasattr(self.ambient_jarvis, "recent_observations"):
                ambient_obs = [o.get("summary", "") for o in self.ambient_jarvis.recent_observations(min_relevance="medium", limit=3) if o.get("summary")]

            available_models: list[str] = []
            resident_model = ""
            gw = self.model_gateway or getattr(self._application, "model_gateway", None)
            if gw is not None:
                slots = getattr(gw, "_slots", None)
                if isinstance(slots, dict):
                    available_models = [getattr(s, "ollama_name", k) for k, s in slots.items()]
                if hasattr(gw, "status"):
                    try:
                        st = gw.status()
                        resident_model = str(st.get("resident_model") or "")
                    except Exception:
                        pass
                if not resident_model and hasattr(gw, "current_kwargs"):
                    try:
                        resident_model = str((gw.current_kwargs() or {}).get("model") or "")
                    except Exception:
                        pass

            voice_status = "unavailable"
            vr = getattr(self, "voice_runtime", None) or getattr(self._application, "voice_runtime", None)
            if vr is not None:
                eng = getattr(vr, "engine", None)
                if eng is not None and getattr(eng, "is_available", lambda: False)():
                    tts = getattr(eng, "local_tts_backend", "local TTS")
                    voice_status = f"available ({type(eng).__name__}, {tts})"
                else:
                    voice_status = f"disabled ({type(eng).__name__ if eng else 'none'})"

            sm.update_operational_state({
                "autonomy_mode": autonomy_mode,
                "emergency_stopped": emergency_stopped,
                "tool_count": len(all_tools),
                "tool_families": families,
                "connected_integrations": connected_ints,
                "disconnected_integrations": disconnected_ints,
                "integration_feed_summary": integration_feed_summary,
                "available_models": available_models,
                "resident_model": resident_model,
                "voice_status": voice_status,
                "browser_status": "available (CDP browser.* + api.fetch_webpage)" if any(t.startswith("browser.") for t in all_tools) else "fetch-only",
                "active_tasks": active_tasks,
                "awaiting_approval": awaiting_approval,
                "recent_ambient_observations": ambient_obs,
            })
        except Exception:
            pass

    async def _request_tool_approval(self, session, input_event: InputEvent,
                                     placeholder: ChatMessage, request,
                                     *, task_type=None, prior_turns=()) -> OutputEvent:
        """Pause any protected tool call and expose its exact payload to UI."""
        components = getattr(self._application, "agent_system_components", None) or {}
        registry = components.get("registry") if isinstance(components, dict) else None
        policy = getattr(registry, "_execution_policy", None)
        if registry is None or policy is None:
            return await self._fail_placeholder(
                session.id, placeholder, "Approval is required, but the policy bridge is unavailable.",
            )

        async def resume():
            tool_name = getattr(request, "tool_name", "") or ""
            approval_token = policy.allow_for_task(tool_name or "*")
            if self.permission_engine is not None and tool_name:
                self.permission_engine.grant_task_approval(tool_name)
            try:
                # Resume the original workflow. The approved tool remains
                # allowed for this active workflow, so its create/write/read/
                # verify sequence does not ask repeatedly.
                brain = get_brain_instance(self._application)
                return await self._run_brain_with_context(
                    session, input_event, placeholder, brain, task_type, prior_turns,
                )
            finally:
                # Approval is never a permanent global bypass for unrelated
                # future tasks.
                policy.reset_task_approval(approval_token)
                if self.permission_engine is not None and tool_name:
                    self.permission_engine.task_approved_tools.discard(tool_name)

        args_text = ", ".join(f"{key}={value!r}" for key, value in request.kwargs.items())
        self.set_pending_action(session.id, PendingAction(
            task_id=placeholder.id,
            planned_steps=[{"tool": request.tool_name, "args": request.kwargs}],
            affected_resources=[str(value) for key, value in request.kwargs.items()
                                if key in {"path", "destination", "command", "url"}],
            risk=request.risk_tier, approval_required=True, resume=resume,
        ))
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.NOTICE, session_id=session.id,
            payload={
                "approval_required": True, "approval_id": placeholder.id,
                "summary": f"Permission required to run {request.tool_name}",
                "title": "SAM requests permission to run an action",
                "detail": f"{request.tool_name}({args_text})", "risk": request.risk_tier,
            },
        ))
        return await self._finish_direct(
            session, input_event, placeholder,
            f"I need your permission to run {request.tool_name}. Use the approval popup or reply YES to continue.",
        )

    async def _create_code_file_on_desktop(self, session, input_event: InputEvent,
                                           placeholder: ChatMessage, name: str) -> OutputEvent:
        """Generate, write and verify one requested source file."""
        from ..core.model_routing import set_active_task_type, reset_active_task_type
        from ..core.turn_model_trace import clear_model_trace, get_model_trace
        from ..contracts.application import get_brain_instance
        clear_model_trace()
        try:
            from model_orchestrator import TaskType
            coding_task_type: Any = TaskType.CODING_LLM
        except ImportError:
            coding_task_type = "coding"
        token = set_active_task_type(coding_task_type)
        try:
            brain = get_brain_instance(self._application)
            answer = await brain.think(input_event.raw + "\nReturn one complete fenced code block for the requested file, with no placeholders.")
        except Exception as exc:
            return await self._finish_direct(session, input_event, placeholder,
                                             f"I could not generate the code: {exc}")
        finally:
            reset_active_task_type(token)
        blocks = re.findall(r"```[^\n]*\n([\s\S]*?)\n```", answer or "")
        if len(blocks) != 1 or not blocks[0].strip():
            return await self._finish_direct(session, input_event, placeholder,
                                             "I could not identify one complete code block. No file was written.")
        content = blocks[0].rstrip() + "\n"
        components = getattr(self._application, "agent_system_components", None) or {}
        registry = components.get("registry") if isinstance(components, dict) else None
        desktop = Path.home() / "Desktop"
        if not desktop.is_dir():
            desktop = Path.home() / "OneDrive" / "Desktop"
        path = desktop / name
        try:
            from agent_system.workspace_policy import default_policy
            default_policy().check(path, write=True)
            if registry is None:
                raise RuntimeError("local file tools unavailable")
            if path.exists():
                raise FileExistsError(f"{name} already exists; I did not overwrite it")
            await registry.invoke("hand.create_file", path=str(path))
            await registry.invoke("hand.append_file", path=str(path), content=content)
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                raise RuntimeError("file contents failed verification")
        except Exception as exc:
            return await self._finish_direct(session, input_event, placeholder,
                                             f"I could not save {name} on your Desktop: {exc}")
        trace = get_model_trace()
        model = trace[0] if trace else "not recorded"
        return await self._finish_direct(session, input_event, placeholder,
                                         f"Created and verified {path} ({len(content)} characters). Model used: {model}.")

    async def _inspect_desktop_entry(self, session, input_event: InputEvent,
                                     placeholder: ChatMessage, name: str) -> OutputEvent:
        """Find the real Desktop entry and report only what was actually observed."""
        components = getattr(self._application, "agent_system_components", None) or {}
        registry = components.get("registry") if isinstance(components, dict) else None
        if registry is None:
            return await self._finish_direct(session, input_event, placeholder,
                                             "The local file tool is unavailable.")
        desktop = Path.home() / "Desktop"
        if not desktop.is_dir():
            desktop = Path.home() / "OneDrive" / "Desktop"
        try:
            from agent_system.workspace_policy import default_policy
            policy = default_policy()
            desktop = policy.check(desktop)
            candidates = [p for p in desktop.iterdir() if p.name.casefold() == name.casefold()]
            if not candidates:
                candidates = [p for p in desktop.iterdir() if name.casefold() in p.name.casefold()]
            if not candidates:
                answer = f"I checked the Desktop and found no file or folder named '{name}'."
            elif len(candidates) > 1:
                answer = "I found several matches on the Desktop: " + ", ".join(p.name for p in candidates[:10])
            else:
                target = policy.check(candidates[0])
                if target.is_dir():
                    listing = await registry.invoke("hand.list_dir", path=str(target))
                    answer = f"I found the folder '{target.name}' on your Desktop. Its immediate contents: {listing}"
                elif target.is_file():
                    if target.stat().st_size > 32768:
                        answer = (f"I found '{target.name}' on your Desktop ({target.stat().st_size} bytes). "
                                  "It is too large for a single chat preview; tell me what you want checked.")
                    elif target.suffix.lower() in {".txt", ".md", ".py", ".json", ".csv", ".log", ".bat"}:
                        raw_content = str(await registry.invoke("hand.read_file", path=str(target)))
                        wants_full = bool(re.search(r"\b(full|entire|exact|raw|all)\b", input_event.raw, re.I))
                        if len(raw_content) <= 800 or wants_full:
                            answer = f"Here is '{target.name}' from your Desktop:\n\n{raw_content[:8000]}"
                        else:
                            lines = raw_content.splitlines()
                            excerpt = "\n".join(lines[:12]).strip()
                            summary_text = ""
                            try:
                                gw = self.model_gateway or getattr(self._application, "model_gateway", None)
                                if gw is not None and hasattr(gw, "as_chat_caller"):
                                    caller = gw.as_chat_caller()
                                    from brain.identity.personality import CommunicationContext
                                    sys_prompt = self._personality.build_system_prompt(CommunicationContext.TECHNICAL)
                                    summary_text = (await caller(
                                        f"{sys_prompt}\nSummarize this file concisely in 3-5 sentences without dumping raw markdown.",
                                        [{"role": "user", "content": f"File: {target.name}\n\n{raw_content[:5000]}"}],
                                    )).strip()
                            except Exception:
                                summary_text = ""
                            if summary_text:
                                answer = f"I reviewed '{target.name}' on your Desktop ({len(lines)} lines, {len(raw_content)} characters).\n\n{summary_text}"
                            else:
                                answer = (f"I reviewed '{target.name}' on your Desktop ({len(lines)} lines, {len(raw_content)} characters). "
                                          f"Opening excerpt:\n\n{excerpt}\n\nAsk for the full file if you'd like the complete text, Sir.")
                    else:
                        answer = (f"I found '{target.name}' on your Desktop ({target.stat().st_size} bytes). "
                                  "Its format needs a suitable reader before I can analyse its contents.")
                else:
                    answer = f"I found '{target.name}', but it is not a regular file or folder."
        except Exception as exc:
            logger.warning("Desktop inspection failed", exc_info=True)
            answer = f"I could not inspect '{name}' on your Desktop: {exc}"
        return await self._finish_direct(session, input_event, placeholder, answer)

    async def _list_desktop(self, session, input_event: InputEvent, placeholder: ChatMessage) -> OutputEvent:
        """Use the registered read-only file tool for an explicit Desktop request."""
        components = getattr(self._application, "agent_system_components", None) or {}
        registry = components.get("registry") if isinstance(components, dict) else None
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.NOTICE, session_id=session.id,
            payload={"activity": "file", "folder": "Desktop", "state": "working"},
        ))
        if registry is None:
            answer = "I cannot list Desktop files because the local file tool is unavailable."
        else:
            desktop = Path.home() / "Desktop"
            if not desktop.is_dir():
                desktop = Path.home() / "OneDrive" / "Desktop"
            try:
                answer = str(await registry.invoke("hand.list_dir", path=str(desktop)))
            except Exception as exc:
                logger.warning("Desktop listing failed: %s", exc)
                answer = f"I could not list Desktop files: {exc}"
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.NOTICE, session_id=session.id,
            payload={"activity": "file", "folder": "Desktop", "state": "complete",
                     "summary": answer[:220]},
        ))
        output = from_brain_response(session.id, answer, voice=input_event.modality == InputModality.VOICE)
        placeholder.content = output.text
        placeholder.status = MessageStatus.COMPLETE
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.THOUGHT_COMPLETE, session_id=session.id,
            payload={"message": placeholder.to_dict()},
        ))
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE_UPDATED, session_id=session.id,
            payload={"message": placeholder.to_dict()},
        ))
        await self._push_voice_phase(session.id, "idle")
        return output

    async def _create_on_desktop(self, session, input_event: InputEvent,
                                 placeholder: ChatMessage, kind: str, name: str) -> OutputEvent:
        components = getattr(self._application, "agent_system_components", None) or {}
        registry = components.get("registry") if isinstance(components, dict) else None
        if not name or name in {".", ".."} or any(c in name for c in '<>:"/\\|?*'):
            answer = "I couldn't create that name on your Desktop. Please give me a single file or folder name."
        elif registry is None:
            answer = "I can't create that right now because the local file tool is unavailable."
        else:
            desktop = Path.home() / "Desktop"
            if not desktop.is_dir():
                desktop = Path.home() / "OneDrive" / "Desktop"
            try:
                answer = str(await registry.invoke("hand.create_dir" if kind == "folder" else "hand.create_file",
                                                   path=str(desktop / name)))
            except Exception as exc:
                logger.warning("Desktop %s creation failed: %s", kind, exc)
                answer = f"I couldn't create the {kind} '{name}': {exc}"
        output = from_brain_response(session.id, answer, voice=input_event.modality == InputModality.VOICE)
        placeholder.content = output.text
        placeholder.status = MessageStatus.COMPLETE
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE_UPDATED, session_id=session.id,
            payload={"message": placeholder.to_dict()},
        ))
        await self._push_voice_phase(session.id, "idle")
        return output

    async def _create_text_file_on_desktop(self, session, input_event: InputEvent,
                                           placeholder: ChatMessage, name: str,
                                           content: str) -> OutputEvent:
        components = getattr(self._application, "agent_system_components", None) or {}
        registry = components.get("registry") if isinstance(components, dict) else None
        desktop = Path.home() / "Desktop"
        if not desktop.is_dir():
            desktop = Path.home() / "OneDrive" / "Desktop"
        path = desktop / name
        try:
            if registry is None:
                raise RuntimeError("local file tool is unavailable")
            if path.exists():
                raise FileExistsError(f"'{path.name}' already exists on the Desktop; I did not append duplicate text")
            created = await registry.invoke("hand.create_file", path=str(path))
            # append_file is reversible and works with the existing workspace
            # policy, avoiding the destructive write_file path for a new file.
            written = await registry.invoke("hand.append_file", path=str(path), content=content)
            if not path.is_file():
                raise RuntimeError("the file tool reported success, but the file is not present on Desktop")
            actual = path.read_text(encoding="utf-8")
            if actual != content:
                raise RuntimeError("the file tool reported success, but verification found different content")
            answer = f"Created '{name}' on your Desktop and wrote the requested text inside it."
            logger.info("Desktop text file completed: path=%s create=%s append=%s", path, created, written)
        except Exception as exc:
            logger.warning("Desktop text file request failed: %s", exc, exc_info=True)
            answer = f"I could not create '{name}' on your Desktop: {exc}"
        return await self._finish_direct(session, input_event, placeholder, answer)

    async def _handle_system_introspection(
        self,
        session,
        input_event: InputEvent,
        placeholder: ChatMessage,
        registry: Any,
        tool_name: str,
        kwargs: dict[str, Any],
    ) -> OutputEvent:
        """Execute a registered local system.* introspection tool and format observed results."""
        try:
            res = await registry.invoke(tool_name, **kwargs)
            if tool_name == "system.chrome_extensions" and isinstance(res, dict):
                profiles = ", ".join(res.get("scanned_profiles") or []) or "none found"
                lines = [
                    f"**Local Browser Extensions ({profiles})** — "
                    f"Total: **{res.get('total_extensions', 0)}** | "
                    f"Enabled: **{res.get('enabled', 0)}** | "
                    f"Disabled: **{res.get('disabled', 0)}** | "
                    f"Broken: **{res.get('broken', 0)}**"
                ]
                for ext in (res.get("extensions") or [])[:40]:
                    icon = "OK" if ext.get("working") else "DISABLED/BROKEN"
                    lines.append(
                        f"- **{ext.get('name')}** (`{ext.get('id')}`, v{ext.get('version')}) "
                        f"[{ext.get('browser')}/{ext.get('profile')}] — `{ext.get('status')}` ({icon})"
                    )
                if not res.get("extensions"):
                    lines.append("No extension directories were found in the scanned local browser profiles.")
                answer = "\n".join(lines)
            elif tool_name == "system.health" and isinstance(res, dict):
                lines = [
                    f"**System Health ({res.get('os', 'Local')})**",
                    f"- CPU: **{res.get('cpu_percent', '?')}%** ({res.get('cpu_cores', '?')} cores)",
                    f"- RAM: **{res.get('ram_used_gb', '?')} / {res.get('ram_total_gb', '?')} GB** ({res.get('ram_percent', '?')}%)",
                    f"- Disk Free: **{res.get('disk_free_gb', '?')} / {res.get('disk_total_gb', '?')} GB**",
                ]
                if isinstance(res.get("gpu"), dict):
                    g = res["gpu"]
                    lines.append(
                        f"- GPU ({g.get('name')}): VRAM **{g.get('vram_used_mb')}/{g.get('vram_total_mb')} MB**, "
                        f"Util **{g.get('gpu_util_percent')}%**, Temp **{g.get('temp_c')}°C**"
                    )
                if "battery_percent" in res:
                    lines.append(f"- Battery: **{res['battery_percent']}%** ({'plugged in' if res.get('power_plugged') else 'on battery'})")
                answer = "\n".join(lines)
            elif tool_name == "system.processes" and isinstance(res, list):
                lines = ["**Top Local Processes:**"]
                for p in res[:15]:
                    lines.append(f"- `{p.get('name')}` (PID {p.get('pid')}) — RAM: **{p.get('ram_mb')} MB**, CPU: **{p.get('cpu_percent')}%**")
                answer = "\n".join(lines)
            elif tool_name == "system.installed_apps" and isinstance(res, list):
                lines = [f"**Installed Applications ({len(res)} shown):**"]
                for a in res[:40]:
                    ver = f" v{a['version']}" if a.get("version") else ""
                    lines.append(f"- {a.get('name')}{ver}")
                answer = "\n".join(lines)
            elif tool_name == "system.network_info" and isinstance(res, dict):
                lines = ["**Local Network & Listening Ports:**"]
                for iface, ips in (res.get("interfaces") or {}).items():
                    lines.append(f"- `{iface}`: {', '.join(ips)}")
                ports = res.get("listening_ports") or []
                if ports:
                    lines.append("Listening ports: " + ", ".join(f"{p['ip']}:{p['port']}" for p in ports[:20]))
                answer = "\n".join(lines)
            else:
                answer = str(res)
        except Exception as exc:
            logger.warning("System introspection tool %s failed: %s", tool_name, exc)
            answer = f"I tried running `{tool_name}` locally, but it failed: {exc}"
        return await self._finish_direct(session, input_event, placeholder, answer)

    async def _finish_direct(self, session, input_event: InputEvent,
                             placeholder: ChatMessage, answer: str) -> OutputEvent:
        output = from_brain_response(session.id, answer,
                                     voice=input_event.modality == InputModality.VOICE)
        placeholder.content = output.text
        placeholder.status = MessageStatus.COMPLETE
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.THOUGHT_COMPLETE, session_id=session.id,
            payload={"message": placeholder.to_dict()},
        ))
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE_UPDATED, session_id=session.id,
            payload={"message": placeholder.to_dict()},
        ))
        await self._push_voice_phase(session.id, "idle")
        return output

    async def _handle_image_analysis(
        self,
        session,
        input_event: InputEvent,
        placeholder: ChatMessage,
        image_attachments: list[dict],
    ) -> OutputEvent:
        """Inspect attached images with the configured local vision model."""
        from ..awareness.service import _local_vision

        vision_model = (
            getattr(self.screen_awareness, "model", "")
            or os.getenv("SAM_VISION_MODEL", "").strip()
        )
        vision_url = (
            getattr(self.screen_awareness, "base_url", "")
            or os.getenv("SAM_VISION_URL", "http://127.0.0.1:11434")
        )
        if not vision_model:
            return await self._finish_direct(
                session, input_event, placeholder,
                "I cannot inspect the attached image because no local vision model is configured. "
                "Set `SAM_VISION_MODEL` (for example `qwen2.5vl:3b`) in `.env` and ensure Ollama has that model.",
            )

        step = {
            "type": "task_phase",
            "phase": "vision",
            "status": "running",
            "detail": f"Inspecting attached image with {vision_model}...",
        }
        placeholder.thought_steps.append(step)
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.THOUGHT_PROGRESS,
            session_id=session.id,
            payload={"message_id": placeholder.id, "step": step},
            source="vision",
        ))

        question = (input_event.raw or "").strip() or "Describe what is visible in this image in clear detail."
        att = image_attachments[0]
        try:
            answer = await asyncio.to_thread(
                _local_vision,
                str(att.get("data_b64") or ""),
                question[:1000],
                vision_model,
                vision_url,
                max_tokens=512,
                context_label="image",
            )
        except Exception as exc:
            logger.warning("Attached image vision analysis failed: %r", exc)
            return await self._finish_direct(
                session, input_event, placeholder,
                f"I could not analyze the attached image with `{vision_model}`: {exc}",
            )

        return await self._finish_direct(session, input_event, placeholder, answer)

    async def _handle_image_generation(
        self, session, input_event: InputEvent, placeholder: ChatMessage, gateway,
    ) -> OutputEvent:
        """Short-circuit branch for TaskType.IMAGE_GENERATION -- see this
        module's docstring and _handle_input's routing block for why
        this never goes through brain.think(). Mirrors the shape of the
        normal turn (placeholder created, MESSAGE_UPDATED published,
        voice phase pushed) so the UI doesn't need special-case handling
        for an image turn versus a text turn -- only the content differs.
        """
        try:
            result = await gateway.generate_image(prompt=input_event.raw)
        except Exception as exc:
            logger.warning("generate_image failed for session=%s: %r", session.id, exc)
            placeholder.status = MessageStatus.FAILED
            placeholder.error = str(exc)
            placeholder.content = "[SAM] Image generation failed."
            await self._router.publish(RuntimeEvent(
                kind=RuntimeEventKind.THOUGHT_FAILED, session_id=session.id,
                payload={"message": placeholder.to_dict(), "detail": str(exc)},
            ))
            await self._push_voice_phase(session.id, "error")
            return image_generation_failed(session.id, input_event.raw, str(exc))

        images_b64 = result.get("images", []) if isinstance(result, dict) else []
        model_id = result.get("model_id", "unknown") if isinstance(result, dict) else "unknown"
        output = from_image_generation(session.id, input_event.raw, model_id, images_b64)

        placeholder.content = output.text
        placeholder.status = MessageStatus.COMPLETE
        placeholder.attachments = [
            {"type": "image", "mime": "image/png", "data_b64": img} for img in images_b64
        ]
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.THOUGHT_COMPLETE, session_id=session.id,
            payload={"message": placeholder.to_dict()},
        ))
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE_UPDATED, session_id=session.id,
            payload={"message": placeholder.to_dict()},
        ))
        await self._push_voice_phase(session.id, "idle")
        return output

    def _arm_task_approval(self, session: Session, task) -> None:
        """Arm structured PendingAction for a task halted in AWAITING_APPROVAL."""
        from autonomy.task_engine.models import TaskState
        pending_meta = task.metadata.get("pending_approval") or {}
        pending_tool = pending_meta.get("tool", "consequential_tool")

        async def _resume_autonomous_task() -> str:
            latest = self.task_engine.store.get_task(task.task_id) or task
            meta = latest.metadata.get("pending_approval") or {}
            target_tool = meta.get("tool") or pending_tool

            self.task_engine.approve_task(task.task_id, tool_name=target_tool, approver=f"chat_{session.id}")
            resumed = await self.task_engine.execute_task(task.task_id)
            res_lines = [
                f"### Autonomous Task [{resumed.task_id}] — {resumed.status.value.upper()}",
                f"**Objective:** {resumed.objective}",
                f"**State:** `{resumed.status.value}`",
            ]
            if resumed.plan and resumed.plan.get("steps"):
                res_lines.append(f"**Execution Plan ({len(resumed.plan['steps'])} steps):**")
                for s in resumed.plan["steps"][:6]:
                    res_lines.append(f"- `{s.get('action_type', 'action')}`: {s.get('target', '')}")
            if resumed.checkpoint_id:
                res_lines.append(f"**Verified Checkpoint:** `{resumed.checkpoint_id}`")
            if resumed.observed_result:
                res_lines.append(f"**Result:**\n```\n{resumed.observed_result}\n```")
            if resumed.error:
                res_lines.append(f"**Notice / Error:** {resumed.error}")

            if resumed.status == TaskState.AWAITING_APPROVAL or str(resumed.status.value).upper() == "AWAITING_APPROVAL":
                self._arm_task_approval(session, resumed)
                next_meta = resumed.metadata.get("pending_approval") or {}
                next_tool = next_meta.get("tool", "consequential_tool")
                res_lines.append(f"> **Authorization Required:** Reply **'yes'** or run `/task approve {resumed.task_id}` to authorize `{next_tool}`.")

            return "\n\n".join(res_lines)

        self.set_pending_action(session.id, PendingAction(
            task_id=task.task_id,
            planned_steps=task.plan.get("steps", []) if task.plan else [],
            affected_resources=[pending_tool],
            risk=task.risk_level,
            approval_required=True,
            resume=_resume_autonomous_task,
        ))

    async def _handle_autonomous_task(
        self, session: Session, input_event: InputEvent, placeholder: ChatMessage, objective: str
    ) -> OutputEvent:
        """Promote request to Layer 4 TaskEngine for autonomous execution."""
        te = self.task_engine
        if te is None:
            return await self._finish_direct(
                session, input_event, placeholder,
                "Autonomous TaskEngine is not active in this runtime session."
            )

        effort = self.get_effort_profile()
        task = te.create_task(
            objective=objective,
            description=f"Initiated via session {session.id} (effort={effort.label})",
            priority=8,
            budget=effort.to_budget(),
        )

        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.ACTIVITY,
            session_id=session.id,
            payload={"event": "task.created", "task": task.to_dict()},
        ))

        # Stream live TaskEngine lifecycle stages into the chat ThinkingView
        async def _stream_task_progress(event: RuntimeEvent) -> None:
            if event.kind != RuntimeEventKind.ACTIVITY:
                return
            p = event.payload or {}
            if p.get("task_id") != task.task_id:
                return
            if p.get("event") == "task.state_changed":
                to_state = str(p.get("to_state", "running"))
                detail = str(p.get("detail", "")) or f"Transitioned to {to_state}"
                step = {
                    "type": "task_phase",
                    "phase": to_state.lower(),
                    "status": "done" if to_state in {"COMPLETED"} else "failed" if to_state in {"FAILED", "CANCELLED"} else "running",
                    "detail": detail,
                }
                placeholder.thought_steps.append(step)
                self._router.publish_soon(RuntimeEvent(
                    kind=RuntimeEventKind.THOUGHT_PROGRESS,
                    session_id=session.id,
                    payload={"message_id": placeholder.id, "step": step},
                    source="task_engine",
                ))

        self._router.subscribe_all(_stream_task_progress)
        try:
            executed = await te.execute_task(task.task_id)
            lines = [
                f"### Autonomous Task [{executed.task_id}] — {executed.status.value.upper()}",
                f"**Objective:** {executed.objective}",
                f"**State:** `{executed.status.value}`",
            ]
            if executed.plan and executed.plan.get("steps"):
                lines.append(f"**Execution Plan ({len(executed.plan['steps'])} steps):**")
                for s in executed.plan["steps"][:6]:
                    lines.append(f"- `{s.get('action_type', 'action')}`: {s.get('target', '')}")
            if executed.checkpoint_id:
                lines.append(f"**Verified Checkpoint:** `{executed.checkpoint_id}`")
            if executed.observed_result:
                lines.append(f"**Result:**\n```\n{executed.observed_result}\n```")
            if executed.error:
                lines.append(f"**Notice / Error:** {executed.error}")

            from autonomy.task_engine.models import TaskState
            if executed.status == TaskState.AWAITING_APPROVAL or str(executed.status.value).upper() == "AWAITING_APPROVAL":
                self._arm_task_approval(session, executed)
                pending_meta = executed.metadata.get("pending_approval") or {}
                pending_tool = pending_meta.get("tool", "consequential_tool")
                lines.append(f"> **Authorization Required:** Reply **'yes'** or run `/task approve {executed.task_id}` to authorize `{pending_tool}`.")

            reply = "\n\n".join(lines)
            return await self._finish_direct(session, input_event, placeholder, reply)
        except Exception as exc:
            logger.error("Autonomous task execution failed: %s", exc, exc_info=True)
            return await self._finish_direct(
                session, input_event, placeholder,
                f"Autonomous task **[{task.task_id}]** encountered an unexpected error: {exc}"
            )
        finally:
            self._router.unsubscribe_all(_stream_task_progress)

    async def _fail_placeholder(self, session_id: str, placeholder: ChatMessage, detail: str) -> OutputEvent:
        placeholder.status = MessageStatus.FAILED
        placeholder.error = detail
        placeholder.content = "[SAM] Something went wrong producing a response."
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.THOUGHT_FAILED, session_id=session_id,
            payload={"message": placeholder.to_dict(), "detail": detail},
        ))
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE_UPDATED, session_id=session_id,
            payload={"message": placeholder.to_dict()},
        ))
        await self._push_voice_phase(session_id, "error")
        return notification(session_id, detail, level="error")

    async def _push_voice_phase(self, session_id: str, phase: str) -> None:
        """Best-effort: presentation_system was removed entirely
        (biological-metaphor dissolution pass, 2026-09-03) -- it was a
        browser-only visualization component with no consumer left.
        get_presentation_push_api() now always returns None, so this is
        a permanent no-op kept only so callers don't need their own
        None-check; it costs nothing to leave in place and means no
        call site needs to change if a real presentation consumer is
        ever wired back in.
        """
        push_api = get_presentation_push_api(self._application)
        if push_api is None:
            return
        try:
            await push_api.push_voice(phase=phase)
        except Exception:
            logger.debug("presentation push_voice failed (non-fatal)", exc_info=True)

    async def _handle_runtime_command(self, input_event: InputEvent) -> OutputEvent:
        session = self._sessions.require(input_event.session_id)
        name = input_event.command_name

        if name == "/clear":
            from ..models.chat import Conversation
            from ..models.identifiers import new_id
            session.conversation = Conversation(id=new_id("conv"), session_id=session.id)
            return notification(session.id, "Conversation history cleared.")

        if name == "/status":
            from ..diagnostics.health import application_health_summary
            summary = application_health_summary(self._application)
            return status_update(session.id, f"{summary['healthy_count']}/{summary['total_count']} components healthy", status=summary)

        if name == "/history":
            count = len(session.conversation.messages)
            return notification(session.id, f"{count} messages in this conversation.")

        if name == "/help":
            return notification(session.id,
                "Commands: /screen on|off|status|click TARGET|confirm ID|cancel, "
                "/work GOAL, /tasks, /task JOB_ID, "
                "/task stop JOB_ID, /clear, /status, /history, /help, /new, /kg, /learn")

        if name == "/new":
            from ..models.chat import Conversation
            from ..models.identifiers import new_id
            session.conversation = Conversation(id=new_id("conv"), session_id=session.id)
            return notification(session.id, "Started a new conversation.")

        if name == "/consolidate":
            mgr = getattr(self, "memory_manager", None)
            if mgr is None:
                return notification(session.id, "Memory manager is not wired.", level="warning")
            try:
                res = mgr.consolidate()
                return notification(
                    session.id,
                    f"Memory consolidated: decayed_nodes={res.get('decayed_nodes', 0)}, "
                    f"pruned_edges={res.get('pruned_edges', 0)}",
                )
            except Exception as exc:
                return notification(session.id, f"Memory consolidation error: {exc}", level="warning")

        if name == "/kg":
            # Knowledge Graph status command
            kg = getattr(self._application, "knowledge_graph", None)
            if kg is None:
                return notification(session.id, "Knowledge Graph is not wired.", level="warning")
            try:
                stats = kg.get_stats()
                topics = stats.get("total_topics", stats.get("topics_covered", 0))
                avg_mastery = float(stats.get("avg_node_mastery", 0.0) or 0.0)
                detail = (
                    f"Knowledge Graph: {stats.get('total_nodes', 0)} nodes, "
                    f"{stats.get('total_edges', 0)} edges, "
                    f"topics={topics}, "
                    f"avg_mastery={avg_mastery:.3f}"
                )
                return notification(session.id, detail)
            except Exception as exc:
                return notification(session.id, f"KG stats error: {exc}", level="warning")

        if name == "/learn":
            topic = (input_event.args or "").strip()
            if not topic:
                return notification(session.id, "Usage: /learn <topic or fact>", level="warning")

            # Declarative fact/relationship statements ("that X is Y, and ...")
            # go through structured fact + SemanticMemory + KnowledgeGraph persistence,
            # while plain topic names ("Python decorators") use KAMS curriculum research.
            is_declarative = bool(re.match(r"^that\s+", topic, re.I)) or bool(
                re.search(r"\b(?:is|are|has|have|contains?|consists?\s+of|belongs?\s+to|modules?)\b", topic, re.I)
                and len(topic.split()) >= 5
            )
            if is_declarative:
                return await self._learn_declarative_fact(session, topic)

            # Dispatch plain 'learn <topic>' to KAMSController
            kams = getattr(self._application, "kams_controller", None)
            if kams is None or not hasattr(kams, "handle_command"):
                return notification(
                    session.id,
                    "Use `/learn that <fact>` to teach SAM a fact directly.",
                    level="warning",
                )
            try:
                result = await kams.handle_command(f"Learn {topic}")
                return notification(session.id, str(result) if result else f"Learning '{topic}' initiated.")
            except Exception as exc:
                return notification(session.id, f"KAMS error: {exc}", level="warning")

        if name == "/progress":
            # Show KAMS mastery progress
            kams = getattr(self._application, "kams_controller", None)
            if kams is None or not hasattr(kams, "show_progress"):
                return notification(session.id, "KAMS curriculum progress is not enabled.", level="warning")
            topic = input_event.args or None
            try:
                result = await kams.show_progress(topic)
                return notification(session.id, str(result))
            except Exception as exc:
                return notification(session.id, f"KAMS progress error: {exc}", level="warning")

        if name == "/test":
            # Run a KAMS mastery test
            kams = getattr(self._application, "kams_controller", None)
            if kams is None or not hasattr(kams, "run_test"):
                return notification(session.id, "KAMS mastery testing is not enabled.", level="warning")
            topic = input_event.args or ""
            if not topic:
                return notification(session.id, "Usage: /test <topic>", level="warning")
            try:
                result = await kams.run_test(topic)
                return notification(session.id, str(result))
            except Exception as exc:
                return notification(session.id, f"KAMS test error: {exc}", level="warning")

        return notification(session.id, f"Unknown command: {name}", level="warning")

    async def _maybe_learn_from_turn(self, brain: Any, user_text: str) -> None:
        """Persist explicit user-taught facts or corrections from natural conversation."""
        raw = (user_text or "").strip()
        if len(raw) < 10 or raw.endswith("?"):
            return
        if re.search(
            r"\b(?:temporary|for\s+today|just\s+for\s+now|do\s+not\s+save|don'?t\s+save|don'?t\s+remember|not\s+permanent)\b",
            raw, re.I,
        ):
            return
        if not re.search(
            r"\b(?:remember\s+that|please\s+remember|keep\s+in\s+mind|note\s+that|don'?t\s+forget|"
            r"actually[, ]+\s*i\s+(?:switched|changed|updated|use|prefer)|correction:|update:)\b",
            raw, re.I,
        ):
            return
        try:
            await self._extract_and_persist_fact(brain, raw)
        except Exception as exc:
            logger.debug("conversational fact persistence failed (non-fatal): %s", exc)

    async def _extract_and_persist_fact(self, brain: Any, raw_statement: str) -> dict[str, Any]:
        """Extract entity-relationship triples and persist to LTM, KG, and SemanticMemory."""
        import asyncio as _asyncio
        import json as _json

        clean_fact = re.sub(
            r"^(?:please\s+)?(?:remember|note|keep\s+in\s+mind)\s+(?:that\s+)?",
            "", raw_statement.strip(), flags=re.I,
        )
        clean_fact = re.sub(r"^that\s+", "", clean_fact.strip(), flags=re.I).strip()
        if not clean_fact:
            return {"clean_fact": "", "triples": [], "facts_saved": 0, "kg_edges": 0, "sem_saved": False, "errors": []}

        planner = getattr(getattr(brain, "executive", None), "_planner", None)
        plain_llm = getattr(planner, "_plain_chat_llm", None) if planner else None

        triple_prompt = (
            "Extract factual entity-relationship triples from the user's statement. "
            "Return ONLY a JSON object: {\"triples\": [{\"subject\": \"...\", \"relation\": \"...\", \"object\": \"...\"}]}. "
            "For user preferences or attributes (e.g. 'my favorite X is Y' or 'I switched my favorite X to Y'), "
            "always use subject \"user\" and snake_case relation like \"favorite_x\" (e.g. \"favorite_database\"). "
            "Keep entity names (subject and object) in natural human spacing (e.g. 'Project Apollo', 'Marcus Chen', NOT 'Project_Apollo'). "
            "Otherwise use concise snake_case relations like \"is_a\", \"led_by\", \"has_module\", \"belongs_to\", \"contains\", \"uses\"."
        )

        triples: list[dict[str, str]] = []
        llm_out: str | None = None
        if plain_llm is not None:
            try:
                llm_out = await plain_llm(triple_prompt, [{"role": "user", "content": clean_fact}])
            except Exception as exc:
                logger.debug("plain_llm triple extraction failed: %s", exc)
        elif getattr(self, "model_gateway", None) is not None and hasattr(self.model_gateway, "generate"):
            try:
                from intelligence.gateway.schemas import InferenceRequest, InferenceRole
                res = await self.model_gateway.generate(InferenceRequest(
                    system_prompt=triple_prompt,
                    messages=[{"role": "user", "content": clean_fact}],
                    role=InferenceRole.CHAT,
                    preferred_model=os.environ.get("SAM_LLM_MODEL", "qwen2.5:7b"),
                    json_mode=True,
                    temperature=0.0,
                    max_tokens=256,
                ))
                llm_out = getattr(res, "text", None)
            except Exception as exc:
                logger.debug("model_gateway triple extraction failed: %s", exc)

        if llm_out:
            try:
                m = re.search(r"\{[\s\S]*\}", llm_out)
                if m:
                    parsed = _json.loads(m.group(0))
                    for item in (parsed.get("triples") or []):
                        if isinstance(item, dict) and item.get("subject") and item.get("object"):
                            subj = str(item["subject"]).strip()
                            if subj.lower() in {"i", "me", "my", "the user"}:
                                subj = "user"
                            rel = re.sub(r"[^a-z0-9]+", "_", str(item.get("relation") or "related_to").strip().lower()).strip("_") or "related_to"
                            triples.append({
                                "subject": subj,
                                "relation": rel,
                                "object": str(item["object"]).strip(),
                            })
            except Exception as exc:
                logger.debug("LLM triple JSON parse failed, using regex fallback: %s", exc)

        if not triples:
            m_fav = re.match(r"^(?:my\s+)(.+?)\s+is\s+([^,.;]+)", clean_fact, re.I)
            if m_fav:
                rel = re.sub(r"[^a-z0-9]+", "_", m_fav.group(1).strip().lower()).strip("_") or "attribute"
                triples.append({"subject": "user", "relation": rel, "object": m_fav.group(2).strip()})
            else:
                m_is = re.match(r"^([A-Z][A-Za-z0-9 _-]{1,40}?)\s+is\s+(?:our\s+|a\s+|an\s+|the\s+)?([^,.;]+)", clean_fact)
                if m_is:
                    subj = m_is.group(1).strip()
                    triples.append({"subject": subj, "relation": "is_a", "object": m_is.group(2).strip()})
                    m_list = re.search(r"(?:modules?|components?|parts?)\s+(?:are|include)\s+([^.]+)", clean_fact, re.I)
                    if m_list:
                        items = [x.strip(" .") for x in re.split(r",|\band\b", m_list.group(1)) if x.strip(" .")]
                        for it in items:
                            triples.append({"subject": subj, "relation": "has_module", "object": it})

        ltm = getattr(brain, "long_term_memory", None)
        kg = getattr(brain, "knowledge_graph_service", None)
        sem = getattr(brain, "semantic_memory", None)
        mem_mgr = getattr(self, "memory_manager", None)

        facts_saved = 0
        kg_edges = 0
        sem_saved = False
        errors: list[str] = []

        if mem_mgr is not None:
            try:
                if triples:
                    for tr in triples:
                        await _asyncio.to_thread(
                            mem_mgr.remember_fact,
                            tr["subject"], tr["relation"], tr["object"],
                            provenance="explicit_user", confidence=0.95, evidence=clean_fact,
                        )
                        facts_saved += 1
                        s_id = f"entity_{re.sub(r'[^a-z0-9]+', '_', tr['subject'].lower()).strip('_')}"
                        o_id = f"entity_{re.sub(r'[^a-z0-9]+', '_', tr['object'].lower()).strip('_')}"
                        mem_mgr._graph_add_node(s_id, "entity", tr["subject"], source="user_taught")
                        mem_mgr._graph_add_node(o_id, "entity", tr["object"], source="user_taught")
                        mem_mgr._graph_add_edge(s_id, tr["relation"], o_id, confidence=0.95)
                        kg_edges += 1
                else:
                    await _asyncio.to_thread(
                        mem_mgr.remember_fact,
                        "knowledge", "user_taught", clean_fact,
                        provenance="explicit_user", confidence=0.95, evidence=clean_fact,
                    )
                    facts_saved += 1
                if hasattr(mem_mgr.graph, "save"):
                    await _asyncio.to_thread(mem_mgr.graph.save)
            except Exception as exc:
                errors.append(f"MemoryManager: {exc}")
        elif ltm is not None and hasattr(ltm, "assert_fact"):
            try:
                for tr in triples:
                    await _asyncio.to_thread(
                        ltm.assert_fact, tr["subject"], tr["relation"], tr["object"],
                        confidence=0.95, source="user_taught",
                    )
                    facts_saved += 1
                if not triples:
                    await _asyncio.to_thread(
                        ltm.assert_fact, "knowledge", "user_taught", clean_fact,
                        confidence=0.95, source="user_taught",
                    )
                    facts_saved += 1
            except Exception as exc:
                errors.append(f"LTM: {exc}")

        if kg is not None:
            try:
                for tr in triples:
                    kg.store_concept_from_dict(
                        tr["subject"], topic="user_taught", importance=0.85,
                        metadata={"summary": clean_fact, "source": "user_taught"},
                    )
                    kg.store_concept_from_dict(
                        tr["object"], topic="user_taught", importance=0.75,
                        metadata={"source": "user_taught"},
                    )
                    if kg.link_concepts_by_label(
                        tr["subject"], tr["object"],
                        edge_type=tr["relation"], description=tr["relation"],
                    ):
                        kg_edges += 1
                if hasattr(kg, "persist"):
                    await _asyncio.to_thread(kg.persist)
            except Exception as exc:
                errors.append(f"KG: {exc}")

        if sem is not None and hasattr(sem, "add_chunk"):
            try:
                main_topic = triples[0]["subject"] if triples else "user_taught"
                await _asyncio.to_thread(sem.add_chunk, clean_fact, "user_taught", main_topic)
                sem_saved = True
            except Exception as exc:
                errors.append(f"SemanticMemory: {exc}")

        return {
            "clean_fact": clean_fact,
            "triples": triples,
            "facts_saved": facts_saved,
            "kg_edges": kg_edges,
            "sem_saved": sem_saved,
            "errors": errors,
        }

    async def _learn_declarative_fact(self, session, raw_statement: str) -> OutputEvent:
        """Extract entities/relationships from a declarative /learn statement and persist
        to LongTermMemory, SemanticMemory (vector index), and KnowledgeGraphService."""
        brain = get_brain_instance(self._application)
        res = await self._extract_and_persist_fact(brain, raw_statement)
        clean_fact = res["clean_fact"]
        if not clean_fact:
            return notification(session.id, "Nothing to learn.", level="warning")

        facts_saved = res["facts_saved"]
        kg_edges = res["kg_edges"]
        sem_saved = res["sem_saved"]
        errors = res["errors"]
        triples = res["triples"]

        if not facts_saved and not kg_edges and not sem_saved:
            return notification(session.id, f"Failed to learn fact: {'; '.join(errors) or 'no memory store available'}", level="error")

        rel_preview = ", ".join(f"{t['subject']} --[{t['relation']}]--> {t['object']}" for t in triples[:5])
        summary = (
            f"Learned and persisted: \"{clean_fact}\"\n"
            f"- Semantic Facts saved: {facts_saved}\n"
            f"- Knowledge Graph edges created & persisted: {kg_edges}"
            + (f" ({rel_preview})" if rel_preview else "")
            + f"\n- Semantic Vector Index updated: {'yes' if sem_saved else 'no'}"
        )
        if errors:
            summary += f"\n- Warnings: {'; '.join(errors)}"
        return notification(session.id, summary)
