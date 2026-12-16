"""Manage an authenticated WebSocket session and its runtime events."""
from __future__ import annotations

import asyncio
import base64
import logging
import time
from typing import AsyncIterator, Awaitable, Callable

from ..chat.runtime import ChatRuntime
from ..diagnostics.health import application_health_summary
from ..models.events import RuntimeEvent, RuntimeEventKind
from ..models.voice import VoiceMode, VoicePhase
from ..orchestrator.context import RuntimeContext
from .protocol import ClientMessage, ProtocolError, error_message, server_message

logger = logging.getLogger("runtime.ui_bridge")

Sender = Callable[[str], Awaitable[None]]
_desktop_senders: set[Sender] = set()


class ConnectionHandler:
    def __init__(self, context: RuntimeContext, send: Sender, *, client_meta: dict | None = None) -> None:
        self._context = context
        self._send = send
        self._client_meta = client_meta or {}
        self.session = context.sessions.create(client_meta=self._client_meta)
        self._unsubscribe_handler = self._on_runtime_event
        self._outbound_closed = False
        self._speech_tasks: set[asyncio.Task] = set()
        self._model_tasks: set[asyncio.Task] = set()
        self._active_chat_task: asyncio.Task | None = None
        self._rate_timestamps: list[float] = []
        self._seen_request_ids: dict[str, float] = {}
        self._remote_results: dict[str, dict] = {}
        self._last_topology_push: float = 0.0

    def _is_local_desktop(self) -> bool:
        remote = self._client_meta.get("remote")
        address = remote[0] if isinstance(remote, (tuple, list)) and remote else remote
        return address in {None, "127.0.0.1", "::1", "localhost"}

    async def open(self) -> None:
        """Subscribes to the EventRouter for this connection's
        lifetime, sends the initial session/history snapshot, and
        announces CONNECTION_OPENED. Call once, before run().

        The session_ready payload also carries a one-shot component health
        summary (application_health_summary()) so a freshly-connected
        client can show an accurate component count immediately. Without
        this, a client that only updates its component count on
        COMPONENT_HEALTH broadcasts is stuck at "0 components" for the whole
        session: that channel is published reactively by only a
        couple of components (actuation, maintenance) under
        specific conditions -- see application/composition/
        cross_links.py's COMPONENT_HEALTH_CHANNEL publishers -- not as a
        routine startup/heartbeat broadcast with an aggregate count.
        """
        self._context.router.subscribe_all(self._on_runtime_event)
        if self._is_local_desktop():
            _desktop_senders.add(self._send)
        await self._send_session_ready()
        await self._context.router.publish(RuntimeEvent(
            kind=RuntimeEventKind.CONNECTION_OPENED, session_id=self.session.id, payload={},
        ))

    async def _send_session_ready(self) -> None:
        await self._send(server_message("session_ready", {
            "session": self.session.to_summary_dict(),
            "history": self.session.conversation.history_for_display(),
            "voice": self.session.voice.to_dict(),
            "health": application_health_summary(self._context.application),
        }))
        await self._handle_get_microphone_status({})
        await self._handle_get_screen_status({})

    async def _handle_get_screen_status(self, payload: dict) -> None:
        awareness = getattr(self._context, "screen_awareness", None)
        remote = self._client_meta.get("remote")
        address = remote[0] if isinstance(remote, (tuple, list)) and remote else remote
        if address not in {None, "127.0.0.1", "::1", "localhost"}:
            await self._send(server_message("screen_status", {"enabled": False,
                                        "capture_available": False, "vision_ready": False}))
            return
        await self._send(server_message("screen_status", awareness.status() if awareness else
                                        {"enabled": False, "capture_available": False,
                                         "vision_ready": False}))

    async def _handle_screen_set_enabled(self, payload: dict) -> None:
        remote = self._client_meta.get("remote")
        address = remote[0] if isinstance(remote, (tuple, list)) and remote else remote
        if address not in {None, "127.0.0.1", "::1", "localhost"}:
            await self._send(error_message("Screen control requires a local connection", code="forbidden"))
            return
        if type(payload.get("enabled")) is not bool:
            await self._send(error_message("enabled must be true or false", code="bad_payload"))
            return
        awareness = getattr(self._context, "screen_awareness", None)
        if awareness is None:
            await self._send(error_message("Screen awareness unavailable", code="unavailable"))
            return
        await awareness.set_enabled(payload["enabled"])
        await self._handle_get_screen_status({})
        await self._context.router.publish(RuntimeEvent(
            kind=RuntimeEventKind.NOTICE, session_id=None,
            payload={"screen_enabled": awareness.enabled, "activity": "screen"},
        ))

    async def _handle_get_microphone_status(self, payload: dict) -> None:
        listener = getattr(self._context, "server_microphone_listener", None)
        await self._send(server_message("microphone_status", {
            "available": listener is not None,
            "enabled": bool(listener is not None and listener.enabled),
            "tts": getattr(getattr(getattr(self._context, "voice_runtime", None), "engine", None),
                           "local_tts_backend", "Voice unavailable"),
        }))

    async def _handle_microphone_set_enabled(self, payload: dict) -> None:
        remote = self._client_meta.get("remote")
        address = remote[0] if isinstance(remote, (tuple, list)) and remote else remote
        if address not in {None, "127.0.0.1", "::1", "localhost"}:
            await self._send(error_message("Desktop microphone control requires a local connection", code="forbidden"))
            return
        if type(payload.get("enabled")) is not bool:
            await self._send(error_message("enabled must be true or false", code="bad_payload"))
            return
        listener = getattr(self._context, "server_microphone_listener", None)
        if listener is None:
            await self._send(error_message("Desktop microphone is unavailable", code="unavailable"))
            return
        try:
            enabled = await listener.set_enabled(payload["enabled"])
        except Exception as exc:
            await self._send(error_message(f"Could not change microphone state: {exc}", code="microphone_error"))
            return
        await self._context.router.publish(RuntimeEvent(
            kind=RuntimeEventKind.NOTICE, session_id=None,
            payload={"microphone_enabled": enabled},
        ))
        await self._handle_get_microphone_status({})

    async def _handle_resume_session(self, payload: dict) -> None:
        """Restore a disconnected chat while this backend process is alive."""
        session_id = payload.get("session_id")
        if not isinstance(session_id, str) or not session_id.startswith("sess_"):
            await self._send(error_message("invalid session id", code="bad_payload")); return
        previous = self._context.sessions.get(session_id)
        if previous is None or previous.connected:
            await self._send(error_message("session cannot be resumed", code="not_found")); return
        if self._active_chat_task is not None and not self._active_chat_task.done():
            self._active_chat_task.cancel()
        self._context.sessions.remove(self.session.id)
        self.session = self._context.sessions.mark_reconnected(session_id)
        await self._send_session_ready()
        await self._context.router.publish(RuntimeEvent(
            kind=RuntimeEventKind.NOTICE,
            session_id=self.session.id,
            payload={"activity": "session_returned"},
        ))

    async def run(self, incoming: AsyncIterator[str]) -> None:
        """Consumes incoming frames until the connection ends. Any
        single malformed/failed message produces an error_message back
        to that client and keeps the connection open -- one bad frame
        must not drop the whole session.
        """
        try:
            async for raw in incoming:
                await self._dispatch(raw, non_blocking_chat=True)
        finally:
            await self.close()

    async def close(self) -> None:
        self._outbound_closed = True
        _desktop_senders.discard(self._send)
        if self._active_chat_task is not None and not self._active_chat_task.done():
            self._active_chat_task.cancel()
        for task in tuple(self._speech_tasks):
            task.cancel()
        for task in tuple(self._model_tasks):
            task.cancel()
        self._context.router.unsubscribe_all(self._unsubscribe_handler)
        self._context.sessions.mark_disconnected(self.session.id)
        await self._context.router.publish(RuntimeEvent(
            kind=RuntimeEventKind.CONNECTION_CLOSED, session_id=self.session.id, payload={},
        ))

    
    # Inbound dispatch
    
    async def _dispatch(self, raw: str, *, non_blocking_chat: bool = False) -> None:
        import time
        now = time.monotonic()
        self._rate_timestamps = [t for t in self._rate_timestamps if now - t < 10.0]
        if len(self._rate_timestamps) >= 120:
            await self._send(error_message("rate limit exceeded", code="rate_limited"))
            return
        self._rate_timestamps.append(now)

        try:
            message = ClientMessage.parse(raw)
        except ProtocolError as exc:
            await self._send(error_message(str(exc), code="protocol_error"))
            return

        req_id = message.payload.get("request_id") if isinstance(message.payload, dict) else None
        if isinstance(req_id, str) and req_id:
            # Prune old request IDs (> 5 min)
            if len(self._seen_request_ids) > 500:
                cutoff = now - 300.0
                self._seen_request_ids = {k: v for k, v in self._seen_request_ids.items() if v >= cutoff}
            if req_id in self._seen_request_ids:
                if message.type == "remote_execute" and req_id in self._remote_results and not self._outbound_closed:
                    await self._send(server_message("remote_execution_result", self._remote_results[req_id]))
                    return
                await self._send(server_message("duplicate_request_ignored", {"request_id": req_id, "type": message.type}))
                return
            self._seen_request_ids[req_id] = now

        handler_name = f"_handle_{message.type}"
        handler = getattr(self, handler_name, None)
        if handler is None:
            await self._send(error_message(f"unrecognized message type: {message.type}", code="unknown_type"))
            return

        if non_blocking_chat and message.type in {"send_message", "run_command"}:
            if self._active_chat_task is not None and not self._active_chat_task.done():
                await self._send(error_message("SAM is already processing a request. Stop or wait for it to finish.", code="busy"))
                return

            async def _run_guarded() -> None:
                try:
                    await handler(message.payload)
                except asyncio.CancelledError:
                    logger.info("chat turn cancelled for session=%s", self.session.id)
                    if not self._outbound_closed:
                        from ..models.chat import MessageStatus
                        for msg in reversed(self.session.conversation.messages):
                            if msg.status == MessageStatus.THINKING:
                                msg.status = MessageStatus.COMPLETE
                                msg.content = msg.content or "Generation stopped."
                                await self._context.router.publish(RuntimeEvent(
                                    kind=RuntimeEventKind.MESSAGE_UPDATED, session_id=self.session.id,
                                    payload={"message": msg.to_dict()},
                                ))
                                break
                        await self._context.router.publish(RuntimeEvent(
                            kind=RuntimeEventKind.NOTICE, session_id=self.session.id,
                            payload={"notice": "Generation stopped.", "level": "info"},
                        ))
                except Exception as exc:
                    logger.exception("error handling client message type=%s", message.type)
                    if not self._outbound_closed:
                        await self._send(error_message(f"{message.type} failed: {exc!r}", code="handler_error"))
                finally:
                    if self._active_chat_task is asyncio.current_task():
                        self._active_chat_task = None

            self._active_chat_task = asyncio.create_task(_run_guarded(), name=f"chat-turn-{self.session.id}")
            return

        if non_blocking_chat and message.type in {
            "get_models", "get_evolution_status", "get_telemetry", "get_tasks", "get_memory_stats",
            "get_cognitive_topology", "get_integrations", "get_notifications",
            "get_intelligence_feed", "get_activity",
            "get_debug_snapshot", "install_model", "switch_chat_model",
            "generate_image", "generate_video", "text_to_speech",
            "speech_to_text", "sync_integration", "search_gmail", "read_gmail_thread",
            "get_curation_stats", "export_curated_dataset",
        }:
            async def _run_query() -> None:
                try:
                    await handler(message.payload)
                except Exception as exc:
                    try:
                        from websockets.exceptions import ConnectionClosed
                        if isinstance(exc, ConnectionClosed):
                            self._outbound_closed = True
                            return
                    except ImportError:
                        pass
                    logger.exception("error handling query type=%s", message.type)
                    if not self._outbound_closed:
                        try:
                            await self._send(error_message(f"{message.type} failed: {exc!r}", code="handler_error"))
                        except Exception:
                            self._outbound_closed = True

            task = asyncio.create_task(_run_query(), name=f"query-{message.type}-{self.session.id}")
            self._model_tasks.add(task)
            task.add_done_callback(self._model_tasks.discard)
            return

        try:
            await handler(message.payload)
        except Exception as exc:
            try:
                from websockets.exceptions import ConnectionClosed
                if isinstance(exc, ConnectionClosed):
                    self._outbound_closed = True
                    return
            except ImportError:
                pass
            logger.exception("error handling client message type=%s", message.type)
            if not self._outbound_closed:
                try:
                    await self._send(error_message(f"{message.type} failed: {exc!r}", code="handler_error"))
                except Exception:
                    self._outbound_closed = True

    async def _handle_ping(self, payload: dict) -> None:
        await self._send(server_message("pong", {}))

    async def _handle_rate_response(self, payload: dict) -> None:
        from training.curation import get_default_curation_store

        raw_rating = payload.get("rating")
        if raw_rating is None:
            await self._send(error_message("rate_response requires 'rating' (1-5)", code="bad_payload"))
            return
        try:
            rating = int(raw_rating)
        except (TypeError, ValueError):
            await self._send(error_message("rating must be an integer 1..5", code="bad_payload"))
            return

        message_id = str(payload.get("message_id") or "").strip()
        user_prompt = str(payload.get("user_prompt") or "").strip()
        assistant_response = str(payload.get("assistant_response") or "").strip()

        if not user_prompt or not assistant_response:
            msgs = list(getattr(self.session.conversation, "messages", []) or [])
            target_idx = None
            if message_id:
                for idx, m in enumerate(msgs):
                    if getattr(m, "id", None) == message_id and m.role.value == "assistant":
                        target_idx = idx
                        break
            if target_idx is None:
                for idx in range(len(msgs) - 1, -1, -1):
                    if msgs[idx].role.value == "assistant" and (msgs[idx].content or "").strip():
                        target_idx = idx
                        break
            if target_idx is not None:
                assistant_response = assistant_response or (msgs[target_idx].content or "").strip()
                message_id = message_id or str(getattr(msgs[target_idx], "id", "") or "")
                for j in range(target_idx - 1, -1, -1):
                    if msgs[j].role.value == "user" and (msgs[j].content or "").strip():
                        user_prompt = user_prompt or (msgs[j].content or "").strip()
                        break

        if not user_prompt or not assistant_response:
            await self._send(error_message("No user/assistant turn found to rate.", code="not_found"))
            return

        store = get_default_curation_store()
        entry = store.record_rating(
            user_prompt=user_prompt,
            assistant_response=assistant_response,
            rating=rating,
            session_id=self.session.id,
            message_id=message_id,
            task_type=str(payload.get("task_type") or "chat"),
            model_used=str(payload.get("model_used") or ""),
            tools_used=list(payload.get("tools_used") or []),
            tags=list(payload.get("tags") or []),
            feedback_note=str(payload.get("feedback_note") or ""),
            curated=payload.get("curated") if "curated" in payload else None,
        )
        await self._send(server_message("response_rated", {
            "entry_id": entry.entry_id,
            "rating": entry.rating,
            "curated": entry.curated,
            "stats": store.stats(),
        }))

    async def _handle_get_curation_stats(self, payload: dict) -> None:
        from training.curation import get_default_curation_store
        store = get_default_curation_store()
        await self._send(server_message("curation_stats", store.stats()))

    async def _handle_export_curated_dataset(self, payload: dict) -> None:
        from pathlib import Path
        from training.curation import get_default_curation_store

        store = get_default_curation_store()
        fmt = str(payload.get("format") or "sft").strip().lower()
        out_raw = payload.get("output_path")
        out_path = Path(out_raw) if out_raw else None
        if fmt == "dpo":
            res = store.export_dpo_pairs(out_path)
        else:
            min_rating = int(payload.get("min_rating", 4))
            include_prev = bool(payload.get("include_previously_exported", True))
            res = store.export_sft_jsonl(
                out_path,
                min_rating=min_rating,
                include_previously_exported=include_prev,
            )
        await self._send(server_message("curated_dataset_exported", {"format": fmt, **res}))

    async def _handle_device_event(self, payload: dict) -> None:
        """A paired companion device (phone client) reporting something
        that happened on it -- e.g. an incoming call, an SMS/notification,
        a connectivity change. This is intake, not a chat message: it does
        not go through ChatRuntime/Brain by itself. It is published on the
        RuntimeEvent router (kind=DEVICE_EVENT) so anything already
        subscribed there -- the debug UI, a future Brain perception hook,
        a reflex -- can react to it, without this handler needing to know
        who, if anyone, is listening.

        Deliberately minimal validation: this channel is reachable only
        after the HMAC auth handshake (see runtime.ui_bridge.server), so
        the sender is a trusted paired device, not an arbitrary client --
        but a malformed/missing field must still degrade to a clear
        bad_payload error rather than a 500-style handler_error.
        """
        device_id = (payload.get("device_id") or "").strip()
        event_type = (payload.get("event_type") or "").strip()
        if not device_id or not event_type:
            await self._send(error_message(
                "device_event requires non-empty 'device_id' and 'event_type'", code="bad_payload",
            ))
            return

        normalized = {
            "device_id": device_id,
            "event_type": event_type,
            "app_package": payload.get("app_package"),
            "title": payload.get("title"),
            "text": payload.get("text"),
            "timestamp": payload.get("timestamp"),
        }
        if event_type == "screen_frame":
            frame = str(payload.get("frame_b64") or "")
            if not frame or len(frame) > 2_500_000:
                await self._send(error_message("screen_frame must contain a JPEG frame under 2.5 MB", code="bad_payload"))
                return
            normalized["frame_b64"] = frame
            await self._context.router.publish(RuntimeEvent(
                kind=RuntimeEventKind.DEVICE_EVENT, session_id=self.session.id, payload=normalized,
            ))
            await self._send(server_message("device_event_ack", {"device_id": device_id, "accepted": True, "event_type": event_type}))
            return
        await self._context.router.publish(RuntimeEvent(
            kind=RuntimeEventKind.DEVICE_EVENT, session_id=self.session.id, payload=normalized,
        ))
        from ..autonomy.device_event_bridge import process_device_event
        bridge_res = await process_device_event(self._context, normalized)
        await self._send(server_message("device_event_ack", {"device_id": device_id, **bridge_res}))

    async def _handle_mobile_control(self, payload: dict) -> None:
        if not self._is_local_desktop():
            await self._send(error_message("Only a local authenticated desktop may control a paired phone", code="forbidden"))
            return
        device_id = str(payload.get("device_id") or "").strip()
        action = str(payload.get("action") or "").strip()
        allowed = {"home", "back", "recents", "notifications", "quick_settings"}
        if not device_id or action not in allowed:
            await self._send(error_message("mobile_control requires a device_id and an allowlisted action", code="bad_payload"))
            return
        from .server import _active_device_sockets
        sockets = list(_active_device_sockets.get(device_id, ()))
        if not sockets:
            await self._send(error_message("Target phone is not connected", code="not_found"))
            return
        import uuid
        request_id = str(payload.get("request_id") or uuid.uuid4())
        frame = server_message("mobile_control_request", {
            "request_id": request_id,
            "action": action,
        })
        delivered = 0
        for socket in sockets:
            try:
                await socket.send(frame)
                delivered += 1
            except Exception:
                pass
        if delivered == 0:
            await self._send(error_message("Could not deliver mobile control request", code="delivery_failed"))
        else:
            await self._send(server_message("mobile_control_sent", {"request_id": request_id, "device_id": device_id, "action": action}))

    async def _handle_mobile_control_result(self, payload: dict) -> None:
        if not payload.get("device_id"):
            await self._send(error_message("mobile_control_result requires device_id", code="bad_payload"))
            return
        message = server_message("mobile_control_result", payload)
        stale: list[Sender] = []
        for sender in tuple(_desktop_senders):
            try:
                await sender(message)
            except Exception:
                stale.append(sender)
        for sender in stale:
            _desktop_senders.discard(sender)

    async def _handle_send_message(self, payload: dict) -> None:
        text = (payload.get("text") or "").strip()
        browser_file = payload.get("file") if isinstance(payload.get("file"), dict) else None
        attachments: list[dict] = []
        if not text and not browser_file:
            await self._send(error_message("send_message requires non-empty 'text'", code="bad_payload"))
            return
        if browser_file:
            try:
                import base64
                import io
                import zipfile
                from pathlib import PurePath
                name = str(browser_file.get("name") or "attachment.txt")
                suffix = PurePath(name).suffix.lower()
                allowed = {".txt", ".md", ".py", ".json", ".csv", ".log", ".bat", ".html", ".css", ".js", ".ts", ".tsx", ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".zip"}
                if suffix not in allowed:
                    raise ValueError("This file type is not yet supported")
                raw = base64.b64decode(str(browser_file.get("data_b64") or ""), validate=True)
                limit = 8 * 1024 * 1024 if suffix in {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"} else 6 * 1024 * 1024 if suffix == ".zip" else 256 * 1024
                if len(raw) > limit:
                    raise ValueError(f"File exceeds the {limit // (1024 * 1024)} MB upload limit")
                if suffix in {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}:
                    mime = str(browser_file.get("mime") or "image/jpeg")
                    attachments.append({"type": "image", "mime": mime, "data_b64": str(browser_file.get("data_b64") or ""), "name": name})
                elif suffix == ".zip":
                    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                        entries = [info for info in archive.infolist() if not info.is_dir()]
                        if len(entries) > 200:
                            raise ValueError("ZIP contains too many files; limit is 200 entries")
                        listing = []
                        for info in entries:
                            line = f"- {info.filename} ({info.file_size} bytes)"
                            if info.file_size <= 128 * 1024 and PurePath(info.filename).suffix.lower() in {".txt", ".md", ".py", ".json", ".csv", ".log", ".html", ".css", ".js", ".ts", ".tsx"}:
                                body = archive.read(info).decode("utf-8", errors="replace")[:4000]
                                line += f"\n{body}"
                            listing.append(line)
                    text = f"{text}\n\nAttached ZIP {name}. Contents are inspection-only; nothing inside the archive was executed:\n" + "\n".join(listing)
                else:
                    content = raw.decode("utf-8", errors="replace")
                    text = f"{text}\n\nAttached browser file {name}:\n{content}".strip()
            except Exception as exc:
                await self._send(error_message(f"Could not attach browser file: {exc}", code="file_attachment_failed"))
                return
        selected_file = (payload.get("file_path") or "").strip()
        if selected_file:
            try:
                from pathlib import Path
                from agent_system.workspace_policy import default_policy
                path = default_policy().check(selected_file)
                if not path.is_file() or path.suffix.lower() not in {".txt", ".md", ".py", ".json", ".csv", ".log", ".bat", ".html", ".css", ".js"}:
                    raise ValueError("This file type is not yet readable as text")
                if path.stat().st_size > 256 * 1024:
                    raise ValueError("File exceeds the 256 KB chat limit; select a smaller text file")
                content = await asyncio.to_thread(path.read_text, encoding="utf-8", errors="replace")
                text = f"{text}\n\nSelected local file {path.name}:\n{content}"
            except Exception as exc:
                await self._send(error_message(f"Could not attach file: {exc}", code="file_attachment_failed"))
                return
        await self._dispatch_chat_text(text, attachments=attachments)

    async def _dispatch_chat_text(self, text: str, *, attachments: list | None = None) -> None:
        from ..session.persistent_store import get_shared_session_store
        store = get_shared_session_store()
        surface = "mobile" if self._client_meta.get("device_id") else "desktop"
        store.append_turn(
            role="user",
            content=text,
            device_id=self._client_meta.get("device_id"),
            source_surface=surface,
        )

        chat: ChatRuntime = self._context.chat
        try:
            output = await chat.handle_text(self.session.id, text, attachments=attachments)
        except TypeError:
            output = await chat.handle_text(self.session.id, text)
        if getattr(output, "text", None):
            store.append_turn(
                role="assistant",
                content=str(output.text),
                device_id=self._client_meta.get("device_id"),
                source_surface=surface,
            )
        voice = self._context.voice_runtime
        if voice is not None and self.session.voice.mode != VoiceMode.OFF and getattr(output, "text", None):
            # Synthesis can block on Windows SAPI. Never hold the socket's
            # receive loop while speech is being prepared or played.
            from runtime.voice.speech_summary import spoken_reply
            task = asyncio.create_task(self._speak_reply(spoken_reply(output.text)))
            self._speech_tasks.add(task)
            task.add_done_callback(self._speech_tasks.discard)

    async def _handle_cancel_generation(self, payload: dict) -> None:
        if self._active_chat_task is not None and not self._active_chat_task.done():
            self._active_chat_task.cancel()
        if self._context.voice_runtime is not None:
            await self._context.voice_runtime.interrupt(self.session.id, reason="client_cancelled")
        # No direct send here: ChatRuntime publishes MESSAGE_CREATED /
        # THOUGHT_* / MESSAGE_UPDATED on the router, and _on_runtime_event
        # (subscribed in open()) fans those out to this socket already.
        # Sending a second, separate reply here would double-deliver.

    async def _speak_reply(self, text: str) -> None:
        # Scale timeout with reply length so longer spoken responses on Windows SAPI
        # do not spuriously fail with TimeoutError.
        timeout_s = max(30.0, min(180.0, len(text) / 6.0 + 15.0))
        try:
            await asyncio.wait_for(
                self._context.voice_runtime.speak(self.session.id, text), timeout=timeout_s,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("text reply speech failed: %s", exc, exc_info=True)
            if not self._outbound_closed:
                await self._context.router.publish(RuntimeEvent(
                    kind=RuntimeEventKind.NOTICE, session_id=self.session.id,
                    payload={"notice": f"Speech unavailable: {exc}", "level": "error"},
                ))

    async def _handle_run_command(self, payload: dict) -> None:
        command = (payload.get("command") or "").strip()
        if not command:
            await self._send(error_message("run_command requires non-empty 'command'", code="bad_payload"))
            return
        await self._dispatch_chat_text(command)

    async def _handle_voice_set_mode(self, payload: dict) -> None:
        mode_raw = payload.get("mode", "off")
        try:
            mode = VoiceMode(mode_raw)
        except ValueError:
            await self._send(error_message(f"unknown voice mode: {mode_raw}", code="bad_payload"))
            return
        if self._context.voice_runtime is None:
            await self._send(error_message("voice runtime not available", code="unavailable"))
            return
        await self._context.voice_runtime.set_mode(self.session.id, mode)
        await self._send(server_message("voice_mode_changed", {"mode": mode.value}))

    async def _handle_voice_ptt_start(self, payload: dict) -> None:
        if self._context.voice_runtime is None:
            await self._send(error_message("voice runtime not available", code="unavailable"))
            return
        await self._context.voice_runtime.push_to_talk_start(self.session.id)

    async def _handle_voice_ptt_stop(self, payload: dict) -> None:
        if self._context.voice_runtime is None:
            await self._send(error_message("voice runtime not available", code="unavailable"))
            return
        audio = self._decode_audio(payload)
        await self._context.voice_runtime.push_to_talk_stop(self.session.id, audio)

    async def _handle_voice_audio_chunk(self, payload: dict) -> None:
        if self._context.voice_runtime is None:
            await self._send(error_message("voice runtime not available", code="unavailable"))
            return
        audio = self._decode_audio(payload)

        # Wake-word gating: continuous_audio_chunk() transcribes
        # every chunk unconditionally whenever mode is CONTINUOUS *or*
        # WAKE_WORD -- there was previously no branch anywhere that
        # ever called wake_word_audio_chunk() (which runs the actual
        # engine.detect_wake_word() check), so "wake word" mode
        # behaved exactly like "continuous" mode: SAM transcribed and
        # responded to everything the mic picked up instead of staying
        # silent until its name was said. Gate here: while in
        # WAKE_WORD mode and not already mid-utterance (LISTENING was
        # just set by a just-detected wake word, or we're already
        # TRANSCRIBING/PROCESSING that utterance), run wake-word
        # detection only; once detected (or once already listening for
        # this utterance), fall through to real transcription like
        # continuous mode does.
        if self.session.voice.mode == VoiceMode.WAKE_WORD and self.session.voice.phase not in (
            VoicePhase.LISTENING, VoicePhase.TRANSCRIBING, VoicePhase.PROCESSING,
        ):
            await self._context.voice_runtime.wake_word_audio_chunk(self.session.id, audio)
            return

        await self._context.voice_runtime.continuous_audio_chunk(self.session.id, audio)

    async def _handle_voice_interrupt(self, payload: dict) -> None:
        if self._context.voice_runtime is None:
            await self._send(error_message("voice runtime not available", code="unavailable"))
            return
        await self._context.voice_runtime.interrupt(self.session.id, reason=payload.get("reason", "client_requested"))

    async def _handle_get_history(self, payload: dict) -> None:
        await self._send(server_message("history", {
            "history": self.session.conversation.history_for_display(),
        }))

    async def _handle_get_sessions(self, payload: dict) -> None:
        """Expose real in-process conversation summaries for the browser sidebar.

        Sessions deliberately remain runtime-owned and are not fabricated by
        the client.  The browser can resume a disconnected session using the
        already-established ``resume_session`` command.
        """
        sessions = []
        for session in self._context.sessions.list_all():
            conversation = session.conversation
            messages = conversation.history_for_display()
            preview = next((m["content"] for m in reversed(messages)
                            if m.get("role") == "user" and m.get("content")), "")
            sessions.append({
                **session.to_summary_dict(),
                "title": conversation.title,
                "preview": preview[:100],
                "updatedAt": conversation.updated_at,
            })
        sessions.sort(key=lambda item: item["updatedAt"], reverse=True)
        await self._send(server_message("sessions", {"sessions": sessions}))

    async def _handle_get_health(self, payload: dict) -> None:
        await self._send(server_message("health", application_health_summary(self._context.application)))

    async def _handle_get_debug_snapshot(self, payload: dict) -> None:
        """Return one consolidated development-lab snapshot.

        This is intentionally observational: it never starts models, tools,
        plugins, or external processes. It gives the debug UI one stable
        endpoint for routing, model, agent, plugin, memory and performance
        state.
        """
        app = self._context.application
        gateway = getattr(app, "model_gateway", None)
        perf = getattr(self._context, "performance_monitor", None)
        tracer = getattr(self._context, "tracer", None)
        agent = getattr(getattr(app, "brain", None), "agent_system", None)
        if agent is None:
            brain_adapter = getattr(app, "adapters", {}).get("brain")
            brain = getattr(brain_adapter, "instance", None)
            agent = getattr(brain, "agent_system", None)
        registry = agent.get("registry") if isinstance(agent, dict) else None
        def _call(obj, method, default=None):
            if obj is None:
                return default
            fn = getattr(obj, method, None)
            if not callable(fn):
                return default
            try:
                return fn()
            except Exception as exc:
                return {"error": f"{type(exc).__name__}: {exc}"}

        brain = getattr(app, "brain", None)
        if brain is None:
            adapter = getattr(app, "adapters", {}).get("brain")
            brain = getattr(adapter, "instance", None)

        autonomous = getattr(app, "autonomous_core", None)
        phase7 = getattr(app, "phase7_controller", None)
        authorities = getattr(app, "phase7_authorities", None)
        memory = None
        mem_adapter = getattr(app, "adapters", {}).get("memory")
        if mem_adapter is not None:
            memory = getattr(mem_adapter, "instance", mem_adapter)

        phase7_state = {
            "available": phase7 is not None,
            "authorities": ([
                {"name": b.name, "source": b.source, "component": type(b.component).__name__}
                for b in authorities.bindings()
            ] if authorities is not None and hasattr(authorities, "bindings") else []),
            "missing_authorities": (authorities.missing() if authorities is not None and hasattr(authorities, "missing") else []),
            "recent_decisions": ([
                {"action": d.action, "reason": d.reason, "confidence": d.confidence, "timestamp": d.timestamp}
                for d in getattr(phase7, "decisions", [])[-20:]
            ] if phase7 is not None else []),
        }

        payload_out = {
            "model": gateway.status() if gateway is not None and hasattr(gateway, "status") else {},
            "performance": perf.snapshot() if perf is not None and hasattr(perf, "snapshot") else {},
            "tracing": tracer.stats() if tracer is not None and hasattr(tracer, "stats") else {},
            "plugins": (getattr(app, "plugin_manager", None).status()
                        if getattr(app, "plugin_manager", None) is not None else []),
            "skills": ([
                {"id":r.descriptor.id,"name":r.descriptor.name,"enabled":r.enabled,"version":r.descriptor.metadata.version}
                for r in getattr(app, "skill_manager", None).list_skills()
            ] if getattr(app, "skill_manager", None) is not None else []),
            "capabilities": (getattr(app, "capability_manager", None).list()
                             if getattr(app, "capability_manager", None) is not None else []),
            "tools": (registry.describe_for_prompt() if registry is not None and hasattr(registry, "describe_for_prompt") else ""),
            "health": application_health_summary(app),
            "architecture": {
                "adapters": sorted(getattr(app, "adapters", {}).keys()),
                "cross_links": getattr(getattr(app, "cross_links", None), "__dict__", {}),
                "router": type(getattr(app, "router", None)).__name__ if getattr(app, "router", None) is not None else None,
                "knowledge_graph": _call(getattr(app, "knowledge_graph", None), "get_stats", {}),
                "kams": type(getattr(app, "kams_controller", None)).__name__ if getattr(app, "kams_controller", None) is not None else None,
            },
            "brain": _call(brain, "status", {}),
            "autonomy": _call(autonomous, "status", {}),
            "agents": _call(getattr(autonomous, "agent_manager", None), "status", {}) if autonomous is not None else {},
            "orchestrator": _call(getattr(autonomous, "agent_manager", None), "orchestrator", {}) if autonomous is not None else {},
            "memory": _call(memory, "snapshot", {}),
            "phase7": phase7_state,
        }
        await self._send(server_message("debug_snapshot", payload_out))

    async def _handle_get_skills(self, payload: dict) -> None:
        manager = getattr(self._context.application, "skill_manager", None)
        rows=[]
        if manager is not None:
            for record in manager.list_skills():
                d=record.descriptor
                rows.append({"id":d.id,"name":d.name,"description":d.description,"version":d.metadata.version,"enabled":record.enabled,"triggers":list(d.triggers)})
        await self._send(server_message("skills", {"skills": rows}))

    async def _handle_install_skill(self, payload: dict) -> None:
        manager = getattr(self._context.application, "skill_manager", None)
        path = (payload.get("zip_path") or "").strip()
        url = (payload.get("github_url") or "").strip()
        overwrite = bool(payload.get("overwrite", False))
        if manager is None:
            await self._send(error_message("skill_system unavailable", code="unavailable"))
            return
        if not path and not url:
            await self._send(error_message("Choose a ZIP file or enter a GitHub skill repository URL", code="bad_payload"))
            return
        try:
            if url:
                from skill_system.github_import import install_github_skill
                record = await asyncio.to_thread(install_github_skill, manager, url)
            else:
                record = await asyncio.to_thread(manager.install_from_zip, path, overwrite=overwrite)
        except Exception as exc:
            await self._send(error_message(f"Skill import failed: {exc}", code="skill_install_failed"))
            return
        await self._handle_get_skills({})
        await self._send(server_message("skill_installed",{"skill":{"id":record.id,"name":record.name,"version":record.metadata.version}}))

    async def _handle_enable_skill(self, payload: dict) -> None:
        manager=getattr(self._context.application,"skill_manager",None); sid=(payload.get("skill_id") or "").strip()
        if manager is None: await self._send(error_message("skill_system unavailable",code="unavailable")); return
        manager.enable(sid); await self._send(server_message("skills",{"skills":[{"id":r.descriptor.id,"name":r.descriptor.name,"description":r.descriptor.description,"version":r.descriptor.metadata.version,"enabled":r.enabled,"triggers":list(r.descriptor.triggers)} for r in manager.list_skills()]}))

    async def _handle_disable_skill(self, payload: dict) -> None:
        manager=getattr(self._context.application,"skill_manager",None); sid=(payload.get("skill_id") or "").strip()
        if manager is None: await self._send(error_message("skill_system unavailable",code="unavailable")); return
        manager.disable(sid); await self._send(server_message("skills",{"skills":[{"id":r.descriptor.id,"name":r.descriptor.name,"description":r.descriptor.description,"version":r.descriptor.metadata.version,"enabled":r.enabled,"triggers":list(r.descriptor.triggers)} for r in manager.list_skills()]}))

    async def _handle_uninstall_skill(self, payload: dict) -> None:
        manager=getattr(self._context.application,"skill_manager",None); sid=(payload.get("skill_id") or "").strip()
        if manager is None: await self._send(error_message("skill_system unavailable",code="unavailable")); return
        manager.uninstall(sid); await self._handle_get_skills({})

    async def _handle_get_capabilities(self, payload: dict) -> None:
        manager=getattr(self._context.application,"capability_manager",None)
        await self._send(server_message("capabilities",{"capabilities":manager.list() if manager is not None else []}))

    async def _handle_inspect_capability(self, payload: dict) -> None:
        manager=getattr(self._context.application,"capability_manager",None); url=(payload.get("repo_url") or "").strip()
        if manager is None: await self._send(error_message("capability_runtime unavailable",code="unavailable")); return
        from tempfile import TemporaryDirectory
        import subprocess
        with TemporaryDirectory(prefix="sam_cap_ui_inspect_") as tmp:
            subprocess.run(
                ["git", "clone", "--depth", "1", url, tmp],
                check=True, capture_output=True, text=True, timeout=120,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            r=manager.inspect_path(tmp,url)
        await self._send(server_message("capability_inspection",{"repo_url":url,"runtimes":list(r.runtimes),"candidates":[{"command":list(c.command),"label":c.label,"reason":c.reason,"port":c.port} for c in r.candidates],"network_required":r.network_required,"likely_ui":r.likely_ui,"notes":list(r.notes)}))

    async def _handle_install_capability(self, payload: dict) -> None:
        manager = getattr(self._context.application, "capability_manager", None)
        url = (payload.get("repo_url") or "").strip()
        cid = (payload.get("capability_id") or "").strip()
        if manager is None:
            await self._send(error_message("capability_runtime unavailable", code="unavailable"))
            return
        if not url:
            await self._send(error_message("Enter a GitHub repository URL", code="bad_payload"))
            return
        await self._send(server_message("capability_install_status", {"state": "working", "detail": "Cloning and inspecting repository..."}))
        try:
            rec = await asyncio.to_thread(manager.install_github, url, capability_id=cid or None)
        except Exception as exc:
            logger.warning("capability install failed: %s", exc, exc_info=True)
            await self._send(server_message("capability_install_status", {"state": "failed", "detail": f"{type(exc).__name__}: {exc}"}))
            return
        await self._send(server_message("capabilities", {"capabilities": manager.list(), "installed": rec.to_dict()}))
        await self._send(server_message("capability_install_status", {"state": "complete", "detail": f"{rec.name} inspected. Review it before enabling."}))

    async def _handle_approve_capability(self, payload: dict) -> None:
        manager=getattr(self._context.application,"capability_manager",None); cid=(payload.get("capability_id") or "").strip()
        if manager is None: await self._send(error_message("capability_runtime unavailable",code="unavailable")); return
        rec=manager.approve(cid,allow_network=bool(payload.get("allow_network",False)))
        await self._send(server_message("capabilities",{"capabilities":manager.list(),"approved":rec.to_dict()}))

    async def _handle_start_capability(self, payload: dict) -> None:
        manager=getattr(self._context.application,"capability_manager",None); cid=(payload.get("capability_id") or "").strip()
        if manager is None: await self._send(error_message("capability_runtime unavailable",code="unavailable")); return
        rec=await asyncio.to_thread(manager.start,cid)
        await self._send(server_message("capabilities",{"capabilities":manager.list(),"started":rec.to_dict()}))

    async def _handle_stop_capability(self, payload: dict) -> None:
        manager=getattr(self._context.application,"capability_manager",None); cid=(payload.get("capability_id") or "").strip()
        if manager is None: await self._send(error_message("capability_runtime unavailable",code="unavailable")); return
        rec=await asyncio.to_thread(manager.stop,cid)
        await self._send(server_message("capabilities",{"capabilities":manager.list(),"stopped":rec.to_dict()}))

    async def _handle_uninstall_capability(self, payload: dict) -> None:
        manager=getattr(self._context.application,"capability_manager",None); cid=(payload.get("capability_id") or "").strip()
        if manager is None: await self._send(error_message("capability_runtime unavailable",code="unavailable")); return
        await asyncio.to_thread(manager.uninstall,cid)
        await self._handle_get_capabilities({})

    async def _handle_get_models(self, payload: dict) -> None:
        eco=getattr(self._context.application,"model_ecosystem",None)
        if eco is None:
            gateway = getattr(self._context, "model_gateway", None) or getattr(self._context.application, "model_gateway", None)
            if gateway is not None and hasattr(gateway, "list_models"):
                rows = await gateway.list_models()
                await self._send(server_message("models", {"models": rows}))
                return
            await self._send(error_message("model ecosystem unavailable",code="unavailable")); return
        from core.model_orchestrator.local_ollama import model_rows
        try:
            rows = await model_rows(eco.center.catalog())
        except Exception as exc:
            await self._send(server_message("models", {"models": eco.center.catalog(),
                                                      "ollama_error": str(exc)}))
            return
        for r in rows:
            size_gb = float(r.get("size_gb") or 0)
            if size_gb > 6.0:
                r["exceeds_vram"] = True
                r["vram_note"] = f"{size_gb:.1f} GB > 6 GB VRAM (RAM spillover)"
        await self._send(server_message("models", {"models": rows}))

    async def _handle_get_evolution_status(self, payload: dict) -> None:
        service = getattr(self._context, "evolution_service", None)
        if service is None:
            await self._send(error_message("model evolution service unavailable", code="unavailable")); return
        await self._send(server_message("evolution_status", service.snapshot()))

    async def _handle_get_model(self, payload: dict) -> None:
        eco=getattr(self._context.application,"model_ecosystem",None); mid=(payload.get("model_id") or "").strip()
        if eco is None or not mid: await self._send(error_message("get_model requires model_id",code="bad_payload")); return
        rows=[r for r in eco.center.catalog() if r["id"]==mid]
        if not rows: await self._send(error_message(f"unknown model: {mid}",code="not_found")); return
        await self._send(server_message("model",rows[0]))

    async def _handle_install_model(self, payload: dict) -> None:
        eco=getattr(self._context.application,"model_ecosystem",None); mid=(payload.get("model_id") or "").strip()
        if eco is None or not mid: await self._send(error_message("install_model requires model_id",code="bad_payload")); return
        if not any(row["id"] == mid for row in eco.center.catalog()):
            await self._send(error_message(f"unknown model: {mid}", code="not_found")); return
        await self._send(server_message("model_operation", {"model_id": mid, "state": "downloading"}))
        async def install():
            try:
                m = await eco.center.install(mid)
                if not self._outbound_closed:
                    await self._send(server_message("model_installed", {"model_id": mid, "state": m.state.value}))
                    await self._handle_get_models({})
            except Exception as exc:
                logger.warning("install_model(%s) failed: %r", mid, exc)
                if not self._outbound_closed:
                    await self._send(error_message(f"could not download {mid}: {exc}", code="install_failed"))
        task = asyncio.create_task(install())
        self._model_tasks.add(task)
        task.add_done_callback(self._model_tasks.discard)

    async def _handle_remove_model(self, payload: dict) -> None:
        eco=getattr(self._context.application,"model_ecosystem",None); mid=(payload.get("model_id") or "").strip()
        if eco is None or not mid: await self._send(error_message("remove_model requires model_id",code="bad_payload")); return
        await eco.center.remove(mid); await self._send(server_message("model_removed",{"model_id":mid}))

    async def _handle_enable_model(self, payload: dict) -> None:
        eco=getattr(self._context.application,"model_ecosystem",None); mid=(payload.get("model_id") or "").strip()
        if eco is None or not mid: await self._send(error_message("enable_model requires model_id",code="bad_payload")); return
        m=eco.center.set_enabled(mid,bool(payload.get("enabled",True))); await self._send(server_message("model_enabled",{"model_id":mid,"enabled":m.enabled}))

    async def _handle_unload_model(self, payload: dict) -> None:
        eco=getattr(self._context.application,"model_ecosystem",None); mid=(payload.get("model_id") or "").strip()
        if eco is None or not mid: await self._send(error_message("unload_model requires model_id",code="bad_payload")); return
        await eco.runtime.unload(mid); await self._send(server_message("model_unloaded",{"model_id":mid}))

    async def _handle_get_chat_model(self, payload: dict) -> None:
        """Current chat backend/model, from the live LLMRouter -- not
        the catalog's static 'installed' flag, which only says a model
        is *available*, not that it's the one currently answering."""
        router = getattr(self._context.application, "llm_router", None)
        if router is None or not hasattr(router, "describe"):
            gateway = getattr(self._context, "model_gateway", None) or getattr(self._context.application, "model_gateway", None)
            if gateway is not None and hasattr(gateway, "describe"):
                await self._send(server_message("chat_model", {**gateway.describe(),
                    "coding_model": getattr(gateway, "coding_model", None)}))
                return
            await self._send(error_message("chat LLM router unavailable", code="unavailable")); return
        await self._send(server_message("chat_model", {**router.describe(),
            "coding_model": getattr(router, "coding_model", None)}))

    async def _handle_switch_coding_model(self, payload: dict) -> None:
        gateway = getattr(self._context, "model_gateway", None) or getattr(self._context.application, "model_gateway", None)
        mid = (payload.get("model_id") or "").strip()
        if gateway is None or not mid:
            await self._send(error_message("coding model requires model_id", code="bad_payload")); return
        try:
            result = await gateway.switch_coding_model(mid)
        except Exception as exc:
            await self._send(error_message(f"could not assign coding model: {exc}", code="switch_failed")); return
        await self._send(server_message("coding_model_switched", result))

    async def _handle_switch_chat_model(self, payload: dict) -> None:
        """Hot-swap the live chat LLM to a different local catalog
        model -- installing/downloading it first if it isn't already
        on disk. This is the entry point a UI's model picker calls;
        all the actual lookup/install/swap logic lives in
        ModelGateway.switch_chat_model so it stays testable and reusable
        outside the websocket transport.
        """
        gateway = getattr(self._context, "model_gateway", None) or getattr(self._context.application, "model_gateway", None)
        mid = (payload.get("model_id") or "").strip()
        if gateway is None:
            await self._send(error_message("model gateway unavailable", code="unavailable")); return
        if not mid:
            await self._send(error_message("switch_chat_model requires model_id", code="bad_payload")); return
        await self._send(server_message("model_operation", {"model_id": mid, "state": "switching"}))
        async def switch():
            try:
                result = await gateway.switch_chat_model(mid)
                if not self._outbound_closed:
                    await self._send(server_message("chat_model_switched", result))
                    await self._handle_get_models({})
            except Exception as exc:
                logger.warning("switch_chat_model(%s) failed: %r", mid, exc)
                if not self._outbound_closed:
                    await self._send(error_message(f"could not switch to {mid}: {exc}", code="switch_failed"))
        task = asyncio.create_task(switch())
        self._model_tasks.add(task)
        task.add_done_callback(self._model_tasks.discard)

    async def _handle_generate_image(self, payload: dict) -> None:
        gateway = getattr(self._context.application, "model_gateway", None)
        prompt = (payload.get("prompt") or "").strip()
        if gateway is None:
            await self._send(error_message("model gateway unavailable", code="unavailable")); return
        if not prompt:
            await self._send(error_message("generate_image requires prompt", code="bad_payload")); return
        params = {k: v for k, v in payload.items() if k not in ("prompt", "model_id")}
        try:
            result = await gateway.generate_image(prompt, model_id=payload.get("model_id"), **params)
        except Exception as exc:
            logger.warning("generate_image failed: %r", exc)
            await self._send(error_message(f"image generation failed: {exc}", code="generation_failed")); return
        await self._send(server_message("image_generated", result))

    async def _handle_generate_video(self, payload: dict) -> None:
        gateway = getattr(self._context.application, "model_gateway", None)
        prompt = (payload.get("prompt") or "").strip()
        if gateway is None:
            await self._send(error_message("model gateway unavailable", code="unavailable")); return
        if not prompt:
            await self._send(error_message("generate_video requires prompt", code="bad_payload")); return
        try:
            # Video generation can run for minutes; this handler awaits
            # the whole thing rather than returning a job id + polling,
            # matching every other handler's request/response shape.
            # A future revision should make this a background task with
            # progress events if real usage makes that latency a problem.
            result = await gateway.generate_video(prompt, model_id=payload.get("model_id"))
        except Exception as exc:
            logger.warning("generate_video failed: %r", exc)
            await self._send(error_message(f"video generation failed: {exc}", code="generation_failed")); return
        await self._send(server_message("video_generated", result))

    async def _handle_text_to_speech(self, payload: dict) -> None:
        gateway = getattr(self._context.application, "model_gateway", None)
        text = (payload.get("text") or "").strip()
        if gateway is None:
            await self._send(error_message("model gateway unavailable", code="unavailable")); return
        if not text:
            await self._send(error_message("text_to_speech requires text", code="bad_payload")); return
        try:
            result = await gateway.text_to_speech(text, model_id=payload.get("model_id"))
        except Exception as exc:
            logger.warning("text_to_speech failed: %r", exc)
            await self._send(error_message(f"text_to_speech failed: {exc}", code="generation_failed")); return
        await self._send(server_message("speech_generated", result))

    async def _handle_speech_to_text(self, payload: dict) -> None:
        import base64
        gateway = getattr(self._context.application, "model_gateway", None)
        audio_b64 = payload.get("audio_b64") or ""
        if gateway is None:
            await self._send(error_message("model gateway unavailable", code="unavailable")); return
        if not audio_b64:
            await self._send(error_message("speech_to_text requires audio_b64", code="bad_payload")); return
        try:
            audio = base64.b64decode(audio_b64)
        except Exception:
            await self._send(error_message("audio_b64 is not valid base64", code="bad_payload")); return
        try:
            result = await gateway.speech_to_text(audio, model_id=payload.get("model_id"))
        except Exception as exc:
            logger.warning("speech_to_text failed: %r", exc)
            detail = str(exc)
            missing = any(token in detail.lower() for token in ("no installed model", "not installed", "snapshot", "whisper"))
            code = "capability_unavailable" if missing else "generation_failed"
            message = ("Speech-to-text is unavailable because no compatible local speech model is installed. "
                       "Install a Whisper-compatible model from the Models panel and try again."
                       if missing else f"speech_to_text failed: {detail}")
            await self._send(error_message(message, code=code)); return
        await self._send(server_message("transcription", result))

    async def _handle_get_plugins(self, payload: dict) -> None:
        """Returns plugin_system.PluginManager.status() rows -- the same
        data integration_layer.health.HealthReport.plugins_detail
        exposes over the /health path, just reachable live over the
        socket a running client already has open, without polling
        the whole health report for one panel. Empty list (not an
        error) if plugin_system never bootstrapped this boot -- see
        _compose_plugins()'s own skip reasons in the boot cross_links
        report for why, surfaced separately via get_health.
        """
        manager = getattr(self._context.application, "plugin_manager", None)
        await self._send(server_message("plugins", {
            "plugins": manager.status() if manager is not None else [],
        }))

    async def _handle_enable_plugin(self, payload: dict) -> None:
        plugin_id = (payload.get("plugin_id") or "").strip()
        if not plugin_id:
            await self._send(error_message("enable_plugin requires non-empty 'plugin_id'", code="bad_payload"))
            return
        manager = getattr(self._context.application, "plugin_manager", None)
        if manager is None:
            await self._send(error_message("plugin_system is not available this boot", code="unavailable"))
            return
        try:
            manager.enable(plugin_id)
        except Exception as exc:
            await self._send(error_message(f"enable_plugin({plugin_id!r}) failed: {exc!r}", code="handler_error"))
            return
        await self._send(server_message("plugins", {"plugins": manager.status()}))

    async def _handle_disable_plugin(self, payload: dict) -> None:
        plugin_id = (payload.get("plugin_id") or "").strip()
        if not plugin_id:
            await self._send(error_message("disable_plugin requires non-empty 'plugin_id'", code="bad_payload"))
            return
        manager = getattr(self._context.application, "plugin_manager", None)
        if manager is None:
            await self._send(error_message("plugin_system is not available this boot", code="unavailable"))
            return
        try:
            manager.disable(plugin_id)
        except Exception as exc:
            await self._send(error_message(f"disable_plugin({plugin_id!r}) failed: {exc!r}", code="handler_error"))
            return
        await self._send(server_message("plugins", {"plugins": manager.status()}))

    async def _handle_get_telemetry(self, payload: dict) -> None:
        """Returns live hardware profile, resident model, VRAM budget, power/thermals, and Ollama status."""
        from ..background.hardware_monitor import collect_hardware_telemetry
        snap = await asyncio.to_thread(collect_hardware_telemetry, include_ollama=True)

        chat_model = "unknown"
        router = getattr(self._context.application, "llm_router", None)
        if router and hasattr(router, "describe"):
            chat_model = str(router.describe().get("model") or chat_model)
        elif router and hasattr(router, "active_model"):
            chat_model = str(router.active_model)
        else:
            mg = getattr(self._context, "model_gateway", None)
            if mg and hasattr(mg, "_current_resident_model") and mg._current_resident_model:
                chat_model = mg._current_resident_model.replace("ollama:", "")
            elif mg and hasattr(mg, "_default_model") and mg._default_model:
                chat_model = str(mg._default_model)

        is_stopped = False
        autonomy_mode = "auto"
        pe = getattr(self._context, "permission_engine", None)
        if pe is not None:
            if hasattr(pe, "emergency_stopped"):
                is_stopped = pe.emergency_stopped
            if hasattr(pe, "autonomy_mode"):
                autonomy_mode = getattr(pe.autonomy_mode, "value", str(pe.autonomy_mode))

        task_queue_depth = 0
        te = getattr(self._context, "task_engine", None)
        if te is not None and hasattr(te, "store"):
            try:
                task_queue_depth = len(te.store.list_active_tasks())
            except Exception:
                pass

        proactive_status = None
        aj = getattr(self._context, "ambient_jarvis", None)
        if aj is not None and hasattr(aj, "status"):
            try:
                proactive_status = aj.status()
            except Exception:
                proactive_status = None

        await self._send(server_message("telemetry", {
            "gpu_name": snap.gpu_name,
            "gpu_available": snap.gpu_available,
            "gpu_util": snap.gpu_util_percent,
            "gpu_temp_c": snap.gpu_temp_c,
            "vram_total": snap.vram_total_mb,
            "vram_used": snap.vram_used_mb,
            "vram_free": snap.vram_free_mb,
            "ram_total": snap.ram_total_mb,
            "ram_used": snap.ram_used_mb,
            "ram_available": snap.ram_total_mb > 0,
            "cpu_percent": snap.cpu_percent,
            "battery_percent": snap.battery_percent,
            "power_plugged": snap.power_plugged,
            "ollama_available": snap.ollama_available,
            "ollama_models": snap.ollama_models,
            "warnings": snap.warnings,
            "task_queue_depth": task_queue_depth,
            "resident_model": chat_model,
            "model_routing": getattr(router, "describe", lambda: {})() if router is not None else {},
            "emergency_stopped": is_stopped,
            "autonomy_mode": autonomy_mode,
            "proactive": proactive_status,
        }))

    async def _handle_get_session_state(self, payload: dict) -> None:
        """Report whether an interactive desktop session is unlocked and reachable."""
        from ..session_agent.ipc import SessionAgentClient
        from ..session_agent.session_probe import probe_interactive_session

        client = SessionAgentClient()
        res = await client.call("get_session_state")
        if res.get("ok"):
            await self._send(server_message("session_state", {
                "agent_connected": True,
                "interactive_available": bool(res.get("interactive_available")),
                "session_locked": bool(res.get("session_locked")),
                "session_id": res.get("session_id"),
                "reason": res.get("reason", ""),
            }))
            return

        local_probe = probe_interactive_session()
        await self._send(server_message("session_state", {
            "agent_connected": False,
            "interactive_available": local_probe.interactive_available,
            "session_locked": local_probe.session_locked,
            "session_id": local_probe.session_id,
            "reason": f"agent_unreachable:{res.get('error', 'unknown')};local:{local_probe.reason}",
        }))

    async def _handle_get_tasks(self, payload: dict) -> None:
        """Returns active and recent autonomous tasks from task engine."""
        try:
            te = getattr(self._context, "task_engine", None)
            if te is not None and hasattr(te, "store"):
                store = te.store
            else:
                from autonomy.task_engine.sqlite_store import SQLiteTaskStore
                store = SQLiteTaskStore()
            tasks = [t.to_dict() for t in store.list_tasks(limit=25)]
            bw = getattr(self._context, "background_work", None)
            if bw is not None and hasattr(bw, "status"):
                state_map = {
                    "queued": "READY",
                    "running": "EXECUTING",
                    "needs_review": "COMPLETED",
                    "cancelled": "CANCELLED",
                    "failed": "FAILED",
                    "interrupted": "INTERRUPTED",
                }
                for job in bw.status():
                    raw_state = str(job.get("state") or "queued").lower()
                    tasks.append({
                        "task_id": job.get("id", ""),
                        "objective": job.get("goal", ""),
                        "description": job.get("detail", ""),
                        "status": state_map.get(raw_state, raw_state.upper()),
                        "risk_level": "routine",
                        "created_at": job.get("created_at", 0),
                        "updated_at": job.get("created_at", 0),
                        "observed_result": (job.get("result") or "")[:600] or None,
                        "error": job.get("detail") if raw_state in {"failed", "interrupted"} else None,
                        "plan": {"steps": []},
                        "evidence": [],
                    })
            tasks.sort(key=lambda t: float(t.get("updated_at") or t.get("created_at") or 0), reverse=True)
            await self._send(server_message("tasks", {"tasks": tasks[:35]}))
        except Exception as exc:
            logger.warning("get_tasks failed: %r", exc)
            await self._send(server_message("tasks", {"tasks": []}))

    async def _handle_get_activity(self, payload: dict) -> None:
        """Returns recent tool execution records."""
        logs = []
        try:
            from config.app_paths import data_root
            import json
            audit_file = data_root() / "data" / "audit.log"
            if audit_file.exists():
                lines = audit_file.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[-30:]
                for line in reversed(lines):
                    try:
                        logs.append(json.loads(line))
                    except Exception:
                        logs.append({"raw": line})
        except Exception:
            pass
        await self._send(server_message("activity_log", {"logs": logs}))

    async def _handle_get_memory_stats(self, payload: dict) -> None:
        """Returns memory metrics across all tiers."""
        stats = {
            "working_focus": "None",
            "scratchpad_slots": 0,
            "episodic_count": 0,
            "episodic_traces": 0,
            "semantic_concepts": 0,
            "semantic_facts": 0,
            "kg_nodes": 0,
            "kg_edges": 0,
            "skills_count": 0,
        }
        kg_nodes = 0
        kg_edges = 0
        ep = 0
        sem = 0
        proc = 0
        focus = ""
        try:
            mgr = getattr(self._context, "memory_manager", None)
            should_close = False
            if mgr is None:
                from memory.manager import MemoryManager
                mgr = MemoryManager()
                should_close = True
            ctx = mgr.get_working_context()
            focus = ctx.active_focus or ""
            stats["scratchpad_slots"] = len(ctx.scratchpad)
            kg_nodes = len(getattr(mgr.graph, "_nodes", {}))
            kg_edges = sum(len(v) for v in getattr(mgr.graph, "_edges", {}).values()) if isinstance(getattr(mgr.graph, "_edges", None), dict) else len(getattr(mgr.graph, "_edges", []))
            if hasattr(mgr, "core") and hasattr(mgr.core, "_all_memories"):
                from memory.core.models import MemoryType
                all_mems = mgr.core._all_memories()
                ep = sum(1 for m in all_mems if m.memory_type == MemoryType.EPISODIC)
                sem = sum(1 for m in all_mems if m.memory_type == MemoryType.SEMANTIC)
                proc = sum(1 for m in all_mems if m.memory_type == MemoryType.PROCEDURAL)
            if should_close:
                mgr.close()
        except Exception as exc:
            logger.debug("MemoryManager stats lookup: %r", exc)

        # Also aggregate authoritative Brain / KnowledgeGraphService / LTM / SemanticMemory counts
        try:
            brain = getattr(self._context, "brain", None) or getattr(self._context.application, "brain", None)
            if brain is None:
                b_ad = getattr(self._context.application, "adapters", {}).get("brain")
                brain = getattr(b_ad, "instance", None)
            if brain is not None:
                kg_svc = getattr(brain, "knowledge_graph_service", None)
                if kg_svc is not None and hasattr(kg_svc, "get_stats"):
                    try:
                        kg_sum = kg_svc.get_stats()
                        kg_nodes = max(kg_nodes, int(kg_sum.get("total_nodes") or kg_sum.get("node_count") or 0))
                        kg_edges = max(kg_edges, int(kg_sum.get("total_edges") or kg_sum.get("edge_count") or 0))
                    except Exception:
                        pass
                ltm = getattr(brain, "long_term_memory", None)
                if ltm is not None:
                    try:
                        sem = max(sem, len(ltm.query_facts()))
                    except Exception:
                        pass
                    try:
                        ep = max(ep, len(ltm.recall_episodes(query="", limit=500)))
                    except Exception:
                        pass
                sem_mem = getattr(brain, "semantic_memory", None)
                if sem_mem is not None:
                    try:
                        if hasattr(sem_mem, "_ensure_loaded"):
                            sem_mem._ensure_loaded()
                        sem = max(sem, len(getattr(sem_mem, "_metadata", []) or getattr(sem_mem, "_chunks", [])))
                    except Exception:
                        pass
                wm = getattr(brain, "working_memory", None)
                if wm is not None and hasattr(wm, "recent_turns"):
                    try:
                        turns = wm.recent_turns(limit=50)
                        stats["scratchpad_slots"] = max(stats["scratchpad_slots"], len(turns))
                        if not focus and turns:
                            last_u = next((t.get("content") for t in reversed(turns) if t.get("role") == "user"), None)
                            if last_u:
                                focus = str(last_u)[:80]
                    except Exception:
                        pass
        except Exception as exc:
            logger.debug("Brain memory stats lookup: %r", exc)

        stats["working_focus"] = focus or "None"
        stats["semantic_concepts"] = kg_nodes
        stats["kg_nodes"] = kg_nodes
        stats["kg_edges"] = kg_edges
        stats["episodic_count"] = ep
        stats["episodic_traces"] = ep
        stats["semantic_facts"] = sem
        stats["skills_count"] = proc
        await self._send(server_message("memory_stats", stats))

    async def _handle_emergency_stop(self, payload: dict) -> None:
        """Engages immediate emergency stop on the execution boundaries."""
        logger.critical("EMERGENCY STOP requested via WebSocket")
        pe = getattr(self._context, "permission_engine", None)
        if pe is not None and hasattr(pe, "emergency_stop"):
            pe.emergency_stop()
        await self._send(server_message("notice", {"summary": "EMERGENCY STOP engaged: All tool executions halted"}))

    async def _handle_resume_operation(self, payload: dict) -> None:
        """Resumes normal operation after an emergency stop."""
        logger.info("Resume operation requested via WebSocket")
        pe = getattr(self._context, "permission_engine", None)
        if pe is not None and hasattr(pe, "resume_normal_operation"):
            pe.resume_normal_operation()
        await self._send(server_message("notice", {"summary": "Normal operation resumed"}))

    async def _handle_get_autonomy_mode(self, payload: dict) -> None:
        pe = getattr(self._context, "permission_engine", None)
        mode = "auto"
        if pe is not None and hasattr(pe, "autonomy_mode"):
            mode = getattr(pe.autonomy_mode, "value", str(pe.autonomy_mode))
        await self._send(server_message("autonomy_mode", {"mode": mode}))

    async def _handle_set_autonomy_mode(self, payload: dict) -> None:
        raw_mode = str(payload.get("mode") or "").strip().lower()
        if raw_mode not in {"review", "auto", "turbo"}:
            await self._send(error_message("autonomy mode must be 'review', 'auto', or 'turbo'", code="bad_payload"))
            return
        pe = getattr(self._context, "permission_engine", None)
        if pe is not None and hasattr(pe, "set_autonomy_mode"):
            pe.set_autonomy_mode(raw_mode)
        components = getattr(self._context.application, "agent_system_components", None) or {}
        registry = components.get("registry") if isinstance(components, dict) else None
        policy = getattr(registry, "_execution_policy", None) if registry else None
        if policy is not None:
            if raw_mode == "turbo":
                policy.max_autonomous_risk = "system_control"
                policy.allow_for_session()
            elif raw_mode == "review":
                policy.reset_session_approval()
                policy.max_autonomous_risk = "read_only"
            else:
                policy.reset_session_approval()
                policy.max_autonomous_risk = "reversible"
        if raw_mode != "turbo" and pe is not None and hasattr(pe, "revoke_session_approvals"):
            # PermissionEngine is the live authorizer; downgrading the mode must
            # also drop "always allow" grants made under a looser mode.
            pe.revoke_session_approvals()
        await self._send(server_message("autonomy_mode", {"mode": raw_mode}))
        await self._send(server_message("notice", {"summary": f"Autonomy mode switched to {raw_mode.upper()}"}))

    async def _handle_get_cognitive_topology(self, payload: dict) -> None:
        tracker = getattr(self._context, "cognitive_tracker", None)
        if tracker is None:
            from .cognitive_map import CognitiveTelemetryTracker
            tracker = CognitiveTelemetryTracker()
            self._context.cognitive_tracker = tracker
        await self._send(server_message("cognitive_topology", tracker.snapshot(self._context)))

    async def _push_topology_if_due(self) -> None:
        """Push a topology snapshot after runtime events, throttled to 300 ms."""
        now = time.monotonic()
        if now - self._last_topology_push < 0.3:
            return
        tracker = getattr(self._context, "cognitive_tracker", None)
        if tracker is None:
            return
        self._last_topology_push = now
        try:
            await self._send(server_message("cognitive_topology", tracker.snapshot(self._context)))
        except Exception:
            pass

    async def _handle_cancel_task(self, payload: dict) -> None:
        task_id = str(payload.get("task_id") or "").strip()
        te = getattr(self._context, "task_engine", None)
        if not task_id or te is None:
            await self._send(error_message("TaskEngine or task_id unavailable", code="bad_payload"))
            return
        ok = te.cancel_task(task_id, reason=str(payload.get("reason") or "Cancelled from Command Center"))
        if not ok:
            await self._send(error_message(f"Task not found: {task_id}", code="not_found"))
            return
        await self._handle_get_tasks({})

    async def _handle_pause_task(self, payload: dict) -> None:
        task_id = str(payload.get("task_id") or "").strip()
        te = getattr(self._context, "task_engine", None)
        if not task_id or te is None:
            await self._send(error_message("TaskEngine or task_id unavailable", code="bad_payload"))
            return
        try:
            te.pause_task(task_id, reason=str(payload.get("reason") or "Paused from Command Center"))
            await self._handle_get_tasks({})
        except Exception as exc:
            await self._send(error_message(str(exc), code="task_error"))

    async def _handle_resume_task(self, payload: dict) -> None:
        task_id = str(payload.get("task_id") or "").strip()
        te = getattr(self._context, "task_engine", None)
        if not task_id or te is None:
            await self._send(error_message("TaskEngine or task_id unavailable", code="bad_payload"))
            return
        try:
            te.resume_task(task_id, reason=str(payload.get("reason") or "Resumed from Command Center"))
            asyncio.create_task(te.execute_task(task_id), name=f"resume-task-{task_id}")
            await self._handle_get_tasks({})
        except Exception as exc:
            await self._send(error_message(str(exc), code="task_error"))

    async def _handle_approve_task(self, payload: dict) -> None:
        task_id = str(payload.get("task_id") or "").strip()
        te = getattr(self._context, "task_engine", None)
        if not task_id or te is None:
            await self._send(error_message("TaskEngine or task_id unavailable", code="bad_payload"))
            return
        try:
            te.approve_task(task_id, tool_name=payload.get("tool_name"), approver="user")
            asyncio.create_task(te.execute_task(task_id), name=f"approved-task-{task_id}")
            await self._handle_get_tasks({})
        except Exception as exc:
            await self._send(error_message(str(exc), code="task_error"))

    async def _handle_deny_task(self, payload: dict) -> None:
        task_id = str(payload.get("task_id") or "").strip()
        te = getattr(self._context, "task_engine", None)
        if not task_id or te is None:
            await self._send(error_message("TaskEngine or task_id unavailable", code="bad_payload"))
            return
        try:
            te.deny_task(task_id, reason=str(payload.get("reason") or "Denied by user"))
            await self._handle_get_tasks({})
        except Exception as exc:
            await self._send(error_message(str(exc), code="task_error"))

    def _get_integration_manager(self):
        im = getattr(self._context, "integration_manager", None)
        if im is None:
            from integrations.manager import IntegrationManager
            im = IntegrationManager(notification_engine=getattr(self._context, "notification_engine", None))
            self._context.integration_manager = im
        try:
            brain = getattr(self._context.application, "brain", None)
            if brain is None:
                b_ad = getattr(self._context.application, "adapters", {}).get("brain")
                brain = getattr(b_ad, "instance", None)
            _exec = getattr(brain, "executive", None)
            planner = getattr(_exec, "_planner", None) or getattr(_exec, "planner", None) or getattr(brain, "_planner", None)
            if planner is not None:
                planner._integration_manager = im
        except Exception:
            pass
        return im

    async def _handle_get_integrations(self, payload: dict) -> None:
        im = self._get_integration_manager()
        await self._send(server_message("integrations", {"providers": im.list_integrations()}))

    async def _handle_connect_integration(self, payload: dict) -> None:
        im = self._get_integration_manager()
        provider_id = str(payload.get("provider_id") or "").strip()
        credentials = payload.get("credentials") or {}
        if not provider_id or not isinstance(credentials, dict):
            await self._send(error_message("provider_id and credentials dict are required", code="bad_payload"))
            return
        try:
            entry = await im.connect(
                provider_id,
                credentials,
                granted_scopes=payload.get("granted_scopes"),
                sync_interval_seconds=payload.get("sync_interval_seconds"),
            )
            await self._send(server_message("integration_updated", {"provider": entry}))
            await self._handle_get_integrations({})
        except Exception as exc:
            await self._send(error_message(f"Integration connection failed: {exc}", code="integration_error"))

    async def _handle_start_oauth_integration(self, payload: dict) -> None:
        im = self._get_integration_manager()
        provider_id = str(payload.get("provider_id") or "").strip()
        config = payload.get("config") or {}
        if not provider_id or not isinstance(config, dict):
            await self._send(error_message("provider_id and config dict are required", code="bad_payload"))
            return
        try:
            session_info, completion = await im.start_oauth_flow(
                provider_id,
                config,
                granted_scopes=payload.get("granted_scopes"),
                sync_interval_seconds=payload.get("sync_interval_seconds"),
                open_browser=bool(payload.get("open_browser", True)),
            )
            await self._send(server_message("oauth_started", session_info))

            async def _await_oauth() -> None:
                try:
                    entry = await completion
                    if not self._outbound_closed:
                        await self._send(server_message("integration_updated", {"provider": entry}))
                        await self._handle_get_integrations({})
                        await self._send(server_message("notice", {"summary": f"Authorized {entry.get('name', provider_id)} via OAuth2"}))
                except Exception as exc:
                    if not self._outbound_closed:
                        await self._send(error_message(f"OAuth2 authorization failed: {exc}", code="oauth_error"))

            asyncio.create_task(_await_oauth(), name=f"oauth-{provider_id}")
        except Exception as exc:
            await self._send(error_message(f"Could not start OAuth2 flow: {exc}", code="oauth_error"))

    async def _handle_disconnect_integration(self, payload: dict) -> None:
        im = self._get_integration_manager()
        provider_id = str(payload.get("provider_id") or "").strip()
        try:
            entry = await im.disconnect(provider_id)
            await self._send(server_message("integration_updated", {"provider": entry}))
            await self._handle_get_integrations({})
        except Exception as exc:
            await self._send(error_message(str(exc), code="integration_error"))

    async def _handle_update_integration_scopes(self, payload: dict) -> None:
        im = self._get_integration_manager()
        provider_id = str(payload.get("provider_id") or "").strip()
        scopes = payload.get("granted_scopes") or []
        try:
            entry = im.update_scopes(provider_id, list(scopes))
            await self._send(server_message("integration_updated", {"provider": entry}))
            await self._handle_get_integrations({})
        except Exception as exc:
            await self._send(error_message(str(exc), code="integration_error"))

    async def _handle_configure_integration(self, payload: dict) -> None:
        im = self._get_integration_manager()
        provider_id = str(payload.get("provider_id") or "").strip()
        try:
            entry = im.configure(
                provider_id,
                enabled=payload.get("enabled"),
                sync_interval_seconds=payload.get("sync_interval_seconds"),
            )
            await self._send(server_message("integration_updated", {"provider": entry}))
            await self._handle_get_integrations({})
        except Exception as exc:
            await self._send(error_message(str(exc), code="integration_error"))

    async def _handle_sync_integration(self, payload: dict) -> None:
        im = self._get_integration_manager()
        provider_id = str(payload.get("provider_id") or "").strip()
        try:
            items = await im.sync_provider(provider_id, manual=True)
            await self._send(server_message("intelligence_feed", {"items": im.list_feed(), "synced": len(items)}))
            await self._handle_get_integrations({})
        except Exception as exc:
            await self._send(error_message(f"Sync failed: {exc}", code="integration_error"))

    async def _handle_search_gmail(self, payload: dict) -> None:
        im = self._get_integration_manager()
        query = str(payload.get("query") or "").strip()
        try:
            results = await im.search_gmail(query, max_results=int(payload.get("max_results") or 20))
            await self._send(server_message("gmail_search_results", {"query": query, "messages": results}))
        except Exception as exc:
            if getattr(exc, "status", None) in (401, 403):
                await self._handle_get_integrations({})
            await self._send(error_message(f"Gmail search failed: {exc}", code="gmail_error"))

    async def _handle_read_gmail_thread(self, payload: dict) -> None:
        im = self._get_integration_manager()
        thread_id = str(payload.get("thread_id") or "").strip()
        try:
            thread = await im.read_gmail_thread(thread_id)
            await self._send(server_message("gmail_thread", thread))
        except Exception as exc:
            if getattr(exc, "status", None) in (401, 403):
                await self._handle_get_integrations({})
            await self._send(error_message(f"Gmail thread read failed: {exc}", code="gmail_error"))

    async def _handle_get_intelligence_feed(self, payload: dict) -> None:
        im = self._get_integration_manager()
        await self._send(server_message("intelligence_feed", {"items": im.list_feed()}))

    def _get_notification_engine(self):
        ne = getattr(self._context, "notification_engine", None)
        if ne is None:
            from ..notifications import NotificationEngine
            ne = NotificationEngine()
            self._context.notification_engine = ne
        return ne

    async def _handle_get_notifications(self, payload: dict) -> None:
        ne = self._get_notification_engine()
        await self._send(server_message("notifications", {
            "items": ne.list_notifications(include_dismissed=bool(payload.get("include_dismissed", False))),
            "unread_count": ne.unread_count(),
        }))

    async def _handle_dismiss_notification(self, payload: dict) -> None:
        ne = self._get_notification_engine()
        ne.dismiss(payload.get("notification_id"))
        await self._handle_get_notifications({})

    async def _handle_mark_notifications_read(self, payload: dict) -> None:
        ne = self._get_notification_engine()
        ne.mark_read(payload.get("notification_id"))
        await self._handle_get_notifications({})

    def _get_google_auth(self):
        ga = getattr(self._context, "google_auth", None)
        if ga is None:
            from security.google_auth import GoogleAuthManager
            ga = GoogleAuthManager()
            self._context.google_auth = ga
        return ga

    async def _handle_get_google_session(self, payload: dict) -> None:
        ga = self._get_google_auth()
        await self._send(server_message("google_session", ga.get_session()))

    async def _handle_start_google_signin(self, payload: dict) -> None:
        ga = self._get_google_auth()
        client_id = str(payload.get("client_id") or "").strip()
        client_secret = str(payload.get("client_secret") or "").strip()
        try:
            info, task = await ga.start_signin(
                client_id,
                client_secret,
                open_browser=bool(payload.get("open_browser", True)),
            )
            await self._send(server_message("google_signin_started", info))

            async def _await_signin() -> None:
                try:
                    sess = await task
                    connected_services: list[str] = []
                    try:
                        from security.google_auth import VAULT_KEY as GOOGLE_VAULT_KEY
                        creds = ga._vault.retrieve(GOOGLE_VAULT_KEY)
                        if isinstance(creds, dict) and (creds.get("access_token") or creds.get("oauth_token")):
                            im = self._get_integration_manager()
                            email_addr = str((sess.get("user") or {}).get("email") or "Google")
                            for pid, base_extra in (
                                ("gmail", {"account_label": email_addr}),
                                ("google_calendar", {"account_label": email_addr}),
                            ):
                                try:
                                    await im.connect(pid, {**creds, **base_extra})
                                    connected_services.append(pid)
                                except Exception:
                                    pass
                    except Exception:
                        pass
                    if not self._outbound_closed:
                        await self._send(server_message("google_session", sess))
                        if connected_services:
                            await self._handle_get_integrations({})
                        email = (sess.get("user") or {}).get("email", "Google")
                        suffix = f" (linked: {', '.join(connected_services)})" if connected_services else ""
                        await self._send(server_message("notice", {"summary": f"Signed in as {email}{suffix}"}))
                except Exception as exc:
                    if not self._outbound_closed:
                        await self._send(error_message(f"Google Sign-In failed: {exc}", code="google_auth_error"))

            asyncio.create_task(_await_signin(), name="google-signin-await")
        except Exception as exc:
            await self._send(error_message(f"Could not start Google Sign-In: {exc}", code="google_auth_error"))

    async def _handle_logout_google(self, payload: dict) -> None:
        ga = self._get_google_auth()
        sess = ga.logout()
        await self._send(server_message("google_session", sess))
        await self._send(server_message("notice", {"summary": "Signed out of Google"}))

    async def _handle_clear_memory_working(self, payload: dict) -> None:
        mgr = getattr(self._context, "memory_manager", None)
        if mgr is not None and hasattr(mgr, "clear_working_context"):
            mgr.clear_working_context()
        elif mgr is not None and hasattr(mgr, "_working_context"):
            mgr._working_context.active_focus = None
            mgr._working_context.scratchpad.clear()
        await self._handle_get_memory_stats({})
        await self._send(server_message("notice", {"summary": "Working memory scratchpad cleared"}))

    # ------------------------------------------------------------------
    # Connectivity, QR Pairing & Paired Device Management (Phases 2 & 3)
    # ------------------------------------------------------------------

    async def _handle_get_network_status(self, payload: dict) -> None:
        from ..connectivity.network import discover_network_endpoints, get_tailscale_status
        ep = await asyncio.to_thread(discover_network_endpoints)
        ts = await asyncio.to_thread(get_tailscale_status)
        await self._send(server_message("network_status", {
            "current_transport": self._client_meta.get("transport", "unknown"),
            "device_id": self._client_meta.get("device_id"),
            "tailscale": ts,
            "endpoints": ep.to_dict(),
        }))

    async def _handle_create_pairing_session(self, payload: dict) -> None:
        if not self._is_local_desktop():
            await self._send(error_message("Pairing creation requires local desktop access", code="forbidden"))
            return
        from hub.pairing import get_pairing_manager
        from ..connectivity.network import discover_network_endpoints

        port = int(payload.get("port") or 8899)
        ep = await asyncio.to_thread(discover_network_endpoints, port=port)
        pm = get_pairing_manager()
        session = pm.create_session(
            endpoints={
                "tailscale_ip": ep.tailscale_ip,
                "tailscale_dns": ep.tailscale_dns,
                "lan_ips": ep.lan_ips,
                "port": ep.port,
            },
            hub_name=str(payload.get("hub_name") or "SAM Desktop"),
            ttl_s=float(payload.get("ttl_s") or 120.0),
        )
        await self._send(server_message("pairing_session", {
            **session.to_public_dict(),
            "qr_payload": session.to_qr_payload(),
        }))

    async def _handle_get_pairing_status(self, payload: dict) -> None:
        from hub.pairing import get_pairing_manager
        pairing_id = str(payload.get("pairing_id", "")).strip()
        s = get_pairing_manager().get_session(pairing_id)
        if s is None:
            await self._send(error_message("Unknown pairing_id", code="not_found"))
            return
        await self._send(server_message("pairing_status", s.to_public_dict()))

    async def _handle_pair_approve(self, payload: dict) -> None:
        if not self._is_local_desktop():
            await self._send(error_message("Pairing approval requires local desktop access", code="forbidden"))
            return
        from hub.pairing import get_pairing_manager
        pairing_id = str(payload.get("pairing_id", "")).strip()
        ok, reason, session = get_pairing_manager().approve_session(pairing_id)
        if not ok or session is None:
            await self._send(error_message(f"Could not approve pairing: {reason}", code="pairing_error"))
            return
        await self._send(server_message("pairing_status", session.to_public_dict()))

    async def _handle_pair_reject(self, payload: dict) -> None:
        if not self._is_local_desktop():
            await self._send(error_message("Pairing rejection requires local desktop access", code="forbidden"))
            return
        from hub.pairing import get_pairing_manager
        pairing_id = str(payload.get("pairing_id", "")).strip()
        ok, reason = get_pairing_manager().reject_session(pairing_id)
        if not ok:
            await self._send(error_message(f"Could not reject pairing: {reason}", code="not_found"))
            return
        s = get_pairing_manager().get_session(pairing_id)
        if s is not None:
            await self._send(server_message("pairing_status", s.to_public_dict()))

    async def _handle_list_devices(self, payload: dict) -> None:
        from hub.authority import list_devices
        from .server import _active_device_sockets
        devices = []
        for d in list_devices():
            did = d["device_id"]
            devices.append({
                "device_id": did,
                "nickname": d.get("nickname", "Device"),
                "paired_at": d.get("paired_at"),
                "revoked": bool(d.get("revoked")),
                "revoked_at": d.get("revoked_at"),
                "last_seen_at": d.get("last_seen_at"),
                "last_transport": d.get("last_transport"),
                "connected": bool(_active_device_sockets.get(did)),
            })
        await self._send(server_message("devices_list", {"devices": devices}))

    async def _handle_revoke_device(self, payload: dict) -> None:
        if not self._is_local_desktop():
            await self._send(error_message("Device revocation requires local desktop access", code="forbidden"))
            return
        from hub.authority import revoke_device
        from .server import disconnect_device
        device_id = str(payload.get("device_id", "")).strip()
        if not device_id or not revoke_device(device_id):
            await self._send(error_message("Unknown device_id", code="not_found"))
            return
        closed = await disconnect_device(device_id, reason="device revoked by desktop")
        await self._send(server_message("device_revoked", {"device_id": device_id, "closed_connections": closed}))
        await self._handle_list_devices({})

    async def _handle_rotate_device_key(self, payload: dict) -> None:
        if not self._is_local_desktop():
            await self._send(error_message("Key rotation requires local desktop access", code="forbidden"))
            return
        from hub.authority import rotate_device_key
        from .server import disconnect_device
        device_id = str(payload.get("device_id", "")).strip()
        new_key = rotate_device_key(device_id)
        if new_key is None:
            await self._send(error_message("Device unknown or revoked", code="not_found"))
            return
        await disconnect_device(device_id, reason="device key rotated; re-pair required")
        await self._send(server_message("device_key_rotated", {"device_id": device_id}))
        await self._handle_list_devices({})

    # ------------------------------------------------------------------
    # Remote Laptop Execution, Shared Context & Proactive Policy (Phases 5, 7, 8)
    # ------------------------------------------------------------------

    async def _handle_remote_execute(self, payload: dict) -> None:
        from ..remote_control.executor import RemoteLaptopExecutor
        action = str(payload.get("action") or "").strip()
        params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
        if not action:
            await self._send(error_message("remote_execute requires 'action'", code="bad_payload"))
            return
        executor = RemoteLaptopExecutor(self._context)
        res = await executor.execute(action, params, conversation_id=self.session.id)
        result = res.to_dict()
        request_id = str(payload.get("request_id") or "").strip()
        if request_id:
            self._remote_results[request_id] = result
            if len(self._remote_results) > 200:
                self._remote_results.pop(next(iter(self._remote_results)))
        if not self._outbound_closed:
            try:
                await self._send(server_message("remote_execution_result", result))
            except Exception:
                self._outbound_closed = True

    async def _handle_get_shared_context(self, payload: dict) -> None:
        from ..session.persistent_store import get_shared_session_store
        limit = int(payload.get("limit") or 50)
        since_ts = float(payload.get("since_ts") or 0.0)
        turns = get_shared_session_store().get_recent_turns(limit=limit, since_ts=since_ts)

        tasks_list = []
        te = getattr(self._context, "task_engine", None)
        if te is not None and hasattr(te, "store"):
            try:
                tasks_list = [t.to_dict() for t in te.store.list_tasks(limit=20)]
            except Exception:
                pass

        proactive_policy = None
        aj = getattr(self._context, "ambient_jarvis", None)
        if aj is not None and hasattr(aj, "proactive"):
            pol = aj.proactive.policy
            proactive_policy = {
                "proactivity_level": getattr(pol, "proactivity_level", 3),
                "quiet_mode": pol.quiet_mode,
                "do_not_disturb": pol.do_not_disturb,
                "quiet_hours_start": pol.quiet_hours_start,
                "quiet_hours_end": pol.quiet_hours_end,
            }
        effort_policy = self._get_effort_manager().get_profile().to_dict()

        if self._outbound_closed:
            return
        try:
            await self._send(server_message("shared_context", {
                "turns": turns,
                "tasks": tasks_list,
                "proactive_policy": proactive_policy,
                "effort_policy": effort_policy,
            }))
        except Exception:
            self._outbound_closed = True

    async def _handle_sync_shared_turn(self, payload: dict) -> None:
        from ..session.persistent_store import get_shared_session_store
        role = str(payload.get("role") or "user")
        content = str(payload.get("content") or "").strip()
        if not content:
            await self._send(error_message("sync_shared_turn requires 'content'", code="bad_payload"))
            return
        inserted, eid = get_shared_session_store().append_turn(
            role=role,
            content=content,
            event_id=payload.get("event_id"),
            device_id=self._client_meta.get("device_id"),
            source_surface=str(payload.get("source_surface") or "mobile"),
            timestamp=payload.get("timestamp"),
        )
        await self._send(server_message("shared_turn_synced", {"event_id": eid, "inserted": inserted}))

    def _get_effort_manager(self):
        from ..autonomy.effort_policy import EffortPolicyManager
        mgr = getattr(self._context, "effort_policy", None)
        if mgr is None:
            mgr = EffortPolicyManager()
            self._context.effort_policy = mgr
            if getattr(self._context, "chat", None) is not None:
                self._context.chat.effort_policy = mgr
        return mgr

    async def _handle_get_settings(self, payload: dict) -> None:
        del payload
        from ..autonomy.proactive_engine import PROACTIVITY_PROFILES
        aj = getattr(self._context, "ambient_jarvis", None)
        proactivity_level = 3
        quiet_mode = False
        dnd = False
        if aj is not None and hasattr(aj, "proactive"):
            pol = aj.proactive.policy
            proactivity_level = max(1, min(5, int(getattr(pol, "proactivity_level", 3))))
            quiet_mode = pol.quiet_mode
            dnd = pol.do_not_disturb
        pro_profile = PROACTIVITY_PROFILES[proactivity_level]
        effort_profile = self._get_effort_manager().get_profile().to_dict()
        await self._send(server_message("settings_state", {
            "proactivity_level": proactivity_level,
            "proactivity_label": pro_profile["label"],
            "proactivity_description": pro_profile["description"],
            "quiet_mode": quiet_mode,
            "do_not_disturb": dnd,
            "effort_level": effort_profile["level"],
            "effort_label": effort_profile["label"],
            "effort_description": effort_profile["description"],
            "effort_profile": effort_profile,
        }))

    async def _handle_set_effort_level(self, payload: dict) -> None:
        raw_level = payload.get("level", payload.get("effort_level"))
        if not isinstance(raw_level, int) or isinstance(raw_level, bool):
            await self._send(error_message("set_effort_level requires integer 'level' (1..5)", code="bad_payload"))
            return
        profile = self._get_effort_manager().set_effort_level(raw_level).to_dict()
        await self._send(server_message("effort_level_updated", {
            "effort_level": profile["level"],
            "effort_label": profile["label"],
            "effort_description": profile["description"],
            "effort_profile": profile,
        }))

    async def _handle_set_proactive_policy(self, payload: dict) -> None:
        aj = getattr(self._context, "ambient_jarvis", None)
        if aj is None or not hasattr(aj, "proactive"):
            await self._send(error_message("Proactive engine unavailable", code="unavailable"))
            return
        from ..autonomy.proactive_engine import PROACTIVITY_PROFILES
        if isinstance(payload.get("proactivity_level"), int) and not isinstance(payload.get("proactivity_level"), bool):
            if hasattr(aj, "apply_proactivity_level"):
                aj.apply_proactivity_level(payload["proactivity_level"])
            else:
                aj.proactive.set_proactivity_level(payload["proactivity_level"])
        pol = aj.proactive.policy
        if isinstance(payload.get("quiet_mode"), bool):
            pol.quiet_mode = payload["quiet_mode"]
        if isinstance(payload.get("do_not_disturb"), bool):
            pol.do_not_disturb = payload["do_not_disturb"]
        if isinstance(payload.get("quiet_hours_start"), int):
            pol.quiet_hours_start = max(0, min(23, payload["quiet_hours_start"]))
        if isinstance(payload.get("quiet_hours_end"), int):
            pol.quiet_hours_end = max(0, min(23, payload["quiet_hours_end"]))
        if hasattr(aj.proactive, "_save"):
            aj.proactive._save()
        lvl = max(1, min(5, int(getattr(pol, "proactivity_level", 3))))
        pro_profile = PROACTIVITY_PROFILES[lvl]
        await self._send(server_message("proactive_policy_updated", {
            "proactivity_level": lvl,
            "proactivity_label": pro_profile["label"],
            "proactivity_description": pro_profile["description"],
            "quiet_mode": pol.quiet_mode,
            "do_not_disturb": pol.do_not_disturb,
            "quiet_hours_start": pol.quiet_hours_start,
            "quiet_hours_end": pol.quiet_hours_end,
        }))


    @staticmethod
    def _decode_audio(payload: dict) -> bytes:
        encoded = payload.get("audio", "")
        if not encoded:
            return b""
        try:
            return base64.b64decode(encoded)
        except Exception as exc:
            raise ProtocolError(f"invalid base64 audio payload: {exc}") from exc

    
    # Outbound: EventRouter -> this socket
    
    async def _on_runtime_event(self, event: RuntimeEvent) -> None:
        # Only forward events relevant to this session, plus
        # session_id=None broadcasts (e.g. application-wide COMPONENT_HEALTH).
        if self._outbound_closed:
            return
        payload = event.payload
        if event.kind == RuntimeEventKind.NOTICE and payload.get("activity") == "screen":
            remote = self._client_meta.get("remote")
            address = remote[0] if isinstance(remote, (tuple, list)) and remote else remote
            if address not in {None, "127.0.0.1", "::1", "localhost"}:
                return
        if event.session_id not in (None, "system") and event.session_id != self.session.id:
            source_session = self._context.sessions.get(event.session_id)
            if (event.kind not in {RuntimeEventKind.VOICE_TRANSCRIPT, RuntimeEventKind.VOICE_STATE_CHANGED}
                    or source_session is None
                    or source_session.client_meta.get("transport") != "server_microphone"):
                return
            payload = {**event.payload, "source": "desktop_microphone"}
        try:
            await self._send(server_message(event.kind.value, payload))
            await self._push_topology_if_due()
        except (ConnectionError, OSError):
            self._outbound_closed = True
            self._context.router.unsubscribe_all(self._unsubscribe_handler)
        except Exception as exc:
            # websockets raises ConnectionClosed (not ConnectionError) when a
            # peer disappears without completing the close handshake.
            try:
                from websockets.exceptions import ConnectionClosed
            except ImportError:
                raise
            if not isinstance(exc, ConnectionClosed):
                raise
            self._outbound_closed = True
            self._context.router.unsubscribe_all(self._unsubscribe_handler)
