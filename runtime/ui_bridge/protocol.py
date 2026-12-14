"""runtime.ui_bridge.protocol: the WebSocket wire format between
runtime and a connected client (currently tools/ui/debug_ui.py, the Flet
debug console -- SAM's only shipped UI client; nothing prevents a
future client from speaking this same protocol).

Plain JSON-over-WebSocket, one message type per line. Deliberately
small and explicit rather than a generic RPC envelope, so a client
can pattern-match on `type` without a schema library. Client -> server
message `type`s are
imperative ("send_message", "start_voice"); server -> client message
`type`s mirror runtime.models.events.RuntimeEventKind so the same
vocabulary appears on both sides of the socket.
"""
from __future__ import annotations

import json
from dataclasses import dataclass


class ProtocolError(ValueError):
    pass


@dataclass(slots=True)
class ClientMessage:
    """Inbound, from a connected UI client to runtime."""
    type: str
    payload: dict

    @classmethod
    def parse(cls, raw: str) -> "ClientMessage":
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProtocolError(f"invalid JSON: {exc}") from exc
        if not isinstance(data, dict) or "type" not in data:
            raise ProtocolError("message must be a JSON object with a 'type' field")
        return cls(type=data["type"], payload=data.get("payload", {}) or {})


# Recognized client -> server message types. Anything else gets a
# server-side error notice rather than a silent drop, so a client-side
# typo is visible during development.
CLIENT_MESSAGE_TYPES = {
    "screen_set_enabled", # {enabled: bool}, local desktop only
    "get_screen_status",  # {}
    "send_message",       # {text: str, file?: {name, mime, data_b64}}
    "cancel_generation",  # {} -- cancel active generation task
    "run_command",        # {command: str}  (e.g. "/clear")
    "voice_set_mode",     # {mode: "off"|"push_to_talk"|"continuous"|"wake_word"}
    "microphone_set_enabled", # {enabled: bool} controls server microphone capture
    "get_microphone_status",  # {}
    "voice_ptt_start",    # {}
    "voice_ptt_stop",     # {audio: base64 str}
    "voice_audio_chunk",  # {audio: base64 str}
    "voice_interrupt",    # {} -- explicit barge-in, e.g. a UI "stop" button
    "get_history",        # {}
    "get_sessions",       # {} -- live runtime sessions with real conversation summaries
    "resume_session",      # {session_id: str} reconnect to a live backend session
    "get_health",         # {}
    "get_debug_snapshot", # {} -- consolidated development-lab state
    "get_plugins",
    "get_models",
    "get_evolution_status",
    "get_model",
    "install_model",
    "remove_model",
    "enable_model",
    "unload_model",        # {} -- plugin_system.PluginManager.status() rows
    "switch_chat_model",   # {model_id: str} -- hot-swap the live chat LLM
                           # to a different local catalog model, installing
                           # it first if needed. See connection.py's
                           # _handle_switch_chat_model / gateway.py's
                           # ModelGateway.switch_chat_model.
    "switch_coding_model", # {model_id: str} -- assign coding specialist model
    "get_chat_model",      # {} -- current chat backend/model (llm_router.describe())
    "get_telemetry",       # {} -- live GPU/RAM/VRAM/CPU budget and resident model
    "get_cognitive_topology", # {} -- live Cognitive Core nodes, edges, pulses, activity
    "get_tasks",           # {} -- autonomous TaskEngine tasks
    "cancel_task",         # {task_id: str, reason?: str}
    "pause_task",          # {task_id: str, reason?: str}
    "resume_task",         # {task_id: str, reason?: str}
    "approve_task",        # {task_id: str, tool_name?: str}
    "deny_task",           # {task_id: str, reason?: str}
    "get_activity",        # {} -- tool execution & cognitive activity audit log
    "get_memory_stats",    # {} -- multi-tier memory & knowledge graph counts
    "get_integrations",    # {} -- list integration providers, scopes, and status
    "connect_integration", # {provider_id: str, credentials: dict, granted_scopes?: list, sync_interval_seconds?: int}
    "start_oauth_integration", # {provider_id: str, config: dict, granted_scopes?: list, sync_interval_seconds?: int}
    "disconnect_integration", # {provider_id: str}
    "update_integration_scopes", # {provider_id: str, granted_scopes: list}
    "configure_integration", # {provider_id: str, enabled?: bool, sync_interval_seconds?: int}
    "sync_integration",    # {provider_id: str}
    "search_gmail",        # {query: str, max_results?: int} -- read-only Gmail search
    "read_gmail_thread",   # {thread_id: str} -- read-only Gmail thread metadata/snippets
    "get_intelligence_feed", # {} -- recent ingested items from authorized integrations
    "get_notifications",   # {} -- proactive notification history & unread count
    "dismiss_notification", # {notification_id?: str}
    "mark_notifications_read", # {notification_id?: str}
    "get_google_session",  # {} -- query Google OIDC sign-in session
    "start_google_signin", # {client_id: str, client_secret?: str, open_browser?: bool}
    "logout_google",       # {} -- sign out and revoke DPAPI OIDC tokens
    "clear_memory_working", # {} -- clear transient working-memory scratchpad/focus
    "emergency_stop",      # {} -- engage PermissionEngine emergency stop
    "resume_operation",    # {} -- disengage PermissionEngine emergency stop
    "set_autonomy_mode",   # {mode: "review"|"auto"|"turbo"} -- set permission mode
    "get_autonomy_mode",   # {} -- query current permission mode
    "set_proactive_policy", # {proactivity_level?: 1..5, quiet_mode?: bool, ...}
    "set_effort_level",    # {level: 1..5} -- set persistent Effort Level
    "get_settings",        # {} -- query persistent proactivity & effort settings
    "generate_image",      # {prompt: str, model_id?: str, ...sd params}
    "generate_video",      # {prompt: str, model_id?: str} -- slow; see ComfyUIAdapter
    "text_to_speech",      # {text: str, model_id?: str} -> {audio_wav_b64}
    "speech_to_text",      # {audio_b64: str, model_id?: str} -> {text}
    "enable_plugin",      # {plugin_id: str}
    "disable_plugin",     # {plugin_id: str}
    "rate_response",      # {rating: 1..5, message_id?: str, user_prompt?: str, assistant_response?: str, task_type?: str, tags?: list[str], feedback_note?: str, curated?: bool}
    "get_curation_stats", # {} -> {total, curated, avg_rating, by_rating, by_task_type, total_exports}
    "export_curated_dataset", # {min_rating?: int, format?: "sft"|"dpo", output_path?: str, include_previously_exported?: bool}
    "ping",                # {}
    "device_event",        # {device_id: str, event_type: str, app_package: str,
                            #  title: str, text: str, timestamp: float}
                            # -- reported by a paired companion device (phone
                            # client), not by a UI client. See connection.py's
                            # _handle_device_event.
    "mobile_control",      # local desktop -> paired phone, allowlisted global action
    "mobile_control_result", # paired phone -> desktop result
}


def server_message(type_: str, payload: dict) -> str:
    return json.dumps({"type": type_, "payload": payload}, default=str)


def error_message(detail: str, *, code: str = "error") -> str:
    return json.dumps({"type": "error", "payload": {"code": code, "detail": detail}})
