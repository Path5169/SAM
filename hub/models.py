"""hub.models: Protocol types for hub/spoke communication."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

class SpokeEvent(str, Enum):
    AUTH_RESPONSE   = "auth_response"
    CONSENT_GRANTED = "consent_granted"
    CONSENT_DENIED  = "consent_denied"
    HEARTBEAT       = "heartbeat"
    CONVERSATION    = "conversation"
    OS_STATS        = "os_stats"
    SCREEN_FRAME    = "screen_frame"
    FILE_LIST       = "file_list"
    FILE_CONTENT    = "file_content"
    COMMAND_ACK     = "command_ack"
    COMMAND_RESULT  = "command_result"

class HubCommand(str, Enum):
    AUTH_CHALLENGE  = "auth_challenge"
    REQUEST_CONSENT = "request_consent"
    START_FEED      = "start_feed"
    STOP_FEED       = "stop_feed"
    START_SCREEN    = "start_screen"
    STOP_SCREEN     = "stop_screen"
    GET_OS_STATS    = "get_os_stats"
    LIST_FILES      = "list_files"
    READ_FILE       = "read_file"
    RUN_SAM_COMMAND = "run_sam_command"
    DISCONNECT      = "disconnect"

@dataclass
class SpokeInfo:
    spoke_id: str; nickname: str; platform: str; sam_version: str
    connected_at: float = field(default_factory=time.time)
    last_seen:    float = field(default_factory=time.time)
    consented:    bool  = False
    streaming_feed:   bool = False
    streaming_screen: bool = False
    cpu_pct: float = 0.0; ram_pct: float = 0.0; disk_pct: float = 0.0

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in
                ["spoke_id","nickname","platform","sam_version","connected_at",
                 "last_seen","consented","streaming_feed","streaming_screen",
                 "cpu_pct","ram_pct","disk_pct"]}

@dataclass
class ConversationTurn:
    spoke_id: str; role: str; content: str
    timestamp: float = field(default_factory=time.time)
    def to_dict(self) -> dict:
        return {"spoke_id":self.spoke_id,"role":self.role,
                "content":self.content,"timestamp":self.timestamp}

def make_frame(msg_type: str, payload: dict[str, Any]) -> dict:
    return {"type": msg_type, "payload": payload}
