"""Desktop voice calls use the existing runtime and respect OFF."""
import asyncio
from types import SimpleNamespace

from runtime.models.voice import VoiceMode
from runtime.session.manager import SessionManager
from runtime.ui_bridge.connection import ConnectionHandler
from runtime.ui_bridge.server import _greet_desktop


def test_desktop_greeting_plays_once_and_cleans_up_session():
    sessions = SessionManager()
    events = []

    class Voice:
        engine = SimpleNamespace(is_available=lambda: True)

        def enable_local_playback(self, sid):
            events.append(("enable", sid))

        async def speak(self, sid, text):
            events.append(("speak", sid, text))

        def disable_local_playback(self, sid):
            events.append(("disable", sid))

    asyncio.run(_greet_desktop(SimpleNamespace(sessions=sessions, voice_runtime=Voice())))
    assert [item[0] for item in events] == ["enable", "speak", "disable"]
    assert events[1][2] == "SAM is ready, sir."
    assert sessions.count() == 0


def test_text_replies_speak_in_voice_mode_and_respect_off():
    sessions = SessionManager()
    spoken = []

    class Chat:
        async def handle_text(self, sid, text):
            return SimpleNamespace(text="A local reply, sir.")

    class Voice:
        async def speak(self, sid, text):
            spoken.append((sid, text))

    async def send(message):
        pass

    connection = ConnectionHandler(SimpleNamespace(sessions=sessions, chat=Chat(), voice_runtime=Voice()), send)
    asyncio.run(connection._handle_send_message({"text": "hello"}))
    assert spoken == []
    connection.session.voice.mode = VoiceMode.WAKE_WORD
    async def voiced_turn():
        await connection._handle_send_message({"text": "hello again"})
        await asyncio.gather(*connection._speech_tasks)
    asyncio.run(voiced_turn())
    assert spoken == [(connection.session.id, "A local reply, sir.")]


def test_slow_speech_does_not_block_next_message():
    sessions = SessionManager()
    seen = []
    release = asyncio.Event()

    class Chat:
        async def handle_text(self, sid, text):
            seen.append(text)
            return SimpleNamespace(text="Answered, sir.")

    class Voice:
        async def speak(self, sid, text):
            await release.wait()

    async def send(message):
        pass

    async def run():
        connection = ConnectionHandler(SimpleNamespace(sessions=sessions, chat=Chat(), voice_runtime=Voice()), send)
        connection.session.voice.mode = VoiceMode.WAKE_WORD
        await connection._handle_send_message({"text": "first"})
        await connection._handle_send_message({"text": "second"})
        assert seen == ["first", "second"]
        release.set()
        await asyncio.gather(*connection._speech_tasks)

    asyncio.run(run())
