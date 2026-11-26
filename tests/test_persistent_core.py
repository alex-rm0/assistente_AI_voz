import os
import threading
from types import SimpleNamespace

import pytest

from assistant.core.local_turns import LocalCoreTurns, incoming_echo_os_turn
from assistant.core.persistent_turns import PersistentCoreClient, open_core_listener, serve_core
from assistant.turn_input import TurnInput


@pytest.mark.skipif(os.name != "nt", reason="Uses a Windows named pipe")
def test_reconnecting_keeps_the_same_core_and_task(tmp_path):
    class Engine:
        response_language = "en-GB"
        llm = None
        calls = 0
        closed = 0
        listener = None

        def respond(self, turn):
            self.calls += 1
            if self.listener is not None:
                self.listener("working")
            return f"Draft for Pedro ({self.calls})"

        def get_last_turn_telemetry(self):
            return {"selected_path": "WRITING_TASK"}

        def consume_ui_events(self):
            return []

        def set_progress_listener(self, listener):
            self.listener = listener

        def close_session(self):
            self.closed += 1

    engine = Engine()
    with open_core_listener(tmp_path) as listener:
        worker = threading.Thread(target=serve_core, args=(listener, LocalCoreTurns(engine), SimpleNamespace()), kwargs={
            "snapshot": lambda: ["draft-for-pedro"] if engine.calls else [],
            "observe": lambda: None, "observation_interval": 60,
        }, daemon=True)
        worker.start()
        first = PersistentCoreClient(tmp_path)
        try:
            first.attach_client()
            pid = first.status()["pid"]
            message = incoming_echo_os_turn(TurnInput.typed("Write an email to Pedro"), sender_id="test")
            progress = []
            assert first.run_turn(message, on_progress=progress.append).text == "Draft for Pedro (1)"
            assert [event.event for event in progress] == ["working"]
            assert first.detach_client()
            assert engine.closed == 0
            reopened = PersistentCoreClient(tmp_path)
            reopened.attach_client()
            assert reopened.status()["pid"] == pid
            assert reopened.workspace_snapshot() == ["draft-for-pedro"]
            assert reopened.run_turn(message).text == "Draft for Pedro (2)"
        finally:
            first.stop_service()
            worker.join(timeout=5)
        assert not worker.is_alive()
        assert engine.closed == 1
