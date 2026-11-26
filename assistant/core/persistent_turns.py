"""Authenticated local IPC for the opt-in persistent Echo OS Core."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
from multiprocessing.connection import Client, Listener
from threading import Event, Lock, Thread

from assistant.core.contracts import IncomingMessage
from assistant.core.contracts.turns import TurnProgress, TurnResult, WorkspaceCapacityReport
from assistant.ui_event_adapter import UIEventAdapter


_MAX_FRAME = 8 * 1024 * 1024
_VERSION = 1


def _send(connection, value):
    data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(data) > _MAX_FRAME:
        raise ValueError("Core IPC frame too large")
    connection.send_bytes(data)


def _receive(connection):
    return json.loads(connection.recv_bytes(_MAX_FRAME))


def _address(data_path):
    name = hashlib.sha256(os.fsencode(os.path.normcase(str(data_path.resolve())))).hexdigest()[:32]
    return rf"\\.\pipe\echo-core-{name}"


def _authkey(data_path):
    # Publish a complete key atomically. Concurrent launchers use the same key.
    data_path.mkdir(parents=True, exist_ok=True)
    path = data_path / ".echo-core-key"
    if not path.exists():
        temporary = path.with_name(f"{path.name}-{secrets.token_hex(8)}")
        try:
            temporary.write_bytes(secrets.token_bytes(32))
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
        finally:
            temporary.unlink(missing_ok=True)
    key = path.read_bytes()
    if len(key) != 32:
        raise ValueError("Invalid local Core IPC key")
    return key


class PersistentCoreClient:
    def __init__(self, data_path):
        self.data_path = data_path
        self.address = _address(data_path)
        self.authkey = _authkey(data_path)
        self._response_language = ""

    def _call(self, operation, payload=None, *, on_progress=None):
        with Client(self.address, family="AF_PIPE", authkey=self.authkey) as connection:
            _send(connection, {"version": _VERSION, "operation": operation, "payload": payload})
            while True:
                frame = _receive(connection)
                if "progress" in frame:
                    if on_progress is not None:
                        on_progress(TurnProgress.from_dict(frame["progress"]))
                elif "result" in frame:
                    return frame["result"]
                else:
                    raise RuntimeError(frame["error"])

    def status(self):
        return self._call("status")

    def ensure_running(self, app_path, model_args):
        try:
            self.status()
            return
        except FileNotFoundError:
            pass
        log_path = self.data_path / "echo-core.log"
        with log_path.open("ab") as log:
            process = subprocess.Popen(
                [sys.executable, str(app_path), "--core-service", *model_args],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
                cwd=app_path.parent,
            )
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                self.status()
                return
            except FileNotFoundError:
                if process.poll() not in (None, 0):
                    break
                time.sleep(0.1)
        raise RuntimeError(f"Echo Core did not start. See {log_path}")

    def attach_client(self):
        self._response_language = self._call("attach")

    def detach_client(self):
        return self._call("detach")

    def release_conversation_model(self):
        # The service owns the model lifetime.
        return None

    def stop_service(self):
        return self._call("stop")

    def run_turn(self, message, *, on_progress=None):
        result = TurnResult.from_dict(self._call("turn", message.to_dict(), on_progress=on_progress))
        self._response_language = result.response_language
        return result

    def cancel_turn(self):
        return self._call("cancel")

    def get_response_language(self):
        if not self._response_language:
            self._response_language = self._call("language")
        return self._response_language

    def clear_conversation(self):
        return self._call("clear")

    def report_workspace_capacity(self, report):
        self._call("capacity", report.to_dict())

    def workspace_snapshot(self):
        return self._call("workspace")

    def current_payload(self, *, state="idle_local", note=""):
        return self._call("model_status", {"state": state, "note": note})

    def request_started_payload(self):
        return self._call("model_started")

    def telemetry_payload(self, telemetry, *, state="response_ready"):
        return self._call("model_telemetry", {"telemetry": telemetry, "state": state})

    def error_payload(self, message, *, provider_error_type):
        return self._call("model_error", {"message": message, "provider_error_type": provider_error_type})

    def execute_command(self, command, *, source="ui"):
        return self._call("model_command", command)


def open_core_listener(data_path):
    return Listener(_address(data_path), family="AF_PIPE", authkey=_authkey(data_path))


def workspace_snapshot(session):
    events = [
        UIEventAdapter.serialize("semantic_object_upserted", {
            "id": obj.id, "kind": obj.kind, "title": obj.title, "payload": dict(obj.payload),
            "task_id": obj.task_id, "state": obj.state,
        })
        for obj in session.objects.values()
    ]
    representation = session.representation
    if representation is not None:
        events.append(UIEventAdapter.serialize("representation_changed", {
            "style": representation.style,
            "style_params": representation.style_params,
            "visible_object_ids": representation.visible_object_ids,
            "major_object_ids": representation.major_object_ids,
            "hidden_object_ids": representation.hidden_object_ids,
            "source": representation.source,
        }))
    if session.attention is not None:
        events.append(UIEventAdapter.serialize("attention_changed", {
            "object_states": dict(session.attention.object_states),
            "focus_object_id": session.attention.focus_object_id, "source": "core_snapshot",
        }))
    return events


def serve_core(listener, core, runtime, *, snapshot, observe, observation_interval):
    from multiprocessing import AuthenticationError

    stopping = Event()
    turn_lock = Lock()
    status = lambda: {"pid": os.getpid(), "version": _VERSION}
    operations = {
        "attach": lambda _: (core.attach_client(), core.get_response_language())[1],
        "detach": lambda _: True,
        "language": lambda _: core.get_response_language(),
        "clear": lambda _: core.clear_conversation(),
        "capacity": lambda value: core.report_workspace_capacity(WorkspaceCapacityReport.from_dict(value)),
        "workspace": lambda _: snapshot(),
        "model_status": lambda value: runtime.current_payload(**value),
        "model_started": lambda _: runtime.request_started_payload(),
        "model_telemetry": lambda value: runtime.telemetry_payload(**value),
        "model_error": lambda value: runtime.error_payload(**value),
        "model_command": lambda value: runtime.execute_command(value, source="ui"),
    }

    def work(connection, operation, payload):
        with connection:
            try:
                if operation == "cancel":
                    result = core.cancel_turn()
                elif operation == "status":
                    result = status()
                else:
                    with turn_lock:
                        if stopping.is_set():
                            raise RuntimeError("Core is stopping")
                        if operation == "turn":
                            result = core.run_turn(
                                IncomingMessage.from_dict(payload),
                                on_progress=lambda event: _send(connection, {"progress": event.to_dict()}),
                            ).to_dict()
                        else:
                            result = operations[operation](payload)
                _send(connection, {"result": result})
            except (EOFError, OSError):
                pass
            except Exception as exc:
                print(f"[CORE IPC] operation={operation} error={type(exc).__name__}", flush=True)
                try:
                    _send(connection, {"error": "Echo Core could not complete the request."})
                except OSError:
                    pass

    def observation_loop():
        while not stopping.wait(observation_interval):
            try:
                observe()
            except Exception as exc:
                print(f"[CORE IPC] observation error={type(exc).__name__}", flush=True)

    observer = Thread(target=observation_loop, daemon=True)
    observer.start()
    stop_connection = None
    try:
        while not stopping.is_set():
            try:
                connection = listener.accept()
            except (AuthenticationError, EOFError):
                continue
            try:
                if not connection.poll(5):
                    connection.close()
                    continue
                request = _receive(connection)
                operation = request["operation"]
                if request["version"] != _VERSION or operation not in (*operations, "status", "cancel", "turn", "stop"):
                    raise ValueError("Unsupported Core IPC operation")
                if operation == "stop":
                    stop_connection = connection
                    break
            except (EOFError, OSError, TypeError, KeyError, ValueError):
                connection.close()
                continue
            Thread(target=work, args=(connection, operation, request.get("payload")), daemon=True).start()
    finally:
        stopping.set()
        listener.close()
        try:
            with turn_lock:
                try:
                    core.close_session()
                finally:
                    core.release_conversation_model()
            observer.join(timeout=2)
            if stop_connection is not None:
                try:
                    _send(stop_connection, {"result": True})
                except OSError:
                    pass
        finally:
            if stop_connection is not None:
                stop_connection.close()
