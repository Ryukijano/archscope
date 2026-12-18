"""The one episode the app runs at a time, as a small state machine."""

from __future__ import annotations

import enum
import threading
import time
import traceback
from collections.abc import Callable
from typing import Any


class ConflictError(Exception):
    """The request is valid but not allowed in the current state (shown to the user as HTTP 409)."""


class Status(str, enum.Enum):
    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    DONE = "done"
    STOPPED = "stopped"
    ERROR = "error"


ACTIVE = (Status.STARTING, Status.RUNNING, Status.STOPPING)
NEXT: dict[Status, tuple[Status, ...]] = {
    Status.STARTING: (Status.RUNNING, Status.STOPPING, Status.ERROR),
    Status.RUNNING: (Status.STOPPING, Status.STOPPED, Status.DONE, Status.ERROR),
    Status.STOPPING: (Status.STOPPED, Status.ERROR),
}

# body(episode_id, should_stop, publish_step) runs the episode; it returns when done or when should_stop() is true
Body = Callable[[str, Callable[[], bool], Callable[[dict[str, Any]], None]], None]


class Episode:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._state: dict[str, Any] = {
            "id": None,
            "prompt": "",
            "status": Status.IDLE.value,
            "steps": [],
            "error": None,
        }

    @property
    def active(self) -> bool:
        with self._lock:
            return Status(self._state["status"]) in ACTIVE

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {**self._state, "steps": list(self._state["steps"])}

    def start(self, prompt: str, body: Body) -> dict[str, Any]:
        with self._lock:
            if Status(self._state["status"]) in ACTIVE:
                raise ConflictError("an episode is already running; stop it first")
            episode_id = time.strftime("%Y%m%d-%H%M%S")
            self._state = {
                "id": episode_id,
                "prompt": prompt,
                "status": Status.STARTING.value,
                "steps": [],
                "error": None,
            }
            self._stop.clear()
        threading.Thread(target=self._run, args=(episode_id, body), daemon=True).start()
        return self.snapshot()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        with self._lock:
            if Status(self._state["status"]) in (Status.STARTING, Status.RUNNING):
                self._move(Status.STOPPING)
        return self.snapshot()

    def _run(self, episode_id: str, body: Body) -> None:
        try:
            with self._lock:
                if self._stop.is_set():
                    self._move(Status.STOPPING)
                else:
                    self._move(Status.RUNNING)
            body(episode_id, self._stop.is_set, self._publish)
            with self._lock:
                self._move(Status.STOPPED if self._stop.is_set() else Status.DONE)
        except Exception as exc:
            traceback.print_exc()
            with self._lock:
                self._move(Status.ERROR)
                self._state["error"] = f"{type(exc).__name__}: {exc}"

    def _publish(self, step: dict[str, Any]) -> None:
        with self._lock:
            self._state["steps"].append(step)

    def _move(self, status: Status) -> None:
        current = Status(self._state["status"])
        if status != current and status not in NEXT.get(current, ()):
            raise RuntimeError(f"episode cannot go from {current.value} to {status.value}")
        self._state["status"] = status.value
