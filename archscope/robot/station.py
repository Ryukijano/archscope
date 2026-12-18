"""Talking to a simulator ("station"). Any simulator works if it answers these ops:

=========== ============================================== =====================================
op          arguments                                      reply
=========== ============================================== =====================================
info                                                       ``robot``, ``cameras`` [{key, label, height, width}],
                                                           ``dof_names``, ``control_dt``, ``scene`` {task,
                                                           suggested_prompt}, ``simulator``, ``embodiment``
reset       ``full``: also restore every object            ``joints``, ``sim_time``
observe                                                    ``joints``, ``frames`` {key: packed uint8 HxWx3}, ``sim_time``
play        ``knots``: joint targets, one per control step ``joints``, ``sim_time``, ``wall_ms``
joints                                                     ``joints``, ``sim_time``, ``free_run``
step        ``seconds``: advance with targets held         ``joints``, ``sim_time``
free_run    ``on``                                         ``free_run``
bodies                                                     ``bodies`` [{name, pos, quat_wxyz}]
set_body    ``name``, ``pos``, optional ``quat_wxyz``      ``bodies``
view        ``quality``                                    ``jpeg`` (a third-person view for people)
set_view    ``eye``, ``target``                            {}
=========== ============================================== =====================================

Physics should advance only inside ``play`` and ``step`` (or while free-run is
on), so a slow policy pauses the world instead of letting it drift.
"""

from __future__ import annotations

import threading

from archscope.rpc import RpcClient


class SharedStation:
    """One station connection shared by the episode loop and the page, reconnecting if the station restarts."""

    def __init__(self, port: int | None = None, local=None) -> None:
        self.port, self.local = port, local
        self.lock = threading.Lock()
        self.client = None
        self._info = None

    def _connect(self):
        if self.local is not None:
            return self.local
        if self.client is None:
            self.client = RpcClient(self.port, "station")
        return self.client

    @property
    def info(self) -> dict:
        if self._info is None:
            self._info = self.call("info")
        return self._info

    def call(self, op: str, **kwargs) -> dict:
        with self.lock:
            try:
                return self._connect().call(op, **kwargs)
            except (EOFError, ConnectionError, OSError):
                self.client = None  # reconnect on the next call
                raise
