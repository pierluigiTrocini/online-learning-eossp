"""EventSink that forwards episode rows to the :class:`~eosol.live.hub.LiveHub`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from eosol.logging.events import LOG_SCHEMA_VERSION, NOT_STREAMED, EventSink

if TYPE_CHECKING:
    from eosol.live.hub import LiveHub


class StreamSink(EventSink):
    """Buffers the rows of one simulator step and hands them to the hub on :meth:`flush`.

    Batching per step keeps the number of SSE messages proportional to the steps, not
    to the rows (a step emits one ``states`` row per satellite plus events).
    """

    def __init__(self, hub: "LiveHub") -> None:
        self.hub = hub
        self._pending: list[list[Any]] = []

    def start(self, meta):
        self._pending = []
        self.hub.episode_started({"log_schema_version": LOG_SCHEMA_VERSION, **meta})  # same as meta.json

    def emit(self, table, row):
        if table not in NOT_STREAMED:
            self._pending.append([table, row])

    def flush(self, t: float) -> None:
        """Publish the rows buffered since the last flush (called once per step)."""
        if self._pending:
            rows, self._pending = self._pending, []
            self.hub.publish_rows(t, rows)

    def close(self, summary):
        self.flush(summary.get("sim_time_s", 0.0))
        self.hub.episode_ended({k: v for k, v in summary.items() if k != "timing"})
