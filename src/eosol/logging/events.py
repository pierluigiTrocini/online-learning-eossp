"""Event sinks: the simulator emits table rows; sinks store or stream them.

The same events feed the episode log on disk (:class:`~eosol.logging.episode_log.LogSink`)
and, from point 2, the live stream to the web viewer. Live and replay therefore show
exactly the same data.
"""

from __future__ import annotations

from typing import Any, Iterable

#: Tables of log schema v0 (implementation plan 01, §3.6).
TABLES_V0: tuple[str, ...] = ("targets", "states", "actions", "acquisitions", "downlinks")
#: Schema v1 (plan 02, §5) adds explicit action outcomes and access windows, plus the
#: ``eclipse`` field in ``states`` and drawing parameters in ``meta``. Backward compatible:
#: every v0 table and field is unchanged.
TABLES_V1: tuple[str, ...] = TABLES_V0 + ("outcomes", "windows")
#: Schema v2 (plan 01, R1) adds ``rounds``, one row per round; empty without ``round_env``.
TABLES_V2: tuple[str, ...] = TABLES_V1 + ("rounds",)
#: Schema v3 (plan 01, R2) adds ``tasks``, the executable tasks of each round (empty without
#: ``cells``), and ``arrival_s``/``deadline_s`` in ``targets``.
TABLES_V3: tuple[str, ...] = TABLES_V2 + ("tasks",)
#: Schema v4 (R3) adds ``plans``: every planned task, planned against executed (empty without
#: ``joint_plan``), and the planned consumption in ``rounds``.
TABLES_V4: tuple[str, ...] = TABLES_V3 + ("plans",)
#: Schema v5 (R4) adds ``feedback``: outcome, reward and delivery round of every planned task
#: (empty without ``ground_reward``).
TABLES_V5: tuple[str, ...] = TABLES_V4 + ("feedback",)
#: Schema v6 (R5) adds ``theta``: one row per round with the true θ_t of every class (empty
#: without ``ground_reward``). For the analysis and the viewer: a learner never sees it.
TABLES_V6: tuple[str, ...] = TABLES_V5 + ("theta",)
#: Schema v7 (R6) adds ``emergencies``, one row per round of E, and ``controlled`` in ``rounds``
#: (with joint plans): the regret only counts the controlled rounds.
TABLES_V7: tuple[str, ...] = TABLES_V6 + ("emergencies",)
#: Schema v8 (plan 05, M5) adds what the learner knows and why it chooses, in the rounds with
#: joint plans and ground reward: ``learner_cells``, one row per class and round (empty for a
#: policy without estimates); ``choices``, one row per task planned by the policy; ``regret``,
#: one row per round. ``theta`` in ``learner_cells`` is the true one: the learner never sees it.
TABLES_V8: tuple[str, ...] = TABLES_V7 + ("learner_cells", "choices", "regret")
#: Schema v9 (plan 05, M6) adds ``low`` and ``high``, the uncertainty of the estimate, to ``learner_cells``.
TABLES: tuple[str, ...] = TABLES_V8
LOG_SCHEMA_VERSION = 9
#: Tables kept on disk but not streamed live: thousands of rows per round, unused by the viewer.
NOT_STREAMED: frozenset[str] = frozenset({"tasks"})


class EventSink:
    """Receiver of episode events. Subclasses override what they need."""

    def start(self, meta: dict[str, Any]) -> None:
        """Called once before the first event, with the episode metadata."""

    def emit(self, table: str, row: dict[str, Any]) -> None:
        """One row of ``table``."""

    def close(self, summary: dict[str, Any]) -> None:
        """Called once at the end of the episode."""


class MultiSink(EventSink):
    """Fan-out to several sinks."""

    def __init__(self, sinks: Iterable[EventSink]) -> None:
        self.sinks = list(sinks)

    def start(self, meta):
        for s in self.sinks:
            s.start(meta)

    def emit(self, table, row):
        for s in self.sinks:
            s.emit(table, row)

    def close(self, summary):
        for s in self.sinks:
            s.close(summary)


class MemorySink(EventSink):
    """Keeps everything in memory (tests)."""

    def __init__(self) -> None:
        self.meta: dict[str, Any] | None = None
        self.tables: dict[str, list[dict[str, Any]]] = {t: [] for t in TABLES}
        self.summary: dict[str, Any] | None = None

    def start(self, meta):
        self.meta = meta

    def emit(self, table, row):
        self.tables.setdefault(table, []).append(row)

    def close(self, summary):
        self.summary = summary
