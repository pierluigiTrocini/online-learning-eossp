"""R4: reward computed on the ground, after downlink and quality check (A7), (A8), (A15).

The path of an image: taken in round s → on board, first in first out → downlinked by BSK-RL
in round s' → checked for a fixed number of rounds → feedback at the start of round
s + δ + 1, with δ = s' − s + check. The outcome is drawn with the random numbers of the
abstract level (A17), but nobody sees it before that moment.

BSK-RL only counts bits. Every image has the same size and the storage is one queue, so the
bits received tell which images have arrived.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from eosol.core.outcomes import NOT_EXECUTED, OBSERVED, Feedback, Outcome, OutcomeModel
from eosol.sim.executor import PlannedTask

#: Status of the images whose feedback did not arrive before the end of the episode (log only).
IN_FLIGHT = "in_flight"


@dataclass(eq=False)
class ImageRecord:
    """An image taken by a satellite; the outcome stays hidden until the delivery."""

    task: PlannedTask
    outcome: Outcome
    duplicate: bool  # target already in D*_t when the round started
    t_ground: float | None = None  # end of the downlink [s]
    ready: int | None = None  # round at whose end the quality check is over
    late: bool = False  # already reported as a divergence; its bits still have to come down


class GroundSegment:
    """Queues of the images and state of the requests.

    Args:
        outcomes: True outcome model.
        image_bits: Size of an image on board, by satellite.
        emit: Receiver of the rows of the ``feedback`` table.
        max_delay: δ_max (A15). An image that would arrive later is a physical divergence:
            worth 0, target still available, θ not updated.
        check_rounds: Rounds needed by the quality check after the downlink.
    """

    def __init__(self, outcomes: OutcomeModel, image_bits: dict[str, float], emit: Callable[[dict], None], max_delay: int, check_rounds: int = 0) -> None:
        self._outcomes, self._bits, self._emit = outcomes, image_bits, emit
        self.max_delay, self.check_rounds = max_delay, check_rounds
        self._on_board: dict[str, deque[ImageRecord]] = defaultdict(deque)
        self._received: dict[str, float] = defaultdict(float)  # bits of the image being received
        self._checking: list[ImageRecord] = []
        self._failed: list[PlannedTask] = []  # tasks without an image, not reported yet
        self._first: dict[str, str] = {}  # D*_t: target → task of its first success
        self.known: set[str] = set()  # D_t: targets with a delivered success
        self._open: dict[str, str] = {}  # planned tasks without a feedback: task → target
        self.reward = 0.0
        self.n_successes = self.n_late = 0

    def planned(self, tasks: Iterable[PlannedTask]) -> None:
        """Tasks of a plan that is about to be executed: their targets are in flight from now on.

        Not from the acquisition: a task that starts just before tΠ is still running when the
        problem of the next round is built.
        """
        self._open.update((x.task_id, x.target_id) for x in tasks)

    @property
    def in_flight(self) -> set[str]:
        """V_t: targets with a planned task whose feedback has not been delivered yet."""
        return set(self._open.values())

    @property
    def served(self) -> set[str]:
        """D*_t: targets with a success, delivered or not. For the regret only."""
        return set(self._first)

    def task_done(self, task: PlannedTask) -> None:
        """The executor closed a task: with an image, or as a divergence."""
        if task.t_image is None:
            self._failed.append(task)
            return
        # φ of the catalogue, as in the abstract level: the real one is in ``acquisitions``
        o = self._outcomes.realize(task.task_id, task.cell_id, task.off_nadir_deg, task.t)
        duplicate = task.target_id in self._first
        if o.success and not duplicate:
            self._first[task.target_id] = task.task_id
        self._on_board[task.sat].append(ImageRecord(task, o, duplicate))

    def downlinked(self, sat: str, bits: float, t: float, round_: int) -> None:
        """``bits`` of ``sat`` arrived by time ``t``, during round ``round_``."""
        self._received[sat] += bits
        while self._on_board[sat] and self._received[sat] >= self._bits[sat] * (1 - 1e-9):
            self._received[sat] -= self._bits[sat]
            image = self._on_board[sat].popleft()
            image.t_ground, image.ready = t, round_ + self.check_rounds
            if not image.late:
                self._checking.append(image)

    def _row(self, task: PlannedTask, status: str, t_feedback: int | None, image: ImageRecord | None = None) -> None:
        seen = image is not None and status != NOT_EXECUTED
        o = image.outcome if seen else None
        reward = task.priority * o.quality if seen and o.success and not image.duplicate else 0.0
        self.reward += reward
        self.n_successes += bool(seen and o.success and not image.duplicate)
        self._emit(dict(
            t=task.t, t_feedback=t_feedback, sat=task.sat, task_id=task.task_id, target_id=task.target_id, cell_id=task.cell_id,
            status=status, clear_sky=o.clear_sky if seen else None, quality=round(o.clear_sky * o.quality, 6) if seen else None,
            reward=round(reward, 6), duplicate=image.duplicate if seen else False, controlled=task.controlled,
            t_image=None if task.t_image is None else round(task.t_image, 3),
            t_ground=None if image is None or image.t_ground is None else round(image.t_ground, 3),
        ))

    def deliver(self, t: int) -> list[Feedback]:
        """Feedback available at the start of round ``t`` + 1. Call it at the end of round ``t``.

        Every success enters D_t and every feedback, of any status, frees its target from V_t;
        only the feedback of the controlled rounds is returned.
        """
        out: list[Feedback] = []
        ready = [i for i in self._checking if i.ready <= t]
        self._checking = [i for i in self._checking if i.ready > t]
        waiting = [*self._checking, *(i for name in sorted(self._on_board) for i in self._on_board[name])]
        late = [i for i in waiting if not i.late and i.task.t + self.max_delay <= t]
        self._checking = [i for i in self._checking if i not in late]
        for image in ready:
            task, o = image.task, image.outcome
            if o.success:
                self.known.add(task.target_id)
            out.append(Feedback(task.task_id, task.t, task.cell_id, OBSERVED, o.clear_sky, o.clear_sky * o.quality, task.controlled))
            self._row(task, OBSERVED, t + 1, image)
        for image in late:
            image.late = True
            self.n_late += 1
            if self._first.get(image.task.target_id) == image.task.task_id:
                del self._first[image.task.target_id]  # the success is lost
        for task, image in [(x, None) for x in self._failed] + [(i.task, i) for i in late]:
            out.append(Feedback(task.task_id, task.t, task.cell_id, NOT_EXECUTED, None, None, task.controlled))
            self._row(task, NOT_EXECUTED, t + 1, image)
        self._failed = []
        for f in out:
            self._open.pop(f.task_id, None)
        return sorted((f for f in out if f.controlled), key=lambda f: f.task_id)

    def finish(self) -> None:
        """Log what is still in flight at the end of the episode."""
        for image in [*self._checking, *(i for name in sorted(self._on_board) for i in self._on_board[name] if not i.late)]:
            self._row(image.task, IN_FLIGHT, None, image)
