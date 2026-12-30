"""R6: emergency channel, outside the learner. Same code for the two levels.

In the rounds t ∈ E the plan is imposed. It comes from the common oracle, with scores only on
the urgent requests, so it respects the same constraints and budgets of any other plan. Those
rounds do not enter the regret and their feedback does not reach the learner; a success still
serves the target (D_t and D*_t).
"""

from __future__ import annotations

import numpy as np

from eosol.config.models import Emergency
from eosol.core.oracles import GreedyOracle
from eosol.core.plan import Plan, RoundProblem
from eosol.core.tasks import target_of
from eosol.seeding import SeedManager


class EmergencyChannel:
    """The set E and the urgent requests: exogenous, they never depend on the learner.

    Args:
        cfg: Rounds given one by one, or a probability per round.
        seeds: Stream ``emergency``.
        n_rounds: H.
    """

    def __init__(self, cfg: Emergency, seeds: SeedManager, n_rounds: int) -> None:
        self._cfg, self._seeds, self._oracle = cfg, seeds, GreedyOracle()
        if cfg.rounds is not None:
            self.rounds = frozenset(cfg.rounds)
        else:
            self.rounds = frozenset(t for t in range(1, n_rounds + 1) if seeds.uniform_for("emergency", f"round|{t}") < cfg.probability)

    def controls(self, t: int) -> bool:
        """True when the learner decides round ``t`` (t ∉ E)."""
        return t not in self.rounds

    def is_urgent(self, t: int, target_id: str) -> bool:
        """Whether the request of a target is urgent in round ``t`` ∈ E."""
        return self._seeds.uniform_for("emergency", f"target|{t}|{target_id}") < self._cfg.urgent_share

    def plan(self, problem: RoundProblem) -> tuple[Plan, list[str]]:
        """Imposed plan of a round in E, and the urgent targets that are visible.

        The scores are w_p, or ρ_p when the quality is hidden, and 0 for the other requests.
        """
        targets = [target_of(x) for x in problem.tasks.task_id.tolist()]
        urgent = {i for i in set(targets) if self.is_urgent(problem.t, i)}
        value = problem.priority if problem.weight is None else problem.weight
        scores = np.where([i in urgent for i in targets], value, 0.0) if targets else np.empty(0)
        return self._oracle.solve(scores, problem), sorted(urgent)
