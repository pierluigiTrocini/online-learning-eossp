"""Step C5 (R6): emergency channel, outside the learner."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from eosol.config import load_config
from eosol.config.models import Emergency, ScenarioConfig
from eosol.core.emergency import EmergencyChannel
from eosol.core.learners import PriorityQuality
from eosol.core.oracles import GreedyOracle
from eosol.core.tasks import target_of, task_id
from eosol.logging.events import MemorySink
from eosol.policies import plans
from eosol.seeding import SeedManager
from eosol.sim.episode import run_episode

SCEN = Path(__file__).parents[1] / "configs" / "scenarios"


def test_target_of_inverts_task_id():
    assert target_of(task_id("sat1", "c012-t3", 4500)) == "c012-t3"


def test_the_set_of_rounds():
    listed = EmergencyChannel(Emergency(rounds=[2, 5]), SeedManager(0), 6)
    assert [t for t in range(1, 7) if not listed.controls(t)] == [2, 5]
    drawn = EmergencyChannel(Emergency(probability=0.3), SeedManager(0), 2000)
    assert 0.25 < len(drawn.rounds) / 2000 < 0.35
    assert drawn.rounds == EmergencyChannel(Emergency(probability=0.3), SeedManager(0, {"policy": 9}), 2000).rounds
    assert not EmergencyChannel(Emergency(probability=0.0), SeedManager(0), 50).rounds


@pytest.mark.parametrize("bad", [{}, {"rounds": [1], "probability": 0.1}, {"probability": 1.5}])
def test_bad_configuration(bad):
    with pytest.raises(ValidationError):
        Emergency(**bad)


def test_round_outside_the_horizon_is_rejected():
    raw = load_config(SCEN / "walker_4sat_full.yaml").model_dump()
    with pytest.raises(ValidationError, match="outside"):
        ScenarioConfig.model_validate({**raw, "emergency": {"rounds": [7]}})


class _Spy(plans.LearnerPolicy):
    """Greedy plans that remember what the learner is asked and told."""

    def __init__(self):
        super().__init__(PriorityQuality(), GreedyOracle())
        self.asked, self.told = [], []

    def plan(self, problem):
        self.asked.append(problem.t)
        return super().plan(problem)

    def update(self, feedback):
        self.told += feedback


def test_emergency_round_in_the_simulator(monkeypatch):
    spy, sink = _Spy(), MemorySink()
    monkeypatch.setattr("eosol.sim.episode.make_plan_policy", lambda *args: spy)
    cfg = load_config(SCEN / "minimal_1sat.yaml").model_dump()
    cfg["horizon"]["n_rounds"] = 4
    cfg["cells"]["targets_per_cell"] = 20
    cfg["outcomes"].update(prior_alpha=9.0, prior_beta=1.0)  # mostly clear: successes in the emergency round
    cfg["features"].update(joint_plan=True, ground_reward=True, emergency=True)
    cfg["emergency"] = dict(rounds=[2], urgent_share=0.5)
    run_episode(ScenarioConfig.model_validate(cfg), sink)
    assert spy.asked == [1, 3, 4]
    assert [r["controlled"] for r in sink.tables["rounds"]] == [True, False, True, True]
    (row,) = sink.tables["emergencies"]
    done = [p for p in sink.tables["plans"] if p["t"] == 2]
    assert row["t"] == 2 and row["n_planned"] == len(done) > 0 and {p["target_id"] for p in done} <= set(row["urgent"])
    feedback = [r for r in sink.tables["feedback"] if r["t"] == 2]
    assert feedback and not any(r["controlled"] for r in feedback)
    assert spy.told and all(f.round != 2 for f in spy.told)
    served = {r["target_id"]: r["t_feedback"] for r in feedback if r["clear_sky"] and r["t_feedback"]}
    assert served  # a success of the channel enters D_t: the target is not offered again
    assert not [p for p in sink.tables["tasks"] if p["t"] >= served.get(p["target_id"], 99)]
