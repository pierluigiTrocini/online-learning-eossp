"""Small scenario in which a learner decides inside BSK-RL (not a test module)."""

from pathlib import Path

from eosol.config import load_config
from eosol.config.models import ScenarioConfig, ThompsonLearner, UcbLearner

SCEN = Path(__file__).parent.parent / "configs" / "scenarios"
UCB = UcbLearner(label="ucb_window", window=40, xi=0.1)
TS = ThompsonLearner(label="ts_window", window=80)


def scenario(rounds=4, seed=0, **sections) -> ScenarioConfig:
    """One satellite, every feature on, round 2 imposed by the emergency channel."""
    raw = load_config(SCEN / "minimal_1sat.yaml", seed=seed).model_dump()
    raw["horizon"]["n_rounds"] = rounds
    raw["cells"]["targets_per_cell"] = 20
    raw["features"].update(joint_plan=True, ground_reward=True, emergency=True, nonstationarity=True)
    raw["nonstationarity"] = dict(theta="piecewise", n_changes=1)
    raw["emergency"] = dict(rounds=[2], urgent_share=0.5)
    return ScenarioConfig.model_validate({**raw, **sections})
