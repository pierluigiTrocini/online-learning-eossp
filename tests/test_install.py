"""Installation smoke test (step 1 of the implementation plan).

Checks that Basilisk and BSK-RL import at the pinned versions and that a minimal
BSK-RL environment with one imaging satellite can be reset and stepped.
"""

from importlib.metadata import version
from typing import ClassVar

import pytest

PINNED = {"bsk": "2.12.2", "bsk-rl": "1.3.12"}


@pytest.mark.parametrize("package, expected", sorted(PINNED.items()))
def test_pinned_versions(package: str, expected: str) -> None:
    """Installed versions match the pins in pyproject.toml."""
    assert version(package) == expected


def test_imports() -> None:
    """Both packages and the eosol package import."""
    import Basilisk  # noqa: F401
    import bsk_rl  # noqa: F401
    import eosol

    assert eosol.__version__


def test_minimal_env_reset_and_step() -> None:
    """One imaging satellite over uniform targets: reset with a seed, then one step."""
    from Basilisk.architecture import bskLogging

    from bsk_rl import SatelliteTasking, act, data, obs, sats, scene

    bskLogging.setDefaultLogLevel(bskLogging.BSK_WARNING)

    class MinimalImagingSatellite(sats.ImagingSatellite):
        """Smallest observation/action spec that exercises imaging and charging."""

        observation_spec: ClassVar[list] = [
            obs.SatProperties(
                dict(prop="storage_level_fraction"),
                dict(prop="battery_charge_fraction"),
            ),
            obs.Time(),
        ]
        action_spec: ClassVar[list] = [
            act.Charge(duration=60.0),
            act.Image(n_ahead_image=3),
        ]

    sat = MinimalImagingSatellite(name="EO1", sat_args={})
    env = SatelliteTasking(
        satellite=sat,
        scenario=scene.UniformTargets(n_targets=100),
        rewarder=data.UniqueImageReward(),
        time_limit=600.0,  # [s] short horizon: this is only an installation check
        log_level="WARNING",
    )
    try:
        observation, _ = env.reset(seed=0)
        assert observation.shape[0] == 3
        observation, reward, terminated, truncated, _ = env.step(0)  # Charge
        assert env.simulator.sim_time > 0.0
        assert observation.shape[0] == 3
    finally:
        env.close()
