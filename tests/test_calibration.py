"""Fit of the transition time (A2) and measurements on BSK-RL."""

import numpy as np
import pytest

from eosol.config import load_config
from eosol.config.models import Slew
from eosol.core.transitions import slew_time_s, transition_time_s
from eosol.sim.calibration import fit_slew, measure_transitions


def test_fit_recovers_known_parameters():
    true = Slew(omega_max_deg_s=2.0, alpha_max_deg_s2=0.1, settle_s=30.0)  # both branches of (A2) are used
    angle = np.linspace(1.0, 120.0, 200)
    fit = fit_slew(angle, transition_time_s(slew_time_s(angle, true), true))
    assert (fit.omega_max_deg_s, fit.alpha_max_deg_s2, fit.settle_s) == pytest.approx((2.0, 0.1, 30.0), rel=1e-3)
    assert fit.margin_s() == pytest.approx(0.0, abs=1e-3)


def test_margin_covers_the_requested_share():
    true = Slew(omega_max_deg_s=2.0, alpha_max_deg_s2=0.1, settle_s=30.0)
    rng = np.random.default_rng(0)
    angle = rng.uniform(1.0, 120.0, 2000)
    time = slew_time_s(angle, true) + true.settle_s + rng.normal(0.0, 5.0, 2000)
    fit = fit_slew(angle, time)
    slew = fit.slew(fit.margin_s())
    assert np.mean(time <= transition_time_s(slew_time_s(angle, slew), slew)) == pytest.approx(0.95, abs=0.005)


def test_measured_transitions_are_within_the_calibrated_time():
    """The values in the YAML describe BSK-RL: about 95% of the real transitions are shorter."""
    cfg = load_config("configs/scenarios/minimal_1sat.yaml")
    cfg = cfg.model_copy(update={"horizon": cfg.horizon.model_copy(update={"n_rounds": 1})})
    x = measure_transitions(cfg, seed=3)
    assert len(x) > 15
    slew = cfg.satellite.slew
    assert np.mean(x[:, 1] <= transition_time_s(slew_time_s(x[:, 0], slew), slew)) > 0.85
