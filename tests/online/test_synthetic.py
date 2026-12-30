"""Step B2 (plan 03, §4.3-4.4): synthetic generator."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from eosol.online.config import OnlineConfig, load_online_config
from eosol.online.instance import Instance, competition_ratio, same_instance
from eosol.online.synthetic import generate_instance
from eosol.seeding import SeedManager

SMALL = Path(__file__).parents[2] / "configs" / "online" / "synthetic_small.yaml"
CFG = load_online_config(SMALL).instance.model_copy(update={"n_rounds": 40})


@pytest.fixture(scope="module")
def inst():
    return generate_instance(CFG, SeedManager(0))


def test_reproducible_and_written_to_disk(inst, tmp_path):
    assert same_instance(inst, generate_instance(CFG, SeedManager(0)))
    assert not same_instance(inst, generate_instance(CFG, SeedManager(1)))
    inst.save(tmp_path)
    assert same_instance(inst, Instance.load(tmp_path))


def test_theta_and_policy_do_not_change_the_instance(inst):
    assert same_instance(inst, generate_instance(CFG, SeedManager(0, {"theta": 1, "policy": 2, "clouds": 3, "noise": 4})))
    other = generate_instance(CFG, SeedManager(0, {"priorities": 1}))
    assert not np.array_equal(other.targets.priority, inst.targets.priority)
    assert all(np.array_equal(p.task_id, q.task_id) for p, q in zip(inst.rounds, other.rounds))


def test_geometry_is_consistent(inst):
    for t, p in enumerate(inst.rounds, start=1):
        assert np.degrees(np.arccos(p.pointing[:, 2])) == pytest.approx(p.off_nadir_deg, abs=1e-6)
        assert p.off_nadir_deg.max() <= CFG.satellite.max_off_nadir_deg + 1e-6
        for j in range(CFG.n_satellites):  # one illuminated interval and cells_per_pass classes per satellite
            s = p.start_s[p.sat == j]
            assert s.max() - s.min() <= CFG.lit_s
            assert len(np.unique(inst.targets.cell[p.target[p.sat == j]])) <= CFG.cells_per_pass


def test_windows_follow_the_discretization(inst):
    """(A1): the tasks of a satellite on a target are spaced by δ and last at most one window."""
    longest = 2 * CFG.altitude_km / CFG.ground_speed_km_s
    p = inst.rounds[0]
    for key in {(j, i) for j, i in zip(p.sat.tolist(), p.target.tolist())}:
        s = p.start_s[(p.sat == key[0]) & (p.target == key[1])]
        assert set(np.diff(s).tolist()) <= {int(CFG.delta_s)}
        assert s[-1] - s[0] + CFG.satellite.observation_s <= longest


def test_open_requests_are_steady(inst):
    """About arrivals·lifetime open requests in every round, from the first one."""
    tg, expected = inst.targets, CFG.arrivals_per_round * CFG.lifetime_rounds
    n_open = [((tg.arrival_s <= t * CFG.period_s) & (tg.deadline_s > t * CFG.period_s)).sum() for t in range(CFG.n_rounds)]
    assert np.abs(np.array(n_open) / expected - 1).max() < 0.15
    for t, p in enumerate(inst.rounds):  # tasks only on open requests
        assert (tg.arrival_s[p.target] <= t * CFG.period_s).all()


def test_competition_grows_with_the_arrivals(inst):
    few = generate_instance(CFG.model_copy(update={"arrivals_per_round": 6}), SeedManager(0))
    assert competition_ratio(few) < 3 < competition_ratio(inst)


def test_invalid_config():
    raw = load_online_config(SMALL).model_dump()
    for bad in ({"cells_per_pass": 9}, {"lit_s": 6000}, {"delta_s": 2.5}, {"unknown": 1}):
        with pytest.raises(ValidationError):
            OnlineConfig.model_validate({**raw, "instance": {**raw["instance"], **bad}})
