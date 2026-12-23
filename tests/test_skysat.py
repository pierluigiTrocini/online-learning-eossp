"""Step A1 (plan 01, §5.0): SkySat scenarios, RAAN from LTDN, Sun, homogeneity, contacts."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from eosol.config import ScenarioConfig, load_config
from eosol.geometry import ecef_to_latlon
from eosol.logging.events import MemorySink
from eosol.seeding import SeedManager
from eosol.sim.builder import build_env
from eosol.sim.episode import run_episode
from eosol.sim.orbits import constellation_orbits, raan_from_ltdn, round_period_s
from eosol.sim.sun import days_since_j2000, sun_direction_ecef, sun_elevation_deg

SCEN = Path(__file__).parents[1] / "configs" / "scenarios"
ROUNDS = 3


def _raw(name="skysat_dev_6sat"):
    return yaml.safe_load((SCEN / f"{name}.yaml").read_text())


def test_raan_from_ltdn():
    assert raan_from_ltdn(13.0, "2021 JUN 21 00:00:00.000 (UTC)") == pytest.approx(284.4, abs=0.5)
    # at the March equinox the mean Sun is near 0°: a noon descending node has RAAN 180°
    assert raan_from_ltdn(12.0, "2021 MAR 21 00:00:00.000 (UTC)") == pytest.approx(180.0, abs=2.5)


def test_epoch_without_fractional_seconds():
    """Same date with and without fractional seconds or suffix: same Sun and RAAN, no crash."""
    full = "2021 JUN 21 06:30:15.000 (UTC)"
    for text in ("2021 JUN 21 06:30:15 (UTC)", "2021 JUN 21 06:30:15"):
        assert days_since_j2000(text) == days_since_j2000(full)
    raw = _raw("minimal_1sat")
    raw["horizon"]["n_rounds"] = 1
    raw["simulation"]["epoch_utc"] = "2021 JUN 21 00:00:00 (UTC)"
    sink, ref = MemorySink(), MemorySink()
    run_episode(ScenarioConfig.model_validate(raw), sink)
    raw["simulation"]["epoch_utc"] = "2021 JUN 21 00:00:00.000 (UTC)"
    run_episode(ScenarioConfig.model_validate(raw), ref)
    assert sink.tables == ref.tables and sink.tables["tasks"]


@pytest.mark.parametrize("epoch", ["", "2021-06-21T00:00:00", "2021 JUN 31 00:00:00.000 (UTC)", "2021 JUN 21 00:00:00.000 (TDB)"])
def test_invalid_epoch_rejected_with_the_config(epoch):
    raw = _raw()
    raw["simulation"]["epoch_utc"] = epoch
    with pytest.raises(ValidationError, match="invalid epoch"):
        ScenarioConfig.model_validate(raw)


@pytest.mark.parametrize("name,n,planes", [("skysat_ref_13sat", 13, 2), ("skysat_dev_6sat", 6, 1), ("minimal_1sat", 1, 1)])
def test_scenarios(name, n, planes):
    cfg = load_config(SCEN / f"{name}.yaml")
    orbits = constellation_orbits(cfg)
    assert cfg.n_satellites == len(orbits) == n
    assert len({round(o.raan_deg, 6) for o in orbits}) == planes
    assert round_period_s(cfg) == pytest.approx(5615, abs=3)
    s = cfg.satellite
    assert s.observation_s * s.memory_rate == pytest.approx(1.0)  # one image per observation
    assert s.bsk_sat_args["dataStorageCapacity"] == 2 * s.memory_budget * s.bsk_sat_args["instrumentBaudRate"]


def test_heterogeneous_altitudes_rejected():
    raw = _raw()
    raw["constellation"]["orbits"][1]["altitude_km"] = 455  # period +0.1%: accepted
    ScenarioConfig.model_validate(raw)
    raw["constellation"]["orbits"][1]["altitude_km"] = 520  # period +1.5%
    with pytest.raises(ValidationError, match="homogeneous"):
        ScenarioConfig.model_validate(raw)


def test_raan_and_ltdn_are_exclusive():
    raw = _raw()
    raw["constellation"]["orbits"][0]["raan_deg"] = 10
    with pytest.raises(ValidationError, match="either raan_deg or ltdn_h"):
        ScenarioConfig.model_validate(raw)


def test_sun_elevation_known_cases():
    solstice_noon = days_since_j2000("2021 JUN 21 12:00:00.000 (UTC)")
    assert sun_elevation_deg(23.44, 0.0, solstice_noon) > 89.0
    assert sun_elevation_deg(-80.0, 0.0, solstice_noon) < 0.0  # polar night
    assert sun_elevation_deg(0.0, 180.0, solstice_noon) < -60.0  # midnight


def test_sun_matches_basilisk():
    """Same Earth-fixed Sun direction as Basilisk's SPICE ephemeris, within 0.1°."""
    cfg = load_config(SCEN / "minimal_1sat.yaml")
    env = build_env(cfg, SeedManager(0)).env
    env.reset(seed=0)
    world = env.simulator.world
    msgs = world.gravFactory.spiceObject.planetStateOutMsgs
    sun, earth = msgs[world.sun_index].read(), msgs[world.body_index].read()
    r = np.array(earth.J20002Pfix) @ (np.array(sun.PositionVector) - np.array(earth.PositionVector))
    ours = sun_direction_ecef(days_since_j2000(cfg.simulation.epoch_utc))
    angle = np.degrees(np.arccos(np.clip(ours @ r / np.linalg.norm(r), -1, 1)))
    env.close()
    assert angle < 0.1, (ecef_to_latlon(r), ecef_to_latlon(ours))


@pytest.fixture(scope="module")
def ref_log():
    cfg = load_config(SCEN / "skysat_ref_13sat.yaml")
    cfg = cfg.model_copy(update={"horizon": cfg.horizon.model_copy(update={"n_rounds": ROUNDS})})
    sink = MemorySink()
    sink.summary_ = run_episode(cfg, sink)
    return sink


def test_every_satellite_has_eclipse_every_round(ref_log):
    period = ref_log.meta["round_period_s"]
    for sat in ref_log.meta["satellites"]:
        for t in range(ROUNDS):
            # weight samples by time: rows are not equally spaced
            rows = [s for s in ref_log.tables["states"] if s["sat"] == sat["name"] and t * period <= s["t"] < (t + 1) * period]
            dt = np.diff([s["t"] for s in rows])
            frac = float(dt @ np.array([s["eclipse"] for s in rows[:-1]], dtype=float) / dt.sum())
            assert frac == pytest.approx(0.38, abs=0.03), (sat["name"], t + 1)


def test_every_satellite_has_contact_every_round(ref_log):
    """Plan 01, §5.0: a contact in every round, at least 3.7 minutes in total."""
    period = ref_log.meta["round_period_s"]
    last = {(w["sat"], w["object"], w["t0"]): w["t1"] for w in ref_log.tables["windows"] if w["type"] == "ground_station"}
    for sat in ref_log.meta["satellites"]:
        for t in range(ROUNDS):
            a, b = t * period, (t + 1) * period
            contact = sum(max(0.0, min(t1, b) - max(t0, a)) for (s, _, t0), t1 in last.items() if s == sat["name"])
            assert contact >= 3.7 * 60, (sat["name"], t + 1, contact)


def test_all_satellites_survive(ref_log):
    assert len(ref_log.summary_["alive"]) == 13
