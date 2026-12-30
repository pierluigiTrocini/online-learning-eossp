"""Step B1 (plan 03, §4.1-4.2): instance format, validation, reading and writing."""

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from eosol.config.models import Slew
from eosol.core.platform import SatelliteParams
from eosol.core.tasks import make_round_tasks, task_id
from eosol.online.instance import Instance, InstanceMeta, InvalidInstance, Targets, same_instance
from eosol.seeding import STREAMS, SeedManager

SLEW = Slew(omega_max_deg_s=1.9, alpha_max_deg_s2=3.5, settle_s=50)
SATS = tuple(SatelliteParams(n, SLEW, 0.1, 30.0, 30.0) for n in ("s0", "s1"))
IDS = ("a", "b", "c")
#: Stream seeds at commit 31eab31, master seed 0.
EXPECTED = {"orbits": 936328820, "targets": 1817905509, "clouds": 3656581660, "bsk": 3949773179}


def tiny() -> Instance:
    """2 satellites, 3 targets, 2 rounds of 1000 s; the second round of s1 is empty."""
    names, z = [s.name for s in SATS], [0.0, 0.0, 1.0]
    r1 = make_round_tasks(names, IDS, [0, 0, 1], [0, 1, 0], [100, 300, 500], [10.0] * 3, [0.0, 5.0, 10.0], [z] * 3)
    r2 = make_round_tasks(names, IDS, [0], [2], [1500], [10.0], [0.0], [z])
    targets = Targets(IDS, np.array([0, 1, 1]), np.array([0.5, 1.0, 0.0]), np.array([0.0, 0.0, 900.0]), np.array([2000.0, np.inf, 1510.0]))
    meta = InstanceMeta("tiny", "synthetic", 0, 2, 1000.0, 2, 10.0, "local_flat")
    return Instance(meta, SATS, np.full((2, 2), 5.0), np.full((2, 2), 1e5), targets, (r1, r2))


def test_round_trip(tmp_path):
    a = tiny().validate()
    a.save(tmp_path / "x")
    b = Instance.load(tmp_path / "x")
    assert same_instance(a, b)
    assert all(type(i) is str for p in b.rounds for i in p.task_id)  # keys of (A17): repr of a built-in str
    assert not same_instance(a, replace(a, memory_budget=a.memory_budget + 1))


def _task(field, value, t=0):
    inst = tiny()
    p = inst.rounds[t]
    x = getattr(p, field).copy()
    x[0] = value
    rounds = list(inst.rounds)
    rounds[t] = replace(p, **{field: x})
    return replace(inst, rounds=tuple(rounds))


def _start(value):
    """Move the first task, with a consistent id."""
    inst = _task("start_s", value)
    p = inst.rounds[0]
    ids = p.task_id.copy()
    ids[0] = task_id("s0", "a", value)
    return replace(inst, rounds=(replace(p, task_id=ids), inst.rounds[1]))


def _target(field, value):
    inst = tiny()
    x = getattr(inst.targets, field).copy()
    x[0] = value
    return replace(inst, targets=replace(inst.targets, **{field: x}))


def _duplicate():
    inst = tiny()
    return replace(inst, rounds=(inst.rounds[0].take(np.array([0, 0, 1])), inst.rounds[1]))


@pytest.mark.parametrize("bad, message", [
    (lambda: _duplicate(), "not unique"),
    (lambda: _task("task_id", "s0|a|101"), "do not match"),
    (lambda: _task("target", 1), "do not match"),
    (lambda: _task("target", 9), "unknown satellite or target"),
    (lambda: _task("sat", -1), "unknown satellite or target"),
    (lambda: _start(1000), "whole seconds"),
    (lambda: _target("deadline_s", 109.0), "after the deadline"),
    (lambda: _task("pointing", [0.0, 0.0, 1.1]), "norm 1"),
    (lambda: _task("off_nadir_deg", 90.0), "off-nadir"),
    (lambda: _task("duration_s", 0.0), "durations"),
    (lambda: _target("priority", 1.1), "priorities"),
    (lambda: _target("cell", 2), "cells"),
    (lambda: _target("arrival_s", 5000.0), "before its arrival"),
    (lambda: replace(tiny(), energy_budget=np.full((2, 2), -1.0)), "energy_budget"),
    (lambda: replace(tiny(), memory_budget=np.ones((2, 3))), "memory_budget has shape"),
    (lambda: replace(tiny(), rounds=tiny().rounds[:1]), "rounds, expected"),
    (lambda: replace(tiny(), targets=replace(tiny().targets, target_id=("a", "a", "c"))), "target ids"),
    (lambda: replace(tiny(), meta=replace(tiny().meta, schema_version=0)), "schema_version"),
])
def test_malformed_instances_are_rejected(bad, message):
    with pytest.raises(InvalidInstance, match=message):
        bad().validate()


def test_new_streams_leave_the_others_unchanged():
    """Seeds derive from the stream name: values recorded before ``instance`` and ``theta`` existed."""
    s = SeedManager(0)
    assert {"instance", "theta"} <= set(STREAMS)
    assert {n: s.stream_seed(n) for n in ("orbits", "targets", "clouds", "bsk")} == EXPECTED


def test_generators_by_key_are_independent():
    s = SeedManager(0)
    a = s.generator_for("policy", "a").uniform(size=3)
    s.generator_for("policy", "b").uniform(size=100)
    assert (s.generator_for("policy", "a").uniform(size=3) == a).all()
    assert (SeedManager(0, {"policy": 1}).generator_for("policy", "a").uniform(size=3) != a).all()


def test_abstract_level_does_not_need_bsk_rl():
    """Every module of eosol.core and eosol.online imports with BSK-RL and Basilisk blocked."""
    code = (
        "import sys, pkgutil, importlib; sys.modules['bsk_rl'] = sys.modules['Basilisk'] = None\n"
        "import eosol.core, eosol.online\n"
        "for pkg in (eosol.core, eosol.online):\n"
        "    for m in pkgutil.iter_modules(pkg.__path__, pkg.__name__ + '.'): importlib.import_module(m.name)\n"
        "assert not any(m.startswith('eosol.sim') for m in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
