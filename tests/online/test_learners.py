"""Steps B6-B7 (plan 03, §8): references and learners that exercise the pipeline."""

import numpy as np
import pytest
from problems import problem

from eosol.config.models import Outcomes
from eosol.core.outcomes import OutcomeModel, QualityModel
from eosol.core.theta import StationaryTheta
from eosol.online.learners import KnownTheta, Priority, PriorityQuality, RandomScores
from eosol.seeding import SeedManager

THETA = np.array([0.9, 0.5, 0.1, 0.3])
MODEL = OutcomeModel(Outcomes(), SeedManager(0), StationaryTheta(THETA))


def _problem(known=True, cell=(0, 1, 2)):
    n, rho, phi = len(cell), np.linspace(0.2, 0.8, len(cell)), np.linspace(0.0, 40.0, len(cell))
    w = QualityModel(Outcomes()).weight(rho, phi) if known else None
    return problem([0] * n, range(n), [200 * i for i in range(n)], phi, priority=rho, cell=cell, weight=w)


@pytest.mark.parametrize("known", [True, False])
def test_reference_scores(known):
    prob = _problem(known)
    w = prob.priority * np.cos(np.radians(prob.tasks.off_nadir_deg)) ** 2 * 0.9
    assert KnownTheta(MODEL).select(prob) == pytest.approx(w * THETA[:3])  # true w_p in both cases
    assert Priority().select(prob) == pytest.approx(prob.priority)
    assert PriorityQuality().select(prob) == pytest.approx(w if known else prob.priority)


def test_random_uses_only_its_generator():
    prob, seeds = _problem(), SeedManager(0)
    a, b = (RandomScores(seeds.generator_for("policy", "random")) for _ in range(2))
    s = a.select(prob)
    assert (s == b.select(prob)).all() and (s > 0).all() and (a.select(prob) != s).all()
