"""Imposed plan of the emergency channel, on random round problems."""

import numpy as np
from problems import random_problem

from eosol.config.models import Emergency
from eosol.core.emergency import EmergencyChannel
from eosol.core.plan import validate_plan
from eosol.core.tasks import target_of
from eosol.seeding import SeedManager


def test_imposed_plan_is_feasible_and_only_serves_urgent_requests():
    rng, planned = np.random.default_rng(0), 0
    channel = EmergencyChannel(Emergency(rounds=[1], urgent_share=0.5), SeedManager(0), 1)
    for _ in range(30):
        prob = random_problem(rng)
        plan, urgent = channel.plan(prob)
        validate_plan(prob, plan)
        assert {target_of(x) for x in plan.task_ids} <= set(urgent)
        planned += len(plan.task_ids)
    assert planned > 0
