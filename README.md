# Online Learning for Earth Observation Scheduling

Online learning for scheduling constellations of agile Earth Observation satellites (AEOS), built on the BSK-RL simulator. 
Master Thesis work, supervised by University of Calabria (Rende,IT) and University of Applied Sciences of Upper Austria (Hagenberg Campus, AT).

## Context

Agile Earth Observation satellites can slew to point at targets off their ground track, so each orbit gives many possible observation plans. Planning is hard because the environment changes over time: cloud cover, orbital dynamics, shifting request priorities and resource degradation all move the best action. That makes the problem a good fit for **online learning**, where a policy improves from the feedback it receives instead of relying on a fixed model.

The project produces two things:

1. **A standard formulation** of the problem, adapted from the AEOSSP survey by Wang et al. (2020), so that several online learning algorithms can be applied to it. Its main points:
   - one round is one orbit;
   - the action of a round is a combinatorial plan: one path per satellite on the DAG of compatible tasks, under memory and energy budgets;
   - arms are classes of targets (lat/lon cells) with context (off-nadir angle);
   - feedback is semi-bandit and delayed, because image quality is assessed on the ground after downlink;
   - regret is measured against the policy that knows the true parameters (π*).
2. **A framework** to implement, test and compare those algorithms on reproducible scenarios.

**Current status:** the simulator layer, the web viewer, the abstract layer and the bridge between them are working. The abstract layer has synthetic and extracted instances, greedy and exact oracles, online environment, reference and test learners, regret, α-regret and clairvoyant bound. The simulator executes joint plans, computes the reward on the ground after the downlink and supports non-stationary clouds, priorities and energy budgets, and an emergency channel outside the learner. The bridge extracts abstract instances from a scenario and executes abstract plans in BSK-RL. The learners are a combinatorial UCB and Thompson Sampling, both with a sliding window: the same objects run in the abstract layer and inside the simulator.

## Architecture

The design has two layers:

- **Abstract layer**: where the learning algorithms run. It follows the formulation and does not depend on BSK-RL.
- **Physical layer**: [BSK-RL](https://github.com/AVSLab/bsk_rl) on top of Basilisk, used as the physical simulator and as the validator of the abstract layer.

A bridge extracts abstract instances (tasks, geometry, requests, budgets) from BSK-RL scenarios and executes abstract plans in the simulator. Only the bridge knows both layers.

```
├── src/eosol/
│   ├── config/        # scenario YAML loading and validation (pydantic)
│   ├── core/          # model shared by the two layers, without BSK-RL: tasks, transitions, plans, oracles, outcomes, learners
│   ├── online/        # abstract layer: instances, synthetic generator, environment, experiments, regret
│   ├── sim/           # BSK-RL environment: orbits, satellites, rounds, task catalogue, plan executor, episode loop
│   ├── bridge/        # instance extraction and physical validation: the only package that imports both sim and online
│   ├── policies/      # demo policies (greedy, random), action by action or as joint plans
│   ├── logging/       # event sink and JSON Lines episode logs
│   ├── live/          # live server (Server-Sent Events, standard library only)
│   ├── provenance.py  # git commit and package versions of a result
│   ├── seeding.py     # SeedManager: independent random streams derived from one seed
│   └── geometry.py
├── configs/scenarios/ # skysat_ref_13sat, skysat_dev_6sat, minimal_1sat, walker_4sat (regression tests), walker_4sat_full, skysat_learning_6sat (demonstration of the learning)
├── configs/online/    # abstract experiments
├── scripts/           # run_online.py, compare_in_flight.py, run_episode.py, extract_instances.py, validate_plans.py, compare_levels.py, check_episode.py, calibrate_slew.py, benchmark_oracle.py, build_basemap.py
├── viewer/            # static web viewer (2D map, 3D globe, timeline, charts) served by nginx
├── external/bsk_rl/   # BSK-RL git submodule, pinned at tag v1.3.12 (not modified)
├── runs/              # episode logs
├── outputs/online/    # results of the abstract experiments
└── tests/             # pytest suite
```

**Data flow:** scenario YAML → `load_config` → `build_env` (BSK-RL `ConstellationTasking`) → policy → `EventSink` → JSON Lines log in `runs/` → viewer in replay mode. In live mode the same events are streamed over SSE straight to the viewer.

**Reproducibility:** all randomness comes from a master seed split into independent streams (clouds, priorities, noise, policy), with no global random state. Two algorithms run on the same seed see the same realization of the environment.

### Web viewer

Replay of a `skysat_learning_6sat` episode (6 satellites, `ucb_window` learner, round 25 of 40): ground tracks with round boundaries, targets, ground stations, imaging activity, episode summary, event log and timeline.

Every satellite has its own colour, also used for its targets: an outline in a light tint for a target planned in the current round, a filled square for an acquired one. Selecting a satellite fades the others.

| 2D map | 3D globe |
| --- | --- |
| ![Viewer, 2D map](docs/screenshots/viewer-2d.png) | ![Viewer, 3D globe](docs/screenshots/viewer-3d.png) |

When a learner decides, the viewer also shows what it learns, in replay and live:

- the clear-sky probability of every cell as the learner estimates it, the true one, which it never sees, and the error. Cells it has not observed are hatched;
- for a cell, clicked on the map or given by its number: outcomes in the window, estimate, uncertainty interval and their history;
- for every task of the plan, how much of its score comes from the estimate and how much from the bonus, and whether it is an exploration;
- the regret per round and the trajectory regret, by orbit or cumulated, with the changes of θ and the emergency rounds. The second one needs `--reference`: without it the viewer shows the command to run.

## Installation and quick start

**Requirements:** Docker with Compose (recommended), or [uv](https://docs.astral.sh/uv/) with Python 3.12. Dependency versions are pinned in `uv.lock` (Basilisk `bsk` 2.12.2, BSK-RL 1.3.12).

```bash
git submodule update --init
```

### With Docker

No image build is needed: the official uv image mounts the project and installs the locked dependencies into a named volume on first run.

```bash
docker compose run --rm sim
```

```bash
docker compose run --rm sim uv run --no-sync python scripts/run_episode.py --config configs/scenarios/skysat_dev_6sat.yaml
```

```bash
docker compose up -d viewer
```

The viewer opens at http://localhost:8080 and replays the logs in `runs/`.

```bash
LIVE_CONFIG=configs/scenarios/minimal_1sat.yaml LIVE_ARGS="--speed max" docker compose up -d live
```

To see a learner that learns, meets a sudden change of the clouds and learns again, run the demonstration scenario, about three minutes per episode, and open it in the viewer:

```bash
docker compose run --rm sim uv run --no-sync python scripts/run_episode.py --config configs/scenarios/skysat_learning_6sat.yaml --learner ucb_window --reference
```

The live server listens on port 8081. The viewer can follow it, and every live episode is also logged to `runs/live/`. The button "Scenario…" of the viewer restarts the episode with another scenario, seed or policy: a learner with its window and ξ can start from a state saved in `runs/states/` (`run_episode.py --save-state runs/states/<name>.json`).

### Local (uv)

```bash
uv sync
```

```bash
uv run pytest -q
```

```bash
uv run python scripts/run_episode.py --config configs/scenarios/skysat_dev_6sat.yaml --seed 0 --policy greedy
```

| Option | Meaning |
| --- | --- |
| `--config` | scenario YAML (required) |
| `--seed` | master seed (default: the one in the config) |
| `--policy` | `greedy`, `random` or `known_theta`, that is π* (default `greedy`) |
| `--learner` | label of a learner, such as `ucb_window` or `ts_window`: it decides the plan of every round and learns from the outcomes that reach the ground. The scenario needs `joint_plan` and `ground_reward` |
| `--learners-from` | abstract experiment that describes the learners (default `configs/online/wide_stationary.yaml`) |
| `--reference` | first run π* on the same scenario and seed, unless `runs/reference/` already has it. The trajectory regret needs it: without it that value is missing |
| `--save-state`, `--load-state` | file with what the learner knows at the end of the episode, or from which it starts. The new episode is marked `warm_start` in `meta.json`: do not compare it with learners that start from nothing. Outcomes still in flight are not saved, and the bonus of UCB counts the rounds from 1 again |
| `--rounds` | override the number of rounds (orbits) |
| `--out` | output folder (default `runs/<name>-s<seed>-<policy>`) |

Each run folder holds `meta.json`, `summary.json`, `timing.json` and JSON Lines files for actions, acquisitions, outcomes, downlinks, states, targets, visibility windows, rounds, tasks, joint plans, feedback, true clear-sky probabilities and emergency rounds. With `joint_plan` and `ground_reward` there are three more:

- `learner_cells.jsonl`: observations, estimate, bonus, index and uncertainty interval of every cell in every round, next to the true probability, which the learner never sees;
- `choices.jsonl`: weight, estimate, bonus and score of every planned task, and whether it is an exploration, that is, absent from the plan made without the bonus;
- `regret.jsonl`: value of the plan of each round, regret per round, trajectory regret and certified ratio of the oracle. The regrets are those of the round, not cumulated.

### Abstract experiments

One command generates the instances, runs every learner on every seed and writes tables and regret plot. BSK-RL is not used.

```bash
uv run python scripts/run_online.py --config configs/online/synthetic_small.yaml --seeds 20
```

The folder `outputs/online/<name>-<date and time>/` holds `rounds.csv` (one row per seed, learner and round), `seeds.json`, `summary.json`, `regret.png` and `regret_learning.png` (only the algorithms that learn), the resolved `config.yaml` and `meta.json` (versions and git commit). The reference π* knows θ but is myopic and uses the same oracle as the learners, so it is not an upper bound and the regret may be negative.

`--processes N` runs N seeds at the same time, with identical results. The completed seeds are kept in `<out>/seeds`: the same command with the same `--out` resumes an interrupted experiment, and a larger `--seeds` computes only the new ones. If the configuration, the code or the package versions have changed, the command stops with an error.

Two regrets are reported. The trajectory regret (`pseudo_regret`) compares a learner with π* along its own history. The per-round regret compares each plan with the plan of the same oracle for the true mean rewards, on the same problem the learner had to solve; `per_round_regret: false` skips it.

`certified_ratio` is the value of a plan divided by an upper bound on the optimum of the round: the true ratio is at least that, and a low value may come from a loose bound.

A target photographed in a round is not available again until its feedback arrives. `allow_in_flight: true` removes this rule; `scripts/compare_in_flight.py` compares the rewards with and without it.

`configs/online/synthetic_full.yaml` adds delayed feedback, a θ that changes three times, a priority event, a loss of the energy budget and emergency rounds.

`learners` lists what runs, with a unique `label`: `ucb` and `thompson` have a sliding `window` in rounds (`null` = none) and `ucb` also has `xi`, the width of its bonus; `priority`, `priority_quality` and `random` are references. The values of the `wide_*.yaml` files are tuned, those of the other files are the first ones tried. `oracle` is common to all of them: `{kind: greedy}`, or `{kind: milp, time_limit_s: 60}` for optimal plans, much slower. The three `configs/online/bench_*.yaml` are the test bench: constant θ, θ with sudden changes and θ that drifts, all with delayed feedback. The three `wide_*.yaml` are the same environments with 72 classes, and `main_*.yaml` the main experiment: `wide_*` with the exact oracle, about 45 minutes per seed. `scripts/measure_scenario.py` tells whether a scenario is suitable: competition, tasks per round, observations per class, time of the exact oracle.

`outcomes: {cloud_correlation: 0.1}` makes the clouds of the tasks of one class in one round correlated; the default 0 keeps them independent. The clear-sky probabilities do not change.

`scripts/tune_learners.py --configs configs/online/wide_*.yaml` compares a grid of windows W and bonuses ξ on seeds that must differ from those of the results, and writes the tables to `outputs/tuning/`. It changes no configuration file.

`scripts/run_sensitivity.py --configs configs/online/wide_*.yaml` repeats an experiment with correlated clouds and with other delays, one folder per variant.

`scripts/summarize_experiments.py` reads finished runs and writes `summary.csv`, `paired.csv` and `summary.md`: means with standard errors, differences paired by seed, order of the learners with the greedy and the exact oracle.

The optional section `exact` compares the greedy oracle with the integer model (8)–(13), solved by HiGHS: `alpha_rounds` solves some rounds per seed to estimate α, and `reference` also runs π* with the exact oracle, which gives the α-regret on small instances. `clairvoyant` computes the bound V*_H of an oracle that knows every outcome in advance. `configs/online/synthetic_tiny.yaml` enables all of them.

### Instances from the simulator

`extract_instances.py` writes one abstract instance per seed and an `experiment.yaml` with the stochastic model of the scenario. Only the reset of the simulator is needed.

```bash
uv run python scripts/extract_instances.py --config configs/scenarios/skysat_dev_6sat.yaml --seeds 5
```

```bash
uv run python scripts/run_online.py --config outputs/instances/skysat_dev_6sat/experiment.yaml
```

The plans of an abstract episode can then be executed in BSK-RL, to count how many planned tasks become images and how much reward is lost:

```bash
uv run python scripts/validate_plans.py --instances outputs/instances/skysat_dev_6sat --learner ucb_window
```

A learner can also decide inside the simulator and learn from what reaches the ground:

```bash
uv run python scripts/run_episode.py --config configs/scenarios/skysat_dev_6sat.yaml --learner ucb_window --reference
```

`compare_levels.py` repeats that episode in the abstract level, with the delays measured in the simulator. The plans must be the same until a planned task is lost:

```bash
uv run python scripts/compare_levels.py runs/skysat_dev_6sat-s0-ucb_window
```

A learning problem needs competition: `extract_instances.py` prints the ratio between visible targets and image capacity, and the runner warns when it is below 3. In a scenario, `arrivals: {per_round: N, lifetime_rounds: L}` replaces the fixed catalogue with a steady flow of N requests per round. The options `--arrivals-per-round N --lifetime-rounds L` of `extract_instances.py` do the same without another scenario file.

How far is the greedy oracle from the optimum on these instances? `benchmark_oracle.py` solves early, central and late rounds of an episode with both oracles:

```bash
uv run python scripts/benchmark_oracle.py --instances outputs/instances/skysat_* --processes 3
```

`outputs/oracle_benchmark/` gets one row per problem (`solves.csv`) and the summary. The *observed* ratio, greedy over optimum, exists only where the optimum is proven and is an estimate; the *certified* one, greedy over a proven upper bound, holds for every round but may be much lower than the true ratio.

## Third-party components

BSK-RL (MIT), Basilisk (ISC), Natural Earth coastlines (public domain) and uPlot (MIT). Details are in [NOTICE](NOTICE).
