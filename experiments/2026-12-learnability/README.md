# Learnability experiments, 27–29 December 2026

Exploratory runs against source commit `56c6bcd` with the committed `uv.lock` (torch 2.13,
PyG 2.8.0.post1). They are diagnostics, not certified gate or study results. Evaluations here
used validation or training worlds. An earlier smoke run scored final-test worlds; its output was deleted,
and [the evaluation](notes/project-evaluation-2026-12-27.md) keeps its partial learning curve.

## Results

### 6×6 smoke task (two outposts, full initial knowledge)

2,000 validation worlds per seed, seeds 42 / 7 / 123, 500 training worlds. Ranges cover seeds.

| Approach | Deterministic success | Stochastic success | Summaries |
| --- | --- | --- | --- |
| PPO from scratch, 200k steps | 0.239–0.249 | 0.379–0.459 | `ppo500/scratch` |
| PPO from scratch, entropy 0.05, 8 workers, 1M steps | 0.197–0.272 | 0.496–0.524 | `out_gpu/scratch` |
| Same, shaping weight 10 | 0.199–0.266 | 0.521–0.578 | `out_shape/w10` |
| Same, shaping weight 30 | 0.255–0.289 | 0.505–0.522 | `out_shape/w30` |
| DAgger from remembered BFS, 6 rounds | 0.825–0.839 | 0.858–0.872 | `smokebc500r6` |
| DAgger, then PPO 200k (CPU) | 0.828–0.884 | 0.991–0.998 | `ppo500/dagger` |
| DAgger, then PPO 200k (GPU) | 0.838–0.902 | 0.995–0.998 | `out_gpu/dagger` |
| Random or greedy options, KG planner executes | 1.000 | not run | `out_options` |

Earlier small runs, with 20 training worlds: PPO scored 0.1 deterministic on 10 validation
episodes (`smokeval`), while remembered BFS scored 1.0 (`smokebase`, `smokebase_train`).

### 12×12 pilot (three outposts), option controls

Mean efficiency over all episodes, averaged across three seeds of 2,000 validation worlds.
The reference is the best route with full knowledge.

| Initial completeness | 0 | 0.25 | 0.5 | 0.75 | 1 |
| --- | --- | --- | --- | --- | --- |
| Greedy | 0.717 | 0.740 | 0.778 | 0.866 | 1.000 |
| Random | 0.350 | 0.371 | 0.416 | 0.500 | 1.000 |

Greedy succeeded in every episode; random succeeded in at least 98.6% for every seed and
completeness level. Summaries: `out_options_pilot`.

## Reading the results

- The network can represent a working policy, but PPO from scratch did not find one.
- Success of the option controls comes from the planner. It is not evidence of learning.
- The start is one of the outposts. Three outposts therefore give one loop, walked in either
  direction, so visit order cannot matter. Random options score 1.0 at full knowledge for
  this reason. Hypothesis H2 in the [design note](notes/option-level-kg-planning.md) needs at
  least four outposts.
- With partial knowledge, part of the gap to 1.0 cannot be closed by any policy, because the
  reference assumes the full map.
- The no-progress cutoff ends most failed deterministic PPO episodes. PPO with that cutoff
  relaxed has not been tested, so these runs do not show that PPO is unsuitable.

## Contents

- `scripts/`: the experiment scripts, reformatted, with lint exemptions added. They contain
  hard-coded output paths (`/tmp/...`, `/home/omniverse/...`) and are kept as records.
  `ppo500.py` ran on both machines; only its output path differed.
- `summaries/`: result summaries, configurations and package versions for each run. The GPU
  runs in `out_gpu` have no configuration files, because their run folders were pruned earlier.
- `notes/`: the 27 December evaluation and the option-planning design note, unchanged. Paths
  under `/tmp` in them refer to the original locations.

Raw episodes, models, logs, world manifests and the unmodified scripts are in
`results/2026-12-learnability-raw/` on the development machine. That folder is ignored by git,
so it is not backed up by pushing. Three intermediate DAgger runs (20 worlds, 500 worlds with
10 episodes, and three rounds) were deleted earlier; only their scripts remain.
