# Design note — option-level KG planning

Status: proposal, 2026-12-29. Source baseline: `56c6bcd`. Nothing here is implemented.

## Motivation

The 6×6 smoke experiments (500 training worlds, 2,000 validation worlds) established:

| Agent | Deterministic success | Stochastic success |
| --- | --- | --- |
| Random | — | 0.12–0.21 |
| Remembered BFS over the KG | 1.00 | — |
| DAgger(BFS), 6 rounds | 0.83–0.84 | 0.86–0.87 |
| DAgger init + PPO, 200k | 0.84–0.90 | 0.995–0.998 |
| PPO from scratch, ent 0.05, 8 workers, 1M | 0.20–0.27 | 0.50–0.55 |
| PPO from scratch, shaping weight 10 / 30 (seed 42) | 0.27 / 0.25 | 0.58 / 0.51 |

The network can represent the solution, and symbolic search in the KG solves the task.
Model-free PPO over primitive moves cannot discover it: it must rediscover navigation that the KG
already encodes exactly. The KG is a world model with known deterministic dynamics; the agent
should act through it rather than around it.

## Hypotheses

- **H1 (learnability).** With options executed by KG path planning, PPO from scratch passes the
  smoke gate (≥ 0.8 deterministic success on 2,000 validation worlds) in ≤ 200k primitive steps,
  all three seeds.
- **H2 (decision quality).** At full completeness, the learned visit order achieves median
  tour efficiency within 1.1× of the optimal target route, beating nearest-outpost greedy.
- **H3 (knowledge value).** Under partial completeness, success and efficiency increase with
  initial KG completeness, and the option agent's advantage over primitive PPO grows with it.
  This is the project's core research claim, now tested where the KG is actually usable.

## Design

### Division of labour

- **Symbolic layer (fixed):** the remembered map (`KnowledgeState`), the energy-weighted
  shortest-path planner (`rl/pathfinding.py`), and the movement rules. It turns a chosen option
  into primitive moves.
- **Learned layer:** chooses which option to run next, given vision, the graph observation,
  task status and path queries. This is where partial knowledge, visit order and the
  exploration–exploitation trade-off live.

### Option action space

Fixed-size discrete space with masking, size `K + F + 1`:

| Index | Option | Valid when | Execution |
| --- | --- | --- | --- |
| `0..K-1` | Go to outpost *k* | Outpost *k* is known, unvisited, reachable in memory | Follow the remembered energy-shortest path |
| `K..K+F-1` | Explore frontier *f* | Frontier slot *f* exists | Walk to the frontier tile, then sense |
| `K+F` | Return to start | All outposts visited | Follow the remembered path to start |

- `K` = number of outposts (2 in smoke, 3 in pilot).
- Frontier slots: known passable tiles adjacent to unknown tiles, clustered and ranked by
  remembered path cost; keep the top `F` (proposed `F = 4`). Each slot's features are its
  relative position, path cost and unknown-tile count, added to the observation as a
  `frontier_queries` array shaped like `path_queries`.
- Primitive special actions (scout, build path, place rock, collect) are out of scope for v1.
  Add them later as options if resource mechanics become part of the study.

### Option execution and termination

- **Replanning:** the executor plans over remembered memory and replans after every primitive
  step, because sensing can reveal new obstacles or shorter paths.
- **Termination:** an option ends when its goal is reached, when it becomes invalid (the target
  turned out unreachable), or after a step cap (proposed 2× the planned length).
- **Masking:** masks are recomputed at every decision. Invalid choices are impossible by
  construction, so there is no penalty term.

### Environment interface

A Gymnasium wrapper around the unmodified `CustomEnv`, as a semi-Markov decision process:

- **Step:** `step(option)` runs primitive steps until the option terminates, summing reward
  with per-step discounting.
- **Return values:** the observation at the decision point, the summed discounted reward,
  `terminated`/`truncated` taken from the inner episode, and an `info` that includes the
  primitive step count *n*.
- **Discounting:** the learner discounts by γⁿ per decision. Simplest v1: SB3 PPO with a
  per-decision γ and *n* logged. Proper SMDP discounting is a small custom-rollout change;
  v1 must record which variant ran.
- **Inner budgets:** the step limit and no-progress cutoff stay as they are, counted in
  primitive steps. Every comparison with primitive PPO therefore uses the same budget.

### Reward

The existing reward runs unchanged at the primitive level and is summed per option:

- energy penalty
- +1 per new outpost
- completion bonus, scaled by efficiency against the target route
- proximity shaping

Keep `shaping_weight = 1`; the option structure should not need extra shaping, and H1 tests
exactly that.

### Learner

1. **v1: MaskablePPO** (`sb3-contrib`) on the existing hybrid encoder, extended with a
   frontier-query branch. `sb3-contrib` is not in the lockfile: install it only in the
   prototype environment, and add it to the repo later via a proper dependency change.
2. **v2 (optional): MCTS over the KG model.** Simulate option outcomes in remembered memory,
   use the policy as the prior and the value head for unknown regions (AlphaZero-style, with
   known dynamics). Pursue only if v1 passes H1 but misses H2.

## Baselines and controls

All on the same 500 training and 2,000 validation worlds, seeds 42 / 7 / 123:

1. Random valid option (masked uniform).
2. Nearest-outpost greedy: nearest known outpost, else the nearest frontier.
3. Remembered BFS (existing primitive baseline).
4. Optimal order at full knowledge: the target route, as the efficiency reference.
5. Primitive PPO from scratch (existing results; rerun only if the protocol changes).
6. **Ablations of the option agent:**
   - graph branch disabled
   - path and frontier queries disabled
   - vision-only

   These separate "options help" from "the KG observation helps".

Baseline 2 is the key control. If greedy already matches the learner, H2 has no learnable
content at this scale, and the study must move to 12×12 with three or more outposts.

## Evaluation protocol

| Stage | Worlds | Completeness | Budget | Pass criterion |
| --- | --- | --- | --- | --- |
| Smoke | 6×6, 2 outposts | 1.0 | 200k primitive steps | ≥ 0.8 deterministic success, all seeds (H1) |
| Smoke-partial | 6×6, 2 outposts | 0, 0.5 | 200k | Report; success above primitive PPO |
| Pilot | 12×12, 3 outposts | 0, 0.25, 0.5, 0.75, 1 | 1M | Efficiency ≤ 1.1× optimal at 1.0 (H2); monotone trend (H3) |

- **Metrics:**
  - success (deterministic and stochastic)
  - tour efficiency (target-route energy divided by spent energy), including on successful
    tours only
  - decisions per episode
  - primitive steps per episode
  - termination reasons
  - option-type histogram
- **Uncertainty:** 2,000 validation episodes per seed with binomial CIs; report per-seed
  results, not IQM on binary success (see F4).
- **Test-set rule:** final-test worlds stay untouched until a preregistered M4 run (see N2).
- **Expected difficulty:** at completeness 1.0, success is nearly guaranteed by construction,
  so the 6×6 smoke checks learnability and plumbing. The scientific signal is efficiency (H2)
  and the completeness trend (H3).

## Implementation plan (prototype, outside the repo)

1. **`options.py`:** the frontier extraction, option masks and executor. Use
   `remembered_grid` and `shortest_paths` with energy costs, as `path_queries` does.
2. **`option_env.py`:** the SMDP wrapper, plus a `frontier_queries` observation key
   with an observation-space extension.
3. **Encoder:** a frontier branch mirroring `query_processor` in `rl/encoders.py`.
4. **Tests:**
   - masks match reachability
   - executor paths equal BFS paths
   - option reward equals the sum of primitive rewards
   - SMDP *n* is logged correctly
   - wrapper determinism under a fixed seed
5. **Baselines 1–2:** implement both and run them; this is cheap and validates plumbing
   before any training.
6. **Runs on omniverse:**
   - smoke at completeness 1.0
   - smoke at completeness 0 and 0.5
   - ablations
   - pilot, if smoke passes
7. **Bring it into the repo** as a selectable `options` action interface in the composable
   backend layer, after M1.1/M1.2 (F1 path rebuild, F2 hidden energy). F1 matters here:
   options replay planned paths, so the cost divergence on rebuilt paths would bias
   efficiency.

## Risks

- **Trivial success at full knowledge.** Mitigation: the primary metrics become efficiency and
  the partial-completeness results.
- **Greedy is near-optimal on small maps.** Mitigation: the H2 test moves to 12×12, or to
  larger outpost counts.
- **Frontier design dominates results.** Mitigation: keep `F` small and fixed, ablate `F`, and
  report how many frontiers are actually chosen.
- **SMDP discounting mismatch biases PPO toward short options.** Mitigation: log *n*; compare
  per-decision γ with γⁿ on smoke before the pilot.
- **Planner–game mismatch.** Remembered energy costs can differ from the live world after path
  rebuilds (F1), or where tiles are still unknown. Mitigation: wait for the F1 fix; log the
  planned and actual cost per option.
- **Weaker comparability with primitive PPO.** Mitigation: equal primitive-step budgets, the
  same worlds and seeds, and both learning curves on a primitive-step axis.

## Open decisions

1. Frontier count `F` and clustering rule (proposed: `F = 4`, connected components of frontier
   tiles, representative = cheapest tile).
2. Per-decision γ or γⁿ in v1.
3. Whether resource actions (build path, place rock) become options in v2 or stay out of the
   study.
4. Whether option-level planning replaces the primitive arms in M4, or is added as a fourth arm.
