# Project evaluation — 2026-12-27

Evaluated source: `56c6bcd` (`codex/composable-rl-kg-models`), identical to the
2026-10-15 evaluation. Read-only: the repository was not modified. All runs used an export of
HEAD in `/tmp/tspeval` with an environment built from the **committed** `uv.lock`.

## Summary

No source changes since October, so all six earlier findings (F1–F6) and the secondary
issues still reproduce. New this round: the working-tree dependency update breaks the
project, the smoke gate leaks the final-test set, and the first real M2 learnability evidence
is negative — the gate is infeasible on this machine and the policy does not learn the 6×6 task
within it. The project remains blocked at M1, and M2 now has a concrete failing result.

## Validation performed

| Check | Result |
| --- | --- |
| Working tree | Uncommitted edits to 5 docs and `uv.lock`; October report and roadmap untracked |
| Tests, working-tree venv | **Collection fails**: torch 2.16 removed `torch.jit.script`, used by PyG 2.8.1 |
| Tests, committed lock (torch 2.13, PyG 2.8.0.post1) | **373 passed, 1 failed**, 86 s |
| GPU test | Fails in `torch.cuda.reset_peak_memory_stats`: NVIDIA kernel module 595.104 vs NVML 620.85 mismatch (host issue; CUDA tensors work) |
| Ruff / `uv lock --check` | Pass |
| M2 smoke gate (3 seeds, 6×6, 2 outposts, PPO, CPU) | Seed 42 **failed (timeout)**; seed 7 on the same trajectory; seed 123 not awaited |

## New findings

### N1 — Uncommitted lock update breaks the environment (high)

The modified `uv.lock` moves torch 2.13 → 2.16 and PyG 2.8.0.post1 → 2.8.1; importing
`torch_geometric` fails, so no test or training runs. `pyproject.toml` only sets lower bounds
(`torch>=2.6.0`). Revert the lock or add an upper bound (`torch<2.16`) until PyG supports it,
and have CI run against the lock.

### N2 — Smoke gate evaluates on the final-test worlds (high)

`research.smoke()` calls `evaluate(..., final=True)`, so the learnability gate consumes the
held-out final-test pool before preregistration. Gate decisions must use validation worlds;
reserve `test_env` for M4.

### N3 — Smoke gate is infeasible on this hardware (medium)

Single-worker CPU PPO ran at roughly 100 env steps/s including periodic evaluation; seed 42
reached 175k of 200k steps when the 30-minute deadline fired. A timeout records no final
evaluation, so the attempt carries no success evidence. Measure throughput first (M2 bullet 1)
and set the budget from it, or allow GPU/multi-worker smoke as a declared exception.

### N4 — No learning signal on the smoke task (high, scientific)

Validation success (10 episodes per checkpoint):

| Steps | 25k | 50k | 75k | 100k | 125k | 150k | 175k |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Seed 42 | 0.2 | 0.3 | 0.2 | 0.0 | 0.0 | 0.1 | 0.1 |
| Seed 7 | 0.2 | 0.2 | 0.3 | 0.2 | 0.2 | — | — |

Mean episode length 42–62 of 100 allowed steps. Far from the 0.8 gate and not trending up.
Before larger runs, diagnose: random and remembered-BFS baseline success on the same worlds,
termination reasons, action histogram, and reward components (F2's hidden energy term in the
terminal reward is a candidate confound). Also note `n_steps=250, batch_size=50`,
`ent_coef=0.01` with 100-step episodes — a small rollout for a sparse closed-tour reward.

### N5 — Host GPU driver mismatch (environment)

Reboot or reinstall matching NVIDIA userspace/kernel packages before the GPU memory check.

## Re-confirmed October findings

| ID | Status | Evidence this round |
| --- | --- | --- |
| F1 path rebuild stacks discount | Open | `place_path` / `Terrain.add_path` have no existing-path check |
| F2 energy hidden from status, used in reward | Open | `EpisodeState.status` lacks energy; `RewardCalculator` uses `episode_energy` |
| F3 gates not bound to immutable config | Open | `prepare` writes input config; pilot/graph pass `n_envs` freely |
| F4 IQM on binary success | Open | Probe: success 0.1 and 0.2 → IQM 0.0; 0.8 and 0.9 → IQM 1.0 |
| F5 study cannot resume | Open | `study` raises `FileExistsError` on existing protocol |
| F6 unknown config keys accepted | Open | Probe: `total_timestep=8` → 100,000; `n_env=8` → 1 |
| Study CLI invalid option | Open | `tsp-study --bogus` prints a traceback |

## Recommended order

1. Restore a working environment (N1) and fix the driver (N5).
2. M1.1–M1.2 (F1, F2), plus N2 — these touch the task and protocol and require fresh runs.
3. Learnability diagnosis (N4) with baselines on 6×6, then re-specify the smoke budget from
   measured throughput (N3).
4. M1.3–M1.6 (F3–F6, CLI) before any pilot.

Smoke artifacts: `/tmp/smokeout` (logs, `evaluations.npz`, configs, manifests).
