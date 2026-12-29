"""Option-level controls (random / greedy) over KG planning — prototype, outside the repo.

Options (design note "option-level KG planning"):
  outpost k  : go to known, unvisited, reachable outpost k     (k < K)
  frontier f : go to frontier cluster f (top F by remembered cost)
  return     : go to start once all outposts are visited
Execution replans every primitive step on remembered memory with energy costs
(`remembered_grid` + `shortest_paths`), so the controls run through the unmodified
CustomEnv and the project's evaluator, step limit and no-progress cutoff.

Usage: options_controls.py SEED {random,greedy} COMPLETENESS [EPISODES]
"""

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from tsp_rl_kg.rl.pathfinding import reconstruct_path, remembered_grid, shortest_paths
from tsp_rl_kg.rl.training.baselines import movement
from tsp_rl_kg.rl.training.research import config_for, prepare

F = 4  # frontier slots


def frontier_clusters(memory, passable, distances, radius):
    """Connected groups of reachable known tiles that border unknown tiles within `radius`."""
    known = memory.known_tiles
    h, w = known.shape
    cand = set()
    for x, y in np.argwhere(passable & np.isfinite(distances)):
        region = known[max(0, x - radius) : x + radius + 1, max(0, y - radius) : y + radius + 1]
        if not region.all():
            cand.add((int(x), int(y)))
    clusters, seen = [], set()
    for start in sorted(cand):
        if start in seen:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            p = stack.pop()
            comp.append(p)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = (p[0] + dx, p[1] + dy)
                if q in cand and q not in seen:
                    seen.add(q)
                    stack.append(q)
        rep = min(comp, key=lambda p: (distances[p], p))
        clusters.append((float(distances[rep]), rep))
    clusters.sort()
    return [rep for _, rep in clusters[:F]]


class OptionControl:
    """Primitive-action policy that selects options and executes them by KG planning."""

    def __init__(self, env, kind, seed):
        self.env, self.kind = env, kind
        self.rng = np.random.default_rng(seed)
        self.goal = None
        self.cap = 0
        self.stats = []  # per-episode option records
        self._ep = None

    def _plan(self):
        memory = self.env.kg.state
        pos = tuple(self.env.kg.player_pos)
        costs, passable = remembered_grid(memory)
        dist, parents = shortest_paths(costs, passable, pos)
        return memory, pos, passable, dist, parents

    def options(self):
        memory, pos, passable, dist, _ = self._plan()
        ep = self.env.episode
        opts = []
        if ep.returning:
            if ep.start != pos and np.isfinite(dist[ep.start]):
                opts.append(("return", ep.start, float(dist[ep.start])))
        else:
            for p in self.env.outpost_coords:
                p = tuple(p)
                if p in ep.targets and memory.known_tiles[p] and p != pos and np.isfinite(dist[p]):
                    opts.append(("outpost", p, float(dist[p])))
        for f in frontier_clusters(memory, passable, dist, self.env.vision_range):
            if f != pos:
                opts.append(("frontier", f, float(dist[f])))
        return opts

    def _choose(self):
        opts = self.options()
        if not opts:
            return None
        if self.kind == "random":
            choice = opts[self.rng.integers(len(opts))]
        else:  # greedy: nearest target if any is known, else nearest frontier
            targets = [o for o in opts if o[0] != "frontier"]
            choice = min(targets or opts, key=lambda o: o[2])
        self._ep["decisions"] += 1
        self._ep["types"][choice[0]] += 1
        self.goal = choice
        self.cap = max(4, int(2 * choice[2]) + 2)
        return choice

    def predict(self, observation, deterministic=True):
        ep = self.env.episode
        if ep.steps == 0 or self._ep is None:
            self._ep = dict(decisions=0, types=Counter(), fallback=0)
            self.stats.append(self._ep)
            self.goal = None
        memory, pos, passable, dist, parents = self._plan()
        # Terminate the current option: reached, invalid, target already satisfied, or capped.
        if self.goal is not None:
            kind, g, _ = self.goal
            done = (
                pos == g
                or not np.isfinite(dist[g])
                or self.cap <= 0
                or (kind == "outpost" and g not in ep.targets)
                or (
                    kind == "frontier"
                    and memory.known_tiles[
                        max(0, g[0] - self.env.vision_range) : g[0] + self.env.vision_range + 1,
                        max(0, g[1] - self.env.vision_range) : g[1] + self.env.vision_range + 1,
                    ].all()
                )
            )
            if done:
                self.goal = None
        if self.goal is None and self._choose() is None:
            self._ep["fallback"] += 1
            return int(self.rng.integers(4)), None  # no valid option: random move
        g = self.goal[1]
        memory, pos, passable, dist, parents = self._plan()
        path = reconstruct_path(parents, pos, g)
        self.cap -= 1
        if len(path) < 2:
            self.goal = None
            self._ep["fallback"] += 1
            return int(self.rng.integers(4)), None
        return movement(path[0], path[1]), None


def main():
    seed, kind, completeness = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
    episodes = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    root = (
        Path(sys.argv[5])
        if len(sys.argv) > 5
        else Path("/home/omniverse/tsp_rl_kg_eval/out_options")
    )
    stage = os.environ.get("STAGE", "smoke")
    d = root / f"{kind}_c{completeness:g}" / str(seed)
    cfg = config_for(stage, completeness=completeness)
    cfg.n_envs = 1  # controls use only the evaluation env
    if stage == "smoke":
        cfg.simulation_manager.number_of_environments = 500
    cfg.evaluation.n_eval_episodes = 2000  # same 2,000 validation worlds as all PPO/DAgger runs
    cfg.evaluation.eval_freq = 10**9
    t0 = time.monotonic()
    tr = prepare(cfg, seed, d, cpu=True)
    try:
        env = tr.eval_env
        policy = OptionControl(env, kind, seed)
        r = tr.model_trainer.evaluator.evaluate(policy, env, episodes)
        eps = r["episodes"]
        succ = [e for e in eps if e["success"]]
        out = dict(
            stage=stage,
            num_tiles=tr.config.game_manager.num_tiles,
            outposts=tr.config.game_manager.number_of_outposts,
            max_episode_steps=tr.config.episode.max_episode_steps,
            seed=seed,
            control=kind,
            kg_completeness=tr.config.kg_completeness,
            train_worlds=len(tr.env_manager.pools["train"]),
            val_worlds=len(tr.env_manager.pools["validation"]),
            episodes=len(eps),
            success_rate=r["success_rate"],
            reasons=dict(Counter(e["termination_reason"] for e in eps)),
            mean_steps=float(np.mean([e["episode_step"] for e in eps])),
            efficiency_mean_all=float(np.mean([e["efficiency"] for e in eps])),
            efficiency_median_success=(
                float(np.median([e["efficiency"] for e in succ])) if succ else None
            ),
            excess_energy_median_success=(
                float(np.median([e["energy_spent"] - e["target_route_energy"] for e in succ]))
                if succ
                else None
            ),
            optimal_tour_share_success=(
                float(np.mean([e["efficiency"] >= 0.999 for e in succ])) if succ else None
            ),
            decisions_mean=float(np.mean([s["decisions"] for s in policy.stats])),
            option_types=dict(sum((s["types"] for s in policy.stats), Counter())),
            fallback_steps=int(sum(s["fallback"] for s in policy.stats)),
            seconds=round(time.monotonic() - t0, 1),
        )
        d.mkdir(parents=True, exist_ok=True)
        (d / "control.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out), flush=True)
    finally:
        tr.close()


if __name__ == "__main__":
    main()
