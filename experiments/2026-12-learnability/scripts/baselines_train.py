"""Baselines over the full training world pool (evaluation-mode env, ordered by template)."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from tsp_rl_kg.rl.training.baselines import (
    FullKnowledgeBaseline,
    RandomBaseline,
    RememberedBFSBaseline,
)
from tsp_rl_kg.rl.training.research import config_for, prepare

seed = int(sys.argv[1])
d = Path(f"/tmp/smokebase_train/{seed}")
tr = prepare(config_for("smoke"), seed, d, cpu=True)
out = {}
try:
    em = tr.env_manager
    templates = em.pools["train"]
    env = em._make(templates, evaluation=True)
    n = len(templates)
    for name, cls, passes in (
        ("random", RandomBaseline, 5),
        ("remembered_bfs", RememberedBFSBaseline, 1),
        ("full_knowledge", FullKnowledgeBaseline, 1),
    ):
        r = tr.model_trainer.evaluator.evaluate(cls(env), env, n * passes)
        eps = r["episodes"]
        per_world = defaultdict(list)
        for e in eps:
            per_world[e["world_id"]].append(bool(e["success"]))
        out[name] = dict(
            episodes=len(eps),
            distinct_worlds=len(per_world),
            success_rate=r["success_rate"],
            worlds_never_solved=sum(not any(v) for v in per_world.values()),
            reasons=dict(Counter(e["termination_reason"] for e in eps)),
            mean_steps=sum(e["episode_step"] for e in eps) / len(eps),
        )
    env.close()
    (d / "baselines_train.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
finally:
    tr.close()
