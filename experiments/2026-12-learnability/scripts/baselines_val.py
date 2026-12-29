"""Random / remembered-BFS / full-knowledge baselines on the smoke validation worlds."""

import json
import sys
from collections import Counter
from pathlib import Path

from tsp_rl_kg.rl.training.baselines import (
    FullKnowledgeBaseline,
    RandomBaseline,
    RememberedBFSBaseline,
)
from tsp_rl_kg.rl.training.research import config_for, prepare

seed = int(sys.argv[1])
d = Path(f"/tmp/smokebase/{seed}")
tr = prepare(config_for("smoke"), seed, d, cpu=True)
out = {}
try:
    n = tr.config.evaluation.n_eval_episodes
    for name, cls in (
        ("random", RandomBaseline),
        ("remembered_bfs", RememberedBFSBaseline),
        ("full_knowledge", FullKnowledgeBaseline),
    ):
        for count in (n, 50):
            r = tr.model_trainer.evaluator.evaluate(cls(tr.eval_env), tr.eval_env, count)
            eps = r["episodes"]
            out[f"{name}_{count}"] = dict(
                success_rate=r["success_rate"],
                mean_length=sum(e.get("length", e.get("steps", 0)) for e in eps) / len(eps),
                world_ids=[e.get("world_id") for e in eps][:n],
                reasons=dict(
                    Counter(str(e.get("termination_reason", e.get("reason"))) for e in eps)
                ),
            )
    (d / "baselines.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: (v["success_rate"], v["reasons"]) for k, v in out.items()}))
    print("episode keys:", sorted(eps[0]))
finally:
    tr.close()
