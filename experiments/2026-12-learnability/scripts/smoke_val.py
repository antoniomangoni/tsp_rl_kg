"""Smoke gate variant: validation worlds only, no deadline. Read-only w.r.t. the repo."""

import json
import sys
import time
from pathlib import Path

from tsp_rl_kg.rl.training.research import config_for, evaluate, prepare, train_to

seed = int(sys.argv[1])
d = Path(f"/tmp/smokeval/{seed}")
t = time.monotonic()
tr = prepare(config_for("smoke"), seed, d, cpu=True)
try:
    train_to(tr, 200_000, d)
    r = evaluate(tr, d, final=False)
    out = {k: v["success_rate"] for k, v in r.items()}
    out.update(seed=seed, elapsed_s=time.monotonic() - t, gate_passed=out["deterministic"] >= 0.8)
    (d / "gate.json").write_text(json.dumps(out, indent=1))
    print(out)
finally:
    tr.close()
