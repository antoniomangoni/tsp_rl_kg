# ruff: noqa: E402
import numpy as np

from tsp_rl_kg.rl.training.statistics import iqm

for p in (0.1, 0.2, 0.8, 0.9):
    print("F4 success", p, "IQM", iqm(np.r_[np.ones(int(p * 100)), np.zeros(100 - int(p * 100))]))
from tsp_rl_kg.config import TrainingConfig

for k, v in (("total_timestep", 8), ("n_env", 8)):
    try:
        c = TrainingConfig.from_dict({k: v})
        print("F6", k, "accepted ->", c.total_timesteps if "time" in k else c.n_envs)
    except Exception as e:
        print("F6", k, "rejected", e)
