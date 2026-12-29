"""Positive control: behaviour cloning (+DAgger) of RememberedBFS into the smoke PPO policy.

Same config, seed, world pools and policy network as the smoke gate; evaluation uses the
gate's validation worlds via research.evaluate(final=False). Repo is not modified.
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.utils import obs_as_tensor

from tsp_rl_kg.rl.training.baselines import RememberedBFSBaseline
from tsp_rl_kg.rl.training.research import config_for, evaluate, prepare

seed = int(sys.argv[1])
d = Path(f"/tmp/smokebc500v2k/{seed}")
torch.manual_seed(seed)
rng = np.random.default_rng(seed)
cfg = config_for("smoke")
cfg.simulation_manager.number_of_environments = 500
cfg.evaluation.n_eval_episodes = 2000
tr = prepare(cfg, seed, d, cpu=True)
log_pool = len(tr.env_manager.pools["train"])
policy = tr.model_trainer.backend.model.policy
env = tr.env_manager.make_env(worker=0)  # training pool, normal (non-eval) resets
expert = RememberedBFSBaseline(env)
opt = torch.optim.Adam(policy.parameters(), lr=3e-4)
data_obs, data_act = [], []
log = {"seed": seed, "stages": []}


def collect(episodes, beta):
    """beta = prob. of executing the expert action; labels are always the expert's."""
    succ = 0
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            a_exp, _ = expert.predict(obs)
            data_obs.append({k: np.array(v, copy=True) for k, v in obs.items()})
            data_act.append(int(a_exp))
            if rng.random() < beta:
                a = a_exp
            else:
                with torch.no_grad():
                    a, _ = policy.predict(obs, deterministic=True)
                a = int(a)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        succ += bool(info.get("is_success", info.get("success", False)))
    return succ / episodes


def fit(epochs=15, batch=128):
    n = len(data_act)
    policy.set_training_mode(True)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            obs = {k: np.stack([data_obs[j][k] for j in idx]) for k in data_obs[0]}
            obs_t = obs_as_tensor(obs, policy.device)
            act = torch.as_tensor([data_act[j] for j in idx], device=policy.device)
            _, logp, _ = policy.evaluate_actions(obs_t, act)
            loss = -logp.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    policy.set_training_mode(False)
    return float(loss)


def gate(stage, rollout_success, loss, t0):
    r = evaluate(tr, d / stage, final=False)
    entry = dict(
        stage=stage,
        samples=len(data_act),
        final_loss=loss,
        rollout_success_train=rollout_success,
        seconds=round(time.monotonic() - t0, 1),
    )
    for mode, res in r.items():
        eps = res["episodes"]
        entry[mode] = dict(
            success_rate=res["success_rate"],
            reasons=dict(Counter(e["termination_reason"] for e in eps)),
            mean_steps=float(np.mean([e["episode_step"] for e in eps])),
        )
    log["stages"].append(entry)
    print(json.dumps(entry), flush=True)


try:
    t0 = time.monotonic()
    log["train_worlds"] = log_pool
    log["val_worlds"] = len(tr.env_manager.pools["validation"])
    s = collect(1000, beta=1.0)  # pure expert demonstrations
    gate("bc", s, fit(), t0)
    for k in range(1, 4):  # DAgger: policy drives, expert labels
        s = collect(500, beta=0.0)
        gate(f"dagger{k}", s, fit(epochs=8), t0)
    log["gate_passed"] = log["stages"][-1]["deterministic"]["success_rate"] >= 0.8
    (d / "bc_gate.json").write_text(json.dumps(log, indent=1))
finally:
    env.close()
    tr.close()
