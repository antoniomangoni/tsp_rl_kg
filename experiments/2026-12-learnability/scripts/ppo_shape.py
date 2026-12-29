# ruff: noqa: E741
"""GPU PPO runs on 500 training worlds; 2000 validation worlds, both modes.

Usage: ppo_gpu.py SEED {scratch,dagger}
  scratch: PPO from scratch, ent_coef=0.05, 8 workers, 1M steps, eval every 250k.
  dagger:  6-round DAgger(BFS) init, then PPO (1 worker, default ent_coef), 200k steps,
           eval every 50k.
Repo is not modified.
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
from tsp_rl_kg.rl.training.research import config_for, evaluate, prepare, train_to


def main():
    seed, mode = int(sys.argv[1]), sys.argv[2]
    weight = float(sys.argv[3])
    d = Path(f"/home/omniverse/tsp_rl_kg_eval/out_shape/w{weight:g}/{seed}")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = config_for("smoke")
    cfg.simulation_manager.number_of_environments = 500
    cfg.evaluation.n_eval_episodes = 2000
    cfg.evaluation.eval_freq = 10**9  # explicit evaluation below
    cfg.reward.shaping_weight = weight
    if mode == "scratch":
        cfg.n_envs = 8
        cfg.algorithm.hyperparameters["ent_coef"] = 0.05
        budgets = (250_000, 500_000, 750_000, 1_000_000)
    else:
        budgets = (50_000, 100_000, 150_000, 200_000)
    tr = prepare(cfg, seed, d, cpu=False)
    policy = tr.model_trainer.backend.model.policy
    log = dict(
        seed=seed,
        mode=mode,
        device=str(policy.device),
        n_envs=cfg.n_envs,
        ent_coef=tr.model_trainer.backend.model.ent_coef,
        n_envs_actual=tr.model_trainer.backend.env.num_envs,
        train_worlds=len(tr.env_manager.pools["train"]),
        val_worlds=len(tr.env_manager.pools["validation"]),
        shaping_weight=tr.config.reward.shaping_weight,
        points=[],
    )
    print(
        json.dumps(
            {
                k: log[k]
                for k in (
                    "device",
                    "n_envs_actual",
                    "ent_coef",
                    "train_worlds",
                    "val_worlds",
                    "shaping_weight",
                )
            }
        ),
        flush=True,
    )
    t0 = time.monotonic()

    def record(label, steps):
        r = evaluate(tr, d / label, final=False)
        p = dict(label=label, ppo_steps=steps, seconds=round(time.monotonic() - t0, 1))
        for m, res in r.items():
            eps = res["episodes"]
            p[m] = dict(
                success_rate=res["success_rate"],
                reasons=dict(Counter(e["termination_reason"] for e in eps)),
                mean_steps=float(np.mean([e["episode_step"] for e in eps])),
            )
        log["points"].append(p)
        (d / "ppo_gpu.json").write_text(json.dumps(log, indent=1))
        print(
            json.dumps({k: p[k] for k in ("label", "ppo_steps", "seconds")}),
            p["deterministic"]["success_rate"],
            p["stochastic"]["success_rate"],
            flush=True,
        )

    def dagger(rounds=6):
        env = tr.env_manager.make_env(worker=0)
        expert = RememberedBFSBaseline(env)
        opt = torch.optim.Adam(policy.parameters(), lr=3e-4)
        O, A = [], []

        def collect(n, beta):
            for _ in range(n):
                obs, _ = env.reset()
                done = False
                while not done:
                    a_exp, _ = expert.predict(obs)
                    O.append({k: np.array(v, copy=True) for k, v in obs.items()})
                    A.append(int(a_exp))
                    if rng.random() < beta:
                        a = a_exp
                    else:
                        with torch.no_grad():
                            a, _ = policy.predict(obs, deterministic=True)
                    obs, _, term, trunc, _ = env.step(int(a))
                    done = term or trunc

        def fit(epochs):
            policy.set_training_mode(True)
            for _ in range(epochs):
                perm = rng.permutation(len(A))
                for i in range(0, len(A), 128):
                    idx = perm[i : i + 128]
                    obs = obs_as_tensor(
                        {k: np.stack([O[j][k] for j in idx]) for k in O[0]}, policy.device
                    )
                    act = torch.as_tensor([A[j] for j in idx], device=policy.device)
                    _, logp, _ = policy.evaluate_actions(obs, act)
                    loss = -logp.mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            policy.set_training_mode(False)

        collect(1000, 1.0)
        fit(15)
        for _ in range(rounds):
            collect(500, 0.0)
            fit(8)
        env.close()
        log["dagger_samples"] = len(A)

    try:
        if mode == "dagger":
            dagger()
        record("init", 0)
        for budget in budgets:
            train_to(tr, budget, d)
            record(f"ppo{budget // 1000}k", budget)
    finally:
        tr.close()


if __name__ == "__main__":
    main()
