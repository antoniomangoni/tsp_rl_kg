"""Algorithm descriptions shared by configuration and backend construction."""

from dataclasses import dataclass
from importlib import import_module
from typing import Any

from tsp_rl_kg.composition import Registry


@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    defaults: dict[str, Any]
    policy_options: dict[str, Any]
    action_spaces: tuple[str, ...]
    buffer_kind: str
    implementation: str

    def algorithm_class(self):
        module, name = self.implementation.rsplit(":", 1)
        return getattr(import_module(module), name)

    def buffer_bytes(self, observation_bytes: int, hp: dict, n_envs: int) -> int:
        if self.buffer_kind == "replay":
            # SB3 rounds replay capacity to a multiple of the worker count.
            capacity = max(int(hp["buffer_size"]) // n_envs, 1) * n_envs
            return 2 * observation_bytes * capacity
        return observation_bytes * int(hp["n_steps"]) * n_envs


ALGORITHMS: Registry[AlgorithmSpec] = Registry("algorithm")
for _spec in (
    AlgorithmSpec(
        "PPO",
        dict(n_steps=4096, batch_size=512, learning_rate=6e-4, gamma=0.99, ent_coef=0.01),
        dict(ortho_init=False, net_arch=dict(pi=[128], vf=[128])),
        ("Discrete", "Box", "MultiDiscrete", "MultiBinary"),
        "rollout",
        "stable_baselines3:PPO",
    ),
    AlgorithmSpec(
        "DQN",
        dict(
            learning_rate=1e-4,
            buffer_size=100_000,
            learning_starts=1000,
            batch_size=64,
            train_freq=4,
            gamma=0.99,
        ),
        dict(net_arch=[128]),
        ("Discrete",),
        "replay",
        "stable_baselines3:DQN",
    ),
    AlgorithmSpec(
        "A2C",
        dict(learning_rate=7e-4, n_steps=5, gamma=0.99),
        dict(ortho_init=False, net_arch=dict(pi=[128], vf=[128])),
        ("Discrete", "Box", "MultiDiscrete", "MultiBinary"),
        "rollout",
        "stable_baselines3:A2C",
    ),
    # Retain legacy SAC config parsing, but its continuous actions cannot train this task.
    AlgorithmSpec(
        "SAC",
        dict(
            learning_rate=3e-4,
            buffer_size=1_000_000,
            learning_starts=100,
            batch_size=256,
            train_freq=1,
            gamma=0.99,
        ),
        dict(net_arch=[128]),
        ("Box",),
        "replay",
        "stable_baselines3:SAC",
    ),
):
    ALGORITHMS.register(_spec.name, _spec)
