"""Backend construction boundary. Factories receive raw Gym environments and worker factories."""

from typing import Callable

from tsp_rl_kg.composition import Registry

BACKENDS: Registry[Callable] = Registry("training backend")


def sb3_factory(**kwargs):
    from tsp_rl_kg.rl.training.backends.sb3 import SB3TrainingBackend

    return SB3TrainingBackend(**kwargs)


BACKENDS.register("sb3", sb3_factory)
