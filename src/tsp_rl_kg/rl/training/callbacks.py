import numpy as np
from loguru import logger
from stable_baselines3.common.callbacks import BaseCallback

from tsp_rl_kg.rl.training.backends.base import CurriculumController


class CurriculumCallback(BaseCallback):
    def __init__(
        self,
        eval_env,
        controller: CurriculumController,
        num_actions: int,
        step_interval=1,
        print_weight_stats_freq=1000,
        verbose=0,
    ):
        super(CurriculumCallback, self).__init__(verbose)
        self.eval_env = eval_env
        self.controller = controller
        self.should_stop = False
        self.step_interval = max(1, step_interval)
        self.print_weight_stats_freq = print_weight_stats_freq
        self.action_counts = np.zeros(num_actions, dtype=int)
        self.num_envs = getattr(
            eval_env.unwrapped, "num_envs", 1
        )  # Use unwrapped to access num_envs

    def _on_step(self) -> bool:
        # SB3 infos retain terminal records even though vector environments auto-reset.
        for worker, (done, info) in enumerate(
            zip(self.locals["dones"], self.locals["infos"], strict=False)
        ):
            if done and "episode_record" in info:
                record = dict(info["episode_record"], worker=worker)
                self.controller.on_episode(self.num_timesteps, record)
        if self.n_calls % self.print_weight_stats_freq == 0:
            self.print_weight_statistics()
        return True

    def print_weight_statistics(self):
        logger.info("Weight Statistics:")
        policy = self.model.policy
        agent_model = (
            policy.q_net.features_extractor
            if hasattr(policy, "q_net")
            else policy.features_extractor
        )

        self.print_module_statistics(agent_model.encoder, "Encoder")

    def print_module_statistics(self, module, module_name):
        if module is None:
            return
        for name, sub_module in module.named_modules():
            if any(True for _ in sub_module.parameters(recurse=False)):
                self.print_layer_statistics(sub_module, f"{module_name} - {name}")

    def print_layer_statistics(self, layer, layer_name):
        if hasattr(layer, "weight"):
            weights = layer.weight.data
            weight_stats = self.compute_stats(weights)
            logger.info(f"{layer_name} weights - {weight_stats}")

        if hasattr(layer, "bias") and layer.bias is not None:
            bias = layer.bias.data
            bias_stats = self.compute_stats(bias)
            logger.info(f"{layer_name} bias - {bias_stats}")

    def compute_stats(self, tensor):
        return {
            "mean": tensor.mean().item(),
            "std": tensor.std().item(),
            "min": tensor.min().item(),
            "max": tensor.max().item(),
        }
