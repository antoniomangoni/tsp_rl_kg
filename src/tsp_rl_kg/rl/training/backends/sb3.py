from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import time
import traceback
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

from tsp_rl_kg.config import (
    AgentModelConfig,
    AlgorithmConfig,
    EvaluationConfig,
    KnowledgeGraphConfig,
)
from tsp_rl_kg.observation.assembler import GraphFeatureLayout
from tsp_rl_kg.rl.agent_model import AgentModel
from tsp_rl_kg.rl.algorithms import ALGORITHMS
from tsp_rl_kg.rl.encoders import resolve_model_config
from tsp_rl_kg.rl.training.backends.base import MetricsDict, TrainingProgress
from tsp_rl_kg.rl.training.callbacks import CurriculumCallback
from tsp_rl_kg.rl.training.curriculum import CurriculumService
from tsp_rl_kg.rl.training.metrics import TrainingMetrics


def monitored_worker(factory):
    return Monitor(factory(), info_keywords=("is_success", "laps", "efficiency"))


class TrainingDeadline(BaseCallback):
    def __init__(self, deadline):
        super().__init__()
        self.deadline = deadline

    def _on_step(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Training deadline exceeded")
        return True


class SaveBestNormalization(BaseCallback):
    def __init__(self, output_dir, metadata):
        super().__init__()
        self.output_dir = output_dir
        self.metadata = metadata

    def _on_step(self):
        self.model.get_vec_normalize_env().save(
            str(Path(self.output_dir) / "best_model.vecnormalize.pkl")
        )
        Path(self.output_dir, "best_model.schema.json").write_text(json.dumps(self.metadata))
        return True


class FixedWorldEvalCallback(EvalCallback):
    """Restart the held-out schedule for every periodic comparison."""

    def _on_step(self):
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self.eval_env.env_method("begin_evaluation")
        result = super()._on_step()
        return result


class SB3TrainingBackend:
    artifact_suffix = ".zip"

    def __init__(
        self,
        env,
        eval_env,
        device,
        algorithm_config: AlgorithmConfig,
        agent_model_config: AgentModelConfig,
        evaluation_config: EvaluationConfig,
        metrics: TrainingMetrics,
        worker_factories=None,
        component_factories=None,
    ):
        self.spec = ALGORITHMS.get(algorithm_config.algorithm.value)
        if type(env.action_space).__name__ not in self.spec.action_spaces:
            raise ValueError(
                f"{self.spec.name} does not support {type(env.action_space).__name__} actions"
            )
        self.worker_factories = worker_factories
        self.component_factories = component_factories
        self._closed = False
        self.raw_env = env
        self.raw_eval_env = eval_env
        gamma = float(algorithm_config.hyperparameters["gamma"])
        self.env = self._normalized(env, gamma=gamma)
        self.eval_env = self._normalized(eval_env, gamma=gamma, evaluation=True)
        self.device = device
        self.algorithm_config = deepcopy(algorithm_config)
        self.agent_model_config = deepcopy(agent_model_config)
        self.evaluation_config = evaluation_config
        self.metrics = metrics
        self.model = None
        self.should_stop = False
        self._best_mean_reward = -np.inf
        self.name = (
            f"{self.algorithm_config.backend.value}_{self.algorithm_config.algorithm.value.lower()}"
        )

    def _progress_bar_enabled(self) -> bool:
        return (
            importlib.util.find_spec("tqdm") is not None
            and importlib.util.find_spec("rich") is not None
        )

    def _ensure_monitored_env(self, env):
        if isinstance(env, Monitor):
            return env
        keywords = ("is_success", "laps", "efficiency") if hasattr(env.unwrapped, "episode") else ()
        return Monitor(env, info_keywords=keywords)

    def _normalized(self, env, gamma, evaluation=False):
        if not isinstance(env, VecEnv):
            monitored = self._ensure_monitored_env(env)
            env = DummyVecEnv([lambda: monitored])
        return VecNormalize(
            env, norm_obs=False, norm_reward=not evaluation, training=not evaluation, gamma=gamma
        )

    def build(self) -> None:
        from functools import partial

        space = self.raw_env.observation_space
        self.feature_layout = getattr(self.raw_env, "feature_layout", None) or GraphFeatureLayout(
            space["node_features"].shape[1] - 5
        )
        self.agent_model_config = resolve_model_config(
            space,
            self.agent_model_config,
            feature_layout=self.feature_layout,
            component_factories=self.component_factories,
        )
        if self.worker_factories:
            vec_env = SubprocVecEnv(
                [partial(monitored_worker, factory) for factory in self.worker_factories],
                start_method="spawn",
            )
            self.env.close()
            self.env = self._normalized(
                vec_env, gamma=float(self.algorithm_config.hyperparameters["gamma"])
            )
        observation_bytes = sum(
            math.prod(v.shape) * np.dtype(v.dtype).itemsize for v in space.spaces.values()
        )
        hp = self.algorithm_config.hyperparameters
        self.resource_estimates = dict(
            observation_bytes=observation_bytes,
            buffer_bytes=self.spec.buffer_bytes(observation_bytes, hp, self.env.num_envs),
        )
        logger.info(f"Preallocation memory estimate: {self.resource_estimates}")
        policy_options = deepcopy(self.spec.policy_options)
        algorithm_class = self.spec.algorithm_class()
        self.model = algorithm_class(
            self.algorithm_config.policy_name,
            self.env,
            policy_kwargs={
                **policy_options,
                "features_extractor_class": AgentModel,
                "features_extractor_kwargs": {
                    "features_dim": self.agent_model_config.features_dim,
                    "model_config": self.agent_model_config,
                    "feature_layout": self.feature_layout,
                    "component_factories": self.component_factories,
                },
            },
            **self.algorithm_config.hyperparameters,
            seed=getattr(self.raw_env, "_seed", None),
            device=self.device,
            verbose=self.algorithm_config.verbose,
        )

    def train(
        self,
        total_timesteps: int,
        output_dir: str | None = None,
        extra_callbacks=None,
        *,
        deadline: float | None = None,
    ) -> None:
        if self.model is None:
            raise RuntimeError("SB3 backend model has not been built")

        if output_dir is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            metadata = {
                **self.resource_estimates,
                "active_parameters": sum(
                    p.numel()
                    for group in self.model.policy.optimizer.param_groups
                    for p in group["params"]
                ),
                "fusion_dims": self.agent_model_config.fusion_dims,
            }
            Path(output_dir, "resources.json").write_text(json.dumps(metadata, indent=2))
        curriculum_controller = CurriculumService(metrics_sink=self.metrics)
        curriculum_callback = CurriculumCallback(
            self.eval_env,
            curriculum_controller,
            num_actions=self.metrics.num_actions,
            step_interval=self._callback_interval(),
        )
        callbacks: list[Any] = [curriculum_callback, *(extra_callbacks or [])]
        if deadline is not None:
            if time.monotonic() >= deadline:
                raise TimeoutError("Training deadline exceeded")
            callbacks.insert(0, TrainingDeadline(deadline))
        if output_dir is not None:
            evaluation_callback = FixedWorldEvalCallback(
                self.eval_env,
                best_model_save_path=output_dir,
                log_path=output_dir,
                eval_freq=max(1, self.evaluation_config.eval_freq // self.env.num_envs),
                callback_on_new_best=SaveBestNormalization(output_dir, self.checkpoint_metadata()),
                n_eval_episodes=self.evaluation_config.n_eval_episodes,
                deterministic=self.evaluation_config.deterministic,
                render=self.evaluation_config.render,
            )
            evaluation_callback.best_mean_reward = self._best_mean_reward
            callbacks.insert(0, evaluation_callback)

        try:
            self.model.learn(
                total_timesteps=total_timesteps,
                callback=callbacks,
                reset_num_timesteps=False,
                tb_log_name=(
                    self.algorithm_config.tensorboard_run_name
                    or self.algorithm_config.algorithm.value
                ),
                progress_bar=self._progress_bar_enabled(),
            )
        except Exception as error:
            if output_dir is not None:
                self.metrics.save_to_csv(str(Path(output_dir) / "episodes.csv"))
            logger.error(f"An error occurred during backend training: {error}")
            logger.error(traceback.format_exc())
            raise

        if output_dir is not None:
            self._best_mean_reward = evaluation_callback.best_mean_reward
            self.metrics.save_to_csv(str(Path(output_dir) / "episodes.csv"))
        self.should_stop = curriculum_callback.should_stop

    def _callback_interval(self) -> int:
        if self.model is None:
            return 1

        n_steps = getattr(self.model, "n_steps", None)
        if n_steps is not None:
            return max(1, int(n_steps))

        train_freq = getattr(self.model, "train_freq", None)
        if hasattr(train_freq, "frequency"):
            return max(1, int(train_freq.frequency))
        if isinstance(train_freq, tuple) and train_freq:
            return max(1, int(train_freq[0]))
        if isinstance(train_freq, int):
            return max(1, train_freq)
        return 1

    def predict(self, observation, deterministic: bool = True):
        if self.model is None:
            raise RuntimeError("SB3 backend model has not been built")
        return self.model.predict(observation, deterministic=deterministic)

    def save(self, path: str) -> str:
        if self.model is None:
            raise RuntimeError("SB3 backend model has not been built")
        self.model.save(path)
        self.env.save(str(Path(path).with_suffix(".vecnormalize.pkl")))
        Path(path).with_suffix(".schema.json").write_text(
            json.dumps(self.checkpoint_metadata(), indent=2)
        )
        return path

    def checkpoint_metadata(self):
        space = self.env.observation_space
        signature = {
            name: dict(
                shape=list(box.shape),
                dtype=str(box.dtype),
                bounds=hashlib.sha256(box.low.tobytes() + box.high.tobytes()).hexdigest(),
            )
            for name, box in space.spaces.items()
        }
        kg_config = getattr(
            getattr(self.raw_env, "current_gm", None),
            "knowledge_graph_config",
            KnowledgeGraphConfig(),
        )
        encoder = getattr(getattr(self.raw_env, "kg", None), "feature_encoder", None)
        representation_factory = getattr(
            getattr(self.raw_env, "current_gm", None), "representation_factory", None
        )

        def factory_id(factory):
            return f"{factory.__module__}:{factory.__qualname__}"

        return json.loads(
            json.dumps(
                dict(
                    observation_schema_version=4,
                    algorithm=self.spec.name,
                    discount=float(self.algorithm_config.hyperparameters["gamma"]),
                    representation=asdict(kg_config),
                    feature_layout=asdict(self.feature_layout),
                    feature_encoder=type(encoder).__name__,
                    feature_metadata=getattr(encoder, "metadata", None),
                    feature_grid_size=getattr(encoder, "_grid_size", None),
                    embedding_hash=(
                        hashlib.sha256(
                            encoder._embeddings.detach().cpu().numpy().tobytes()
                        ).hexdigest()
                        if hasattr(encoder, "_embeddings")
                        else None
                    ),
                    representation_factory=(
                        factory_id(representation_factory) if representation_factory else None
                    ),
                    component_factories={
                        k: factory_id(v) for k, v in (self.component_factories or {}).items()
                    },
                    architecture=asdict(self.agent_model_config),
                    observation_space=signature,
                )
            )
        )

    def load(self, path):
        metadata_path = Path(path).with_suffix(".schema.json")
        if not metadata_path.exists():
            raise ValueError("Observation schema v4 required; fresh training is required")
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("observation_schema_version") != 4:
            raise ValueError("Observation schema v4 required; fresh training is required")
        current = self.checkpoint_metadata()
        legacy = "observation_space" not in metadata
        if not legacy:
            for key, value in current.items():
                if metadata.get(key) != value:
                    raise ValueError(f"Checkpoint compatibility mismatch: {key}")
        elif (
            current["representation"] != asdict(KnowledgeGraphConfig())
            or self.component_factories
            or current["representation_factory"]
            or any(
                getattr(self.agent_model_config, branch) is not None
                for branch in ("vision", "graph", "status", "queries", "fusion")
            )
        ):
            raise ValueError("Legacy schema-4 checkpoints require the default graph and components")
        # SB3 archives reconstruct the saved policy kwargs. For legacy archives, retain the
        # previously ignored FC dimensions by replacing them on the deserialized config.
        from io import BytesIO

        from stable_baselines3.common.save_util import load_from_zip_file, save_to_zip_file

        model_source = path
        if legacy:
            data, params, variables = load_from_zip_file(path, device=self.device)
            if data.get("gamma") != current["discount"]:
                raise ValueError("Checkpoint compatibility mismatch: discount")
            kwargs = data["policy_kwargs"]["features_extractor_kwargs"]
            kwargs["legacy_architecture"] = True
            model_source = BytesIO()
            save_to_zip_file(model_source, data=data, params=params, pytorch_variables=variables)
            model_source.seek(0)
        normalization = VecNormalize.load(
            str(Path(path).with_suffix(".vecnormalize.pkl")), self.env.venv
        )
        model = self.spec.algorithm_class().load(
            model_source, env=normalization, device=self.device
        )
        self.env, self.model = normalization, model
        if legacy:
            self.agent_model_config = deepcopy(
                model.policy_kwargs["features_extractor_kwargs"]["model_config"]
            )
            self.agent_model_config.vision_fc_dims = [64]
            self.agent_model_config.graph_fc_dims = [64]

    @property
    def progress(self) -> TrainingProgress:
        return TrainingProgress(
            self.model.num_timesteps if self.model is not None else 0, self.should_stop
        )

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self.env.close()
            finally:
                self.eval_env.close()

    def collect_metrics(self) -> MetricsDict:
        if self.model is None:
            return {}

        metrics: MetricsDict = {}
        ep_info_buffer = list(getattr(self.model, "ep_info_buffer", []))
        metrics["episode_info_buffer_size"] = len(ep_info_buffer)
        if ep_info_buffer:
            metrics["mean_reward"] = float(np.mean([ep_info["r"] for ep_info in ep_info_buffer]))
            metrics["mean_episode_length"] = float(
                np.mean([ep_info["l"] for ep_info in ep_info_buffer])
            )
        else:
            metrics["mean_reward"] = 0.0
            metrics["mean_episode_length"] = 0.0

        logger_values = getattr(getattr(self.model, "logger", None), "name_to_value", {})
        for key in (
            "train/policy_loss",
            "train/value_loss",
            "train/loss",
            "rollout/exploration_rate",
        ):
            if key in logger_values:
                metrics[key] = float(logger_values[key])

        return metrics
