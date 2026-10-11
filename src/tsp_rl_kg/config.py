from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from enum import Enum

from tsp_rl_kg.composition import RegisteredName
from tsp_rl_kg.rl.algorithms import ALGORITHMS

OBSERVATION_SCHEMA_VERSION = 4
KNOWLEDGE_SEMANTICS = "initial_prior_v1"


def validate_completeness(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("kg_completeness must be finite and in [0, 1]")
    return value


class RLBackend(str, Enum):
    SB3 = "sb3"
    CUSTOM = "custom"

    @classmethod
    def from_value(cls, value: RLBackend | str) -> RLBackend | RegisteredName:
        if isinstance(value, cls):
            return value
        try:
            return cls(value.lower())
        except ValueError:
            from tsp_rl_kg.rl.training.backends.registry import BACKENDS

            BACKENDS.get(value.lower())
            return RegisteredName(value.lower())


class AlgorithmName(str, Enum):
    PPO = "PPO"
    DQN = "DQN"
    A2C = "A2C"
    SAC = "SAC"

    @classmethod
    def from_value(cls, value: AlgorithmName | str) -> AlgorithmName | RegisteredName:
        if isinstance(value, cls):
            return value
        try:
            return cls(value.upper())
        except ValueError:
            ALGORITHMS.get(value.upper())
            return RegisteredName(value.upper())


class RewardComponent(str, Enum):
    PROXIMITY = "proximity"
    CIRCULAR_PENALTY = "circular_penalty"
    ROUTE_IMPROVEMENT = "route_improvement"


@dataclass
class GameManagerConfig:
    number_of_outposts: int = 3
    num_tiles: int = 32
    screen_size: int = 800
    vision_range: int = 2
    headless: bool = False
    human_mode: bool = False
    use_random_human_actions: bool = False
    target_fps: int = 30
    max_steps: int | None = None

    def __post_init__(self) -> None:
        if not 2 <= self.number_of_outposts <= 6:
            raise ValueError("number_of_outposts must be in [2, 6]")
        if self.num_tiles < 1:
            raise ValueError(f"num_tiles must be >= 1, got {self.num_tiles}")
        if self.screen_size < self.num_tiles:
            raise ValueError(
                f"screen_size ({self.screen_size}) must be >= num_tiles ({self.num_tiles})"
            )
        if self.vision_range < 0:
            raise ValueError(f"vision_range must be >= 0, got {self.vision_range}")
        if self.target_fps < 1:
            raise ValueError(f"target_fps must be >= 1, got {self.target_fps}")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1 when provided, got {self.max_steps}")


@dataclass
class SimulationManagerConfig:
    number_of_environments: int = 500
    number_of_curricula: int = 10
    min_episodes_per_curriculum: int = 1

    def __post_init__(self) -> None:
        if self.number_of_environments < 1:
            raise ValueError(
                f"number_of_environments must be >= 1, got {self.number_of_environments}"
            )
        if self.number_of_curricula < 1:
            raise ValueError(f"number_of_curricula must be >= 1, got {self.number_of_curricula}")
        if self.min_episodes_per_curriculum < 1:
            raise ValueError(
                f"min_episodes_per_curriculum must be >= 1, got {self.min_episodes_per_curriculum}"
            )


@dataclass
class ModelArgs:
    num_actions: int = 11

    def __post_init__(self) -> None:
        if self.num_actions < 1:
            raise ValueError(f"num_actions must be >= 1, got {self.num_actions}")


@dataclass
class ModelConfig:
    """Legacy PPO hyperparameters kept for backward-compatible config parsing."""

    n_steps: int = 4096
    batch_size: int = 512
    learning_rate: float = 6e-4
    gamma: float = 0.99

    def to_dict(self) -> dict:
        """Convert to dict for use as default PPO backend hyperparameters."""
        return {
            "n_steps": self.n_steps,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
        }


def default_algorithm_hyperparameters(
    algorithm: AlgorithmName | str = AlgorithmName.PPO,
) -> dict[str, int | float | bool | str]:
    """Return baseline hyperparameters for the selected algorithm."""

    return deepcopy(ALGORITHMS.get(str(AlgorithmName.from_value(algorithm).value)).defaults)


@dataclass
class AlgorithmConfig:
    """Backend and algorithm selection for the training stack."""

    backend: RLBackend | RegisteredName = RLBackend.SB3
    algorithm: AlgorithmName | RegisteredName = AlgorithmName.PPO
    policy_name: str = "MultiInputPolicy"
    verbose: int = 1
    tensorboard_run_name: str | None = None
    hyperparameters: dict[str, int | float | bool | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.backend = RLBackend.from_value(self.backend)
        self.algorithm = AlgorithmName.from_value(self.algorithm)
        defaults = default_algorithm_hyperparameters(self.algorithm)
        raw_hyperparameters = self.hyperparameters or {}
        self.hyperparameters = {**defaults, **dict(raw_hyperparameters)}
        if not self.policy_name:
            raise ValueError("policy_name must be a non-empty string")
        if self.verbose < 0:
            raise ValueError(f"verbose must be >= 0, got {self.verbose}")

    @classmethod
    def from_legacy_model_config(
        cls,
        model_config: ModelConfig | dict | None = None,
        *,
        policy_name: str = "MultiInputPolicy",
    ) -> AlgorithmConfig:
        if model_config is None:
            model_config = ModelConfig()
        if isinstance(model_config, dict):
            model_config = ModelConfig(**model_config)
        return cls(
            backend=RLBackend.SB3,
            algorithm=AlgorithmName.PPO,
            policy_name=policy_name,
            hyperparameters=model_config.to_dict(),
        )


@dataclass
class EvaluationConfig:
    eval_freq: int = 10_000
    n_eval_episodes: int = 10
    deterministic: bool = True
    render: bool = False
    final_eval_episodes: int = 50

    def __post_init__(self) -> None:
        if self.final_eval_episodes < 1:
            raise ValueError("final_eval_episodes must be positive")
        if self.eval_freq < 1:
            raise ValueError(f"eval_freq must be >= 1, got {self.eval_freq}")
        if self.n_eval_episodes < 1:
            raise ValueError(f"n_eval_episodes must be >= 1, got {self.n_eval_episodes}")


@dataclass
class ReplayConfig:
    buffer_size: int = 100_000
    learning_starts: int = 1_000
    train_freq: int = 1

    def __post_init__(self) -> None:
        if self.buffer_size < 1:
            raise ValueError(f"buffer_size must be >= 1, got {self.buffer_size}")
        if self.learning_starts < 0:
            raise ValueError(f"learning_starts must be >= 0, got {self.learning_starts}")
        if self.train_freq < 1:
            raise ValueError(f"train_freq must be >= 1, got {self.train_freq}")


@dataclass
class SequenceConfig:
    sequence_length: int = 16
    batch_size: int = 32

    def __post_init__(self) -> None:
        if self.sequence_length < 1:
            raise ValueError(f"sequence_length must be >= 1, got {self.sequence_length}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")


@dataclass
class WorldModelConfig:
    enabled: bool = False
    latent_dim: int = 128
    imagination_horizon: int = 15

    def __post_init__(self) -> None:
        if self.latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {self.latent_dim}")
        if self.imagination_horizon < 1:
            raise ValueError(f"imagination_horizon must be >= 1, got {self.imagination_horizon}")


@dataclass
class CurriculumConfig:
    min_episodes_per_curriculum: int = 20
    performance_threshold: float = 0.8
    success_rate_threshold: float = 0.8
    window_size: int = 100

    def __post_init__(self) -> None:
        if self.window_size < 1 or not 0 <= self.success_rate_threshold <= 1:
            raise ValueError("Invalid curriculum window or success threshold")
        if self.min_episodes_per_curriculum < 1:
            raise ValueError("min_episodes_per_curriculum must be positive")
        if (
            not math.isfinite(self.performance_threshold)
            or self.performance_threshold < 0
            or self.performance_threshold > 1
        ):
            raise ValueError(
                f"performance_threshold must be in [0, 1], got {self.performance_threshold}"
            )


@dataclass
class AgentConfig:
    resource_max: int = 5
    action_energy_cost: int = 3
    scout_vision_multiplier: int = 2

    def __post_init__(self) -> None:
        if self.resource_max < 1:
            raise ValueError(f"resource_max must be >= 1, got {self.resource_max}")
        if self.action_energy_cost < 0:
            raise ValueError(f"action_energy_cost must be >= 0, got {self.action_energy_cost}")
        if self.scout_vision_multiplier < 1:
            raise ValueError(
                f"scout_vision_multiplier must be >= 1, got {self.scout_vision_multiplier}"
            )


@dataclass
class RewardConfig:
    """Stationary transition reward weights; task state belongs to EpisodeState."""

    new_outpost_reward: float = 1.0
    completion_reward: float = 10.0
    penalty_per_step: float = -0.01
    shaping_weight: float = 1.0

    def __post_init__(self):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Reward weights must be finite")
        if (
            self.penalty_per_step > 0
            or min(self.new_outpost_reward, self.completion_reward, self.shaping_weight) < 0
        ):
            raise ValueError("Reward bonuses must be nonnegative and energy penalty nonpositive")


@dataclass
class EpisodeConfig:
    max_episode_steps: int = 2048 * 8
    max_steps_without_progress: int = 2048 * 4
    max_game_worlds_trained_in: int = 100

    def __post_init__(self) -> None:
        if self.max_episode_steps < 1:
            raise ValueError(f"max_episode_steps must be >= 1, got {self.max_episode_steps}")
        if self.max_steps_without_progress < 1:
            raise ValueError(
                f"max_steps_without_progress must be >= 1, got {self.max_steps_without_progress}"
            )


@dataclass
class ComponentConfig:
    kind: str
    options: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.kind or not isinstance(self.options, dict):
            raise ValueError("Component requires a nonempty kind and mapping options")


@dataclass
class KnowledgeGraphConfig:
    representation: str = "layered_grid"
    projection: str = "full"
    distance: int = 2

    def __post_init__(self):
        if not self.representation:
            raise ValueError("Graph representation must be nonempty")
        if self.projection not in {"full", "k_hop"}:
            raise ValueError("Graph projection must be full or k_hop")
        if not isinstance(self.distance, int) or self.distance < 0:
            raise ValueError("Projection distance must be a nonnegative integer")


@dataclass
class AgentModelConfig:
    # VisionProcessor defaults
    vision_num_conv_layers: int = 2
    vision_conv_channels: list[int] = field(default_factory=lambda: [32, 32])
    vision_fc_dims: list[int] = field(default_factory=lambda: [64])

    # GraphProcessor defaults
    graph_num_gat_layers: int = 2
    graph_gat_heads: list[int] = field(default_factory=lambda: [2, 2])
    graph_fc_dims: list[int] = field(default_factory=lambda: [64])
    gat_hidden_dim: int = 32

    # Shared
    features_dim: int = 128
    dropout: float = 0.0
    fusion_dims: list[int] = field(default_factory=lambda: [128])
    parameter_budget: int | None = 250_000
    use_path_queries: bool = False

    # Ablation flags
    disable_vision: bool = False
    disable_graph: bool = False

    vision: ComponentConfig | None = None
    graph: ComponentConfig | None = None
    status: ComponentConfig | None = None
    queries: ComponentConfig | None = None
    fusion: ComponentConfig | None = None

    def __post_init__(self):
        for name in ("vision", "graph", "status", "queries", "fusion"):
            value = getattr(self, name)
            if isinstance(value, dict):
                setattr(self, name, ComponentConfig(**value))
        if self.parameter_budget is not None and self.parameter_budget < 1:
            raise ValueError("parameter_budget must be positive or None")
        if not self.fusion_dims or any(v < 1 for v in self.fusion_dims):
            raise ValueError("fusion_dims must contain positive widths")
        if not 1 <= self.vision_num_conv_layers <= len(self.vision_conv_channels):
            raise ValueError("vision_num_conv_layers must match available channels")
        if not 1 <= self.graph_num_gat_layers <= len(self.graph_gat_heads):
            raise ValueError("graph_num_gat_layers must match available heads")
        if not self.vision_fc_dims or not self.graph_fc_dims:
            raise ValueError("Vision and graph FC dimensions must not be empty")
        if any(
            dim < 1
            for dim in [
                *self.vision_conv_channels,
                *self.graph_gat_heads,
                *self.vision_fc_dims,
                *self.graph_fc_dims,
                self.features_dim,
                self.gat_hidden_dim,
            ]
        ):
            raise ValueError("Model dimensions must be positive")
        if self.dropout != 0:
            raise ValueError("dropout must be zero for deterministic rollout/update policies")

    def to_vision_params(self) -> dict:
        return {
            "num_conv_layers": self.vision_num_conv_layers,
            "conv_channels": self.vision_conv_channels,
            "fc_dims": self.vision_fc_dims,
        }

    def to_graph_params(self) -> dict:
        return {
            "num_gat_layers": self.graph_num_gat_layers,
            "gat_heads": self.graph_gat_heads,
            "fc_dims": self.graph_fc_dims,
        }


@dataclass
class FeatureEncodingConfig:
    strategy: str = "one_hot"
    schema_path: str | None = None
    embedding_path: str | None = None

    def __post_init__(self) -> None:
        self.strategy = self.strategy.lower()
        allowed_strategies = {"raw_int", "one_hot", "embedding_lookup"}
        if self.strategy not in allowed_strategies:
            raise ValueError(
                f"strategy must be one of {sorted(allowed_strategies)}, got {self.strategy!r}"
            )

        if self.strategy == "embedding_lookup":
            if not self.schema_path:
                raise ValueError("schema_path is required when strategy='embedding_lookup'")
            if not self.embedding_path:
                raise ValueError("embedding_path is required when strategy='embedding_lookup'")


@dataclass
class AblationConfig:
    disable_vision: bool = False
    disable_graph: bool = False
    disable_reward_components: list[RewardComponent] = field(default_factory=list)
    disable_curriculum: bool = False
    use_path_queries: bool = False

    def __post_init__(self) -> None:
        if self.disable_vision and self.disable_graph:
            raise ValueError("Cannot disable both vision and graph processors")
        # Normalize strings to enum values
        self.disable_reward_components = [
            RewardComponent(c) if isinstance(c, str) else c for c in self.disable_reward_components
        ]


@dataclass
class TrainingConfig:
    """Top-level config container aggregating all sub-configs."""

    game_manager: GameManagerConfig = field(default_factory=GameManagerConfig)
    simulation_manager: SimulationManagerConfig = field(default_factory=SimulationManagerConfig)
    model_args: ModelArgs = field(default_factory=ModelArgs)
    model_config: ModelConfig = field(default_factory=ModelConfig)
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    n_envs: int = 1
    agent_model: AgentModelConfig = field(default_factory=AgentModelConfig)
    feature_encoding: FeatureEncodingConfig = field(default_factory=FeatureEncodingConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)
    total_timesteps: int = 100_000
    kg_completeness: float = 0.5
    seeds: list[int] = field(default_factory=lambda: [42, 123, 456])
    observation_schema_version: int = field(default=OBSERVATION_SCHEMA_VERSION, init=False)
    knowledge_semantics: str = field(default=KNOWLEDGE_SEMANTICS, init=False)
    knowledge_graph: KnowledgeGraphConfig = field(default_factory=KnowledgeGraphConfig)

    def __post_init__(self) -> None:
        if isinstance(self.game_manager, dict):
            self.game_manager = GameManagerConfig(**self.game_manager)
        if isinstance(self.simulation_manager, dict):
            self.simulation_manager = SimulationManagerConfig(**self.simulation_manager)
        if isinstance(self.model_args, dict):
            self.model_args = ModelArgs(**self.model_args)
        if isinstance(self.model_config, dict):
            self.model_config = ModelConfig(**self.model_config)
        if isinstance(self.algorithm, dict):
            self.algorithm = AlgorithmConfig(**self.algorithm)
        if isinstance(self.evaluation, dict):
            self.evaluation = EvaluationConfig(**self.evaluation)
        if isinstance(self.curriculum, dict):
            self.curriculum = CurriculumConfig(**self.curriculum)
        if self.n_envs < 1:
            raise ValueError("n_envs must be positive")
        if isinstance(self.reward, dict):
            self.reward = RewardConfig(**self.reward)
        if isinstance(self.episode, dict):
            self.episode = EpisodeConfig(**self.episode)
        if isinstance(self.knowledge_graph, dict):
            self.knowledge_graph = KnowledgeGraphConfig(**self.knowledge_graph)
        if isinstance(self.agent_model, dict):
            self.agent_model = AgentModelConfig(**self.agent_model)
        if isinstance(self.feature_encoding, dict):
            self.feature_encoding = FeatureEncodingConfig(**self.feature_encoding)
        if isinstance(self.ablation, dict):
            self.ablation = AblationConfig(**self.ablation)

        if self.total_timesteps < 1:
            raise ValueError("total_timesteps must be positive")
        if not self.seeds:
            raise ValueError("Training requires at least one seed")
        if any(
            not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 or seed > 2**32 - 1
            for seed in self.seeds
        ) or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique integers in [0, 2**32-1]")
        if self.model_args.num_actions != 11:
            raise ValueError("Training uses exactly the 11 actions in ActionType")
        self.kg_completeness = validate_completeness(self.kg_completeness)
        self._synchronise_algorithm_config()

    def _synchronise_algorithm_config(self) -> None:
        default_model_config = ModelConfig().to_dict()
        default_algorithm = AlgorithmConfig()
        current_model_config = self.model_config.to_dict()

        if self.algorithm == default_algorithm and current_model_config != default_model_config:
            self.algorithm = AlgorithmConfig.from_legacy_model_config(self.model_config)
            return

        if (
            self.algorithm.backend == RLBackend.SB3
            and self.algorithm.algorithm == AlgorithmName.PPO
        ):
            merged_hyperparameters = {**default_model_config, **self.algorithm.hyperparameters}
            self.model_config = ModelConfig(
                **{k: merged_hyperparameters[k] for k in default_model_config}
            )
            self.algorithm.hyperparameters = merged_hyperparameters

    @staticmethod
    def from_dict(d: dict) -> TrainingConfig:
        """Construct from the legacy nested-dict format for backwards compatibility."""
        if (
            d.get("observation_schema_version", OBSERVATION_SCHEMA_VERSION)
            != OBSERVATION_SCHEMA_VERSION
        ):
            raise ValueError("Observation schema v4 required; fresh training is required")
        obsolete = {
            "replay",
            "sequence",
            "world_model",
            "replay_config",
            "sequence_config",
            "world_model_config",
        }.intersection(d)
        if obsolete:
            raise ValueError(
                f"Unsupported experimental training settings: {sorted(obsolete)}. "
                "Remove these keys; configure DQN replay through algorithm.hyperparameters. "
                "Trajectory utilities remain standalone and experimental."
            )
        game_manager_data = d.get("game_manager", d.get("game_manager_args", {}))
        simulation_manager_data = d.get(
            "simulation_manager",
            d.get("simulation_manager_args", {}),
        )
        model_args_data = d.get("model_args", {})
        model_config_data = d.get("model_config", {})
        algorithm_data = d.get("algorithm", d.get("algorithm_config"))
        evaluation_data = d.get("evaluation", d.get("evaluation_config", {}))
        curriculum_data = d.get("curriculum", d.get("curriculum_config", {}))
        episode_data = d.get("episode", d.get("episode_config", {}))
        agent_model_data = d.get("agent_model", d.get("agent_model_config", {}))
        feature_encoding_data = d.get("feature_encoding", d.get("feature_encoding_config", {}))
        ablation_data = d.get("ablation", d.get("ablation_config", {}))

        model_config = ModelConfig(**model_config_data)
        algorithm = (
            AlgorithmConfig(**algorithm_data)
            if algorithm_data is not None
            else AlgorithmConfig.from_legacy_model_config(model_config)
        )

        return TrainingConfig(
            game_manager=GameManagerConfig(**game_manager_data),
            simulation_manager=SimulationManagerConfig(**simulation_manager_data),
            model_args=ModelArgs(**model_args_data),
            model_config=model_config,
            algorithm=algorithm,
            evaluation=EvaluationConfig(**evaluation_data),
            curriculum=CurriculumConfig(**curriculum_data),
            episode=EpisodeConfig(**episode_data),
            reward=RewardConfig(**d.get("reward", {})),
            n_envs=d.get("n_envs", 1),
            agent_model=AgentModelConfig(**agent_model_data),
            knowledge_graph=KnowledgeGraphConfig(**d.get("knowledge_graph", {})),
            feature_encoding=FeatureEncodingConfig(**feature_encoding_data),
            ablation=AblationConfig(**ablation_data),
            total_timesteps=d.get("total_timesteps", 100_000),
            kg_completeness=d.get("kg_completeness", 0.5),
            seeds=d.get("seeds", [42, 123, 456]),
        )

    def to_dict(self) -> dict:
        """Serialize to a plain dict for JSON output."""
        return asdict(self)


def resolve_training_config(config: TrainingConfig | dict) -> TrainingConfig:
    """Resolve legacy ablations on an isolated copy; size models once the space is known."""
    resolved = (
        deepcopy(config) if isinstance(config, TrainingConfig) else TrainingConfig.from_dict(config)
    )
    resolved.agent_model.disable_vision = resolved.ablation.disable_vision
    resolved.agent_model.disable_graph = resolved.ablation.disable_graph
    resolved.agent_model.use_path_queries = resolved.ablation.use_path_queries
    return resolved
