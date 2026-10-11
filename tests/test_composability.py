"""Behavioral contracts for independent graphs, encoders, and construction factories."""

from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from tsp_rl_kg.composition import Registry
from tsp_rl_kg.config import (
    AgentModelConfig,
    AlgorithmConfig,
    ComponentConfig,
    GameManagerConfig,
    KnowledgeGraphConfig,
    ModelArgs,
    SimulationManagerConfig,
    TrainingConfig,
    resolve_training_config,
)
from tsp_rl_kg.graph.feature_encoder import OneHotEncoder, RawIntEncoder
from tsp_rl_kg.graph.projection import KHopProjection
from tsp_rl_kg.graph.representation import GRAPH_REPRESENTATIONS, GraphRepresentation
from tsp_rl_kg.knowledge.knowledge_graph import KnowledgeGraph
from tsp_rl_kg.observation.assembler import annotate_snapshot
from tsp_rl_kg.rl.algorithms import ALGORITHMS, AlgorithmSpec
from tsp_rl_kg.rl.custom_env import CustomEnv
from tsp_rl_kg.rl.encoders import MODEL_COMPONENTS, HybridEncoder, resolve_model_config
from tsp_rl_kg.rl.training.ablation_study import AblationStudy
from tsp_rl_kg.rl.training.model_trainer import ModelTrainer


@pytest.mark.parametrize("representation", ["layered_grid", "tile_graph"])
def test_representation_tracks_remembered_values_and_metadata(headless_environment, representation):
    env = headless_environment
    env.player.grid_x = env.player.grid_y = 0
    env.terrain_index_grid[:] = 1
    env.entity_index_grid[:] = 0
    env.entity_index_grid[0, 0] = 5
    kg = KnowledgeGraph(
        env,
        vision_range=0,
        completion=0,
        representation=representation,
        feature_encoder=OneHotEncoder(),
    )
    assert isinstance(kg.representation, GraphRepresentation)
    initial = kg.snapshot()
    assert initial.roles[initial.player_index] == "player"
    assert initial.outposts.sum() == 1
    np.testing.assert_array_equal(initial.coordinates[initial.player_index], [0, 0])
    old = initial.graph.x.clone()
    # Hidden edits cannot enter a snapshot or path query memory until observed.
    env.terrain_index_grid[2, 2] = 3
    env.entity_index_grid[2, 2] = 5
    torch.testing.assert_close(kg.snapshot().graph.x, old)
    kg.observe_tile(2, 2)
    assert kg.snapshot().outposts.sum() == 2
    assert kg.state.terrain[2, 2] == 3
    env.entity_index_grid[2, 2] = 0
    kg.remove_entity_node(2, 2)
    assert kg.snapshot().outposts.sum() == 1
    env.terrain_index_grid[2, 2] = 2
    kg.build_path_node(2, 2)
    assert kg.state.terrain[2, 2] == 2
    env.terrain_index_grid[2, 2] = 4
    kg.elevate_terrain_node(2, 2)
    assert kg.state.terrain[2, 2] == 4
    env.player.grid_x = env.player.grid_y = 2
    kg.move_player_node(2, 2)
    kg.sense()
    moved = kg.snapshot()
    np.testing.assert_array_equal(moved.coordinates[moved.player_index], [2, 2])
    assert moved.graph.num_nodes <= kg.capacity.max_nodes
    assert moved.graph.num_edges <= kg.capacity.max_edges
    # Signed geometry survives every layout and projection, including zero-hop.
    for distance in (0, 1, 2):
        snapshot = moved.project(KHopProjection(distance))
        assert snapshot.roles[snapshot.player_index] == "player"
        assert len(snapshot.coordinates) == snapshot.graph.num_nodes
        task = SimpleNamespace(visited={(0, 0)}, start=(0, 0))
        graph = annotate_snapshot(snapshot, kg.player_pos, env.width, task)
        source, dest = graph.edge_index.numpy()
        np.testing.assert_array_equal(
            graph.edge_attr[:, -2:].numpy(),
            snapshot.coordinates[dest] - snapshot.coordinates[source],
        )
        assert graph.x[snapshot.player_index, -3] == 1
        assert snapshot.graph.x.shape[1] == kg.capacity.node_features


@pytest.mark.parametrize("representation", ["layered_grid", "tile_graph"])
def test_reset_restores_world_and_graph(representation):
    env = CustomEnv(
        GameManagerConfig(num_tiles=5, screen_size=20, vision_range=0, headless=True),
        SimulationManagerConfig(number_of_environments=2),
        ModelArgs(),
        OneHotEncoder(),
        seed=42,
        kg_completeness=0.5,
        knowledge_graph_config=KnowledgeGraphConfig(representation=representation),
    )
    try:
        expected, _ = env.reset(seed=42, options={"world_index": 0})
        env.environment.terrain_index_grid[:] = 4
        env.kg.sense()
        actual, _ = env.reset(seed=42, options={"world_index": 0})
        assert env.observation_space.contains(actual)
        for key in expected:
            np.testing.assert_array_equal(expected[key], actual[key])
        graph = env.kg.snapshot().graph
        oversized = graph.clone()
        oversized.x = torch.zeros(env.max_nodes + 1, env.kg.capacity.node_features + 5)
        with pytest.raises(ValueError, match="capacity"):
            env.encoder.encode(oversized, env._get_vision())
    finally:
        env.close()


def test_tile_graph_has_merged_features_and_smaller_capacity(headless_environment):
    env = headless_environment
    kg = KnowledgeGraph(
        env, 0, completion=1, representation="tile_graph", feature_encoder=RawIntEncoder()
    )
    snapshot = kg.snapshot()
    assert snapshot.graph.num_nodes == env.width * env.height + 1
    assert snapshot.graph.num_node_features == 2
    for i in range(1, snapshot.graph.num_nodes):
        x, y = snapshot.coordinates[i]
        assert snapshot.graph.x[i].tolist() == [
            env.terrain_index_grid[x, y],
            env.entity_index_grid[x, y],
        ]


def tiny_model(graph="gat"):
    return AgentModelConfig(
        features_dim=8,
        parameter_budget=None,
        vision_num_conv_layers=1,
        vision_conv_channels=[4],
        vision_fc_dims=[12, 7],
        graph_num_gat_layers=1,
        graph_gat_heads=[1],
        gat_hidden_dim=4,
        graph_fc_dims=[13, 9],
        fusion_dims=[11],
        graph=ComponentConfig(
            graph,
            options=(dict(num_layers=1, hidden_dim=4, fc_dims=[13, 9]) if graph == "gine" else {}),
        ),
        status=ComponentConfig("mlp", dict(fc_dims=[5])),
        queries=ComponentConfig("mlp", dict(fc_dims=[6])),
        use_path_queries=True,
    )


@pytest.mark.parametrize("graph", ["gat", "gine"])
@pytest.mark.parametrize("disabled", [None, "vision", "graph"])
def test_branch_dimensions_gradients_and_padding(graph, disabled):
    from test_agent_model import _make_observation_space, _make_observations

    torch.manual_seed(42)
    cfg = tiny_model(graph)
    if disabled:
        setattr(cfg, "disable_" + disabled, True)
    encoder = HybridEncoder(_make_observation_space(), cfg.features_dim, cfg)
    obs = _make_observations()
    obs["status"] = torch.rand_like(obs["status"])
    obs["path_queries"] = torch.rand_like(obs["path_queries"])
    obs["num_nodes"][:] = 4
    obs["num_edges"][:] = 3
    obs["edge_index"][:, :, :3] %= 4
    single = {k: v[:1] for k, v in obs.items()}
    encoder.train()
    train = encoder(obs)
    encoder.eval()
    torch.testing.assert_close(train, encoder(obs), rtol=0, atol=0)
    torch.testing.assert_close(encoder(single), train[:1], rtol=1e-5, atol=1e-6)
    changed = {k: v.clone() for k, v in obs.items()}
    changed["node_features"][:, 4:] = float("nan")
    changed["edge_attr"][:, 3:] = float("nan")
    changed["edge_index"][:, :, 3:] = 999
    torch.testing.assert_close(encoder(changed), train, rtol=0, atol=0)
    train.square().sum().backward()
    active = [encoder.status_processor, encoder.fc]
    if disabled != "vision":
        assert encoder.vision_processor.output_dim == 7
        active.append(encoder.vision_processor)
    if disabled != "graph":
        assert encoder.graph_processor.output_dim == 9
        active.extend([encoder.graph_processor, encoder.query_processor])
    for module in active:
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
            for p in module.parameters()
        )
    assert train.shape == (2, 8)


def test_component_registration_and_constructor_injection():
    from test_agent_model import _make_observation_space, _make_observations

    def alternate_status(context):
        module = nn.Sequential(nn.Linear(context.observation_space["status"].shape[0], 3))
        module.output_dim = 3
        return module

    registry = MODEL_COMPONENTS["status"]
    registry.register("test_status", alternate_status)
    try:
        cfg = tiny_model()
        cfg.status = ComponentConfig("test_status")
        registered = HybridEncoder(_make_observation_space(), 8, cfg)
        assert registered.status_processor.output_dim == 3
        cfg.status = None
        injected = HybridEncoder(
            _make_observation_space(), 8, cfg, component_factories={"status": alternate_status}
        )
        assert injected(_make_observations()).shape == (2, 8)
    finally:
        registry._entries.pop("test_status")


def test_resolution_is_immutable_and_budget_preserves_rng():
    from test_agent_model import _make_observation_space

    requested = TrainingConfig()
    requested.ablation.disable_graph = True
    original = deepcopy(requested.to_dict())
    resolved = resolve_training_config(requested)
    assert resolved.agent_model.disable_graph
    assert requested.to_dict() == original
    model_original = deepcopy(asdict(resolved.agent_model))
    rng = torch.get_rng_state().clone()
    model = resolve_model_config(_make_observation_space(), resolved.agent_model)
    assert asdict(resolved.agent_model) == model_original
    torch.testing.assert_close(torch.get_rng_state(), rng)
    assert model.fusion_dims != resolved.agent_model.fusion_dims
    encoder = HybridEncoder(_make_observation_space(), model.features_dim, model)
    assert sum(p.numel() for p in encoder.parameters()) == pytest.approx(
        model.parameter_budget, rel=0.01
    )
    explicit = tiny_model()
    assert asdict(resolve_model_config(_make_observation_space(), explicit)) == asdict(explicit)


def test_study_component_overrides_round_trip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    study = AblationStudy(TrainingConfig(), kg_completeness_values=[0.5])
    cfg, _, _ = study._build_experiment_config(
        dict(
            config_overrides=dict(
                knowledge_graph=dict(representation="tile_graph", projection="k_hop", distance=1),
                agent_model=dict(graph=dict(kind="gine", options=dict(num_layers=1))),
            )
        )
    )
    assert cfg.knowledge_graph.representation == "tile_graph"
    assert cfg.agent_model.graph.kind == "gine"
    assert TrainingConfig.from_dict(cfg.to_dict()).to_dict() == cfg.to_dict()


def test_algorithm_registration_does_not_require_enum_changes():
    spec = AlgorithmSpec(
        "TEST_ALGORITHM",
        dict(gamma=0.99, n_steps=2),
        {},
        ("Discrete",),
        "rollout",
        "stable_baselines3:A2C",
    )
    ALGORITHMS.register(spec.name, spec)
    try:
        cfg = AlgorithmConfig(algorithm="test_algorithm")
        assert cfg.algorithm.value == "TEST_ALGORITHM"
        assert cfg.hyperparameters == spec.defaults
    finally:
        ALGORITHMS._entries.pop(spec.name)


def test_backend_factory_receives_raw_environments_and_worker_factories():
    from test_training_backends import DummyDictEnv

    received = {}

    class Backend:
        name = "test_backend"
        artifact_suffix = ".bin"

        def build(self):
            pass

    def factory(**kwargs):
        received.update(kwargs)
        return Backend()

    env = DummyDictEnv()
    workers = [DummyDictEnv, DummyDictEnv]
    trainer = ModelTrainer(
        env, DummyDictEnv(), "cpu", backend_factory=factory, worker_factories=workers
    )
    trainer.create_model(AlgorithmConfig(), tiny_model())
    assert received["env"] is env
    assert received["worker_factories"] is workers
    assert trainer.get_model_artifact_name("run").endswith(".bin")


def test_unknown_components_and_options_fail_early():
    from test_agent_model import _make_observation_space

    cfg = tiny_model()
    cfg.graph = ComponentConfig("typo")
    with pytest.raises(ValueError, match="Unknown graph component"):
        HybridEncoder(_make_observation_space(), 8, cfg)
    cfg.graph = ComponentConfig("gat", dict(typo=10))
    with pytest.raises(ValueError, match="Invalid options"):
        HybridEncoder(_make_observation_space(), 8, cfg)
    cfg.status = ComponentConfig("mlp", dict(fc_dims=[0]))
    cfg.graph = None
    with pytest.raises(ValueError, match="positive"):
        HybridEncoder(_make_observation_space(), 8, cfg)
    registry = Registry("test")
    registry.register("name", 1)
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register("name", 2)
    with pytest.raises(ValueError, match="Unknown"):
        GRAPH_REPRESENTATIONS.get("typo")
