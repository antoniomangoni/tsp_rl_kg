"""Bounded CPU evidence for interchangeable components and checkpoint contracts."""

import json
import time
from copy import deepcopy
from pathlib import Path

import mlflow
import numpy as np
import pytest
import torch
from test_composability import tiny_model
from test_training_integration import small_config

from tsp_rl_kg.config import AgentModelConfig, KnowledgeGraphConfig, TrainingConfig
from tsp_rl_kg.rl.training.backends.base import TrainingBackend
from tsp_rl_kg.rl.training.trainer import Trainer

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def isolated_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    old_threads = torch.get_num_threads()
    old_uri = mlflow.get_tracking_uri()
    torch.set_num_threads(1)
    mlflow.set_tracking_uri(f'sqlite:///{tmp_path / "mlflow.db"}')
    yield
    if mlflow.active_run():
        mlflow.end_run()
    mlflow.set_tracking_uri(old_uri)
    torch.set_num_threads(old_threads)


def variant_config(algorithm="PPO", representation="layered_grid", graph="gat"):
    cfg = small_config()
    if algorithm == "A2C":
        cfg.algorithm = type(cfg.algorithm)(
            algorithm="A2C", verbose=0, hyperparameters=dict(n_steps=4)
        )
    elif algorithm == "DQN":
        cfg.algorithm = small_config("DQN").algorithm
    cfg.agent_model = tiny_model(graph)
    cfg.knowledge_graph = KnowledgeGraphConfig(representation=representation)
    cfg.evaluation.final_eval_episodes = 2
    return cfg


@pytest.mark.parametrize("algorithm", ["PPO", "DQN", "A2C"])
@pytest.mark.parametrize("representation", ["layered_grid", "tile_graph"])
@pytest.mark.parametrize("graph", ["gat", "gine"])
def test_component_matrix_updates_evaluates_and_reloads(tmp_path, algorithm, representation, graph):
    cfg = variant_config(algorithm, representation, graph)
    before_config = deepcopy(cfg.to_dict())
    trainer = Trainer(0.5, results_dir=str(tmp_path))
    trainer.setup(cfg, seed=42)
    backend = trainer.model_trainer.backend
    assert isinstance(backend, TrainingBackend)
    initial = {
        key: value.detach().clone() for key, value in backend.model.policy.state_dict().items()
    }
    try:
        backend.train(8, str(tmp_path / "run"))
        assert backend.progress.total_steps >= 8
        assert backend.model._n_updates > 0
        assert any(
            not torch.equal(initial[key], value)
            for key, value in backend.model.policy.state_dict().items()
        )
        assert (tmp_path / "run/best_model.schema.json").exists()
        result = trainer.model_trainer.evaluator.evaluate(backend, trainer.eval_env, 2)
        assert np.isfinite(result["mean_reward"])
        obs, _ = trainer.eval_env.reset(seed=42, options={"world_index": 0})
        expected = backend.predict(obs)[0]
        path = tmp_path / "model.zip"
        backend.save(str(path))
        metadata = json.loads(path.with_suffix(".schema.json").read_text())
        assert metadata["representation"]["representation"] == representation
        assert metadata["architecture"]["graph"]["kind"] == graph
        normalization = backend.env.ret_rms.mean.copy()
        backend.load(str(path))
        np.testing.assert_array_equal(backend.predict(obs)[0], expected)
        np.testing.assert_array_equal(backend.env.ret_rms.mean, normalization)
        backend.load(str(tmp_path / "run/best_model.zip"))
        backend.train(4, deadline=time.monotonic() + 60)
        assert cfg.to_dict() == before_config
    finally:
        trainer.close()


@pytest.mark.parametrize("algorithm", ["PPO", "A2C", "DQN"])
def test_two_worker_alternate_components(tmp_path, algorithm):
    cfg = variant_config(algorithm, "tile_graph", "gine")
    cfg.n_envs = 2
    trainer = Trainer(0.5, results_dir=str(tmp_path))
    trainer.setup(cfg, seed=42)
    try:
        backend = trainer.model_trainer.backend
        backend.train(16, str(tmp_path / "vector"))
        records = trainer.model_trainer.metrics.episode_records
        assert {r["worker"] for r in records} == {0, 1}
        assert all(r["episode_step"] > 0 for r in records)
        path = tmp_path / "vector/model.zip"
        backend.save(str(path))
        backend.load(str(path))
        assert backend.env.num_envs == 2
    finally:
        trainer.close()


def test_setup_can_repeat_without_changing_requested_config(tmp_path):
    cfg = variant_config()
    cfg.agent_model = AgentModelConfig()
    original = deepcopy(cfg.to_dict())
    trainer = Trainer(0.5, results_dir=str(tmp_path))
    try:
        trainer.setup(cfg, seed=42)
        resolved = deepcopy(trainer.config.to_dict())
        first = trainer.model_trainer.backend
        trainer.setup(cfg, seed=42)
        assert first._closed
        assert trainer.config.to_dict() == resolved
        assert cfg.to_dict() == original
        trainer.run("repeat")
        assert json.loads((tmp_path / "repeat/requested_config.json").read_text()) == original
        assert json.loads((tmp_path / "repeat/resolved_config.json").read_text()) == resolved
    finally:
        trainer.close()


@pytest.mark.parametrize(
    "mismatch",
    ["representation", "feature_layout", "architecture", "observation_space", "algorithm"],
)
def test_checkpoint_mismatch_is_specific_and_leaves_backend_usable(tmp_path, mismatch):
    trainer = Trainer(0.5, results_dir=str(tmp_path))
    trainer.setup(variant_config(), seed=42)
    try:
        backend = trainer.model_trainer.backend
        path = tmp_path / "model.zip"
        backend.save(str(path))
        metadata_path = path.with_suffix(".schema.json")
        metadata = json.loads(metadata_path.read_text())
        metadata[mismatch] = "incompatible"
        metadata_path.write_text(json.dumps(metadata))
        env, model = backend.env, backend.model
        with pytest.raises(ValueError, match=f"mismatch: {mismatch}"):
            backend.load(str(path))
        assert backend.env is env and backend.model is model
        obs, _ = trainer.env.reset()
        assert trainer.env.action_space.contains(int(backend.predict(obs)[0]))
    finally:
        trainer.close()


def test_legacy_sidecar_load_and_resave(tmp_path):
    cfg = variant_config()
    cfg.agent_model = AgentModelConfig()
    trainer = Trainer(0.5, results_dir=str(tmp_path))
    trainer.setup(cfg, seed=42)
    try:
        backend = trainer.model_trainer.backend
        obs, _ = trainer.eval_env.reset()
        expected = backend.predict(obs)[0]
        path = tmp_path / "legacy.zip"
        backend.save(str(path))
        path.with_suffix(".schema.json").write_text(json.dumps(dict(observation_schema_version=4)))
        backend.load(str(path))
        np.testing.assert_array_equal(backend.predict(obs)[0], expected)
        upgraded = tmp_path / "upgraded.zip"
        backend.save(str(upgraded))
        backend.load(str(upgraded))
        np.testing.assert_array_equal(backend.predict(obs)[0], expected)
    finally:
        trainer.close()


def test_deadline_expires_before_training(tmp_path):
    trainer = Trainer(0.5, results_dir=str(tmp_path))
    trainer.setup(variant_config(), seed=42)
    try:
        backend = trainer.model_trainer.backend
        with pytest.raises(TimeoutError, match="deadline"):
            backend.train(100, deadline=time.monotonic() - 1)
        assert backend.progress.total_steps == 0
    finally:
        trainer.close()


def test_sac_is_rejected_before_model_allocation(tmp_path):
    cfg = variant_config()
    cfg.algorithm = type(cfg.algorithm)(algorithm="SAC")
    trainer = Trainer(0.5, results_dir=str(tmp_path))
    with pytest.raises(ValueError, match="SAC does not support Discrete"):
        trainer.setup(cfg, seed=42)
    assert trainer._closed


def test_bounded_composability_example_runs_every_variant(tmp_path):
    from tsp_rl_kg.rl.training.run import main

    root = Path(__file__).resolve().parents[1]
    assert main(["--config", str(root / "configs/composable.toml")]) == 0
    (path,) = tmp_path.glob("results/*/ablation_study_results.json")
    results = json.loads(path.read_text())
    assert set(results) == {"a2c_layered", "ppo_tiles", "dqn_tiles_gine"}
    assert all(r["succeeded"] == r["attempted"] == 1 and r["failed"] == 0 for r in results.values())


def test_default_schema4_matches_pre_refactor_fixture(tmp_path):
    import hashlib

    root = Path(__file__).resolve().parent
    golden = json.loads((root / "fixtures/default_schema4.json").read_text())

    cfg = TrainingConfig.from_dict(golden["requested"])
    trainer = Trainer(0.5, results_dir=str(tmp_path))
    trainer.setup(cfg, seed=42)
    try:
        obs, _ = trainer.env.reset(seed=42, options={"world_index": 0})
        for name, expected in golden["observations"].items():
            assert hashlib.sha256(obs[name].tobytes()).hexdigest() == expected, name
        policy = trainer.model_trainer.backend.model.policy
        state = policy.state_dict()
        assert set(state) == set(golden["state"])
        for name, expected in golden["state"].items():
            assert list(state[name].shape) == expected["shape"]
            torch.testing.assert_close(
                state[name].flatten()[:8], torch.tensor(expected["sample"]), rtol=1e-6, atol=1e-7
            )
        policy.set_training_mode(False)
        tensor, _ = policy.obs_to_tensor(obs)
        torch.testing.assert_close(
            policy.extract_features(tensor), torch.tensor(golden["features"]), rtol=1e-5, atol=1e-6
        )
    finally:
        trainer.close()


def test_checkpoint_rejects_changed_feature_normalization_and_discount(tmp_path):
    from tsp_rl_kg.graph.feature_encoder import OneHotEncoder

    trainer = Trainer(0.5, results_dir=str(tmp_path))
    trainer.setup(variant_config(), seed=42)
    try:
        backend = trainer.model_trainer.backend
        path = tmp_path / "model.zip"
        backend.save(str(path))
        encoder = backend.raw_env.kg.feature_encoder
        backend.raw_env.kg.feature_encoder = OneHotEncoder(grid_size=100)
        with pytest.raises(ValueError, match="mismatch: feature_grid_size"):
            backend.load(str(path))
        backend.raw_env.kg.feature_encoder = encoder
        backend.algorithm_config.hyperparameters["gamma"] = 0.5
        with pytest.raises(ValueError, match="mismatch: discount"):
            backend.load(str(path))
    finally:
        trainer.close()
