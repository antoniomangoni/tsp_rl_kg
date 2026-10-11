# Knowledge Graph-Enhanced Reinforcement Learning for NPC Decision Making

A research engineering project combining knowledge graphs with reinforcement learning for NPC
decision-making in a custom game environment. The agent navigates a procedurally generated world
modelled as a Travelling Salesman Problem (TSP), using a hybrid CNN-GAT policy that fuses visual
observations with a dynamic knowledge graph built from discovered terrain and entity data. Training
is handled by a composable backend layer (SB3 PPO, DQN, and A2C) and an ablation study CLI for
systematic experiments across different KG completeness configurations.

## Key Features

- Custom game environment with procedurally generated terrain
- Dynamic Knowledge Graph integration
- Hybrid CNN-GAT model for processing visual and graph-based inputs
- Composable RL backend layer with SB3 PPO, DQN, and A2C support
- Configurable layered/tile graph representations and independent model branches (CNN, GAT, GINE)
- Ablation study across different KG completeness levels

## System Overview

```mermaid
flowchart TD
    CLI["main.py Typer CLI\nplay / train / simulate"]

    subgraph GameWorldPkg["game_world"]
      GM["game_manager.GameManager\n(single game world)"]
    end

    subgraph TrainPkg["rl + rl.training"]
      ENV["custom_env.CustomEnv\n(Gym training context)"]
      SIM["simulation_manager.SimulationManager\n(curriculum / game-world pool)"]
      TR["training.Trainer"]
      MT["training.ModelTrainer"]
      BE["training.backends (TrainingBackend)"]
      EV["training.EpisodeEvaluator"]
      ENV --> SIM
      TR --> ENV
      TR --> MT --> BE --> EV
    end

    subgraph KGObsPkg["knowledge graph"]
      KG["knowledge.KnowledgeGraph"]
      CON["graph.constitution"]
      FE["graph.feature_encoder"]
      PROJ["graph.projection"]
      OE["observation.encoder\n(PaddedPyGObservationEncoder)"]
      KG --> CON --> FE --> OE
      KG --> PROJ --> OE
    end

    subgraph ModelPkg["rl.encoders (HybridEncoder) via agent_model.AgentModel"]
      CNN["VisionEncoder\n(CNN)"]
      GAT["GraphEncoder\n(GAT)"]
      FUSION["fusion FC"]
      CNN --> FUSION
      GAT --> FUSION
    end

    CLI -->|play| GM
    CLI -->|simulate| SIM
    CLI -->|train| TR

    SIM -->|"spawns"| GM
    GM -->|"game state"| KG
    ENV -->|"vision window"| OE
    OE -->|"vision obs"| CNN
    OE -->|"graph obs"| GAT
    FUSION -->|"action"| ENV
```

## Project Structure

### `src/tsp_rl_kg` (top level)
Root package containing the CLI entrypoint and shared config contracts: `main.py` (Typer CLI with
`play`, `train`, `simulate` commands), `config.py` (typed dataclasses and enums), and
`renderer.py` (optional Pygame renderer).

### `src/tsp_rl_kg/game_world`
Core simulation domain: environment step/reset coordination, agent state, game entity structures,
procedural terrain generation, and episode lifecycle management.

### `src/tsp_rl_kg/knowledge`
Knowledge graph construction (`knowledge_graph.py`) and index mapping utilities
(`graph_idx_manager.py`).

### `src/tsp_rl_kg/graph`
Graph feature processing: schema/constitution definitions, feature encoding (RawInt / OneHot /
EmbeddingLookup), and projection/transformation of graph outputs.

### `src/tsp_rl_kg/observation`
Observation encoding boundary between the game environment and the RL policy (`encoder.py`).

### `src/tsp_rl_kg/rl`
RL-facing wrappers and model components: Gymnasium-compatible environment, CNN-GAT policy
architecture, reward shaping, and simulation coordination.

### `src/tsp_rl_kg/rl/training`
Training orchestration, ablation studies, evaluation, and backend adapters. Entry point for
ablation runs: `run.py` (`tsp-study`, legacy `tsp-rl-kg-study`). Backend protocol defined in `backends/base.py`;
Stable-Baselines3 implementation in `backends/sb3.py`.

### `src/tsp_rl_kg/utils`
Shared helpers: JSON/TOML config loading, generic utilities, and logging setup.

## Running the Project

Use Python 3.14 or newer and `uv`. From the repository root, install the locked
runtime and development dependencies, then inspect the command help:

```bash
uv sync --locked
uv run tsp --help
uv run tsp train --help
uv run tsp-study --help
```

Run the examples below from the repository root so the relative config and output
paths resolve as shown. Interactive play requires a graphical display.

Installed console scripts (from `pyproject.toml`):

- `tsp = tsp_rl_kg.main:main`
- `tsp-study = tsp_rl_kg.rl.training.run:main`
- `tsp-rl-kg = tsp_rl_kg.main:main`
- `tsp-rl-kg-study = tsp_rl_kg.rl.training.run:main`

Short aliases are preferred below; the legacy long names remain available.

### Non-RL / world commands (`tsp`)

```bash
uv run tsp
uv run tsp play --random-actions
uv run tsp simulate --headless
```

`play` opens a keyboard-controlled session by default. Controls: `WASD` move, `Q` scout,
`E` build path, `R` place rock, and `IJKL` collect from adjacent tiles. Use
`--random-actions` for autoplay. A bounded headless session is:

```bash
uv run tsp play --random-actions --headless --max-steps 20
```

The HUD shows wood/stone capacity, target route energy, and current route energy.
`Target route` is the generated world's reference route, not the player's best run.
Play writes telemetry under `results/play_<timestamp>/`; visible sessions also save
frames. `simulate` exports `game_world.npy`, `terrain_dict.json`, and
`entity_dict.json` in the current directory, replacing those files on subsequent runs.

### RL training via main CLI (`tsp`)

```bash
uv run tsp train --algorithm PPO
uv run tsp train --algorithm DQN
uv run tsp train --algorithm A2C
uv run tsp train --config configs/train.json
uv run tsp train --config configs/train_namespaced.json
```

The JSON examples are eight-timestep smoke runs. `tsp train` uses only the first
configured seed; use `tsp-study` to run every seed. Add `--benchmark` for a vision-only
run and a `results/benchmark_<timestamp>.json` summary.

### Ablation study CLI (`tsp-study`)

```bash
uv run tsp-study --config configs/ablation.toml
```

The bounded example runs four experiments with one seed each: PPO, vision-only,
DQN, and raw-integer graph features. It checks the pipeline, not learning quality.
`configs/ablation_full.toml` is the longer research sweep: five experiments, two
seeds, and 150,000 requested timesteps per seed. Running `tsp-study` without a
config also starts a large study (3,000 worlds, three seeds, 100,000 timesteps per
run); use the bounded example for setup checks.

See [training outputs and tracking](src/tsp_rl_kg/rl/training/README.md#outputs-and-tracking)
for saved models, metrics, and failure diagnostics.

## Component composition

RL algorithms, knowledge-graph representations, and model branches are independently selectable.
Run `uv run tsp-study --config configs/composable.toml` for a bounded example using A2C,
merged tile graphs, and GINE. See [component configuration and extension contracts](docs/composability.md)
for options, factory registration, constructor injection, and checkpoint compatibility.

## Observation and experiment reliability

`kg_completeness` is the fraction of tiles initially known to the knowledge graph.
Priors use a seeded world-specific permutation, so smaller fractions are subsets of larger
ones. Local sensing updates remembered terrain and entities. Completeness never expands
visual discovery; full completeness is initial knowledge, not permanent omniscience.
Every episode restores the pristine world. Headless and displayed training use the same
semantic RGB policy image; sprites and HUD are only for human display.

Observation schema 4 includes explicit node/edge counts and uses compact graph batches.
Saved configurations record `knowledge_semantics="initial_prior_v1"`. Older checkpoints
require fresh training; historical artifacts remain available as legacy results.

Evaluation uses a reproducible held-out world pool. Studies retain per-seed diagnostics,
write partial results and return nonzero if any seed fails. Check `study_summary.json`
and each experiment's results for attempted/succeeded/failed counts and incomplete
aggregates. Run directories have unique identifiers; training creates no play recordings.

Standalone trajectory, sequence and model-update utilities are experimental and are not
connected to active training. Obsolete `replay`, `sequence`, and `world_model` configuration
sections are rejected. Configure DQN replay through `algorithm.hyperparameters`.

The bounded example is `uv run tsp-study --config configs/ablation.toml`.
For local CPU checks (no external tracking service required):

```bash
MPLBACKEND=Agg SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 uv run pytest tests/ -v
uv run ruff check .
uv run black --check .
uv run isort --check-only .
```

See the [reliability roadmap](docs/plans/repository-reliability-roadmap.md) and
[graph semantics contract](docs/specs/g21-graph-semantics.md).

## Configuration files and precedence

Both CLIs accept JSON or TOML. The loader checks mapping sections in the order
below. It uses the first matching mapping; if it is empty or none matches, it
falls back to the root object.

| Command | Mapping lookup order |
| --- | --- |
| `tsp train` | `main.train`, `train`, `training`, `base_config` |
| `tsp play` | `main.play`, `play`, `base_config` |
| `tsp simulate` | `main.simulate`, `simulate`, `base_config` |
| `tsp-study` | `ablation`, `study`, `run` |

Training settings merge into command defaults; explicit CLI options override the
loaded settings. A study looks for `base_config`, `training`, then `training_config`
inside the selected study mapping, with the same root fallback behavior. Study
and main-CLI defaults differ, so use the supplied examples as starting points.

For study experiments, use `algorithm`, `ablation`, and `kg_completeness` for those
settings, and `config_overrides` for other nested training changes. Switching
algorithms resets inherited algorithm-specific hyperparameters before merging
the new options. DQN replay options belong in `algorithm.hyperparameters`.

The configuration dataclasses and validation live in
[`config.py`](src/tsp_rl_kg/config.py); runnable examples are in
[`configs/`](configs/).

## Architecture Diagrams

Detailed architecture diagrams are maintained in `docs/mermaid_diagrams/` and aligned with the current code:

- [`training_backend_protocols.md`](docs/mermaid_diagrams/training_backend_protocols.md): backend contracts in `rl/training/backends/base.py`.
- [`training_sb3_backend.md`](docs/mermaid_diagrams/training_sb3_backend.md): SB3 backend internals (`rl/training/backends/sb3.py`).
- [`training_orchestration.md`](docs/mermaid_diagrams/training_orchestration.md): interaction across `trainer.py`, `environment_manager.py`, `curriculum.py`, `evaluation.py`, and `trajectory_store.py`.
- [`kg_observation_flow.md`](docs/mermaid_diagrams/kg_observation_flow.md): knowledge-graph constitution/projection/encoding and observation assembly.

## Docs Index

- Root documentation:
  - [`README.md`](README.md)
- Module READMEs:
  - [`src/tsp_rl_kg/README.md`](src/tsp_rl_kg/README.md) - top-level package overview.
  - [`src/tsp_rl_kg/game_world/README.md`](src/tsp_rl_kg/game_world/README.md)
  - [`src/tsp_rl_kg/knowledge/README.md`](src/tsp_rl_kg/knowledge/README.md)
  - [`src/tsp_rl_kg/graph/README.md`](src/tsp_rl_kg/graph/README.md)
  - [`src/tsp_rl_kg/observation/README.md`](src/tsp_rl_kg/observation/README.md)
  - [`src/tsp_rl_kg/rl/README.md`](src/tsp_rl_kg/rl/README.md)
  - [`src/tsp_rl_kg/rl/training/README.md`](src/tsp_rl_kg/rl/training/README.md)
  - [`src/tsp_rl_kg/rl/training/backends/README.md`](src/tsp_rl_kg/rl/training/backends/README.md)
  - [`src/tsp_rl_kg/utils/README.md`](src/tsp_rl_kg/utils/README.md)
- Mermaid diagrams:
  - [`docs/mermaid_diagrams/training_backend_protocols.md`](docs/mermaid_diagrams/training_backend_protocols.md)
  - [`docs/mermaid_diagrams/training_sb3_backend.md`](docs/mermaid_diagrams/training_sb3_backend.md)
  - [`docs/mermaid_diagrams/training_orchestration.md`](docs/mermaid_diagrams/training_orchestration.md)
  - [`docs/mermaid_diagrams/kg_observation_flow.md`](docs/mermaid_diagrams/kg_observation_flow.md)

## Background

This project originated as a master's thesis at the University of Gothenburg (2024), supervised by [Kivanc Tatar](https://www.chalmers.se/en/persons/tatar/), investigating
neuro-symbolic approaches to NPC decision-making by combining knowledge graphs with reinforcement
learning. Since submission it has continued to evolve as a standalone research engineering
project.

[Read the full thesis (PDF)](https://gupea.ub.gu.se/bitstream/handle/2077/86450/CSE%2024-36%20AM.pdf?sequence=1&isAllowed=y)

## Contributing

All changes to `main` must go through a pull request. Direct pushes to `main` are not allowed, including for the maintainer.

Before opening a pull request, bootstrap the repository and run the same checks that CI enforces:

```bash
uv sync --locked
uv run pre-commit install
uv run pre-commit run --all-files --show-diff-on-failure
MPLBACKEND=Agg SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" uv run pytest tests/ -v -m "not integration"
MPLBACKEND=Agg SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" uv run pytest tests/ -v -m integration
```

Create a topic branch from `main` for each change using one of these prefixes: `codex/`, `feature/`, `fix/`, `chore/`, `docs/`, `refactor/`, or `test/`.

Maintainer-authored pull requests may merge once all required checks pass. Pull requests authored by anyone else require an approving review from `@antoniomangoni` before merge.

## Contact

Antonio Mangoni: antoniomangoni@gmail.com

### Gated closed-tour research protocol

Fresh training uses observation schema 4: compact tile vision, task status, a directional
remembered graph, and optional symbolic path queries. Episodes start at an outpost and
terminate only after visiting every other outpost and returning. Older checkpoints require
retraining. Reward-normalization files must accompany model checkpoints.

The research driver freezes terrain-disjoint manifests and records failed attempts. Run
these stages in order, using the same output directory:

```sh
uv run python -m tsp_rl_kg.rl.training.research smoke --output results/research
uv run python -m tsp_rl_kg.rl.training.research pilot --output results/research
uv run python -m tsp_rl_kg.rl.training.research graph --output results/research
uv run python -m tsp_rl_kg.rl.training.research study --output results/research
```

The CPU smoke requires all three seeds to reach 80% success within 200k steps and 30
minutes per seed. Pilot budgets are gated at 1M, 3M and 10M steps; graph-only navigation
must pass before the 75-run study starts. Failed or stale gates block the study. Nightly
CI runs the smoke and retains evidence even on failure. `--n-envs 1` selects serial
execution for debugging; research defaults to eight workers. Passing software tests does
not imply any of these learning gates have passed.
