# Composing training experiments

Training selects three independent layers: the RL algorithm, the remembered-world graph
representation, and the feature-extractor components. Existing configurations retain PPO,
the layered grid, CNN vision, GAT graph encoding, and concatenation with an MLP fusion.
No additional dependencies are required.

Run the bounded three-experiment example from the repository root:

```sh
uv run tsp-study --config configs/composable.toml
```

It exercises A2C, a merged tile graph, and DQN with GINE. Each experiment requests eight
training timesteps; this validates execution, updates, evaluation, and artifact production.
It does not measure learning quality.

## Selecting components

Both training entrypoints accept JSON or TOML. Study experiments can set any of these fields
through their existing `config_overrides` mappings. Algorithm changes use the study's
`algorithm` section, which resets inherited algorithm-specific hyperparameters.

```toml
[training.algorithm]
backend = "sb3"
algorithm = "A2C"

[training.algorithm.hyperparameters]
n_steps = 8
learning_rate = 0.0007

[training.knowledge_graph]
representation = "tile_graph"
projection = "full"

[training.agent_model.graph]
kind = "gine"

[training.agent_model.graph.options]
num_layers = 2
hidden_dim = 32
fc_dims = [64]

[training.agent_model.status]
kind = "mlp"

[training.agent_model.status.options]
fc_dims = [32]
```

Available components and their options:

| Component | Kind | Options |
| --- | --- | --- |
| Vision | `cnn` | `num_conv_layers`, `conv_channels`, `fc_dims` |
| Graph | `gat` | `num_layers`, `heads`, `hidden_dim`, `fc_dims` |
| Graph | `gine` | `num_layers`, `hidden_dim`, `fc_dims` |
| Status | `mlp` | `fc_dims` |
| Queries | `mlp` | `fc_dims` |
| Fusion | `concat_mlp` | `dims` |

Explicit component options override the corresponding legacy flat model settings. When
no selection is supplied, legacy settings control the default component. The last branch
FC dimension is its output width; fusion computes its input width from the active branches.
Vision ends with a linear layer; graph, status, queries, and fusion use ReLU activations.

The existing ablation flags still control which branches are active. Queries require
`ablation.use_path_queries = true` and an enabled graph. Neither dropout nor BatchNorm is
allowed in policy components.

The default parameter budget remains 250,000 feature-extractor parameters. Model resolution
fits the last hidden fusion width to that budget, retaining earlier fusion widths. Set
`parameter_budget` to `null` in JSON, or supply `AgentModelConfig(parameter_budget=None)`
in Python, to use explicit fusion widths. TOML has no null value: use JSON/Python when
turning off the budget. Budgets exclude algorithm-specific policy heads. An injected or
custom fusion requires the budget to be disabled.

## Graph semantics

`layered_grid` preserves the original terrain/entity/player graph and its stable IDs.
`tile_graph` merges terrain and entity encodings into a single feature vector for each tile
and retains a separate player node. It uses bidirectional grid adjacency and player attachment
edges. Snapshot filtering includes only known tiles; outpost flags attach to the merged tile.

KnowledgeState owns priors, sensing, and last-observed values for both layouts. Changing the
representation cannot expose hidden live terrain or entities. World modification updates only
observed tiles, and episode reset restores both the world and memory.

`projection = "k_hop"` uses `distance` (default 2) around the player's tile. Projection retains
one player even at distance zero, relabels local indices, and preserves coordinates, node roles,
and outpost metadata. Maximum capacities belong to the representation and remain fixed across
worlds and resets. Overflow raises an error instead of truncating data.

## Adding implementations

Registries are explicit and process-local. Register implementations before constructing
configuration or environments. There is no dynamic plugin discovery.

- `rl.algorithms.ALGORITHMS`: register an `AlgorithmSpec` with defaults, policy options,
  supported action-space class names, `rollout`/`replay` buffer sizing, and an importable
  `module:Class` implementation. Registered algorithm names do not require enum changes.
- `rl.training.backends.registry.BACKENDS`: register a factory accepting raw Gym environments,
  worker factories, configs, metrics, device, and optional model-component factories.
  Its result implements `TrainingBackend`: build, train, predict, save/load, metrics,
  progress, artifact suffix, and close. Training deadlines are absolute `time.monotonic()`
  timestamps. SB3 owns worker vectorization, monitoring, normalization, and callbacks.
- `graph.representation.GRAPH_REPRESENTATIONS`: register a zero-argument factory producing
  a `GraphRepresentation`. Initialize from remembered state, update changed tiles and the
  player position, and return GraphSnapshots with aligned tensors, coordinates, roles,
  outpost flags, player/center indices, and stable world IDs. Declare a GraphCapacity.
- `rl.encoders.MODEL_COMPONENTS[branch]`: register a factory accepting `ModelContext` and
  keyword options. Return a PyTorch module with a positive `output_dim`. Vision/status/query
  modules consume their observation tensor. Graph modules consume `(x, edge_index, batch,
  edge_attr)`; fusion consumes concatenated branch features. Its output equals `features_dim`.

Constructor injection is also available:

```python
trainer = Trainer(
    0.5,
    results_dir="results/custom",
    backend_factory=my_backend_factory,
    representation_factory=my_representation_factory,
    component_factories={"graph": my_graph_encoder_factory},
)
```

For spawned workers, supply an importable/serializable representation factory through
constructor injection. Parent-only runtime registrations are not inherited by a spawned
Python interpreter. Each worker constructs its own representation and memory.

## Configuration and checkpoint compatibility

Setup resolves a private configuration copy. It never changes caller-owned configs.
Runs save `requested_config.json`, `resolved_config.json`, and `resources.json`; the latter
includes actual active parameter counts and buffer estimates. Historical study presets and
learning gates remain unchanged.

New final and best checkpoints have schema metadata covering the algorithm, graph representation,
projection, discount, semantic feature encoder/grid size/embedding fingerprint, named geometry layout, resolved model
configuration, injected factory identities, and observation-space dimensions/dtypes/bounds.
`SB3TrainingBackend.load()` rejects specific mismatches before replacing a running model.
Normalization sidecars must accompany checkpoints.

Existing schema-4 default checkpoints load with the original architecture reconstruction,
including their previously fixed 64-dimensional vision/graph branches. Resaving writes the new
metadata. The default observation tensors, parameter paths, initialization, and feature output
are checked against a fixture captured before this refactor. Older observation schemas and
legacy checkpoints loaded into alternate components require fresh training.

Changes to historically ignored `vision_fc_dims` and `graph_fc_dims` now affect fresh model
construction. Existing checkpoints use their saved reconstruction path.

Validation covers the 12 algorithm/representation/graph-encoder combinations, real updates,
fixed evaluation, checkpoint round trips, alternate components with two workers, padding and
batch isolation, reset behavior, config immutability, and rejection of incompatible checkpoints.
Learning success still requires the separate smoke, pilot, and graph-only research gates.
