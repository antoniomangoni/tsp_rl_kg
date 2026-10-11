"""Compact, deterministic policy encoders with isolated graph batching."""

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn
from torch_geometric.nn import GATConv, GINEConv
from torch_geometric.utils import softmax

from tsp_rl_kg.composition import Registry
from tsp_rl_kg.config import AgentModelConfig
from tsp_rl_kg.observation.assembler import GraphFeatureLayout


class VisionEncoder(nn.Module):
    def __init__(self, observation_shape, vision_params, output_dim=None):
        super().__init__()
        channels, height, width = observation_shape
        layers = []
        for output in vision_params["conv_channels"][: vision_params["num_conv_layers"]]:
            layers.extend([nn.Conv2d(channels, output, 3, padding=1), nn.ReLU()])
            channels = output
        self.cnn = nn.Sequential(*layers, nn.Flatten())
        dims = list(vision_params.get("fc_dims", [64]))
        if output_dim is not None:
            dims[-1] = output_dim
        _positive_widths(dims)
        width = channels * height * width
        if len(dims) == 1:
            self.fc = nn.Linear(width, dims[0])
        else:
            layers = []
            for i, output in enumerate(dims):
                layers.append(nn.Linear(width, output))
                if i != len(dims) - 1:
                    layers.append(nn.ReLU())
                width = output
            self.fc = nn.Sequential(*layers)
        self.output_dim = dims[-1]

    def forward(self, observations):
        return self.fc(self.cnn(observations.float()))


class GraphEncoder(nn.Module):
    def __init__(
        self,
        num_graph_node_features,
        graph_params,
        output_dim=None,
        gat_hidden_dim=32,
        num_edge_features=0,
        feature_layout=None,
    ):
        super().__init__()
        self.feature_layout = feature_layout or GraphFeatureLayout(num_graph_node_features - 5)
        self.gat = nn.ModuleList()
        width = num_graph_node_features
        for heads in graph_params["gat_heads"][: graph_params["num_gat_layers"]]:
            self.gat.append(
                GATConv(
                    width,
                    gat_hidden_dim,
                    heads=heads,
                    edge_dim=num_edge_features or None,
                    dropout=0,
                )
            )
            width = gat_hidden_dim * heads
        # Include raw relative geometry so it cannot be washed out by local aggregation.
        width += len(self.feature_layout.names)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        dims = list(graph_params.get("fc_dims", [64]))
        if output_dim is not None:
            dims[-1] = output_dim
        self.fc = _mlp(width * 2, dims)
        self.output_dim = dims[-1]

    def forward(self, x, edge_index, batch, edge_attr=None):
        geometry = x[:, self.feature_layout.geometry]
        players = x[:, self.feature_layout.column("is_player")] > 0.5
        for layer in self.gat:
            x = torch.relu(layer(x, edge_index, edge_attr=edge_attr))
        x = torch.cat([x, geometry], dim=1)
        return player_attention_readout(self, x, players, batch)


def player_attention_readout(module, x, players, batch):
    """Shared readout; parameter names remain at the encoder root for legacy checkpoints."""
    anchors = x[players]
    if not torch.equal(
        torch.bincount(batch[players], minlength=int(batch.max()) + 1),
        torch.ones(int(batch.max()) + 1, device=batch.device, dtype=torch.long),
    ):
        raise ValueError("Graph must contain one player per sample")
    scores = (module.key(x) * module.query(anchors)[batch]).sum(-1) / math.sqrt(x.shape[1])
    weights = softmax(scores, batch)
    pooled = torch.zeros_like(anchors).index_add(0, batch, weights[:, None] * x)
    return module.fc(torch.cat([anchors, pooled], dim=1))


class GINEGraphEncoder(nn.Module):
    def __init__(
        self, node_dim, edge_dim, feature_layout, *, num_layers=2, hidden_dim=32, fc_dims=None
    ):
        super().__init__()
        if num_layers < 1 or hidden_dim < 1:
            raise ValueError("GINE layer count and hidden width must be positive")
        self.feature_layout = feature_layout
        self.layers = nn.ModuleList()
        width = node_dim
        for _ in range(num_layers):
            self.layers.append(
                GINEConv(
                    nn.Sequential(
                        nn.Linear(width, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
                    ),
                    edge_dim=edge_dim,
                )
            )
            width = hidden_dim
        width += len(feature_layout.names)
        self.query, self.key = nn.Linear(width, width), nn.Linear(width, width)
        dims = fc_dims if fc_dims is not None else [64]
        self.fc = _mlp(2 * width, dims)
        self.output_dim = dims[-1]

    def forward(self, x, edge_index, batch, edge_attr=None):
        geometry = x[:, self.feature_layout.geometry]
        players = x[:, self.feature_layout.column("is_player")] > 0.5
        for layer in self.layers:
            x = torch.relu(layer(x, edge_index, edge_attr))
        return player_attention_readout(self, torch.cat([x, geometry], dim=1), players, batch)


def _positive_widths(dims):
    if not dims or any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in dims):
        raise ValueError("Component dimensions must contain positive integers")


def _mlp(width, dims, *, flatten=False):
    _positive_widths(dims)
    layers = [nn.Flatten()] if flatten else []
    for output in dims:
        layers.extend([nn.Linear(width, output), nn.ReLU()])
        width = output
    result = nn.Sequential(*layers)
    result.output_dim = dims[-1]
    return result


@dataclass(frozen=True)
class ModelContext:
    observation_space: object
    config: AgentModelConfig
    feature_layout: GraphFeatureLayout
    fusion_input_dim: int = 0
    features_dim: int = 128


# Each factory takes a context plus keyword options and declares output_dim on its module.
MODEL_COMPONENTS = {
    name: Registry[Callable](name + " component")
    for name in ("vision", "graph", "status", "queries", "fusion")
}


def cnn_factory(context, *, conv_channels=None, num_conv_layers=None, fc_dims=None):
    params = context.config.to_vision_params()
    if conv_channels is not None:
        _positive_widths(conv_channels)
        params["conv_channels"] = conv_channels
    if num_conv_layers is not None:
        params["num_conv_layers"] = num_conv_layers
    if not 1 <= params["num_conv_layers"] <= len(params["conv_channels"]):
        raise ValueError("CNN layer count must match available channels")
    if fc_dims is not None:
        params["fc_dims"] = fc_dims
    return VisionEncoder(context.observation_space["vision"].shape, params)


def gat_factory(context, *, num_layers=None, heads=None, hidden_dim=None, fc_dims=None):
    params = context.config.to_graph_params()
    if heads is not None:
        _positive_widths(heads)
        params["gat_heads"] = heads
    if num_layers is not None:
        params["num_gat_layers"] = num_layers
    if not 1 <= params["num_gat_layers"] <= len(params["gat_heads"]):
        raise ValueError("GAT layer count must match available heads")
    if fc_dims is not None:
        params["fc_dims"] = fc_dims
    width = context.config.gat_hidden_dim if hidden_dim is None else hidden_dim
    _positive_widths([width])
    return GraphEncoder(
        context.observation_space["node_features"].shape[1],
        params,
        gat_hidden_dim=width,
        num_edge_features=context.observation_space["edge_attr"].shape[1],
        feature_layout=context.feature_layout,
    )


def gine_factory(context, **options):
    options.setdefault("fc_dims", context.config.graph_fc_dims)
    return GINEGraphEncoder(
        context.observation_space["node_features"].shape[1],
        context.observation_space["edge_attr"].shape[1],
        context.feature_layout,
        **options,
    )


def status_factory(context, *, fc_dims=None):
    return _mlp(context.observation_space["status"].shape[0], [32] if fc_dims is None else fc_dims)


def queries_factory(context, *, fc_dims=None):
    return _mlp(
        math.prod(context.observation_space["path_queries"].shape),
        [32] if fc_dims is None else fc_dims,
        flatten=True,
    )


def fusion_factory(context, *, dims=None):
    return _mlp(
        context.fusion_input_dim,
        [*(context.config.fusion_dims if dims is None else dims), context.features_dim],
    )


for _branch, _name, _factory in (
    ("vision", "cnn", cnn_factory),
    ("graph", "gat", gat_factory),
    ("graph", "gine", gine_factory),
    ("status", "mlp", status_factory),
    ("queries", "mlp", queries_factory),
    ("fusion", "concat_mlp", fusion_factory),
):
    MODEL_COMPONENTS[_branch].register(_name, _factory)


def build_component(branch, context, factories=None):
    selection = getattr(context.config, branch, None)
    defaults = dict(vision="cnn", graph="gat", status="mlp", queries="mlp", fusion="concat_mlp")
    kind = selection.kind if selection else defaults[branch]
    factory = (factories or {}).get(branch) or MODEL_COMPONENTS[branch].get(kind)
    try:
        result = factory(context, **(selection.options if selection else {}))
    except TypeError as error:
        raise ValueError(f"Invalid options for {branch} component {kind!r}: {error}") from error
    if not isinstance(result, nn.Module) or getattr(result, "output_dim", 0) < 1:
        raise ValueError(f"{branch} factory must return nn.Module with a positive output_dim")
    if any(
        isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.modules.dropout._DropoutNd))
        for m in result.modules()
    ):
        raise ValueError("Policy components cannot contain dropout or BatchNorm")
    return result


class HybridEncoder(nn.Module):
    def __init__(
        self,
        observation_space,
        features_dim=128,
        model_config=None,
        feature_layout=None,
        component_factories=None,
    ):
        super().__init__()
        config = model_config or AgentModelConfig()
        required = {"num_nodes", "num_edges", "status", "path_queries"}
        if not required.issubset(observation_space.spaces):
            raise ValueError("Observation schema v4 required; fresh training is required")
        self.disable_vision, self.disable_graph = config.disable_vision, config.disable_graph
        self.use_path_queries = config.use_path_queries and not self.disable_graph
        self.vision_params, self.graph_params = config.to_vision_params(), config.to_graph_params()
        self.fc_dims = config.fusion_dims
        self.dropout_p = 0
        self.dropout = nn.Identity()
        layout = feature_layout or GraphFeatureLayout(
            observation_space["node_features"].shape[1] - 5
        )
        context = ModelContext(observation_space, config, layout, features_dim=features_dim)
        self.vision_processor = (
            None if self.disable_vision else build_component("vision", context, component_factories)
        )
        self.graph_processor = (
            None if self.disable_graph else build_component("graph", context, component_factories)
        )
        self.status_processor = build_component("status", context, component_factories)
        self.query_processor = (
            build_component("queries", context, component_factories)
            if self.use_path_queries
            else None
        )
        width = sum(
            module.output_dim
            for module in (
                self.status_processor,
                self.vision_processor,
                self.graph_processor,
                self.query_processor,
            )
            if module is not None
        )
        self.fc = build_component(
            "fusion",
            ModelContext(observation_space, config, layout, width, features_dim),
            component_factories,
        )
        if self.fc.output_dim != features_dim:
            raise ValueError("Fusion output_dim must equal features_dim")
        self._initialize_weights()

    def _prepare_graph_batch(self, observations):
        return prepare_graph_batch(observations)

    def forward(self, observations):
        features = [self.status_processor(observations["status"].float())]
        if not self.disable_vision:
            features.append(self.vision_processor(observations["vision"]))
        if not self.disable_graph:
            x, edges, batch, attrs = self._prepare_graph_batch(observations)
            features.append(self.graph_processor(x, edges, batch, attrs))
        if self.use_path_queries:
            features.append(self.query_processor(observations["path_queries"].float()))
        return self.fc(torch.cat(features, dim=1))

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def sanity_check(self, observations):
        if not torch.isfinite(self(observations)).all():
            raise ValueError("Nonfinite policy features")


def prepare_graph_batch(observations):
    nodes = observations["node_features"]
    counts = observations["num_nodes"].reshape(-1)
    edge_counts = observations["num_edges"].reshape(-1)
    raw_edges = observations["edge_index"]
    if not (
        torch.isfinite(counts).all()
        and torch.isfinite(edge_counts).all()
        and (counts == counts.long()).all()
        and (edge_counts == edge_counts.long()).all()
        and (counts >= 1).all()
        and (counts <= nodes.shape[1]).all()
        and (edge_counts >= 0).all()
        and (edge_counts <= raw_edges.shape[2]).all()
    ):
        raise ValueError("Invalid graph counts for padded observation")
    counts, edge_counts = counts.long(), edge_counts.long()
    node_mask = torch.arange(nodes.shape[1], device=nodes.device)[None, :] < counts[:, None]
    edge_mask = (
        torch.arange(raw_edges.shape[2], device=nodes.device)[None, :] < edge_counts[:, None]
    )
    real_edges = raw_edges.permute(0, 2, 1)[edge_mask]
    edge_members = torch.arange(len(counts), device=nodes.device)[:, None].expand_as(edge_mask)[
        edge_mask
    ]
    if not (
        torch.isfinite(real_edges).all()
        and (real_edges == real_edges.long()).all()
        and (real_edges >= 0).all()
        and (real_edges < counts[edge_members, None]).all()
    ):
        raise ValueError("Graph edge references an invalid local node")
    offsets = counts.cumsum(0) - counts
    edges = (real_edges.long() + offsets[edge_members, None]).T
    memberships = torch.arange(len(counts), device=nodes.device)[:, None].expand_as(node_mask)[
        node_mask
    ]
    return (
        nodes[node_mask].float(),
        edges,
        memberships,
        observations["edge_attr"][edge_mask].float(),
    )


def resolve_model_config(
    observation_space, config, *, feature_layout=None, component_factories=None
):
    """Fit real fusion capacity without changing requested configs or consuming random state."""
    resolved = deepcopy(config)
    if resolved.parameter_budget is None:
        with torch.random.fork_rng():
            HybridEncoder(
                observation_space,
                resolved.features_dim,
                resolved,
                feature_layout,
                component_factories,
            )
        return resolved
    if resolved.fusion is not None and resolved.fusion.kind != "concat_mlp":
        raise ValueError("Custom fusion requires parameter_budget=None")
    if component_factories and "fusion" in component_factories:
        raise ValueError("Injected fusion requires parameter_budget=None")
    dims = list(
        resolved.fusion.options.get("dims", resolved.fusion_dims)
        if resolved.fusion
        else resolved.fusion_dims
    )
    _positive_widths(dims)
    dims[-1] = 1

    def set_dims():
        resolved.fusion_dims = list(dims)
        if resolved.fusion is not None:
            resolved.fusion.options["dims"] = list(dims)

    set_dims()
    with torch.random.fork_rng():
        probe = HybridEncoder(
            observation_space, resolved.features_dim, resolved, feature_layout, component_factories
        )
    small = sum(p.numel() for p in probe.parameters())
    if small > resolved.parameter_budget * 1.1:
        raise ValueError("Branch capacity exceeds parameter budget; reduce branch dimensions")
    slope = probe.fc[-4].in_features + 1 + resolved.features_dim
    dims[-1] = max(1, round((resolved.parameter_budget - small) / slope) + 1)
    set_dims()
    return resolved
