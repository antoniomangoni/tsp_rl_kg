"""Remembered-world graph layouts and their explicit observation metadata."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable, Protocol, runtime_checkable

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import subgraph

from tsp_rl_kg.composition import Registry
from tsp_rl_kg.graph.constitution import DefaultGridConstitution
from tsp_rl_kg.graph.feature_encoder import EDGE_ADJACENCY, EDGE_PLAYER_TERRAIN, FeatureEncoder
from tsp_rl_kg.knowledge.state import KnowledgeState


@dataclass(frozen=True)
class GraphCapacity:
    max_nodes: int
    max_edges: int
    node_features: int
    edge_features: int


@dataclass(frozen=True)
class GraphSnapshot:
    graph: Data
    coordinates: np.ndarray
    roles: np.ndarray
    outposts: np.ndarray
    player_index: int
    center_index: int

    def project(self, policy) -> "GraphSnapshot":
        # The projection contract carries world IDs; use local IDs to slice all metadata.
        graph = self.graph.clone()
        graph.world_node_ids = torch.arange(graph.num_nodes)
        graph.player_index = self.player_index
        projected = policy.project(graph, graph.edge_index, self.center_index)
        ids = projected.world_node_ids.numpy()
        players = np.flatnonzero(ids == self.player_index)
        if len(players) != 1:
            raise ValueError("Projection must retain exactly one player")
        world_ids = self.graph.world_node_ids
        projected.world_node_ids = world_ids[torch.as_tensor(ids)]
        centers = np.flatnonzero(ids == self.center_index)
        return GraphSnapshot(
            projected,
            self.coordinates[ids],
            self.roles[ids],
            self.outposts[ids],
            int(players[0]),
            int(centers[0]) if len(centers) else int(players[0]),
        )


@runtime_checkable
class GraphRepresentation(Protocol):
    capacity: GraphCapacity

    def initialize(
        self, memory: KnowledgeState, player: tuple[int, int], encoder: FeatureEncoder
    ) -> None: ...

    def update(
        self, memory: KnowledgeState, tiles: np.ndarray, player: tuple[int, int]
    ) -> None: ...

    def snapshot(self) -> GraphSnapshot: ...


class LayeredGridRepresentation:
    """Legacy three-layer constitution, isolated behind the representation contract."""

    def __init__(self, constitution=None):
        self.constitution = constitution or DefaultGridConstitution()

    def initialize(self, memory, player, encoder):
        self.memory, self.player, self.encoder = memory, player, encoder
        width, height = memory.terrain.shape
        remembered = SimpleNamespace(
            width=width,
            height=height,
            terrain_index_grid=memory.terrain,
            entity_index_grid=memory.entities,
        )
        self.graph, self.graph_manager = self.constitution.build(
            remembered, player, memory.known_tiles, encoder
        )
        ordered = [self.graph_manager.nodeIdx_id_dict[i] for i in range(self.graph.num_nodes)]
        self.node_coordinates = np.array([coords for coords, _ in ordered])
        self.node_levels = np.array([level for _, level in ordered])
        self.capacity = GraphCapacity(
            self.graph.num_nodes, self.graph.num_edges, encoder.node_dim, encoder.edge_dim
        )

    def update(self, memory, tiles, player):
        self.memory, self.player = memory, player
        gm = self.graph_manager
        for x, y in np.argwhere(tiles):
            self.graph.x[gm.get_node_idx((x, y), 0)] = self.encoder.encode_terrain(
                int(memory.terrain[x, y])
            )
            self.graph.x[gm.get_node_idx((x, y), 1)] = self.encoder.encode_entity(
                int(memory.entities[x, y])
            )
        self.node_coordinates[gm.player_idx] = player
        self.graph.x[gm.player_idx] = self.encoder.encode_player()
        tile = gm.get_node_idx(player, 0)
        self.graph.edge_index[:, gm.player_edge_direct_idx] = torch.tensor([gm.player_idx, tile])
        self.graph.edge_index[:, gm.player_edge_reverse_idx] = torch.tensor([tile, gm.player_idx])
        attr = self.encoder.encode_edge(0, EDGE_PLAYER_TERRAIN)
        self.graph.edge_attr[gm.player_edge_direct_idx] = attr
        self.graph.edge_attr[gm.player_edge_reverse_idx] = attr
        gm.rewire_player_edge(tile)

    def snapshot(self):
        x, y = self.node_coordinates.T
        known = self.memory.known_tiles[x, y]
        real = (self.node_levels != 1) | (self.memory.entities[x, y] != 0)
        selected = torch.as_tensor(np.flatnonzero((known & real) | (self.node_levels == 2)))
        edges, attrs = subgraph(
            selected,
            self.graph.edge_index.long(),
            self.graph.edge_attr,
            relabel_nodes=True,
            num_nodes=self.graph.num_nodes,
        )
        graph = Data(
            x=self.graph.x[selected], edge_index=edges, edge_attr=attrs, world_node_ids=selected
        )
        coords, levels = self.node_coordinates[selected.numpy()], self.node_levels[selected.numpy()]
        roles = np.array(["terrain", "entity", "player"])[levels]
        outposts = (levels == 1) & (self.memory.entities[coords[:, 0], coords[:, 1]] == 5)
        player = int(np.flatnonzero(levels == 2)[0])
        tile_id = self.graph_manager.get_node_idx(self.player, 0)
        center = int((selected == tile_id).nonzero()[0])
        return GraphSnapshot(graph, coords, roles, outposts, player, center)


class TileGraphRepresentation:
    """Merged terrain/entity tiles with stable full-grid IDs and a separate player."""

    def initialize(self, memory, player, encoder):
        self.memory, self.player, self.encoder = memory, player, encoder
        width, height = memory.terrain.shape
        self.node_coordinates = np.array(
            [player, *[(x, y) for y in range(height) for x in range(width)]]
        )
        self.node_levels = np.array([2, *([0] * (width * height))])
        self.width, self.height = width, height
        self.capacity = GraphCapacity(
            width * height + 1,
            2 * (width * (height - 1) + height * (width - 1)) + 2,
            2 * encoder.node_dim,
            encoder.edge_dim,
        )
        edges, attrs = [], []
        for x in range(width):
            for y in range(height):
                for nx, ny in ((x + 1, y), (x, y + 1)):
                    if nx < width and ny < height:
                        a, b = self.tile_id((x, y)), self.tile_id((nx, ny))
                        edges.extend([(a, b), (b, a)])
                        attrs.extend([encoder.encode_edge(1, EDGE_ADJACENCY)] * 2)
        tile = self.tile_id(player)
        edges.extend([(0, tile), (tile, 0)])
        attrs.extend([encoder.encode_edge(0, EDGE_PLAYER_TERRAIN)] * 2)
        self.graph = Data(
            x=torch.zeros(self.capacity.max_nodes, self.capacity.node_features),
            edge_index=torch.tensor(edges).T.contiguous(),
            edge_attr=torch.stack(attrs),
        )
        self.update(memory, memory.known_tiles, player)

    def tile_id(self, coords):
        x, y = coords
        return 1 + y * self.width + x

    def update(self, memory, tiles, player):
        self.memory, self.player = memory, player
        for x, y in np.argwhere(tiles):
            self.graph.x[self.tile_id((x, y))] = torch.cat(
                [
                    self.encoder.encode_terrain(int(memory.terrain[x, y])),
                    self.encoder.encode_entity(int(memory.entities[x, y])),
                ]
            )
        self.node_coordinates[0] = player
        self.graph.x[0] = torch.cat(
            [self.encoder.encode_player(), torch.zeros(self.encoder.node_dim)]
        )
        tile = self.tile_id(player)
        self.graph.edge_index[:, -2:] = torch.tensor([[0, tile], [tile, 0]])

    def snapshot(self):
        coords = self.node_coordinates
        selected = torch.as_tensor(
            np.flatnonzero(np.r_[True, self.memory.known_tiles[coords[1:, 0], coords[1:, 1]]])
        )
        edges, attrs = subgraph(
            selected,
            self.graph.edge_index,
            self.graph.edge_attr,
            relabel_nodes=True,
            num_nodes=self.graph.num_nodes,
        )
        graph = Data(
            x=self.graph.x[selected], edge_index=edges, edge_attr=attrs, world_node_ids=selected
        )
        coords = coords[selected.numpy()]
        outposts = self.memory.entities[coords[:, 0], coords[:, 1]] == 5
        outposts[0] = False
        center = int((selected == self.tile_id(self.player)).nonzero()[0])
        roles = np.array(["player", *(["tile"] * (len(selected) - 1))])
        return GraphSnapshot(graph, coords, roles, outposts, 0, center)


GRAPH_REPRESENTATIONS: Registry[Callable[[], GraphRepresentation]] = Registry(
    "graph representation"
)
GRAPH_REPRESENTATIONS.register("layered_grid", LayeredGridRepresentation)
GRAPH_REPRESENTATIONS.register("tile_graph", TileGraphRepresentation)
