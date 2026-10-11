import matplotlib.pyplot as plt
import numpy as np
from torch_geometric.utils import to_networkx

from tsp_rl_kg.graph.feature_encoder import RawIntEncoder
from tsp_rl_kg.graph.representation import GRAPH_REPRESENTATIONS, LayeredGridRepresentation
from tsp_rl_kg.knowledge.state import KnowledgeState


class KnowledgeGraph:
    """Graph features derive exclusively from last-observed knowledge."""

    terrain_z_level = 0
    entity_z_level = 1
    player_z_level = 2

    def __init__(
        self,
        environment,
        vision_range,
        completion=1.0,
        plot=False,
        feature_encoder=None,
        projection=None,
        constitution=None,
        seed=0,
        template=None,
        representation=None,
    ):
        self.environment = environment
        self.feature_encoder = feature_encoder or RawIntEncoder()
        self.vision_range = vision_range
        self.projection = projection
        self.state = KnowledgeState(environment, completion, seed, template)
        self.visible_tiles = self.state.sense(environment, self.player_pos, vision_range)
        if constitution is not None and representation is not None:
            raise ValueError("Pass constitution or representation, not both")
        self.representation = representation or LayeredGridRepresentation(constitution)
        if isinstance(self.representation, str):
            self.representation = GRAPH_REPRESENTATIONS.get(self.representation)()
        self.representation.initialize(self.state, self.player_pos, self.feature_encoder)
        self.capacity = self.representation.capacity
        self.num_possible_nodes = self.capacity.max_nodes
        self.num_possible_edges = self.capacity.max_edges

    # Compatibility accessors for graph tooling; observations consume snapshots instead.
    @property
    def graph(self):
        return self.representation.graph

    @property
    def graph_manager(self):
        return self.representation.graph_manager

    @property
    def constitution(self):
        return self.representation.constitution

    @property
    def node_coordinates(self):
        return self.representation.node_coordinates

    @property
    def node_levels(self):
        return self.representation.node_levels

    @property
    def player_pos(self):
        return (self.environment.player.grid_x, self.environment.player.grid_y)

    def _refresh(self, tiles):
        self.representation.update(self.state, tiles, self.player_pos)

    def sense(self, radius=None):
        radius = self.vision_range if radius is None else radius
        self.visible_tiles = self.state.sense(self.environment, self.player_pos, radius)
        self._refresh(self.visible_tiles)

    def observe_tile(self, x, y):
        tiles = np.zeros_like(self.state.known_tiles)
        tiles[x, y] = True
        self.state.observe(self.environment, tiles)
        self._refresh(tiles)

    def build_path_node(self, x, y):
        self.observe_tile(x, y)

    def elevate_terrain_node(self, x, y):
        self.observe_tile(x, y)

    def remove_entity_node(self, x, y):
        self.observe_tile(x, y)

    def move_player_node(self, x, y):
        self.representation.update(self.state, np.zeros_like(self.state.known_tiles), (x, y))

    def snapshot(self):
        snapshot = self.representation.snapshot()
        return snapshot.project(self.projection) if self.projection is not None else snapshot

    def get_subgraph(self):
        return self.snapshot().graph

    def visualise_graph(self, node_size=100, edge_color="tab:gray", show_ticks=True):
        snapshot = self.snapshot()
        graph = snapshot.graph
        if not hasattr(graph, "world_node_ids") or graph.world_node_ids is None:
            raise ValueError("Visualization requires world_node_ids metadata")
        display_levels = {"terrain": 0, "tile": 0, "entity": 1, "player": 2}
        positions = {
            i: (*coords, display_levels.get(role, 0))
            for i, (coords, role) in enumerate(
                zip(snapshot.coordinates, snapshot.roles, strict=True)
            )
        }
        ax = plt.figure().add_subplot(111, projection="3d")
        points = np.array(list(positions.values()))
        ax.scatter(*points.T, s=node_size)
        for left, right in to_networkx(graph).edges():
            ax.plot(*np.array([positions[left], positions[right]]).T, color=edge_color)
        if not show_ticks:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
        plt.show()
