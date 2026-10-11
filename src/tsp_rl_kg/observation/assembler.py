"""Task annotations independent of a representation's node layout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from tsp_rl_kg.graph.representation import GraphSnapshot


@dataclass(frozen=True)
class GraphFeatureLayout:
    semantic_width: int
    names: tuple[str, ...] = ("relative_x", "relative_y", "is_player", "visited", "is_start")

    def column(self, name: str) -> int:
        return self.semantic_width + self.names.index(name)

    @property
    def geometry(self) -> slice:
        return slice(self.semantic_width, self.semantic_width + len(self.names))


def annotate_snapshot(snapshot: GraphSnapshot, position, map_side, episode):
    graph = snapshot.graph.clone()
    coords = snapshot.coordinates
    extra = np.zeros((len(coords), 5), dtype=np.float32)
    extra[:, :2] = (coords - np.asarray(position)) / max(1, map_side - 1)
    extra[snapshot.player_index, 2] = 1
    for i in np.flatnonzero(snapshot.outposts):
        point = tuple(coords[i])
        extra[i, 3] = point in episode.visited
        extra[i, 4] = point == episode.start
    graph.x = torch.cat([graph.x, torch.from_numpy(extra)], dim=1)
    source, destination = graph.edge_index.numpy()
    directions = coords[destination] - coords[source]
    graph.edge_attr = torch.cat(
        [graph.edge_attr, torch.tensor(directions, dtype=torch.float32)], dim=1
    )
    return graph
