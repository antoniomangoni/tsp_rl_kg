from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph, subgraph


@runtime_checkable
class ProjectionPolicy(Protocol):
    def project(self, graph: Data, edge_index: torch.Tensor, player_node_idx: int) -> Data: ...


class KHopProjection:
    """Extract a k-hop subgraph around a given node."""

    def __init__(self, distance: int):
        if distance < 0:
            raise ValueError("Projection distance must be nonnegative")
        self._distance = distance

    @property
    def distance(self) -> int:
        return self._distance

    def project(self, graph: Data, edge_index: torch.Tensor, player_node_idx: int) -> Data:
        subset, sub_edge_index, _mapping, edge_mask = k_hop_subgraph(
            node_idx=player_node_idx,
            num_hops=self._distance,
            edge_index=edge_index,
            relabel_nodes=True,
            num_nodes=graph.num_nodes,
        )
        player = graph.get("player_index")
        if player is not None and not (subset == player).any():
            subset = torch.unique(torch.cat([subset, torch.tensor([player])]), sorted=True)
            sub_edge_index, attrs = subgraph(
                subset, edge_index, graph.edge_attr, relabel_nodes=True, num_nodes=graph.num_nodes
            )
        else:
            attrs = graph.edge_attr[edge_mask]
        return Data(
            world_node_ids=(
                graph.world_node_ids[subset] if graph.get("world_node_ids") is not None else subset
            ),
            x=graph.x[subset],
            edge_index=sub_edge_index,
            edge_attr=attrs,
        )


class FullGraphProjection:
    """Return the entire graph unfiltered - useful as a testing baseline."""

    @property
    def distance(self) -> None:
        return None

    def project(self, graph: Data, edge_index: torch.Tensor, player_node_idx: int) -> Data:
        return Data(
            world_node_ids=graph.get("world_node_ids"),
            x=graph.x,
            edge_index=graph.edge_index,
            edge_attr=graph.edge_attr,
        )
