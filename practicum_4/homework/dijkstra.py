from pathlib import Path
from typing import Any
from abc import ABC, abstractmethod
import heapq

import numpy as np
import networkx as nx

from practicum_4.dfs import GraphTraversal 
from src.plotting.graphs import plot_graph
from src.common import AnyNxGraph


class DijkstraAlgorithm(GraphTraversal):
    def __init__(self, G: AnyNxGraph) -> None:
        self.shortest_paths: dict[Any, list[Any]] = {}
        super().__init__(G)

    def previsit(self, node: Any, **params) -> None:
        self.shortest_paths[node] = params["path"]

    def postvisit(self, node: Any, **params) -> None:
        pass

    def run(self, node: Any) -> None:
        d = {v: float('inf') for v in self.G.nodes()}
        d[node] = 0
        p = {v: None for v in self.G.nodes()}
        q = [(0, node)]
        def get_path(v):
            path = []
            curr = v
            while curr is not None:
                path.append(curr)
                curr = p[curr]
            return path[::-1]
        while q:
            dist, u = heapq.heappop(q)
            if dist > d[u]:
                continue
            if u not in self.shortest_paths:
                self.previsit(u, path=get_path(u))
            for v in self.G.neighbors(u):
                weight = self.G[u][v].get('weight', 1)
                if d[u] + weight < d[v]:
                    d[v] = d[u] + weight
                    p[v] = u
                    heapq.heappush(q, (d[v], v))


if __name__ == "__main__":
    G = nx.read_edgelist(
        Path("practicum_4") / "simple_weighted_graph_9_nodes.edgelist",
        create_using=nx.Graph
    )
    plot_graph(G)

    sp = DijkstraAlgorithm(G)
    sp.run("0")

    test_node = "5"
    shortest_path_edges = [
        (sp.shortest_paths[test_node][i], sp.shortest_paths[test_node][i + 1])
        for i in range(len(sp.shortest_paths[test_node]) - 1)
    ]
    plot_graph(G, highlighted_edges=shortest_path_edges)

