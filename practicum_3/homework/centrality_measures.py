from typing import Any, Protocol
from itertools import combinations

import numpy as np
import networkx as nx
from collections import deque

from src.plotting.graphs import plot_graph, plot_network_via_plotly
from src.common import AnyNxGraph 


class CentralityMeasure(Protocol):
    def __call__(self, G: AnyNxGraph) -> dict[Any, float]:
        ...


def closeness_centrality(G: AnyNxGraph) -> dict[Any, float]:
    scores = {}
    for v in G.nodes():
        distances = {v: 0} 
        q = deque([v])
        while q:
            u = q.popleft()        
            d_u = distances[u]     
            for w in G.neighbors(u):
                if w not in distances:
                    distances[w] = d_u + 1
                    q.append(w)             
        sum_distances = sum(distances.values())
        if sum_distances > 0:
            C_v = 1.0 / sum_distances
        else:
            C_v = 0.0
        scores[v] = C_v
    return scores
        

def betweenness_centrality(G: AnyNxGraph) -> dict[Any, float]: 
    C = {v: 0.0 for v in G.nodes()}
    for s in G.nodes():
        distances = {s: 0}
        q = deque([s])
        st = deque()
        sigma = {s: 1.0}
        pred = {}
        while q:
            u = q.popleft()
            st.append(u)
            for w in G.neighbors(u):
                if w not in distances:
                    distances[w] = distances[u] + 1
                    q.append(w)
                    sigma[w] = sigma[u]
                    pred[w] = [u]
                elif distances[w] == distances[u] + 1:
                    sigma[w] += sigma[u]
                    if w not in pred:
                        pred[w] = []
                    pred[w].append(u)

        delta = {v: 0.0 for v in G.nodes()}
        while st:
            t = st.pop()
            if t in pred:
                for u in pred[t]:
                    share = (sigma[u] / sigma[t]) * (1.0 + delta[t])
                    delta[u] += share
            if t != s:
                C[t] += delta[t]
    return C
                    
def eigenvector_centrality(G: AnyNxGraph) -> dict[Any, float]: 
    return nx.eigenvector_centrality(G)


def plot_centrality_measure(G: AnyNxGraph, measure: CentralityMeasure) -> None:
    values = measure(G)
    if values is not None:
        plot_graph(G, node_weights=values, figsize=(14, 8), name=measure.__name__)
    else:
        print(f"Implement {measure.__name__}")


if __name__ == "__main__":
    G = nx.karate_club_graph()
    
    plot_centrality_measure(G, closeness_centrality)
    plot_centrality_measure(G, betweenness_centrality)
    plot_centrality_measure(G, eigenvector_centrality)

