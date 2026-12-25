"""Multiscale heterogeneous-community graph generator with separated internal mixing times.

Builds a 60-node network with three communities of sizes ``(5, 15, 40)`` and strongly
separated internal diffusion/mixing times:
  * Small community  (n=5) : Complete graph K_5 (diameter = 1, fast mixing & fast leakage)
  * Medium community (n=15): Connected Watts-Strogatz (k=4, p=0.15)
  * Large community  (n=40): Connected sparse Watts-Strogatz ring lattice (k=4, p=0.08,
    bounded internal degree -> large diameter & slow internal mixing)
  * Bridges: 2-3 random inter-community edges between every pair of communities.
"""

from __future__ import annotations

from typing import Sequence

import networkx as nx
import numpy as np

from dtqw.graph import CommunityGraph, PortOrdering, from_adjacency_matrix


def _build_community_subgraph(
    size: int,
    role: str,
    seed: int,
) -> nx.Graph:
    """Build a connected internal subgraph with controlled diameter / mixing scale."""
    if role == "small" or size <= 6:
        return nx.complete_graph(size)
    if role == "medium":
        k = min(4, size - 1 if (size - 1) % 2 == 0 else size - 2)
        return nx.connected_watts_strogatz_graph(size, k=k, p=0.15, tries=200, seed=seed)
    if role == "large":
        k = min(4, size - 1 if (size - 1) % 2 == 0 else size - 2)
        return nx.connected_watts_strogatz_graph(size, k=k, p=0.08, tries=200, seed=seed)
    raise ValueError(f"Unknown community role: {role!r}")


def build_multiscale_network(
    sizes: Sequence[int] = (5, 15, 40),
    seed: int = 42,
    weighted: bool = True,
    bridges_per_pair: tuple[int, int] = (2, 3),
    intra_weight_range: tuple[float, float] = (0.6, 1.0),
    inter_weight_range: tuple[float, float] = (0.15, 0.30),
    port_ordering: PortOrdering = "weight_desc",
    self_loop_alpha: float = 0.0,
) -> tuple[CommunityGraph, dict[str, float]]:
    """Construct the multiscale heterogeneous-community benchmark network.

    Args:
        sizes: Sizes of the three communities ``(n_small, n_med, n_large)``; defaults to ``(5, 15, 40)``.
        seed: Random seed controlling Watts-Strogatz rewiring, bridge endpoints, and edge weights.
        weighted: If True, draws intra weights from ``intra_weight_range`` and inter bridge
            weights from ``inter_weight_range``. If False, all edges have weight 1.0.
        bridges_per_pair: Inclusive ``(min_bridges, max_bridges)`` drawn per community pair.
        intra_weight_range: ``(low, high)`` uniform range for intra-community edge weights.
        inter_weight_range: ``(low, high)`` uniform range for inter-community bridge weights.
        port_ordering: Port ordering strategy (default ``"weight_desc"``).
        self_loop_alpha: Optional lazy self-loop factor ``alpha >= 0``.

    Returns:
        ``(graph, diagnostics)`` where ``diagnostics`` includes per-community average
        shortest-path lengths and internal diameters.
    """
    if len(sizes) != 3:
        raise ValueError(f"Expected 3 community sizes (small, medium, large), got {sizes}.")

    rng = np.random.default_rng(seed)
    total_nodes = int(sum(sizes))
    W = np.zeros((total_nodes, total_nodes), dtype=float)

    roles = ("small", "medium", "large")
    role_labels = ("Small", "Medium", "Large")
    communities: dict[int, list[int]] = {}
    community_names: dict[int, str] = {}
    node_names: list[str] = []
    diag: dict[str, float] = {}

    offset = 0
    for cid, (n_c, role, r_lbl) in enumerate(zip(sizes, roles, role_labels)):
        sub_seed = int(rng.integers(0, 2**31 - 1))
        g_sub = _build_community_subgraph(int(n_c), role=role, seed=sub_seed)
        communities[cid] = list(range(offset, offset + int(n_c)))
        community_names[cid] = f"{r_lbl} (n={n_c})"
        for local_idx in range(int(n_c)):
            node_names.append(f"{r_lbl[0]}{local_idx + 1}")

        for u_loc, v_loc in g_sub.edges():
            u = offset + int(u_loc)
            v = offset + int(v_loc)
            w = (
                float(rng.uniform(intra_weight_range[0], intra_weight_range[1]))
                if weighted
                else 1.0
            )
            W[u, v] = W[v, u] = w

        diag[f"aspl_{role}"] = float(nx.average_shortest_path_length(g_sub))
        diag[f"diameter_{role}"] = float(nx.diameter(g_sub))
        diag[f"edges_{role}"] = float(g_sub.number_of_edges())
        offset += int(n_c)

    # Connect every pair of communities with 2-3 distinct random bridge edges
    b_min, b_max = bridges_per_pair
    num_bridges = 0
    for c1 in range(3):
        for c2 in range(c1 + 1, 3):
            n_b = int(rng.integers(b_min, b_max + 1))
            candidates = [(u, v) for u in communities[c1] for v in communities[c2]]
            chosen_idx = rng.choice(len(candidates), size=min(n_b, len(candidates)), replace=False)
            for idx in chosen_idx:
                u, v = candidates[int(idx)]
                w = (
                    float(rng.uniform(inter_weight_range[0], inter_weight_range[1]))
                    if weighted
                    else 1.0
                )
                W[u, v] = W[v, u] = w
                num_bridges += 1

    graph = from_adjacency_matrix(
        weight_matrix=W,
        communities=communities,
        port_ordering=port_ordering,
        seed=seed,
        self_loop_alpha=self_loop_alpha,
        node_names=node_names,
        community_names=community_names,
    )
    if not graph.is_connected():
        raise RuntimeError("Multiscale network unexpectedly disconnected.")

    diag["num_bridges"] = float(num_bridges)
    diag["num_edges"] = float(graph.num_edges)
    diag["hilbert_dim"] = float(graph.num_directed_edges)
    return graph, diag
