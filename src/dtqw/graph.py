"""Graph construction, port ordering, and null-model rewiring for DTQW experiments.

All internal node indices are 0-based (0..N-1). One-based labels (1..N) are kept
explicitly for plotting and cross-referencing with Mukai & Hatano (Phys. Rev.
Research 2, 023378, 2020).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence
import warnings

import networkx as nx
import numpy as np

PortOrdering = Literal["ascending", "geometric", "random", "degree_desc", "weight_desc"]

# Mukai & Hatano (2020), Fig. 3(a): three 7-node wheel communities (N = 21, |E| = 39, D = 78).
# 1-based bridge edges connecting the three communities in a triangle:
#   (7, 8)   : Community 1 <-> Community 2
#   (6, 20)  : Community 1 <-> Community 3
#   (14, 15) : Community 2 <-> Community 3
MUKAI_DEFAULT_BRIDGES_1BASED: tuple[tuple[int, int], ...] = (
    (7, 8),
    (6, 20),
    (14, 15),
)

DEFAULT_COMMUNITY_COLORS: dict[int, str] = {
    0: "#2b6cb0",  # Community 1 (blue)
    1: "#c53030",  # Community 2 (red)
    2: "#0d9488",  # Community 3 (teal)
}


@dataclass(frozen=True)
class CommunityGraph:
    """Undirected (optionally weighted) graph with community labels and port ordering.

    Attributes:
        num_nodes: Number of vertices N.
        edges: Canonical undirected edges (u, v) with 0 <= u < v < N.
        communities: Mapping from community id (0-based) to sorted 0-based node indices.
        node_to_community: Array of length N giving each node's community id.
        hubs: 0-based indices of designated hub vertices.
        weights: Symmetric (N, N) non-negative weight matrix (0 on diagonal and non-edges).
        ports: ``ports[i]`` is the ordered list of neighbors of node ``i``. This fixes the
            local coin basis ``|i -> j_0>, ..., |i -> j_{k_i - 1}>`` on ``H_i``.
        port_ordering: Strategy name used to order ``ports``.
        labels_1based: 1-based vertex labels used in plots and paper references.
        community_colors: Display hex colors keyed by community id.
        positions: Optional 2D layout coordinates (0-based node -> (x, y)) for plotting
            and geometric port ordering.
    """

    num_nodes: int
    edges: tuple[tuple[int, int], ...]
    communities: dict[int, tuple[int, ...]]
    node_to_community: np.ndarray
    hubs: tuple[int, ...]
    weights: np.ndarray
    ports: tuple[tuple[int, ...], ...]
    port_ordering: str = "ascending"
    labels_1based: tuple[int, ...] = field(default_factory=tuple)
    community_colors: dict[int, str] = field(default_factory=lambda: dict(DEFAULT_COMMUNITY_COLORS))
    positions: dict[int, tuple[float, float]] | None = None
    node_names: tuple[str, ...] | None = None
    community_names: dict[int, str] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.num_nodes, (int, np.integer)) or isinstance(self.num_nodes, bool) or self.num_nodes <= 0:
            raise ValueError(f"num_nodes must be a positive integer, got {self.num_nodes!r}.")

        N = int(self.num_nodes)
        if not self.labels_1based:
            object.__setattr__(self, "labels_1based", tuple(range(1, N + 1)))
        elif len(self.labels_1based) != N:
            raise ValueError(
                f"labels_1based must have length {N}, got {len(self.labels_1based)}."
            )

        # Validate weight matrix: square, finite, symmetric, non-negative
        W = np.asarray(self.weights, dtype=float)
        if W.ndim != 2 or W.shape != (N, N):
            raise ValueError(f"weights must have shape {(N, N)}, got {W.shape}.")
        if not np.all(np.isfinite(W)):
            raise ValueError("weights must contain only finite values.")
        if not np.allclose(W, W.T, atol=1e-12):
            raise ValueError("weights must be symmetric.")
        if np.any(W < 0.0):
            raise ValueError(
                f"weights must be non-negative (min entry={float(np.min(W)):.3e})."
            )

        # Validate edges: canonical (0 <= u <= v < N), unique, exact match with weights > 0
        edge_set: set[tuple[int, int]] = set()
        expected_nbrs: list[set[int]] = [set() for _ in range(N)]
        for edge in self.edges:
            if len(edge) != 2:
                raise ValueError(f"Each edge must be a 2-tuple, got {edge!r}.")
            u, v = int(edge[0]), int(edge[1])
            if not (0 <= u <= v < N):
                raise ValueError(
                    f"Edge {(u, v)} must satisfy 0 <= u <= v < {N}."
                )
            if (u, v) in edge_set:
                raise ValueError(f"Duplicate edge {(u, v)} in CommunityGraph.edges.")
            if W[u, v] <= 0.0 or W[v, u] <= 0.0:
                raise ValueError(
                    f"Edge {(u, v)} listed in edges has non-positive weight ({W[u, v]}, {W[v, u]})."
                )
            edge_set.add((u, v))
            expected_nbrs[u].add(v)
            if u != v:
                expected_nbrs[v].add(u)

        nz_u, nz_v = np.where(np.triu(W) > 0.0)
        weight_edge_set = {(int(u), int(v)) for u, v in zip(nz_u, nz_v)}
        if weight_edge_set != edge_set:
            missing = sorted(weight_edge_set - edge_set)
            extra = sorted(edge_set - weight_edge_set)
            raise ValueError(
                f"Inconsistency between edges and positive weights: "
                f"missing from edges={missing[:5]}, extra in edges={extra[:5]}."
            )

        # Validate ports: length N, no duplicates, exact match with incident edges
        if len(self.ports) != N:
            raise ValueError(f"ports must have length {N}, got {len(self.ports)}.")
        for i, nbrs in enumerate(self.ports):
            if len(set(nbrs)) != len(nbrs):
                raise ValueError(f"Duplicate port entries at node {i}: {nbrs!r}.")
            port_set = {int(j) for j in nbrs}
            if port_set != expected_nbrs[i]:
                raise ValueError(
                    f"ports[{i}]={nbrs!r} does not match incident edges {sorted(expected_nbrs[i])}."
                )

        # Validate community assignments: exact disjoint partition of 0..N-1 matching node_to_community
        ntc = np.asarray(self.node_to_community, dtype=int)
        if ntc.ndim != 1 or ntc.shape[0] != N:
            raise ValueError(
                f"node_to_community must have shape ({N},), got {ntc.shape}."
            )
        seen_nodes: set[int] = set()
        for cid, members in self.communities.items():
            if len(set(members)) != len(members):
                raise ValueError(f"Duplicate node entries in community {cid}: {members!r}.")
            for node in members:
                node_int = int(node)
                if not (0 <= node_int < N):
                    raise ValueError(
                        f"Community {cid} contains out-of-range node {node_int} (N={N})."
                    )
                if node_int in seen_nodes:
                    raise ValueError(
                        f"Node {node_int} appears in multiple communities (overlapping partition)."
                    )
                seen_nodes.add(node_int)
        if len(seen_nodes) != N:
            missing_nodes = sorted(set(range(N)) - seen_nodes)
            raise ValueError(
                f"communities must partition all {N} nodes; missing nodes={missing_nodes[:5]}."
            )
        for i in range(N):
            cid = int(ntc[i])
            if cid not in self.communities or i not in self.communities[cid]:
                raise ValueError(
                    f"node_to_community[{i}]={cid} is inconsistent with communities mapping."
                )

        if self.node_names is not None and len(self.node_names) != N:
            raise ValueError(
                f"node_names must have length {N}, got {len(self.node_names)}."
            )

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    @property
    def num_directed_edges(self) -> int:
        return int(np.sum(self.degrees))

    @property
    def degrees(self) -> np.ndarray:
        return np.array([len(nbrs) for nbrs in self.ports], dtype=int)

    @property
    def strengths(self) -> np.ndarray:
        """Weighted degree (sum of incident edge weights) for each node."""
        return self.weights.sum(axis=1)

    @property
    def adjacency(self) -> np.ndarray:
        """Unweighted binary simple adjacency matrix (self-loops excluded)."""
        A = (self.weights > 0).astype(float)
        np.fill_diagonal(A, 0.0)
        return A

    @property
    def self_loop_alphas(self) -> np.ndarray:
        """Per-node laziness ratio ``alpha_i = w_ii / sum_{j != i} w_ij`` (0 if ``w_ii == 0``, ``inf`` if pure loop)."""
        diag = np.diag(self.weights)
        off_strengths = self.weights.sum(axis=1) - diag
        alphas = np.zeros(self.num_nodes, dtype=float)
        has_off = off_strengths > 0.0
        alphas[has_off] = diag[has_off] / off_strengths[has_off]
        pure_loop = (~has_off) & (diag > 0.0)
        alphas[pure_loop] = np.inf
        return alphas

    def is_connected(self) -> bool:
        return nx.is_connected(self.to_networkx())

    def to_networkx(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(range(self.num_nodes))
        for u, v in self.edges:
            g.add_edge(u, v, weight=float(self.weights[u, v]))
        return g


def _mukai_2d_positions() -> dict[int, tuple[float, float]]:
    """Deterministic 2D coordinates mimicking Mukai & Hatano (2020) Fig. 3(a).

    Three 7-node wheels arranged in an equilateral triangle so that the bridge
    edges (7, 8), (6, 20), and (14, 15) sit cleanly along the inner triangle.
    """
    r = 1.0
    centers = {
        0: (-1.95, 1.15),   # Community 1 (top-left, blue)
        1: (1.95, 1.15),    # Community 2 (top-right, red)
        2: (0.0, -2.05),    # Community 3 (bottom, teal)
    }

    pos: dict[int, tuple[float, float]] = {}

    # Community 1: hub 1 (idx 0), outer cycle 2-3-4-5-6-7-2
    # Place 7 facing right toward 8, and 6 facing bottom-right toward 20.
    cx, cy = centers[0]
    pos[0] = (cx, cy)
    c1_ring_1based = [7, 2, 3, 4, 5, 6]
    c1_angles = np.deg2rad([0, 60, 120, 180, 240, 300])
    for node_1b, ang in zip(c1_ring_1based, c1_angles):
        pos[node_1b - 1] = (cx + r * float(np.cos(ang)), cy + r * float(np.sin(ang)))

    # Community 2: hub 13 (idx 12), outer cycle 8-9-10-11-12-14-8
    # Place 8 facing left toward 7, and 14 facing bottom-left toward 15.
    cx, cy = centers[1]
    pos[12] = (cx, cy)
    c2_ring_1based = [8, 9, 10, 11, 12, 14]
    c2_angles = np.deg2rad([180, 120, 60, 0, -60, -120])
    for node_1b, ang in zip(c2_ring_1based, c2_angles):
        pos[node_1b - 1] = (cx + r * float(np.cos(ang)), cy + r * float(np.sin(ang)))

    # Community 3: hub 21 (idx 20), outer cycle 15-16-17-18-19-20-15
    # Place 15 facing top-right toward 14, and 20 facing top-left toward 6.
    cx, cy = centers[2]
    pos[20] = (cx, cy)
    c3_ring_1based = [15, 16, 17, 18, 19, 20]
    c3_angles = np.deg2rad([60, 0, -60, -120, 180, 120])
    for node_1b, ang in zip(c3_ring_1based, c3_angles):
        pos[node_1b - 1] = (cx + r * float(np.cos(ang)), cy + r * float(np.sin(ang)))

    return pos


def _canonical_ccw_angle(dx: float, dy: float, tol: float = 1e-12) -> float:
    """Canonical CCW angle in ``(-pi, pi]`` immune to ``±pi`` / ``±0`` branch-cut noise."""
    ang = float(np.arctan2(dy, dx))
    if ang <= -np.pi + tol or ang >= np.pi - tol:
        return float(np.pi)
    if abs(ang) <= tol:
        return 0.0
    return ang


def _compute_ports(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    port_ordering: PortOrdering = "ascending",
    positions: dict[int, tuple[float, float]] | None = None,
    weights: np.ndarray | None = None,
    seed: int | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Assign a deterministic neighbor port ordering for every node."""
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        adj[u].append(v)
        if u != v:
            adj[v].append(u)

    degrees = [len(nbrs) for nbrs in adj]
    if port_ordering == "random":
        if seed is None or isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("port_ordering='random' requires an explicit integer `seed`.")
        rng = np.random.default_rng(int(seed))
    else:
        rng = None

    ports: list[tuple[int, ...]] = []
    for i in range(num_nodes):
        nbrs = sorted(adj[i])
        if port_ordering == "ascending":
            ordered = nbrs
        elif port_ordering == "geometric":
            if positions is None:
                raise ValueError("port_ordering='geometric' requires node positions.")
            xi, yi = positions[i]
            ordered = sorted(
                nbrs,
                key=lambda j: (_canonical_ccw_angle(positions[j][0] - xi, positions[j][1] - yi), j),
            )
        elif port_ordering == "degree_desc":
            ordered = sorted(nbrs, key=lambda j: (-degrees[j], j))
        elif port_ordering == "weight_desc":
            if weights is None:
                ordered = sorted(nbrs, key=lambda j: (-degrees[j], j))
            else:
                ordered = sorted(nbrs, key=lambda j: (-float(weights[i, j]), -degrees[j], j))
        elif port_ordering == "random":
            assert rng is not None
            perm = rng.permutation(len(nbrs))
            ordered = [nbrs[idx] for idx in perm]
        else:
            raise ValueError(f"Unknown port_ordering: {port_ordering!r}")
        ports.append(tuple(ordered))
    return tuple(ports)


def build_mukai_three_community_graph(
    bridge_edges_1based: Sequence[tuple[int, int]] | None = None,
    port_ordering: PortOrdering = "ascending",
    seed: int | None = None,
    edge_weights: dict[tuple[int, int], float] | None = None,
    allow_disconnected: bool = False,
) -> CommunityGraph:
    """Build the 21-node, 3-community prototypical network from Mukai & Hatano (2020) Fig. 3(a).

    Topology (1-based labels):
      - Community 1 (blue): nodes 1..7, hub 1 connected to 2..7, outer cycle 2-3-4-5-6-7-2
      - Community 2 (red):  nodes 8..14, hub 13 connected to 8..12,14, outer cycle 8-9-10-11-12-14-8
      - Community 3 (teal): nodes 15..21, hub 21 connected to 15..20, outer cycle 15-16-17-18-19-20-15
      - Inter-community bridges (default): (7, 8), (6, 20), (14, 15) -> N = 21, |E| = 39, D = 78.

    Args:
        bridge_edges_1based: Optional custom 1-based inter-community edges. Defaults to
            Mukai & Hatano Fig. 3(a)'s ``((7, 8), (6, 20), (14, 15))``.
        port_ordering: Neighbor port order per node (``"ascending"``, ``"geometric"``,
            or ``"random"``). Note that Fourier coin dynamics depend on this ordering.
        seed: RNG seed used only when ``port_ordering == "random"``.
        edge_weights: Optional mapping ``(u_1based, v_1based) -> positive weight`` to
            override default unit weights (hook for weighted/financial networks).
        allow_disconnected: If False (default), raises ValueError if the resulting graph
            is disconnected.

    Returns:
        A populated ``CommunityGraph`` instance using 0-based internal indexing.
    """
    num_nodes = 21
    raw_edges_1based: list[tuple[int, int]] = []

    # Community 1: hub 1, outer cycle 2-3-4-5-6-7-2
    c1_ring = [2, 3, 4, 5, 6, 7]
    for v in c1_ring:
        raw_edges_1based.append((1, v))
    for idx in range(len(c1_ring)):
        raw_edges_1based.append((c1_ring[idx], c1_ring[(idx + 1) % len(c1_ring)]))

    # Community 2: hub 13, outer cycle 8-9-10-11-12-14-8
    c2_ring = [8, 9, 10, 11, 12, 14]
    for v in c2_ring:
        raw_edges_1based.append((13, v))
    for idx in range(len(c2_ring)):
        raw_edges_1based.append((c2_ring[idx], c2_ring[(idx + 1) % len(c2_ring)]))

    # Community 3: hub 21, outer cycle 15-16-17-18-19-20-15
    c3_ring = [15, 16, 17, 18, 19, 20]
    for v in c3_ring:
        raw_edges_1based.append((21, v))
    for idx in range(len(c3_ring)):
        raw_edges_1based.append((c3_ring[idx], c3_ring[(idx + 1) % len(c3_ring)]))

    bridges = MUKAI_DEFAULT_BRIDGES_1BASED if bridge_edges_1based is None else bridge_edges_1based
    for u, v in bridges:
        raw_edges_1based.append((u, v))

    # Deduplicate and canonicalize to 0-based (u < v)
    edge_set: set[tuple[int, int]] = set()
    for u1, v1 in raw_edges_1based:
        if u1 == v1:
            raise ValueError(f"Self-loop ({u1}, {v1}) is not allowed.")
        if not (1 <= u1 <= num_nodes and 1 <= v1 <= num_nodes):
            raise ValueError(f"Edge ({u1}, {v1}) out of 1..{num_nodes} range.")
        u0, v0 = u1 - 1, v1 - 1
        edge_set.add((min(u0, v0), max(u0, v0)))

    edges = tuple(sorted(edge_set))

    weights = np.zeros((num_nodes, num_nodes), dtype=float)
    for u, v in edges:
        w = 1.0
        if edge_weights is not None:
            if (u + 1, v + 1) in edge_weights:
                w = float(edge_weights[(u + 1, v + 1)])
            elif (v + 1, u + 1) in edge_weights:
                w = float(edge_weights[(v + 1, u + 1)])
        if w <= 0.0:
            raise ValueError(f"Edge weight for ({u + 1}, {v + 1}) must be positive, got {w}.")
        weights[u, v] = w
        weights[v, u] = w

    communities = {
        0: tuple(range(0, 7)),    # 1..7
        1: tuple(range(7, 14)),   # 8..14
        2: tuple(range(14, 21)),  # 15..21
    }
    node_to_community = np.zeros(num_nodes, dtype=int)
    for cid, nodes in communities.items():
        for node in nodes:
            node_to_community[node] = cid

    hubs = (0, 12, 20)  # 1-based: 1, 13, 21
    positions = _mukai_2d_positions()
    ports = _compute_ports(
        num_nodes=num_nodes,
        edges=edges,
        port_ordering=port_ordering,
        positions=positions,
        weights=weights,
        seed=seed,
    )

    graph = CommunityGraph(
        num_nodes=num_nodes,
        edges=edges,
        communities=communities,
        node_to_community=node_to_community,
        hubs=hubs,
        weights=weights,
        ports=ports,
        port_ordering=port_ordering,
        labels_1based=tuple(range(1, num_nodes + 1)),
        community_colors=dict(DEFAULT_COMMUNITY_COLORS),
        positions=positions,
    )

    if not allow_disconnected and not graph.is_connected():
        raise ValueError(
            "Constructed graph is disconnected. Check bridge_edges_1based "
            f"(received {list(bridges)})."
        )

    return graph


def from_adjacency_matrix(
    weight_matrix: np.ndarray,
    communities: dict[int, Sequence[int]] | None = None,
    hubs: Sequence[int] | None = None,
    port_ordering: PortOrdering = "ascending",
    seed: int | None = None,
    threshold: float = 0.0,
    self_loop_alpha: float = 0.0,
    keep_self_loops: bool = False,
    node_names: Sequence[str] | None = None,
    community_names: dict[int, str] | None = None,
) -> CommunityGraph:
    """Construct a CommunityGraph from an arbitrary symmetric non-negative weight matrix.

    Designed as a direct extension hook for financial correlation, exposure, or
    empirical adjacency matrices.

    Args:
        weight_matrix: Symmetric (N, N) non-negative matrix; entries <= ``threshold`` are dropped.
        communities: Optional community partition (0-based indices). Defaults to one
            single community containing all nodes.
        hubs: Optional 0-based hub indices. Defaults to empty tuple.
        port_ordering: Neighbor port ordering (``"ascending"``, ``"degree_desc"``,
            ``"weight_desc"``, or ``"random"``).
        seed: Explicit integer RNG seed required when ``port_ordering == "random"``.
        threshold: Minimum strictly positive weight to include an edge (must be >= 0).
        self_loop_alpha: Optional lazy self-loop factor ``alpha >= 0``. When ``alpha > 0``,
            adds a self-loop ``(i, i)`` of weight ``w_ii = alpha * s_i`` where
            ``s_i = sum_{j != i} w_ij``. Defaults to ``0.0`` (simple graph).
        keep_self_loops: If True, preserves positive diagonal entries of ``weight_matrix``
            as explicit self-loops (mutually exclusive with ``self_loop_alpha > 0``).
            If False (default) and ``weight_matrix`` contains positive diagonal entries,
            emits a ``UserWarning`` before zeroing them.
        node_names: Optional display labels (e.g., ticker symbols) for each node.
        community_names: Optional mapping from community id to display name (e.g., sector).
    """
    W = np.asarray(weight_matrix, dtype=float)
    if W.ndim != 2 or W.shape[0] != W.shape[1] or W.shape[0] == 0:
        raise ValueError(f"weight_matrix must be non-empty square, got shape {W.shape}.")
    if not np.all(np.isfinite(W)):
        raise ValueError("weight_matrix must contain only finite values.")
    if not np.allclose(W, W.T, atol=1e-12):
        raise ValueError("weight_matrix must be symmetric.")
    if np.any(W < 0.0):
        raise ValueError(
            f"weight_matrix must be non-negative (min entry={float(np.min(W)):.3e})."
        )
    if threshold < 0.0:
        raise ValueError(f"threshold must be >= 0, got {threshold}.")
    if self_loop_alpha < 0.0:
        raise ValueError(f"self_loop_alpha must be >= 0, got {self_loop_alpha}.")
    if keep_self_loops and self_loop_alpha > 0.0:
        raise ValueError("Cannot specify both keep_self_loops=True and self_loop_alpha > 0.")

    # Enforce exact symmetry after passing atol=1e-12 validation
    W_sym = 0.5 * (W + W.T)
    num_nodes = W_sym.shape[0]
    cleaned = np.where(W_sym > threshold, W_sym, 0.0)
    diag_entries = np.diag(cleaned).copy()
    has_user_loops = bool(np.any(diag_entries > 0.0))

    if has_user_loops and not keep_self_loops:
        warnings.warn(
            "weight_matrix contains positive diagonal self-loops; dropping them "
            "(pass keep_self_loops=True to preserve or self_loop_alpha > 0 to synthesize lazy loops).",
            UserWarning,
            stacklevel=2,
        )
        np.fill_diagonal(cleaned, 0.0)
    elif not keep_self_loops:
        np.fill_diagonal(cleaned, 0.0)

    edges_list: list[tuple[int, int]] = []
    for u in range(num_nodes):
        for v in range(u + 1, num_nodes):
            if cleaned[u, v] > 0.0:
                edges_list.append((u, v))

    if keep_self_loops:
        for i in range(num_nodes):
            if cleaned[i, i] > 0.0:
                edges_list.append((i, i))
    elif self_loop_alpha > 0.0:
        nonloop_strengths = cleaned.sum(axis=1)
        for i in range(num_nodes):
            w_ii = float(self_loop_alpha * nonloop_strengths[i])
            if w_ii > 0.0:
                cleaned[i, i] = w_ii
                edges_list.append((i, i))

    edges = tuple(sorted(edges_list))

    if communities is None:
        comm_map = {0: tuple(range(num_nodes))}
    else:
        comm_map = {}
        for cid, nodes in communities.items():
            nodes_list = [int(n) for n in nodes]
            if len(set(nodes_list)) != len(nodes_list):
                raise ValueError(f"Duplicate node entries in community {cid}.")
            comm_map[cid] = tuple(sorted(nodes_list))

    node_to_comm = np.full(num_nodes, -1, dtype=int)
    for cid, nodes in comm_map.items():
        for node in nodes:
            if not (0 <= node < num_nodes):
                raise ValueError(
                    f"Community {cid} contains out-of-range node {node} (N={num_nodes})."
                )
            if node_to_comm[node] >= 0:
                raise ValueError(
                    f"Node {node} belongs to multiple communities ({node_to_comm[node]} and {cid})."
                )
            node_to_comm[node] = cid
    if np.any(node_to_comm < 0):
        raise ValueError("Every node must belong to a community.")

    ports = _compute_ports(
        num_nodes=num_nodes,
        edges=edges,
        port_ordering=port_ordering,
        positions=None,
        weights=cleaned,
        seed=seed,
    )

    return CommunityGraph(
        num_nodes=num_nodes,
        edges=edges,
        communities=comm_map,
        node_to_community=node_to_comm,
        hubs=tuple(hubs) if hubs is not None else (),
        weights=cleaned,
        ports=ports,
        port_ordering=port_ordering,
        node_names=tuple(node_names) if node_names is not None else None,
        community_names=dict(community_names) if community_names is not None else None,
    )


def add_lazy_self_loops(
    graph: CommunityGraph,
    self_loop_alpha: float = 0.0,
    seed: int | None = None,
) -> CommunityGraph:
    """Return a copy of ``graph`` with lazy self-loops ``w_ii = alpha * s_i`` (``alpha >= 0``).

    When ``self_loop_alpha == 0.0``, returns a copy without self-loops (or unchanged if
    none exist). Self-loops are excluded when computing the base node strength ``s_i``.
    """
    if self_loop_alpha < 0.0:
        raise ValueError(f"self_loop_alpha must be >= 0, got {self_loop_alpha}.")

    W = graph.weights.copy()
    np.fill_diagonal(W, 0.0)
    base_edges = [(u, v) for u, v in graph.edges if u != v]

    if self_loop_alpha > 0.0:
        nonloop_strengths = W.sum(axis=1)
        for i in range(graph.num_nodes):
            w_ii = float(self_loop_alpha * nonloop_strengths[i])
            if w_ii > 0.0:
                W[i, i] = w_ii
                base_edges.append((i, i))

    edges = tuple(sorted(base_edges))
    if graph.port_ordering == "random":
        ports = tuple(
            tuple(
                [int(j) for j in graph.ports[i] if int(j) != i]
                + ([i] if W[i, i] > 0.0 else [])
            )
            for i in range(graph.num_nodes)
        )
    else:
        ports = _compute_ports(
            num_nodes=graph.num_nodes,
            edges=edges,
            port_ordering=graph.port_ordering,  # type: ignore[arg-type]
            positions=graph.positions,
            weights=W,
            seed=seed,
        )
    return CommunityGraph(
        num_nodes=graph.num_nodes,
        edges=edges,
        communities=graph.communities,
        node_to_community=graph.node_to_community.copy(),
        hubs=graph.hubs,
        weights=W,
        ports=ports,
        port_ordering=graph.port_ordering,
        labels_1based=graph.labels_1based,
        community_colors=dict(graph.community_colors),
        positions=graph.positions,
        node_names=graph.node_names,
        community_names=dict(graph.community_names) if graph.community_names is not None else None,
    )


def with_port_ordering(
    graph: CommunityGraph,
    port_ordering: PortOrdering,
    seed: int | None = None,
) -> CommunityGraph:
    """Return a copy of ``graph`` with recomputed local neighbor port orderings."""
    new_ports = _compute_ports(
        num_nodes=graph.num_nodes,
        edges=graph.edges,
        port_ordering=port_ordering,
        positions=graph.positions,
        weights=graph.weights,
        seed=seed,
    )
    return CommunityGraph(
        num_nodes=graph.num_nodes,
        edges=graph.edges,
        communities=graph.communities,
        node_to_community=graph.node_to_community.copy(),
        hubs=graph.hubs,
        weights=graph.weights.copy(),
        ports=new_ports,
        port_ordering=port_ordering,
        labels_1based=graph.labels_1based,
        community_colors=dict(graph.community_colors),
        positions=graph.positions,
        node_names=graph.node_names,
        community_names=dict(graph.community_names) if graph.community_names is not None else None,
    )


def rewire_degree_preserving(
    graph: CommunityGraph,
    nswap: int | None = None,
    seed: int = 42,
    port_ordering: PortOrdering = "ascending",
) -> CommunityGraph:
    """Create a connected degree-preserving null-model graph via double-edge swaps.

    Only defined for connected, unweighted simple graphs (all edge weights == 1.0,
    no self-loops): unweighted double-edge swaps cannot preserve vertex strengths on
    weighted graphs. Preserves the exact degree of every vertex, community labels,
    ``node_names``, and ``community_names``.
    """
    if any(u == v for u, v in graph.edges):
        raise ValueError(
            "rewire_degree_preserving does not support graphs with self-loops."
        )
    edge_weights = [float(graph.weights[u, v]) for u, v in graph.edges]
    if edge_weights and not np.allclose(edge_weights, 1.0, atol=1e-12):
        raise ValueError(
            "rewire_degree_preserving only supports unweighted simple graphs "
            "(all edge weights must equal 1.0)."
        )
    if not graph.is_connected():
        raise ValueError(
            "rewire_degree_preserving requires a connected graph."
        )

    g_nx = graph.to_networkx()
    swaps = 5 * graph.num_edges if nswap is None else nswap

    # connected_double_edge_swap preserves connectivity and exact degree sequence.
    nx.connected_double_edge_swap(g_nx, nswap=swaps, seed=seed)

    new_edges = tuple(sorted((min(u, v), max(u, v)) for u, v in g_nx.edges()))
    new_weights = np.zeros((graph.num_nodes, graph.num_nodes), dtype=float)
    for u, v in new_edges:
        new_weights[u, v] = 1.0
        new_weights[v, u] = 1.0

    new_ports = _compute_ports(
        num_nodes=graph.num_nodes,
        edges=new_edges,
        port_ordering=port_ordering,
        positions=graph.positions if port_ordering == "geometric" else None,
        weights=new_weights,
        seed=seed,
    )

    return CommunityGraph(
        num_nodes=graph.num_nodes,
        edges=new_edges,
        communities=graph.communities,
        node_to_community=graph.node_to_community.copy(),
        hubs=graph.hubs,
        weights=new_weights,
        ports=new_ports,
        port_ordering=port_ordering,
        labels_1based=graph.labels_1based,
        community_colors=dict(graph.community_colors),
        positions=graph.positions,
        node_names=graph.node_names,
        community_names=dict(graph.community_names) if graph.community_names is not None else None,
    )
