"""Hilbert space construction, coin operators, and flip-flop shift operator on irregular graphs.

Hilbert space convention (Mukai & Hatano, Phys. Rev. Research 2, 023378, 2020, Sec. II):
---------------------------------------------------------------------------------------
On an undirected graph G = (V, E) with N vertices and vertex degrees k_i = deg(i), the
total Hilbert space is the direct sum of local node spaces:

    H = H_0 (+) H_1 (+) ... (+) H_{N-1},   dim(H_i) = k_i,   D = dim(H) = sum_i k_i = 2|E|.

No zero-padding is used for irregular vertex degrees: each vertex i has a local coin space
H_i of exact dimension k_i, spanned by the directed-edge ("port") basis states

    |i -> j_0>, |i -> j_1>, ..., |i -> j_{k_i - 1}>

ordered according to ``graph.ports[i]``. Basis indices are packed contiguously per node,
so ``space.node_slices[i]`` slices the k_i basis components belonging to node i.

Operators:
  * Coin operator C = (+) C_i acts block-diagonally on each H_i (Fourier, Grover,
    weighted Grover, or user-supplied coin factory).
  * Flip-flop shift operator S maps |i -> j> |-> |j -> i> across every edge (i, j).
    This handles arbitrary irregular degrees and dangling bonds (degree-1 nodes) cleanly.
  * One-step unitary time evolution is U = S @ C.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

from dtqw.graph import CommunityGraph

CoinType = Literal["fourier", "grover", "weighted_grover", "weighted_phase_grover"]
CustomCoinFn = Callable[[int, int, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class HilbertSpace:
    """Index layout for the arc-based Hilbert space H = (+)_i H_i."""

    num_nodes: int
    dim: int
    degrees: np.ndarray
    node_slices: tuple[slice, ...]
    arcs: tuple[tuple[int, int], ...]
    arc_to_index: dict[tuple[int, int], int]

    def node_indices(self, node: int) -> range:
        sl = self.node_slices[node]
        return range(sl.start, sl.stop)


def build_hilbert_space(graph: CommunityGraph) -> HilbertSpace:
    """Build the contiguous node-x-port Hilbert space index map for ``graph``."""
    arcs: list[tuple[int, int]] = []
    arc_to_index: dict[tuple[int, int], int] = {}
    node_slices: list[slice] = []
    degrees = np.zeros(graph.num_nodes, dtype=int)

    offset = 0
    for i in range(graph.num_nodes):
        nbrs = graph.ports[i]
        k_i = len(nbrs)
        if k_i == 0:
            raise ValueError(
                f"Isolated node {i} (1-based {i + 1}) has degree 0; DTQW requires k_i >= 1."
            )
        degrees[i] = k_i
        node_slices.append(slice(offset, offset + k_i))
        for j in nbrs:
            if (i, j) in arc_to_index:
                raise ValueError(f"Duplicate directed arc {(i, j)} in graph.ports[{i}].")
            arc_to_index[(i, j)] = len(arcs)
            arcs.append((i, j))
        offset += k_i

    for i, j in arcs:
        if (j, i) not in arc_to_index:
            raise ValueError(
                f"Directed arc {(i, j)} has no reverse arc {(j, i)}; DTQW requires undirected arcs."
            )

    return HilbertSpace(
        num_nodes=graph.num_nodes,
        dim=offset,
        degrees=degrees,
        node_slices=tuple(node_slices),
        arcs=tuple(arcs),
        arc_to_index=arc_to_index,
    )


def fourier_coin(degree: int, phase: float = 2.0 * np.pi) -> np.ndarray:
    """Construct the k x k discrete Fourier transform (DFT) coin matrix (Mukai Eq. 10).

    Entry (a, b) is ``(1 / sqrt(k)) * exp(i * phase * a * b / k)`` for ``0 <= a, b < k``.
    Note that because rows/columns are indexed by the port order ``graph.ports[i]``,
    permuting a node's neighbor ordering changes the Fourier walk dynamics.
    """
    if degree <= 0:
        raise ValueError(f"degree must be >= 1, got {degree}.")
    if not np.isfinite(phase):
        raise ValueError(f"phase must be finite, got {phase!r}.")
    idx = np.arange(degree, dtype=float)
    angles = (phase / degree) * np.outer(idx, idx)
    mat = np.exp(1j * angles) / np.sqrt(degree)
    if not np.isclose(phase, 2.0 * np.pi, atol=1e-12):
        if not np.allclose(mat.conj().T @ mat, np.eye(degree, dtype=np.complex128), atol=1e-10):
            raise ValueError(
                f"fourier_coin(degree={degree}, phase={phase!r}) is not unitary; "
                "phase must be an integer multiple 2*pi*m with gcd(m, degree) == 1."
            )
    return mat


def grover_coin(degree: int, weights: np.ndarray | None = None) -> np.ndarray:
    """Construct the k x k Grover diffusion coin (Mukai Eq. 11) or its weighted generalization.

    Unweighted (``weights is None``):
        C^G_{a, b} = 2 / k - delta_{a, b} = 2 |u><u| - I_k,   |u> = (1/sqrt(k)) (1, ..., 1)^T.

    Weighted (``weights`` positive array of length k):
        C^G(w) = 2 |w><w| - I_k,   |w>_a = sqrt(w_a / sum_b w_b).

    Both forms are unitary, Hermitian, and invariant under port permutations.
    """
    if degree <= 0:
        raise ValueError(f"degree must be >= 1, got {degree}.")
    if weights is None:
        return (2.0 / degree) * np.ones((degree, degree), dtype=np.complex128) - np.eye(
            degree, dtype=np.complex128
        )

    w = np.asarray(weights, dtype=float)
    if w.shape != (degree,) or not np.all(np.isfinite(w)) or np.any(w <= 0.0):
        raise ValueError("weights must be a 1D finite strictly positive array of length `degree`.")
    amp = np.sqrt(w / np.sum(w)).astype(np.complex128)
    return 2.0 * np.outer(amp, amp.conj()) - np.eye(degree, dtype=np.complex128)


def weighted_phase_grover_coin(
    degree: int,
    weights: np.ndarray | None = None,
    theta: float = np.pi,
) -> np.ndarray:
    """Construct the generalized weighted Phase-Grover coin on a k-dimensional node space.

    For positive incident weights ``w_a > 0`` with node strength ``s = sum_a w_a`` and
    normalized weight vector ``|w>_a = sqrt(w_a / s)``:

        C^{(w)}(theta) = (1 - exp(i * theta)) |w><w| - I_k,   theta in (0, 2*pi).

    Properties:
      * Strictly unitary (``C^H C = I_k``) for all real ``theta``.
      * Invariant under arbitrary port permutations.
      * Reduces identically to standard Weighted Grover (Szegedy) ``2|w><w| - I_k``
        at ``theta = pi`` (since ``1 - exp(i*pi) = 2``).
    """
    if degree <= 0:
        raise ValueError(f"degree must be >= 1, got {degree}.")
    if not np.isfinite(theta):
        raise ValueError(f"theta must be finite, got {theta!r}.")
    if weights is None:
        amp = np.ones(degree, dtype=np.complex128) / np.sqrt(degree)
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != (degree,) or not np.all(np.isfinite(w)) or np.any(w <= 0.0):
            raise ValueError("weights must be a 1D finite strictly positive array of length `degree`.")
        amp = np.sqrt(w / np.sum(w)).astype(np.complex128)

    coeff = 1.0 - np.exp(1j * float(theta))
    return coeff * np.outer(amp, amp.conj()) - np.eye(degree, dtype=np.complex128)


def build_coin_operator(
    graph: CommunityGraph,
    space: HilbertSpace,
    coin: CoinType = "fourier",
    custom_coin_fn: CustomCoinFn | None = None,
    fourier_phase: float = 2.0 * np.pi,
    phase_theta: float = np.pi,
) -> np.ndarray:
    """Build the D x D block-diagonal coin operator C = C_0 (+) ... (+) C_{N-1}.

    Args:
        graph: Input ``CommunityGraph`` (supplies port order and optional edge weights).
        space: Precomputed ``HilbertSpace`` for ``graph``.
        coin: One of ``"fourier"``, ``"grover"``, ``"weighted_grover"``, or
            ``"weighted_phase_grover"``.
        custom_coin_fn: Optional hook ``fn(node_idx, degree, edge_weights) -> (k, k) unitary``
            overriding ``coin`` (useful for custom coins, phase disorder, or weighted models).
        fourier_phase: Phase angle theta in Mukai Eq. (10); defaults to 2*pi.
        phase_theta: Phase angle theta in ``(0, 2*pi)`` for ``"weighted_phase_grover"``
            (defaults to ``pi``, reducing to standard Weighted Grover).

    Returns:
        Complex128 unitary matrix of shape ``(D, D)``.
    """
    C = np.zeros((space.dim, space.dim), dtype=np.complex128)

    for i in range(space.num_nodes):
        sl = space.node_slices[i]
        k_i = int(space.degrees[i])
        nbr_weights = np.array([graph.weights[i, j] for j in graph.ports[i]], dtype=float)

        if custom_coin_fn is not None:
            block = np.asarray(custom_coin_fn(i, k_i, nbr_weights), dtype=np.complex128)
        elif coin == "fourier":
            block = fourier_coin(k_i, phase=fourier_phase)
        elif coin == "grover":
            block = grover_coin(k_i, weights=None)
        elif coin == "weighted_grover":
            block = grover_coin(k_i, weights=nbr_weights)
        elif coin == "weighted_phase_grover":
            block = weighted_phase_grover_coin(k_i, weights=nbr_weights, theta=phase_theta)
        else:
            raise ValueError(f"Unsupported coin type: {coin!r}")

        if block.shape != (k_i, k_i):
            raise ValueError(f"Coin block at node {i} must have shape {(k_i, k_i)}, got {block.shape}.")
        if not np.all(np.isfinite(block)):
            raise ValueError(f"Coin block at node {i} contains non-finite values.")
        if custom_coin_fn is not None or (
            coin == "fourier" and not np.isclose(fourier_phase, 2.0 * np.pi, atol=1e-12)
        ):
            if not np.allclose(block.conj().T @ block, np.eye(k_i, dtype=np.complex128), atol=1e-10):
                raise ValueError(f"Coin block at node {i} is not unitary.")
        C[sl, sl] = block

    return C


def build_shift_operator(space: HilbertSpace) -> np.ndarray:
    """Build the D x D flip-flop shift operator S (Mukai Eq. 8): S |i -> j> = |j -> i>."""
    S = np.zeros((space.dim, space.dim), dtype=np.complex128)
    for idx, (i, j) in enumerate(space.arcs):
        if (j, i) not in space.arc_to_index:
            raise ValueError(f"Reverse arc {(j, i)} missing from HilbertSpace.")
        rev_idx = space.arc_to_index[(j, i)]
        S[rev_idx, idx] = 1.0
    return S


def build_evolution_operator(
    graph: CommunityGraph,
    coin: CoinType = "fourier",
    custom_coin_fn: CustomCoinFn | None = None,
    fourier_phase: float = 2.0 * np.pi,
    phase_theta: float = np.pi,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, HilbertSpace]:
    """Construct (U, S, C, space) where U = S @ C is the one-step DTQW unitary."""
    space = build_hilbert_space(graph)
    C = build_coin_operator(
        graph=graph,
        space=space,
        coin=coin,
        custom_coin_fn=custom_coin_fn,
        fourier_phase=fourier_phase,
        phase_theta=phase_theta,
    )
    S = build_shift_operator(space)
    U = S @ C
    return U, S, C, space
