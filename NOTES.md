# Operator Conventions & Ambiguities in Mukai & Hatano (2020)

This note documents the exact conventions implemented in this prototype against Kanae Mukai & Naomichi Hatano, *"Discrete-time quantum walk on complex networks for community detection"* (*Phys. Rev. Research* **2**, 023378, 2020; arXiv:2005.13104), highlighting subtle points worth double-checking with your supervisor before extending to finite-time windows, decoherence, or financial graphs.

---

## 1. Bridge Edges of the 21-Node Prototypical Graph (Important Check)

- **Prompt specification:** `(7, 8), (6, 14), (20, 15)`
- **Mukai & Hatano (2020) Fig. 3(a):** `(7, 8), (6, 20), (14, 15)`

Because `(20, 15)` is already part of Community 3's outer 6-cycle (`15-16-17-18-19-20-15`), using `(7, 8), (6, 14), (20, 15)` leaves Community 3 completely disconnected from Communities 1 and 2 and produces $|E| = 38$, $D = 76$.

Using Mukai & Hatano Fig. 3(a)'s bridges `(7, 8), (6, 20), (14, 15)` gives a connected, 3-fold symmetric triangle of communities with **$N = 21$, $|E| = 39$, $D = 78$** and reproduces the exact Grover $\pm 1$ eigenvalue multiplicities reported in Fig. 3(c) (**20** for $+1$ and **18** for $-1$). The code defaults to `(7, 8), (6, 20), (14, 15)` and exposes `bridge_edges_1based` in `build_mukai_three_community_graph()` so any variant can be tested.

---

## 2. Hilbert Space & Degree Handling

Mukai & Hatano (Sec. II, Eqs. 1–9) use the **arc-based (port-labeled) Hilbert space** without zero-padding:
$$\mathcal{H} = \bigoplus_{i=1}^{N} \mathcal{H}_i, \qquad \dim(\mathcal{H}_i) = k_i = \deg(i), \qquad D = \sum_{i=1}^{N} k_i = 2|E|.$$
Each basis state $|i \to j\rangle$ sits on node $i$ pointing along the directed edge toward neighbor $j$. The flip-flop shift $S |i \to j\rangle = |j \to i\rangle$ (Eq. 8) naturally supports arbitrary irregular degrees and dangling (degree-1) vertices without padding or ancilla states, and $U = S C$ with $C = \bigoplus_i C_i$.

---

## 3. Port Ordering Sensitivity of the Fourier Coin

In Mukai & Hatano Eq. (10), the local Fourier coin is
$$(C_i^F)_{a, b} = \frac{1}{\sqrt{k_i}} \exp\!\left(i \frac{2\pi a b}{k_i}\right), \qquad a, b \in \{0, \dots, k_i - 1\}.$$
The authors explicitly note after Eq. (10) that *"the numbering of the neighboring nodes $\{j_1, \dots, j_{k_i}\}$ is arbitrary but does affect the dynamics"*, without specifying which port ordering produced Fig. 4. In contrast, the Grover coin $C_i^G = \frac{2}{k_i}\mathbf{1}\mathbf{1}^T - I_{k_i}$ (Eq. 11) is strictly invariant under port permutations.

Empirical sensitivity on the 21-node network (`init="incoherent_ports"`, `normalization="target_degree"`, 50 random seeds via `scripts/run_port_ordering_sweep.py`):

| Port ordering | Distinct evals | Off-diag contrast ratio | Mod-like | Mukai Acc ($q = 1/78$) | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ascending` (sorted neighbor IDs) | 78 / 78 | 2.67 | 0.2523 | 0.986 | 1.000 |
| `geometric` (CCW angle around node) | 78 / 78 | 3.19 | 0.2963 | 0.986 | 1.000 |
| `degree_desc` (neighbor degree desc.) | 78 / 78 | 2.86 | 0.2710 | 0.981 | 1.000 |
| `random` (50 seeds, mean ± std) | 78.0 / 78 (all 50) | **2.71 ± 0.24** `[2.09, 3.22]` | **0.2558 ± 0.0214** | **0.9837 ± 0.0039** `[0.971, 0.990]` | **1.000** |
| **Port-averaged $\langle\bar{P}_{\text{random}}\rangle$** (50 seeds) | — | **2.69** | **0.2559** | **0.986** | **1.000** |
| `grover` (port-invariant control) | 26 / 78 | 3.89 | 0.3708 | 0.957 | 0.905 |

Key takeaways from the 50-seed sweep (`outputs/port_ordering_sensitivity.png`):
- **Spectral non-degeneracy is completely robust:** all 50 random seeds yield `78 / 78` distinct eigenvalues.
- **Matrix-level and contrast variance is non-trivial:** off-diagonal contrast varies by >50% from worst to best seed (`2.09` to `3.22`), with mean relative Frobenius matrix dispersion $\|\bar{P}^{(s)} - \langle\bar{P}\rangle\|_F / \|\langle\bar{P}\rangle\|_F = 10.7\%$ and max entrywise $\sigma[\bar{P}] = 0.00488$ (concentrated on the diagonal / local rim of degree-3 non-bridge nodes, while hubs and inter-community entries stay stable). Notice `geometric` sits near the top (~98th percentile) of random orderings.
- **Threshold classification stays remarkably stable on the clean toy graph:** even the worst random seed (`0.971` accuracy, `1.000` recall) still outperforms port-invariant Grover (`0.957` accuracy, `0.905` recall). However, on noisier financial correlation graphs closer to the detectability limit, a ~10% Frobenius perturbation can flip boundary assets.
- **Practical fix for real/financial graphs:** either sort ports deterministically by edge weight (`port_ordering="weight_desc"`, now implemented in `graph.py`) or average $\bar{P}(\infty)$ over an ensemble of random port permutations ($\langle\bar{P}\rangle$), which restores permutation invariance and recovers `Acc(q) = 0.986`.

**Question for supervisor:** On real non-planar financial networks (e.g., S&P 500 sector ETFs / RMT-filtered correlation graphs), should we benchmark `weight_desc` port sorting against port-permutation averaging $\langle\bar{P}\rangle$ (and against permutation-invariant weighted Grover / Szegedy walks)?

---

## 4. Coin Initialization: Incoherent Port Average vs. Coherent Superposition

Mukai & Hatano Eq. (13) defines the transition probability from node $i$ to node $l$ as an **incoherent uniform average** over single-port initial states $|i \to j\rangle$:
$$p(i \to l; t) = \frac{1}{k_i} \sum_{m=1}^{k_l} \sum_{j=1}^{k_i} \left|\langle l \to m | U^t | i \to j \rangle\right|^2 = \operatorname{Tr}\!\left(P_l \, U^t \rho_i U^{-t}\right), \qquad \rho_i = \frac{1}{k_i} P_i.$$
An alternative convention in the DTQW literature prepares a **coherent pure superposition** $|\psi_i(0)\rangle = \frac{1}{\sqrt{k_i}} \sum_{j=1}^{k_i} |i \to j\rangle$ (implemented here as `init="uniform_superposition"`).

Key differences observed on the 21-node graph (`port_ordering="ascending"`):
- `incoherent_ports` (Mukai Eq. 13): guarantees exact matrix symmetry $\bar{P}(i \to l) = \bar{P}(l \to i)$ under target-degree normalization and achieves **98.6%** threshold accuracy.
- `uniform_superposition`: introduces cross-port interference terms at $t=0$, breaks $\bar{P}(i \to l) = \bar{P}(l \to i)$ symmetry, and lowers threshold accuracy to **93.3%**.

**Question for supervisor:** Confirm whether future experiments should keep Mukai's incoherent port average $\rho_i = \frac{1}{k_i} P_i$ (ideal for symmetric similarity matrices and clustering) or also benchmark pure coherent initial states.

---

## 5. Normalization of $\bar{P}$ and Community Threshold $q$

- **Raw $\bar{p}(i \to l)$ (Eq. 15, Fig. 4a):** row-stochastic ($\sum_l \bar{p}(i \to l) = 1$), roughly proportional to target degree $k_l$, which makes hubs (nodes 1, 13, 21) stand out as bright vertical columns.
- **Target-degree normalized $\bar{P}(i \to l) = \bar{p}(i \to l) / k_l$ (Eqs. 17–18, Fig. 4b):** divides out target degree bias so the stationary classical random walk $\pi_l = k_l / D$ collapses to the flat constant $q = 1 / D = 1 / 78 \approx 0.01282$ (Eq. 20), and Fourier community blocks sit in the $\sim 0.015\text{–}0.05$ range (colorbar `0..0.06`).
- **Weighted-graph ambiguity:** On weighted networks (e.g., financial exposure/correlation graphs), dividing by unweighted degree $k_l$ vs. weighted node strength $s_l = \sum_m w_{lm}$ is a modeling choice. Both `degrees` and `strengths` hooks are built into `normalize_transition_matrix()`.

---

## 6. Degenerate Eigenspaces in $\bar{P}(\infty)$

Mukai & Hatano Eq. (15) writes
$$\bar{p}(i \to l) = \frac{1}{k_i} \sum_{\mu=1}^{D} \sum_{m=1}^{k_l} \sum_{j=1}^{k_i} |\langle l \to m | \mu \rangle|^2 |\langle \mu | i \to j \rangle|^2,$$
which relies on Eq. (16), $\lim_{T\to\infty} \frac{1}{T}\sum_{t=0}^{T-1} e^{i(\theta_\mu - \theta_\nu)t} = \delta_{\mu\nu}$. That assumption holds for the Fourier walk on the 21-node graph (78 distinct eigenvalues within double precision), but **fails** whenever $U$ has degenerate eigenvalues — notably the Grover walk ($\lambda = +1$ has multiplicity 20, $\lambda = -1$ has multiplicity 18).

For general unitaries with degeneracies, the exact basis-independent limit is the orthogonal eigenprojector sum:
$$\bar{p}(i \to l) = \sum_{\alpha} \operatorname{Tr}\!\left(P_l \, \Pi_\alpha \rho_i \Pi_\alpha\right) \xrightarrow{\rho_i = P_i / k_i} \frac{1}{k_i} \sum_{\alpha} \|\Pi_\alpha^{(l, i)}\|_F^2,$$
where $\Pi_\alpha = \sum_{\mu \in \mathcal{E}_\alpha} |\mu\rangle\langle\mu|$ projects onto each eigenspace cluster $\mathcal{E}_\alpha$ (clustered on the unit circle with chordal tolerance `deg_tol = 1e-9` from a unitary Schur decomposition `scipy.linalg.schur`).

On the 21-node graph, the naive Eq. (15) sum differs from the true $\lim_{T\to\infty} \bar{P}(T)$ for Grover by $\|\bar{P}_{\text{exact}} - \bar{P}_{\text{naive}}\|_F \approx 0.215$. Furthermore, near-degenerate eigenvalues (gap $\Delta\theta \ll 1$) govern the $O(1 / (T \Delta\theta))$ convergence timescale of finite-time averages $\bar{P}(T)$ — worth monitoring if you later analyze finite-time windows or symmetric/weighted financial graphs.

---

## 7. Ready Extension Hooks in This Prototype

- **Weighted / financial graphs:** `from_adjacency_matrix(W, ...)` builds a `CommunityGraph` from any symmetric non-negative correlation/exposure matrix; `coin="weighted_grover"` or `custom_coin_fn(node, degree, edge_weights)` plugs edge weights directly into the coin blocks.
- **Finite-time windows:** `finite_time_average(U, space, T, include_t0=...)` uses exact spectral geometric summation for fast sweeps over arbitrary $T$ without iterative drift.
- **Noise / decoherence:** Initial states are already formulated as local density matrices $\rho_i$, making it straightforward to replace unitary evolution $U \rho U^\dagger$ with a Lindblad / Kraus dephasing channel (e.g., projective coin decoherence with rate $p$) to interpolate continuously between Fourier DTQW and classical random walk.
