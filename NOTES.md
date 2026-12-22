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

---

## 8. Financial Correlation Stress-Test & Synthetic SNR Findings (Candid Assessment)

Empirical benchmarks on **60 liquid US equities across 6 GICS sectors** (`2022-01-04` to `2024-12-31`, $T_{\text{obs}} = 752$, cached in `data/us_sector_returns.csv`, `scripts/run_finance_stress_test.py`) and the **synthetic multi-factor SNR sweep** ($N=48$, 4 sectors, $\beta_m=0.6$, $\beta_s=0.5$, `scripts/run_snr_sweep.py`) give clear, nuanced answers to three core research questions:

### Q1. Does an untuned DTQW detect sectors on raw noisy correlation graphs?
- **Partially — and mostly thanks to MST + Top-$k$ sparsification, not the raw correlation matrix itself.** On **Stage 0** (raw Pearson correlation, strong market mode $\lambda_{\max} = 18.04$, mean off-diagonal correlation $0.279$, sparsified via MST $\cup$ Top-6), all models reach `ARI (Spectral) = 0.919, NMI = 0.939` once given $K=6$.
- **Without knowing $K$ (unsupervised Louvain), untuned Fourier fails badly:** Fourier (`weight_desc` and 10-seed `port-avg`) achieves only `ARI (Louvain) = 0.405` (collapsing 6 sectors into 3 macro-clusters) and weak block contrast (`2.09`), because it operates strictly on the unweighted graph topology and ignores edge-weight hierarchy.
- **Denoising (Stage 1: market residualization + Marchenko–Pastur RMT clipping at $\lambda_+ = 1.64$ yielding exactly 5 sector signal modes + $\gamma = 2$ sharpening) sharply improves every walk:** Spectral ARI rises from `0.919` to **`0.959`** (`NMI = 0.969`), Fourier contrast doubles (`2.09 → 4.18`), and Weighted Grover / Phase-Grover contrast jumps nearly 3× (`10.45 → 28.64–28.81`).

### Q2. Does Fourier still outperform Weighted Grover / Phase-Grover on noisy weighted graphs?
- **No — on weighted financial graphs, the Mukai toy-graph ordering reverses.**
  - On unweighted Mukai graphs, Fourier wins because Grover's $\pm 1$ degeneracy traps mass on the starting node (`SelfLoc = 2.58` vs Fourier `1.42`).
  - On **weighted** equity correlation graphs (Stage 0 and Stage 1), **Weighted Grover / Phase-Grover strictly outperforms or ties Fourier across every metric:** higher off-diagonal contrast (**28.6–28.8 vs. 4.18** on Stage 1), much stronger unsupervised Louvain recovery (**0.791 vs. 0.456**), **zero port-ordering ambiguity**, and ~2.5× faster execution (25× faster than 10-seed port-averaged Fourier). Even with high `SelfLoc (~6.4)`, zeroing the diagonal in kernel affinity $A = \frac{1}{2}(\bar{P} + \bar{P}^T)$ removes self-return bias and exposes clean weighted sector blocks.
- **Exact spectral finding on Generalized Weighted Phase-Grover $C_i^{(w)}(\theta) = (1 - e^{i\theta})|w_i\rangle\langle w_i| - I_{k_i}$:**
  - Because $C^{(w)}(\theta)$ is a **rank-1** reflector per node, on any connected non-bipartite simple graph its Dark Subspace $K^\perp = (\operatorname{span}(A_W, S A_W))^\perp$ has exact dimension $D - 2N + 1$ (e.g., $490 - 119 = 371 = 186 + 185$ on Stage 1, splitting into $+1$ $\ker(B)$ of dim $M - N + 1$ and $-1$ $\ker(|B|)$ of dim $M - N$; active Bright dim $= 2N - 1 = 119$) and satisfies $C^{(w)}(\theta)|\psi\rangle = -|\psi\rangle$ **independently of $\theta$**.
  - Sweeping $\theta \in (0, 2\pi)$ lifts only a single degeneracy inside the Bright subspace (`120 → 121` distinct eigenvalues out of `490`), and because $\Pi_{\text{dark},+} P_j |\pi\rangle = 0$ (zero Bright–Dark cross-interference at $\lambda = +1$), $\bar{P}(\infty; \theta)$ is smoothly $O((\theta - \pi)^2)$-continuous as $\theta \to \pi$ (`28.64` at $\theta = \pi$ vs. `28.81` for $\theta \neq \pi$). Likewise, uniform lazy self-loops ($w_{ii} = \alpha s_i$, $p_{\text{lazy}} = \alpha/(1+\alpha)$) leave $\Pi_{\text{dark},+}$ strictly invariant while expanding $\Pi_{\text{dark},-}$ by $N$.
  - **Implication for future coin design:** Lifting the $D - 2N + 1$ topological dark subspace while preserving weight sensitivity requires a higher-rank weighted coin or edge-dependent phase shifts $\theta_{ij}$ (not a uniform global phase $\theta$ on a rank-1 reflector).

### Q3. Does $\bar{P}(\infty)$ add value over Direct Spectral Clustering / Louvain on $W$, or where does it win/lose?
- **Where DTQW wins:** On **Stage 1** (RMT-cleaned, $\gamma=2$ sharpened weights), **Direct Spectral Clustering on $W$ degrades to `ARI = 0.831`** (`NMI = 0.900`) because power sharpening creates extreme local weight contrasts (`OffContr = 122`), whereas **infinite-time DTQW smoothing (`Fourier`, `Weighted Grover`, `Phase-Grover`) lifts Spectral ARI to `0.959` (+0.128 ARI)** without requiring a hand-tuned stopping horizon $T$ (unlike Classical RW, which achieves `0.959` Louvain ARI at oracle $T=3$ but drops to `0.791` at $T=15$ and collapses to flat $1/D$ as $T \to \infty$).
- **Where Direct Classical baselines win:**
  1. On **Stage 2 (Ledoit–Wolf Partial Correlation)**, **Direct Louvain on $W$ achieves a perfect `ARI = 1.000, NMI = 1.000`** (exact 6 sectors) and Direct Spectral gets `0.852` — beating every DTQW (`0.731–0.796`) and Classical RW (`0.808–0.846`). Sparse precision matrices already remove indirect paths, so multi-step walk diffusion blurs local sector boundaries.
  2. In the **Synthetic SNR Phase-Transition Sweep** ($N=48$, Stage 1 RMT), **all methods exhibit essentially the same detectability threshold** ($T_{\text{obs}}/N \approx 1.5 \to 2.5$: ARI jumps from `~0.72` to `0.977` and hits `1.000` at $T_{\text{obs}}/N \ge 4.0$). At the noisiest point ($T_{\text{obs}}/N = 1.5$), DTQWs (`0.718–0.721`) slightly edge out fixed-$T$ Classical RW (`0.687`) while matching Direct Spectral on $W$ (`0.731`).
  3. **Computational cost:** Dense $D \times D$ Schur decomposition scales as $O(D^3)$ (~0.2–0.5s for $N=60, D\approx 500$), versus `< 0.01s` for Direct $W$ clustering or Classical RW — making DTQW attractive primarily as a **horizon-free ($T \to \infty$) spectral smoothing kernel** on moderately sized, strongly weighted graphs rather than a drop-in speed replacement for Louvain on large precision matrices.

---

## 9. Lazy Self-Loops & Multiscale Heterogeneous-Community Findings

Two targeted follow-up experiments (`scripts/run_self_loop_sweep.py` and `scripts/run_multiscale_benchmark.py`) tested (1) whether lazy self-loops ($w_{ii} = \alpha s_i$) cure Weighted Grover's 5-vs-6 Louvain sector merge on the 60 US equities, and (2) whether time-scale-invariant $\bar{P}(\infty)$ genuinely outperforms every fixed stopping time $T$ of a Classical RW on a multiscale `[5, 15, 40]` network with strongly separated mixing times (`ASPL = 1.00, 2.07, 3.60`).

### Q1. Did `self_loop_alpha` fix Weighted Grover's 5-vs-6 Louvain merge on 60 US equities?
- **No — and the mechanism is diagnostic.** Sweeping $\alpha \in \{0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0\}$ on both Stage 1 (denoised) and Stage 0 (raw) leaves Weighted Grover's Louvain recovery completely unchanged at `#Louv = 5`, `ARI(Louv) = 0.791` (Stage 1) and `0.767` (Stage 0).
- **Why self-loops did not damp self-localization:** Adding a self-loop arc $|i \to i\rangle$ expands the Hilbert space by $N$ ($D: 490 \to 550$) while keeping the active Szegedy Bright subspace fixed at $2N - 1 = 119$ and $\Pi_{\text{dark},+}$ strictly invariant. Those extra $N$ dimensions feed the $-1$ dark subspace $\Pi_{\text{dark},-}$ (`185 → 245`), *increasing* self-localization (`SelfLoc: 6.37 → 8.42` at $\alpha = 0.05$, settling at `7.69` for $\alpha \ge 2$; raw return probability `0.358 → 0.407`) while nudging off-diagonal contrast slightly up (`28.64 → 29.51`).
- **Root cause of the 5-vs-6 merge:** Inspecting the Stage 1 Louvain clusters at $\alpha = 0$ shows four pure sectors (Energy 10/10, Financials 10/10, Utilities 10/10, Tech 10 + 1 Staples) and a single merged defensive cluster of **Healthcare (10) + Consumer Staples (9)**. This reflects genuine defensive-equity co-movement combined with Louvain's modularity resolution limit (Direct Louvain on $W$ produces the exact same 5-cluster merge). Raising Louvain's `resolution` slightly from `1.00` to `1.15–1.50` on the unmodified $\alpha = 0$ Weighted Grover matrix immediately splits Healthcare and Consumer Staples, lifting unsupervised Louvain ARI from `0.791` to **`0.959` (`#Louv = 6`, `NMI = 0.969`)**.

### Q2. On the multiscale `[5, 15, 40]` benchmark, does $\bar{P}(\infty)$ beat every fixed Classical RW $T$?
- **Yes — decisively on Spectral Clustering (`WorstF1`, `MacroF1`, global ARI) across BOTH weighted and unweighted graphs, while exposing an exact Pareto trade-off on unsupervised Louvain:**

| Multiscale `[5, 15, 40]` (15 seeds) | ARI (Spec) | WorstF1 (Spec) | MacroF1 (Spec) | ARI (Louv) | #Louv | Louv MacroF1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Weighted — Weighted Grover ($\alpha=0$)** | **0.925** | **0.896** | **0.945** | 0.401 | 5.2 | **0.850** |
| Weighted — Lazy Grover ($\alpha=0.5$) | 0.894 | 0.858 | 0.928 | 0.383 | 5.5 | 0.845 |
| Weighted — Best CRW by WorstF1 ($T=3$) | 0.652 | 0.448 | 0.734 | 0.354 | 5.8 | 0.832 |
| Weighted — Best CRW by LouvARI ($T=100$) | 0.625 | 0.418 | 0.721 | **0.802** | 2.3 | 0.597 |
| Weighted — Direct Baseline on $W$ | 0.688 | 0.515 | 0.765 | 0.313 | 6.5 | 0.806 |
| Weighted — Fourier (`weight_desc`) | 0.360 | 0.062 | 0.524 | 0.393 | 3.7 | 0.543 |
| **Unweighted — Lazy Grover ($\alpha=0.5$)** | **0.801** | **0.738** | **0.872** | 0.372 | 5.7 | 0.845 |
| **Unweighted — Grover ($\alpha=0$)** | **0.771** | **0.728** | **0.861** | 0.402 | 5.3 | **0.858** |
| Unweighted — Best CRW ($T \ge 2$) | 0.435 | 0.095 | 0.552 | 0.457 | 3.3 | 0.556 |
| Unweighted — Direct Baseline on $W$ | 0.398 | 0.074 | 0.544 | 0.312 | 6.6 | 0.808 |
| Unweighted — Fourier (`weight_desc`) | 0.414 | 0.054 | 0.534 | 0.423 | 3.5 | 0.549 |

- **Why Grover / Lazy Grover wins by 2× (weighted) to 8–10× (unweighted) on `WorstF1`:** Because the sparse 40-node Watts–Strogatz ring (`ASPL = 3.6–3.7`) has a weak internal bottleneck comparable to the 2–3 bridge edges leaving $K_5$, both Direct Spectral Clustering on $W$ and *every* diffusive Classical RW($T$) split the 40-node ring and swallow the 5-node clique (`F1(n=5) = 0.45` weighted, `0.08` unweighted). In Grover $\bar{P}(\infty)$, the cycle-localized $\pm 1$ eigenspace strongly amplifies the dense cliques/triangles of $K_5$ (`Contr(5) = 16.3` weighted, `13.6` unweighted) while coherent quantum transport simultaneously maintains connectivity across the sparse 40-node ring (`F1(40) = 0.946`, `F1(5) = 0.896`). Notice that **Fourier DTQW fails completely on $n=5$** (`F1(5) = 0.062` weighted, `0.054` unweighted) precisely because it lacks those cycle-localized eigenstates.
- **Exact Louvain Pareto trade-off:** At default `resolution = 1.0`, Louvain over-splits the long 40-node sparse ring on both Direct $W$ (`#Louv = 6.5`), short-$T$ CRW (`#Louv = 5.8`), and Weighted Grover (`#Louv = 5.2`, `ARI(Louv) = 0.401`), though Weighted Grover still achieves the highest `Louv MacroF1` (`0.850` weighted / `0.858` unweighted). Conversely, long-$T$ CRW ($T = 100$) achieves high global `ARI(Louv) = 0.802` *only* by smoothing the 40-node ring together at the cost of erasing the 5-node cluster (`#Louv = 2.3`, `Louv MacroF1 = 0.597`).
- **Role of lazy self-loops on unweighted multiscale topology:** On the harder **unweighted** multiscale graph, `Lazy Grover (alpha=0.5)` actually improves over standard Grover (`ARI: 0.771 → 0.801`, `F1(40): 0.868 → 0.898`, `WorstF1: 0.728 → 0.738`), whereas on the weighted version $\alpha = 0$ is already optimal (`0.925`).

---

## 10. Real-World SEC EDGAR Form 13F Institutional Co-Ownership Benchmark

Using live Form `13F-HR` long common-equity filings across **25 curated institutional managers** in 5 strategy archetypes (`34,530` positions, `9,033` unique CUSIPs, cached in `data/sec_13f_holdings.csv`, `scripts/run_13f_benchmark.py`), we tested a multiscale stock-stock co-ownership universe ($N = 82$: `44 Index_Core`, `14 Biotech_Clique`, `14 Tech_Growth_Clique`, `10 Value_Activist_Clique`) and a 25-manager portfolio overlap network.

### Q1. Does TF-IDF weighting on 13F filings act as the structural analogue to market-mode removal on correlation graphs?
- **Only partially — with an illuminating structural twist.**
  - Manager-breadth IDF ($\text{idf}_m = \log(1 + S_{\text{total}}/\text{breadth}_m)$) cuts Passive Giants' squared-energy share by **25×** (`0.046 → 0.0018`), increases Weighted Grover off-diagonal contrast (`3.06 → 3.35`), and sharpens Weighted Grover's Biotech crowded-trade purity (`F1(Biotech): 0.875 → 0.923`, 12/12 pure biotech cluster).
  - **However**, unlike market-mode removal on return correlations (which cleanly separates all 6 GICS sectors), down-weighting Passive Giants on 13F holdings *reduces* global `Index_Core` cohesion (`F1(Index): 0.646 → 0.581`, global Spectral ARI `0.289 → 0.222–0.263`). Why? In raw co-ownership, Vanguard/BlackRock/State Street are the exact universal holders that glue the 44 mega-cap `Index_Core` stocks together; once TF-IDF strips them out, mega-caps split according to their largest active hedge-fund owners (e.g., Berkshire Hathaway pulls `KO`, `V`, `AXP` into `Value_Activist_Clique`, while Tiger Cubs pull `AMZN`, `JPM`, `LRCX`, `LLY` into `Tech_Growth_Clique`).

### Q2. On real SEC 13F data, does Weighted Grover $\bar{P}(\infty)$ beat Classical RW, Fourier, and Direct $W$?
- **On the single truly disjoint specialist clique (`Biotech_Clique`), YES — on overlapping multi-style cliques, NO (Classical RW & Direct $W$ edge ahead on global Macro-F1):**
  - **Where Weighted Grover wins:** On Stage 1 TF-IDF, Weighted Grover ($\alpha = 0$ and Lazy $\alpha = 0.5$) achieves the **highest `F1(Biotech) = 0.923`** (12/12 pure biotech crowded trades, zero index contamination), beating every fixed-$T$ Classical RW (`0.875`, size 18 with 4 non-biotech stocks), Fourier (`0.875`), and Direct $W$ (`0.875`). It also retains ~2.4× higher off-diagonal contrast than Fourier (`3.35` vs. `1.38`).
  - **Where Classical RW / Direct $W$ win:** Because `Tech_Growth_Clique` and `Value_Activist_Clique` share heavy real-world mega-cap overlap with `Index_Core` (rather than forming topologically disjoint cliques like synthetic `[5, 15, 40]`), Weighted Grover's strong local localization (`SelfLoc = 24.9`) fragments `Tech_Growth_Clique` (`F1 = 0.474`, `MacroF1 = 0.626`), whereas Classical RW at `T = 40` and Direct Spectral on $W$ achieve `F1(Tech) = 0.667`, `WorstF1 = 0.581`, `MacroF1 = 0.678`.
  - **Manager-Manager (25 filers, 5 archetypes):** All models recover the same clean core structure (`ARI(Spec) = 0.302–0.323`), with `Direct on W` (`Louv ARI = 0.510`, `MacroF1 = 0.692`) and `Classical RW (T=3)` (`MacroF1 = 0.692`) slightly ahead of Weighted Grover (`MacroF1 = 0.639`, `Lazy Grover = 0.648`). Visually (`outputs/sec13f_manager_benchmark.png`), Weighted Grover isolates **Biotech Specialists (5/5)** and **Multi-Strat Pod Shops (`Citadel`, `D.E. Shaw`, `Millennium`)** cleanly, while `Tiger Cubs` and `Value/Activist` funds overlap genuinely across shared mega-cap compounders (`Lone Pine ↔ Baupost`, `Pershing Square ↔ Akre/Baupost`).

### Q3. Concrete Real-World Crowded-Trade Cliques Detected
- **Biotech Specialist Crowded Trades** (12/12 pure in Weighted Grover Stage 1): `INSMED INC`, `CELCUITY INC`, `SPYRE THERAPEUTICS INC`, `KODIAK SCIENCES INC`, `REVOLUTION MEDICINES INC` (plus `RHYTHM PHARMACEUTICALS INC`, `PROTAGONIST THERAPEUTICS INC` in CRW).
- **Concentrated Value / Activist Cluster** (10/10 Value/Activist stocks captured alongside Berkshire mega-cap anchors): `KKR & CO INC`, `MOODYS CORP`, `AMERICAN EXPRESS CO`, `RESTAURANT BRANDS INTL INC`, `BROOKFIELD CORP`, `LIVE NATION ENTERTAINMENT`, `CAPITAL ONE FINL CORP`, `SALESFORCE INC`, `LIBERTY LIVE HOLDINGS` (pulling Berkshire holdings `VISA INC`, `COCA COLA CO`, `AMAZON COM INC`).
- **Tech / Tiger-Cub Growth Cluster:** `CARVANA CO`, `SEA LTD`, `NU HLDGS LTD`, `THERMO FISHER SCIENTIFIC INC`, `DANAHER CORP` (blended with large Tiger-Cub positions in `LAM RESEARCH`, `UNITEDHEALTH`, `ELI LILLY`, `JPMORGAN`, `MORGAN STANLEY`).

---

## 11. Pre-Exposé Mathematical Verification, Exact $N \times N$ Szegedy Solver & Bright/Dark Ablation

See [`outputs/pre_expose_verification/VERIFICATION_REPORT.md`](outputs/pre_expose_verification/VERIFICATION_REPORT.md) and [`outputs/bright_dark_ablation.json`](outputs/bright_dark_ablation.json) (`src/dtqw/szegedy.py`, `scripts/run_pre_expose_verification.py`, `scripts/run_bright_dark_ablation.py`, `tests/test_pre_expose_verification.py`, 56 total unit tests) for the complete numerical audit covering:
1. Exact $O(N^3)$-time, $O(N^2)$-memory Szegedy solver matching dense $D \times D$ Schur decomposition to $\le 3 \times 10^{-12}$ (and independent brute-force $2M \times 2M$ checks to $\le 1.42 \times 10^{-15}$) while solving $N = 1000$ ($D = 121{,}134$) in **`1.20 s`** and **`238.7 MB`** RAM without Krylov approximations.
2. Exact Dark Subspace splitting $\dim(K^\perp) = D - 2N + 1 = (M - N + 1) + (M - N)$, exact Effective Resistance bridge $(\Pi_{\text{dark},+})_{ee} = 1 - w_e R_{\text{eff}}(e)$ (Foster's theorem), zero Bright–Dark cross-interference $\Pi_{\text{dark},+} P_j |\pi\rangle = 0$, and smooth $O((\theta-\pi)^2)$ Phase-Grover continuity.
3. Two-regime Bright vs. Dark ablation (`outputs/bright_dark_ablation.png`):
   - **Moderate coupling (`[5, 15, 40]`, Equity Stage 1):** Bright-only $|\psi_i^{(w)}\rangle$ ($\Pi_{\text{dark}}|\psi_i^{(w)}\rangle = 0$) achieves `ARI = 0.994, WorstF1 = 0.989` (and `incoherent_ports` gets `0.925 / 0.896`; `weighted_mixed` gets `1.000 / 1.000`), while Dark-only fails alone (`0.171`), proving the **coherent Bright Szegedy spectral kernel** drives the base multiscale gain over all 84 strength-normalized Classical/Lazy RW configs (`WorstF1 <= 0.472`) and dense $1/R_{\text{eff}}$ kernels (`0.738`).
   - **Strong bridge over-coupling ($w_{\text{out}}/w_{\text{in}} \ge 2.0$) & SEC 13F:** Bright-only (`ARI = 0.526/0.565`), `weighted_mixed` (`0.634/0.605`, injecting initial mass onto heavy bridges), and $1/R_{\text{eff}}$ (`0.357/0.274`) degrade, whereas full `incoherent_ports` ($\rho_i(0) = \frac{1}{d_i}P_i$) holds `ARI = 0.793/0.794` (`WorstF1 = 0.637/0.652`) and lifts SEC 13F `MacroF1` from `0.519` (Bright-only) / `0.493` (`weighted_mixed`, $1/R_{\text{eff}}$) to `0.626` (Dark-only `0.665`), confirming `incoherent_ports` as the cleanest default initialization.



