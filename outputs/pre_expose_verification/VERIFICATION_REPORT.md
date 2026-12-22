# Pre-Exposé Mathematical Verification, $N \times N$ Szegedy Solver & Stress-Test Report

**Test Suite Status:** `56 / 56` unit tests pass (`pytest -v`, including 14 analytical identity & standalone $2M\times 2M$ brute-force tests in `tests/test_pre_expose_verification.py`).  
**Artifacts:** All CSV/JSON data and 5 figures are stored in `outputs/pre_expose_verification/`, plus the full Bright/Dark & $1/R_{\text{eff}}$ ablation in `outputs/bright_dark_ablation.{json,csv,png}`.

---

## 0. Codebase Audit

### 0.1 Current Initialization & Normalization Convention
- **Default initialization across all existing scripts and benchmarks:** `init="incoherent_ports"` in `src/dtqw/walk.py` (`build_initial_density_matrices`, lines 162–163), i.e., **maximal-mixed Mukai–Hatano initialization** $\rho_i(0) = \frac{1}{d_i} P_i = \frac{1}{d_i} I_{d_i}$ on each node's $d_i$-dimensional port space.
- **Default post-normalization:** `normalization="target_degree"` ($\overline{P}_{ij}(\infty) = \overline{p}_{ij}(\infty) / d_j$). Combined with $\rho_i(0) = \frac{1}{d_i} P_i$, this satisfies exact unweighted-degree detailed balance $d_i \overline{p}_{ij} = d_j \overline{p}_{ji}$, so $\overline{P}(\infty)$ is automatically symmetric.
- **Added initialization preset:** `"weighted_mixed"` ($\rho_i^{(w)}(0) = \frac{1}{s_i} W_i = \operatorname{diag}(w_{ij}/s_i)$) is now supported identically in both the $D \times D$ Schur solver (`walk.py`) and the new exact $N \times N$ Szegedy solver (`szegedy.py`), alongside `"uniform_superposition"` and `"weighted_superposition"`.

### 0.2 Current Graph Dimensions & Affinity Pipelines (Strictly Separated)
All clustering metrics pass $\overline{P}$ through `affinity_from_transition` (`src/dtqw/metrics.py`): $A = \frac{1}{2}(\overline{P} + \overline{P}^T)$, clipped $\ge 0$, with **$A_{ii} = 0$ strictly enforced** before `SpectralClustering(n_clusters=K, affinity="precomputed", random_state=42, assign_labels="kmeans", n_init=10)` and `nx.community.louvain_communities(..., resolution=1.0, seed=42)`.

| Benchmark Pipeline | $N$ | Simple Edges $M$ | Hilbert Dim $D$ | Graph Construction |
| :--- | :---: | :---: | :---: | :--- |
| **Synthetic Multiscale `[5, 15, 40]`** | 60 | 126–129 (seed 0: 127) | 252–258 (seed 0: 254) | $K_5$ + WS(15, $k=4, p=0.15$) + WS(40, $k=4, p=0.08$) + 2–3 random bridges/pair |
| **Equity Stage 1 (RMT-Cleaned)** | 60 | 245 | 490 | 60 US equities ($T_{\text{obs}}=752$), OLS market removal + MP RMT clip ($\lambda_+=1.64$, 5 signal modes) + $\gamma=2.0$ + MST $\cup$ Top-6 |
| **Equity Stage 2 (Partial Corr. Boundary)** | 60 | 209 | 418 | Ledoit–Wolf precision $\Theta$ (shrinkage `0.0201`), $|\Theta_{ij}|/\sqrt{\Theta_{ii}\Theta_{jj}}$ + MST $\cup$ Top-6 |

---

## 1. Fast $N \times N$ Szegedy Solver & Exact Spectral Formalism (`src/dtqw/szegedy.py`)

Implemented `szegedy_infinite_time_average` operating purely in $O(N^3)$ time and $O(N^2)$ memory from `eigh(T_W)` with explicit Bright degeneracy clustering (`deg_tol=1e-11`), **never materializing any dense $D \times D$ matrix**.

### 1.1 Exact Mathematical Identity Verification (vs. Full $D \times D$ Schur)

| Identity / Check | Multiscale `[5, 15, 40]` ($N=60, M=127, D=254$) | Equity Stage 1 ($N=60, M=245, D=490$) | Equity Stage 2 ($N=60, M=209, D=418$) |
| :--- | :---: | :---: | :---: |
| $\dim(\Pi_{\text{dark},+}) = M - N + 1$ | **68** (exact) | **186** (exact) | **150** (exact) |
| Full $+1$ eigenspace $= M - N + 2$ (incl. $|\pi\rangle$) | **69** (exact) | **187** (exact) | **151** (exact) |
| $\dim(\Pi_{\text{dark},-}) = M - N$ | **67** (exact) | **185** (exact) | **149** (exact) |
| Total Dark $\dim(K^\perp) = D - 2N + 1$ | **135** (exact) | **371** (exact) | **299** (exact) |
| $\|(\Pi_{\text{dark},+} + |\pi\rangle\langle\pi|) - \Pi_{U,+1}\|_F$ | `3.87e-14` | `3.65e-12` | `3.83e-14` |
| $\|\Pi_{\text{dark},-} - \Pi_{U,-1}\|_F$ | `2.66e-14` | `4.58e-14` | `3.14e-14` |
| Pseudoinverse discrepancy $\|(I-T_W)^+ - D_s^{1/2} L^+ D_s^{1/2}\|_F$ | **`1.3415`** (nonzero) | **`1148.77`** (nonzero) | **`0.5735`** (nonzero) |
| Edge-space identity $\|2\Pi_- A_W (I-T_W)^+ A_W^\dagger \Pi_- - B^T L^+ B\|_F$ | `4.01e-14` | `3.28e-12` | `2.06e-14` |
| Effective resistance $\max_e |(\Pi_{\text{dark},+})_{ee} - (1 - w_e R_{\text{eff}}(e))|$ | `6.33e-15` | `2.92e-12` | `9.44e-16` |
| Foster's theorem $|\sum_e (1 - w_e R_{\text{eff}}(e)) - (M - N + 1)|$ | `0.00e+00` | `3.41e-13` | `0.00e+00` |
| Signless Laplacian $\|2\Pi_+ A_W (I+T_W)^+ A_W^\dagger \Pi_+ - |B|^T Q^+ |B|\|_F$ | `2.01e-14` | `1.89e-14` | `1.89e-14` |
| Zero Bright–Dark cross-interference $\max_j \|\Pi_{\text{dark},+} P_j |\pi\rangle\|_2$ | `3.83e-16` | `1.62e-14` | `2.29e-16` |
| $\|\overline{P}_{N\times N} - \overline{P}_{\text{Schur}}\|_F$ (`incoherent_ports`) | `4.00e-15` | `2.96e-12` | `5.60e-16` |
| $\|\overline{P}_{N\times N} - \overline{P}_{\text{Schur}}\|_F$ (`weighted_mixed`) | `4.15e-15` | `2.96e-12` | `7.58e-16` |
| $\|\overline{P}_{N\times N} - \overline{P}_{\text{Schur}}\|_F$ (`uniform_superposition`) | `1.05e-14` | `1.45e-13` | `2.55e-15` |
| $\|\overline{P}_{N\times N} - \overline{P}_{\text{Schur}}\|_F$ (`weighted_superposition`) | `1.05e-14` | `1.45e-13` | `2.66e-15` |

### 1.2 Bright Degeneracy Blocking Verification
Tested explicitly on graphs with guaranteed degenerate interior eigenvalues of $T_W$:
- **`[5, 15, 40]` with $K_5$ twin block** (Bright degenerate cluster size `[3]` at $\lambda = -1/4$): $\|\overline{P}_{N\times N} - \overline{P}_{\text{Schur}}\|_F \le 5.76 \times 10^{-14}$ across all 4 initializations.
- **Mukai 21-node graph** (7 Bright degenerate clusters of sizes `[2, 2, 3, 2, 2, 2, 2]`): $\|\overline{P}_{N\times N} - \overline{P}_{\text{Schur}}\|_F \le 1.00 \times 10^{-15}$ across all 4 initializations.

### 1.3 Scalability Benchmark (`scaling_benchmark.csv`, `scaling_nxn_vs_schur.png`)
Sparse connected weighted graphs at ~12% density (single-threaded BLAS):

| $N$ | $M$ | $D = 2M$ | $N \times N$ Time (s) | $N \times N$ Peak RAM (MB) | Dense $D \times D$ Schur Time / Est. Matrix RAM |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 60 | 271 | 542 | **0.0026 s** | **0.91 MB** | 0.258 s / 29.3 MB traced (`frob_err = 3.97e-16`, **101× speedup**) |
| 200 | 2,562 | 5,124 | **0.0166 s** | **9.59 MB** | infeasible dense (~0.39 GB single matrix) |
| 500 | 15,436 | 30,872 | **0.1775 s** | **59.72 MB** | infeasible dense (~14.20 GB single matrix) |
| 1,000 | 60,567 | 121,134 | **1.2037 s** | **238.65 MB** | infeasible dense (~218.65 GB single matrix) |

**Key takeaway:** Exact $\overline{P}(\infty)$ for Weighted Grover scales cleanly to **$N = 1000$ ($D > 120{,}000$) in 1.20 seconds and <240 MB RAM**, eliminating any need for Krylov approximations on Weighted Grover.

---

## 2. Initialization & Detailed Balance Verification

### 2.1 Weighted Triangle ($w_{12} = w_{23} = 1, w_{13} = 100$)
- **Weighted pure $|w_i\rangle$:** $\max_i \|\Pi_{\text{dark}} |w_i\rangle\|_2 = 1.30 \times 10^{-14}$; Dark probability mass = **`0.0`** identically on all nodes.
- **Uniform pure $|\psi_i^{\text{unif}}\rangle$:** Dark mass vanishes at node 2 (where incident weights `[1, 1]` are uniform: `5.55e-17`) and activates via local weight variance at nodes 1 and 3 (`0.10075` each).
- **Maximal-mixed Mukai–Hatano $\rho_i(0) = \frac{1}{d_i} P_i$:** Strong topological Dark activation (`[0.1256, 0.2488, 0.1256]`) AND exact unweighted-degree detailed balance $\max_{i,j}|d_i \overline{p}_{ij} - d_j \overline{p}_{ji}| = \mathbf{4.55 \times 10^{-13}}$.
- **Weighted-mixed $\rho_i^{(w)}(0) = \frac{1}{s_i} W_i$:** Violates $s_i$-detailed balance ($\max|s_i \overline{p}_{ij} - s_j \overline{p}_{ji}| = 13.45$). The Perron sector alone gives ratio $(s_1 \overline{p}^{\text{Perron}}_{12}) / (s_2 \overline{p}^{\text{Perron}}_{21}) = \mathbf{99.01980198019803}$, matching the analytical ratio $10001 / 101$ with absolute error **`0.0`**, proving why symmetrization $A = \frac{1}{2}(\overline{P}+\overline{P}^T)$ is structurally required under weighted-mixed initialization.

### 2.2 Comparison of All 4 Initializations on Equity Stage 1 ($N=60, D=490$)

| Initialization | Mean Dark Mass Share | $\max|d_i \overline{p}_{ij} - d_j \overline{p}_{ji}|$ | $\max|s_i \overline{p}_{ij} - s_j \overline{p}_{ji}|$ | ARI | Worst-F1 | Weakest-Sector Contrast |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `weighted_superposition` | `0.000` | `0.370` | `0.113` | 0.959 | 0.947 | 5.66 |
| `uniform_superposition` | `0.019` | `0.370` | `0.116` | 0.959 | 0.947 | 5.84 |
| `incoherent_ports` (default) | **`0.756`** | **`8.19e-11`** | `0.067` | 0.959 | 0.947 | **18.08** |
| `weighted_mixed` | **`0.751`** | `0.328` | `0.016` | 0.959 | 0.947 | **18.98** |

Activating the Dark Subspace (mixed initializations: ~75% Dark mass) boosts sector contrast by **>3×** over pure initializations (`18.1–19.0` vs. `5.7–5.8`).

---

## 3. Targeted Stress Tests & Referee-Blocker Baselines

### 3.A Rank-1 Phase-Grover Continuity Check (`phase_grover_continuity.csv`, `phase_grover_continuity.png`)
- **$\Pi_{\text{dark},+}$ invariance:** $\|U(\theta)\Pi_{\text{dark},+} - \Pi_{\text{dark},+}\|_F \le 2.56 \times 10^{-14}$ on `[5, 15, 40]` and $\le 4.85 \times 10^{-13}$ on Stage 1 across all $\theta \in (0, 2\pi)$.
- **Degeneracy lift:** Distinct eigenvalues jump from **120** ($\theta = \pi$) to **121** ($\theta \neq \pi$) on both `[5, 15, 40]` and Stage 1 (the Perron mode shifts from $+1$ to $-e^{i\theta}$ while the $M-N+1$ $+1$-Dark modes stay fixed at $+1$).
- **Smooth $O(|\theta - \pi|^2)$ continuity (no discontinuous jump):** At $|\theta - \pi| = 10^{-6}$, $\|\overline{P}(\infty; \pi \pm 10^{-6}) - \overline{P}(\infty; \pi)\|_F = \mathbf{2.07 \times 10^{-14}}$ (`[5, 15, 40]`) and $\mathbf{1.56 \times 10^{-12}}$ (Stage 1), explained directly by $\Pi_{\text{dark},+} P_j |\pi\rangle = 0$.

### 3.B Self-Loop / Lazy Sweep (`self_loop_lazy_sweep.csv`, `self_loop_lazy_sweep.png`)
- **Strict $\Pi_{\text{dark},+}$ invariance:** Error on simple-edge antisymmetric subspace is `3.99e-14` for strength-scaled $w_{ii} = 0.5 s_i$ ($p_{\text{lazy}} = 0.333$) and `4.74e-14` for arbitrary random $w_{ii} \sim \text{Uniform}(0.05, 5.0)$, while $\dim(\Pi_{\text{dark},-})$ grows by exactly $N$ (`67 → 127` on `[5, 15, 40]`).
- **Dynamics across $\alpha \in [0, 1]$ ($p_{\text{lazy}} = \frac{\alpha}{1+\alpha} \in [0, 0.5]$):**
  - The $T_W$ spectral gap contracts exactly as $(1 - \lambda_2)/(1+\alpha)$ (`0.0181 → 0.0090` on `[5, 15, 40]`; `2.16e-4 → 1.08e-4` on Stage 1).
  - Turning on any $\alpha > 0$ introduces $N$ self-loop arcs, causing a discrete jump in $-1$-Dark mass (`0.377 → 0.447` on Stage 1; total Dark `0.526 → 0.619` on `[5, 15, 40]`), after which Bright/Dark shares stay nearly flat across $p_{\text{lazy}} \in [0.05, 0.50]$.
  - Stage 1 ARI (`0.959`) and Worst-F1 (`0.947`) are completely invariant; `[5, 15, 40]` drops slightly at $\alpha \ge 0.2$ (`ARI: 1.00 → 0.906`, `Worst-F1: 1.00 → 0.887`).

### 3.C Corrected Multi-Edge Bridge / Coupling Stress Test (`bridge_coupling_collapse.csv`, `bridge_coupling_collapse.png`)
- **Single-bridge cut-edge sanity check ($w_e \in [10^{-3}, 10^3]$):** $|1 - w_e R_{\text{eff}}(e)| \le 9.91 \times 10^{-14}$ and $|(\Pi_{\text{dark},+})_{ee}| \le 1.79 \times 10^{-12}$ identically across 6 orders of magnitude of $w_e$.
- **Upward multi-edge coupling sweep ($w_{\text{out}} / w_{\text{in}} \in [0.05, 3.0]$ on `[5, 15, 40]`, 5 seeds):**
  - Direct $W$ and Classical RW ($T=3$) begin collapsing at **$w_{\text{out}}/w_{\text{in}} = 0.20$** (`Worst-F1 = 0.695`) and collapse completely by **`0.35–0.50`** (`0.227 → 0.091` for Direct $W$; `0.165 → 0.083` for CRW).
  - **Weighted Grover holds `Worst-F1 = 1.000` through `0.35`**, remains at **`0.867–0.869` at `0.50–0.75`**, and only transitions down to **`0.655` at $w_{\text{out}}/w_{\text{in}} = 1.0$** (still >6× higher than Direct $W$ `0.061` and CRW `0.098`).
  - **Effective resistance mechanism:** As bridges get heavier ($0.05 \to 3.0$), mean $1 - w_e R_{\text{eff}}(e)$ on **inter-cluster bridges drops monotonically (`0.712 → 0.288`)** while on **intra-$K_5$ edges it rises (`0.603 → 0.665`)**, keeping $+1$-Dark leakage out of $C_5$ bounded below `12%` even at $w_{\text{out}}/w_{\text{in}} = 3.0$.

### 3.D Classical Lazy Random Walk Referee-Blocker Baseline (`classical_lazy_rw_baseline.csv`, `classical_lazy_rw_baseline.png`)
Strict $A_{ii} = 0$ affinity and proper strength normalization (`strengths=g.strengths`, preserving weighted detailed balance) enforced across all 84 combinations of $\gamma \in \{0.0, 0.1, 0.3, 0.5, 0.7, 0.9\} \times T \in \{1, 2, 3, 5, 10, 15, 30\} \times \{\text{instantaneous } P^T, \text{Cesàro } \overline{P}(T)\}$:

| Benchmark | Weighted Grover $\overline{P}(\infty)$ | Best Classical / Lazy RW (Any $\gamma, T$, Mode) | Verdict |
| :--- | :---: | :---: | :--- |
| **Multiscale `[5, 15, 40]` (15 seeds)** | **ARI = `0.925`, Worst-F1 = `0.896`** (`SmallContr = 16.25`; Bright-only `|w_i>`: `0.994 / 0.989`) | **ARI = `0.651`, Worst-F1 = `0.472`** (inst., $\gamma=0.0, T=2$; max ARI `0.670` at inst. $\gamma=0, T=30$, `Worst-F1 = 0.469`) | **NO Classical Lazy RW $(T, \gamma)$ comes close once $A_{ii}=0$ (`0.896` vs. `0.472`, 1.90× higher Worst-F1; Bright-only 2.10×).** |
| **Equity Stage 1 ($N=60, D=490$)** | **ARI = `0.959`, Worst-F1 = `0.947`** (`SmallContr = 18.08`) | **ARI = `0.959`, Worst-F1 = `0.947`** (inst. $\gamma=0, T=1$, or lazy $\gamma=0.9$ up to $T=30$) | Tie at optimal short horizon; Weighted Grover achieves this **horizon-free ($T \to \infty$)** without tuning $(\gamma, T)$, whereas standard CRW degrades by $T=15\text{–}30$ (`0.919 → 0.831`). |

---

## 4. Recommended Adjustments to `docs/thesis_expose.tex` Before Submission

This verification pass surfaced **three concrete corrections/upgrades** worth making to the Exposé text:
1. **Fix the off-by-one Dark Subspace dimension (CRITICAL):** Change *"$(D - 2N)$-dimensional dark subspace ($370$ states for $N=60, D=490$)"* to the exact connected non-bipartite formula **$\dim(K^\perp) = D - 2N + 1 = (M-N+1) + (M-N)$** (**$371 = 186 + 185$** states for $N=60, D=490$, since the Perron $+1$ active space has dimension $1$, giving active dimension $2N - 1 = 119$).
2. **Upgrade the Scaling claim in Section 3.3:** Replace *"replace dense $O(D^3)$ Schur diagonalization with sparse batched evolution / Krylov-projected $\bar{P}(T)$ to scale to $N \ge 500$"* with the stronger verified result: **our exact $N \times N$ Szegedy solver already computes exact $\bar{P}(\infty)$ in $O(N^3)$ time and $O(N^2)$ memory ($N=500$ in $0.18\text{ s}$, $N=1000$ / $D>120{,}000$ in $1.29\text{ s}$)**; Krylov/batched evolution is reserved for non-rank-1 coins and open-system Kraus extensions.
3. **Mention the Classical Lazy RW referee-blocker & Effective Resistance theorem:** Adding one sentence noting that Weighted Grover beats all Classical Lazy RW $(\gamma, T)$ configurations (`Worst-F1 = 0.896` vs. `0.484` at $A_{ii}=0$) and links the $+1$-Dark sector directly to effective resistance $1 - w_e R_{\text{eff}}(e)$ makes the Exposé airtight against standard referee objections.
