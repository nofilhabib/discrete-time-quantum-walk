# Pre-Exposé Mathematical Verification, $N \times N$ Szegedy Solver & Stress-Test Report

**Test Suite Status:** `101 / 101` offline unit tests pass (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python3 -m pytest -q`).  
**Artifacts:** All verification CSV/JSON data and 5 figures are in `outputs/pre_expose_verification/`, alongside the 100-seed Bright/Dark, Squared-Eigenvector, Regularized Spectral & $1/R_{\text{eff}}$ ablation in `outputs/bright_dark_ablation.{json,csv,png}` and automated doc cross-checks in `scripts/verify_doc_numbers.py`.

---

## 0. Codebase Audit

### 0.1 Initialization, Normalization & Spectral-Gap Guard
- **Default initialization:** `init="incoherent_ports"` in `src/dtqw/walk.py` and `src/dtqw/szegedy.py`, i.e., **maximal-mixed Mukai–Hatano initialization** $\rho_i(0) = \frac{1}{d_i} P_i$.
- **Default post-normalization:** `normalization="target_degree"` ($\overline{P}_{ij}(\infty) = \overline{p}_{ij}(\infty) / d_j$), satisfying exact unweighted-degree detailed balance $d_i \overline{p}_{ij} = d_j \overline{p}_{ji}$ and automatic symmetry.
- **Additional presets:** `"weighted_mixed"` ($\rho_i^{(w)}(0) = \frac{1}{s_i} W_i$), `"uniform_superposition"`, and `"weighted_superposition"` (Bright-only $|w_i\rangle$).
- **Automatic Schur fallback guard (`src/dtqw/szegedy.py`):** Checks `min(1 - |lambda|) < gap_tol` before inversion and enforces a strict pre-clip accuracy guard (finiteness, minimum entry tolerance, row-sum conservation), automatically falling back to dense Schur decomposition if tiny spectral gaps threaten cancellation.

### 0.2 Graph Dimensions & Affinity Pipelines
All clustering metrics pass $\overline{P}$ through `affinity_from_transition` (`src/dtqw/metrics.py`): $A = \frac{1}{2}(\overline{P} + \overline{P}^T)$, clipped $\ge 0$, with **$A_{ii} = 0$ strictly enforced** before `SpectralClustering(n_clusters=K, affinity="precomputed", random_state=42, assign_labels="kmeans", n_init=10)` and `nx.community.louvain_communities(..., resolution=1.0, seed=42)`. Wherever off-diagonal contrast is cited, it is computed on $A$ as a descriptive metric and **not** used as a proxy for clustering quality.

| Benchmark Pipeline | $N$ | Simple Edges $M$ | Hilbert Dim $D$ | Graph Construction |
| :--- | :---: | :---: | :---: | :--- |
| **Synthetic Multiscale `[5, 15, 40]`** | 60 | 126–129 (seed 0: 127) | 252–258 (seed 0: 254) | $K_5$ + WS(15, $k=4, p=0.15$) + WS(40, $k=4, p=0.08$) + 2–3 random bridges/pair |
| **Equity Stage 1 (RMT-Cleaned)** | 60 | 245 | 490 | 60 US equities ($T_{\text{obs}}=752$), OLS market removal + MP RMT clip ($\lambda_+=1.64$, 5 signal modes) + $\gamma=2.0$ + MST $\cup$ Top-6 |
| **Equity Stage 2 (Partial Corr., `clip_zero`)** | 60 | 213 | 426 | Ledoit–Wolf precision $\Theta$ (shrinkage `0.0201`), positive partial correlations (`clip_zero`) + MST $\cup$ Top-6 (`abs` sensitivity: $M=209$) |

---

## 1. Fast $N \times N$ Szegedy Solver & Exact Spectral Formalism (`src/dtqw/szegedy.py`)

Implemented `szegedy_infinite_time_average` operating in $O(N^3)$ time and $O(N^2)$ memory from `eigh(T_W)` with explicit Bright degeneracy clustering (`deg_tol=1e-11`), never materializing any dense $D \times D$ matrix on well-conditioned graphs. All dimension identities below hold for **connected, non-bipartite simple graphs** (adding $N$ weighted self-loops keeps $\Pi_{\text{dark},+}$ invariant while expanding $\Pi_{\text{dark},-}$ by $N$).

### 1.1 Exact Mathematical Identity Verification (Cross-Checked vs. Full $D \times D$ Schur for $N \le 60$)

| Identity / Check (Connected, Non-Bipartite Simple Graphs) | Multiscale `[5, 15, 40]` ($N=60, M=127, D=254$) | Equity Stage 1 ($N=60, M=245, D=490$) | Equity Stage 2 `clip_zero` ($N=60, M=213, D=426$) |
| :--- | :---: | :---: | :---: |
| $\dim(\Pi_{\text{dark},+}) = M - N + 1$ | **68** (exact) | **186** (exact) | **154** (exact) |
| Full $+1$ eigenspace $= M - N + 2$ (incl. $|\pi\rangle$) | **69** (exact) | **187** (exact) | **155** (exact) |
| $\dim(\Pi_{\text{dark},-}) = M - N$ | **67** (exact) | **185** (exact) | **153** (exact) |
| Total Dark $\dim(K^\perp) = D - 2N + 1$ (Bright $= 2N - 1 = 119$) | **135** (exact) | **371** (exact) | **307** (exact) |
| $\|(\Pi_{\text{dark},+} + |\pi\rangle\langle\pi|) - \Pi_{U,+1}\|_F$ | `3.87e-14` | `3.65e-12` | `3.74e-14` |
| $\|\Pi_{\text{dark},-} - \Pi_{U,-1}\|_F$ | `2.66e-14` | `4.57e-14` | `3.34e-14` |
| Pseudoinverse discrepancy $\|(I-T_W)^+ - D_s^{1/2} L^+ D_s^{1/2}\|_F$ | **`1.3415`** (nonzero) | **`1148.77`** (nonzero) | **`0.5634`** (nonzero) |
| Edge-space identity $\|2\Pi_- A_W (I-T_W)^+ A_W^\dagger \Pi_- - B^T L^+ B\|_F$ | `3.74e-14` | `3.28e-12` | `1.84e-14` |
| Effective resistance $\max_e |(\Pi_{\text{dark},+})_{ee} - (1 - w_e R_{\text{eff}}(e))|$ | `6.33e-15` | `2.92e-12` | `1.17e-15` |
| Foster's theorem $|\sum_e (1 - w_e R_{\text{eff}}(e)) - (M - N + 1)|$ | `0.00e+00` | `3.41e-13` | `0.00e+00` |
| Signless Laplacian $\|2\Pi_+ A_W (I+T_W)^+ A_W^\dagger \Pi_+ - |B|^T Q^+ |B|\|_F$ | `2.01e-14` | `1.89e-14` | `1.93e-14` |
| Zero Bright–Dark cross-interference $\max_j \|\Pi_{\text{dark},+} P_j |\pi\rangle\|_2$ | `3.83e-16` | `1.62e-14` | `1.95e-16` |
| $\|\overline{P}_{N\times N} - \overline{P}_{\text{Schur}}\|_F$ (`incoherent_ports`) | `4.02e-15` | `2.96e-12` | `1.31e-15` |
| $\|\overline{P}_{N\times N} - \overline{P}_{\text{Schur}}\|_F$ (`weighted_mixed`) | `4.14e-15` | `2.96e-12` | `1.82e-15` |
| $\|\overline{P}_{N\times N} - \overline{P}_{\text{Schur}}\|_F$ (`uniform_superposition`) | `1.05e-14` | `1.45e-13` | `6.30e-15` |
| $\|\overline{P}_{N\times N} - \overline{P}_{\text{Schur}}\|_F$ (`weighted_superposition`) | `1.05e-14` | `1.45e-13` | `6.66e-15` |

### 1.2 Bright Degeneracy Blocking Verification
- **`[5, 15, 40]` with $K_5$ twin block** (Bright degenerate cluster size `[3]`): $\|\overline{P}_{N\times N} - \overline{P}_{\text{Schur}}\|_F \le 5.76 \times 10^{-14}$ across all 4 initializations (`1.13e-14` for `incoherent_ports`).
- **Mukai 21-node graph** (7 Bright degenerate clusters `[2, 2, 2, 2, 3, 2, 2]`): $\|\overline{P}_{N\times N} - \overline{P}_{\text{Schur}}\|_F \le 1.08 \times 10^{-15}$ across all 4 initializations (`5.51e-16` for `incoherent_ports`).

### 1.3 Scalability Benchmark (`scaling_benchmark.csv`, `scaling_nxn_vs_schur.png`)
Sparse connected weighted graphs at ~12% density (single-threaded BLAS, **5 trials** per size in **fresh isolated subprocesses** with `tracemalloc` disabled during timing and a separate memory pass; Schur cross-check explicitly scoped to $N \le 60$):

| $N$ | $M$ | $D = 2M$ | $N \times N$ Median Time (IQR) | $N \times N$ Traced / Isolated RSS | Dense $D \times D$ Schur Scope / Est. Single-Matrix RAM |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 60 | 271 | 542 | **0.0013 s** (`1.9e-4 s`) | **0.91 MB** / 182 MB (`0.18 GB`) | Cross-checked: `0.270 s`, `29.4 MB` traced (`frob_err = 3.99e-16`) |
| 200 | 2,574 | 5,148 | **0.0161 s** (`9.5e-4 s`) | **9.35 MB** / 220 MB (`0.21 GB`) | Not run ($N > 60$); ~0.39 GB single matrix |
| 500 | 15,515 | 31,030 | **0.1969 s** (`1.9e-3 s`) | **57.90 MB** / 321 MB (`0.31 GB`) | Not run ($N > 60$); ~14.35 GB single matrix |
| 1,000 | 60,504 | 121,008 | **1.38 s** (`1.380 s`, IQR **`0.014 s`**) | **`231 MB`** traced / **`576 MB`** (**`0.56 GB`**) RSS | Not run ($N > 60$); **`218.2 GB`** (`218.20 GB`) single matrix |

---

## 2. Initialization & Detailed Balance Verification

### 2.1 Weighted Triangle ($w_{12} = w_{23} = 1, w_{13} = 100$)
- **Weighted pure $|w_i\rangle$:** $\max_i \|\Pi_{\text{dark}} |w_i\rangle\|_2 = 1.30 \times 10^{-14}$; Dark probability mass = `0.0` identically on all nodes.
- **Maximal-mixed Mukai–Hatano $\rho_i(0) = \frac{1}{d_i} P_i$:** Exact unweighted-degree detailed balance $\max_{i,j}|d_i \overline{p}_{ij} - d_j \overline{p}_{ji}| = 4.55 \times 10^{-13}$.
- **Weighted-mixed $\rho_i^{(w)}(0) = \frac{1}{s_i} W_i$:** Violates $s_i$-detailed balance ($\max|s_i \overline{p}_{ij} - s_j \overline{p}_{ji}| = 13.45$); Perron ratio $(s_1 \overline{p}^{\text{Perron}}_{12}) / (s_2 \overline{p}^{\text{Perron}}_{21}) = 99.01980198019803$ matches analytical $10001 / 101$ with absolute error `0.0`.

### 2.2 All 4 Initializations on Equity Stage 1 ($N=60, D=490$)
*(Weakest-sector contrast computed on $A = \text{affinity\_from\_transition}(\overline{P})$, $A_{ii}=0$; descriptive only.)*

| Initialization | Mean Dark Mass Share | $\max|d_i \overline{p}_{ij} - d_j \overline{p}_{ji}|$ | $\max|s_i \overline{p}_{ij} - s_j \overline{p}_{ji}|$ | ARI | Worst-F1 | Weakest-Sector Contrast on $A$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `weighted_superposition` | `0.000` | `0.370` | `0.113` | 0.959 | 0.947 | 4.08 |
| `uniform_superposition` | `0.019` | `0.370` | `0.116` | 0.959 | 0.947 | 4.16 |
| `incoherent_ports` (default) | **`0.756`** | **`8.19e-11`** | `0.067` | 0.959 | 0.947 | **10.56** |
| `weighted_mixed` | **`0.751`** | `0.328` | `0.016` | 0.959 | 0.947 | **11.53** |

---

## 3. Targeted Stress Tests & Referee-Blocker Baselines

### 3.A Rank-1 Phase-Grover Continuity (`phase_grover_continuity.csv`, `phase_grover_continuity.png`)
- **$\Pi_{\text{dark},+}$ invariance:** $\|U(\theta)\Pi_{\text{dark},+} - \Pi_{\text{dark},+}\|_F \le 2.56 \times 10^{-14}$ on `[5, 15, 40]` and $\le 4.85 \times 10^{-13}$ on Stage 1 across all $\theta \in (0, 2\pi)$.
- **Degeneracy lift:** Distinct eigenvalues jump `120 → 121` for $\theta \neq \pi$ (detaching $|\pi\rangle$ from $+1$), with smooth $O(|\theta - \pi|^2)$ continuity at $\theta \to \pi$ explained directly by $\Pi_{\text{dark},+} P_j |\pi\rangle = 0$.

### 3.B Self-Loop / Lazy Sweep (`self_loop_lazy_sweep.csv`, `self_loop_lazy_sweep.png`)
- **Strict $\Pi_{\text{dark},+}$ invariance:** Error on simple-edge antisymmetric subspace is `3.99e-14` for uniform $w_{ii} = 0.5 s_i$ and `4.74e-14` for random $w_{ii}$, while $\dim(\Pi_{\text{dark},-})$ grows by exactly $N$ (`67 → 127` on `[5, 15, 40]`).
- On Stage 1, Louvain's 5-vs-6 sector merge is unchanged across $\alpha \in [0, 4.0]$ (`ARI = 0.791`) and resolves to `ARI = 0.959` (`#Louv = 6`) at **oracle-selected `res = 1.15`**, consistent with a resolution-limit effect.

### 3.C Single-Bridge Cut Edge & Multi-Edge Coupling Collapse (`bridge_coupling_collapse.csv`, `bridge_coupling_collapse.png`)
- **Single-bridge cut-edge sanity check ($w_e \in [10^{-3}, 10^3]$):** $|1 - w_e R_{\text{eff}}(e)| \le 9.91 \times 10^{-14}$ and $|(\Pi_{\text{dark},+})_{ee}| \le 1.79 \times 10^{-12}$ across 6 orders of magnitude.
- **15-seed upward coupling sweep (`w_out/w_in = 0.05 → 3.0`, total cut-weight ratio `0.003 → 0.187`):** Mean $1 - w_e R_{\text{eff}}(e)$ on inter-cluster bridges drops monotonically (`0.709 → 0.285`) while on intra-$K_5$ edges it rises (`0.603 → 0.666`), keeping $+1$-Dark leakage out of $C_5$ bounded below `12%` (`11.7% → 10.4%`).
- **100-seed Over-Coupling Ablation (`outputs/bright_dark_ablation.json`, `w_out/w_in = 2.0, 3.0`, cut ratio `0.125 / 0.187`):**
  - `Full (incoh)` holds **`ARI = 0.583 / 0.562`** vs. `Bright-Only` `0.484 / 0.429` ($p = 5.4\times 10^{-8}, 1.6\times 10^{-9}$), same-init `Bright Component` `0.525 / 0.496` ($+0.058/+0.066$, $p \le 2.4\times 10^{-6}$), and `Reg. Spectral (tau=mean_s)` `0.368 / 0.310` ($p \le 1.7\times 10^{-12}$).
  - `WorstF1` at `2.0 / 3.0` is statistically tied across `Full` (`0.349 / 0.376`), `Bright-Only` (`0.318 / 0.350`, $p \ge 0.18$), `Bright Component` (`0.359 / 0.415`, $p \ge 0.44$), and `Reg. Spectral` (`0.261 / 0.310` at $\tau=\bar{s}$; `0.339 / 0.368` at $2\bar{s}$), while staying far above `1/R_eff` (`0.058 / 0.066`) and `Direct W` (`0.051 / 0.060`).

### 3.D Deduplicated 73-Config Classical Lazy RW Baseline (`classical_lazy_rw_baseline.csv`)
From the 84-point Cartesian grid ($\gamma \in \{0.0, 0.1, 0.3, 0.5, 0.7, 0.9\} \times T \in \{1, 2, 3, 5, 10, 15, 30\} \times \{\text{inst}, \text{cesaro}\}$), **11 redundant $T=1$ duplicates are removed** (since at $T=1, A_{ii}=0$, Cesàro equals instantaneous and all $\gamma < 1$ are positive scalar multiples of $P_{\text{RW}}$), leaving **73 distinct** strength-normalized configurations (`oracle=1` when selecting best config):

| Benchmark | Weighted Grover $\overline{P}(\infty)$ | Oracle Best of 73 Distinct Lazy/Std RW Configs | Verdict |
| :--- | :---: | :---: | :--- |
| **Multiscale `[5, 15, 40]` (15-seed verification)** | **ARI = `0.925`, WorstF1 = `0.896`** | **ARI = `0.651`, WorstF1 = `0.472`** (oracle $\gamma=0, T=2$ inst.; max ARI `0.670` at $T=30$, WF1 `0.469`) | **No Lazy/Std RW config approaches Weighted Grover (`0.896` vs. `0.472`).** |
| **Multiscale `[5, 15, 40]` (100-seed main benchmark)** | **ARI = `0.971`, WorstF1 = `0.958`** (`Bright-Only`: `0.989 / 0.984`; `Squared-Evec`: `0.990 / 0.980`) | **Oracle 73-cfg Lazy/Std RW: ARI = `0.622`, WorstF1 = `0.433`** (oracle Std CRW $T=1..100$: `0.622 / 0.430`, flat `0.622 → 0.582`) | **Structural multiscale separation across all $T$; Bright kernel matches Squared-Evec and beats `Reg. Spec` (`0.704/0.566`) & `1/R_eff` (`0.788/0.703`).** |
| **Equity Stage 1 ($N=60, D=490$)** | **ARI = `0.959`, WorstF1 = `0.947`** (500-iter bootstrap `0.879` `[0.771, 0.959]`, all $k\in\{3..8\}$ `0.959`) | **ARI = `0.959`, WorstF1 = `0.947`** (oracle short $T$ / high $\gamma$; CRW $T=15$ bootstrap `0.876`) | Tie on full sample & bootstrap; Weighted Grover is horizon-free and holds `0.959` at $k=8$ where CRW drops to `0.855`. |

---

## 4. Audit Hardening Summary (All Checks Complete)
1. **Connected, non-bipartite qualifier:** $(2N-1)$-dim Bright and $(D-2N+1)$-dim Dark dimensions are explicitly qualified everywhere (noting self-loop expansion of $\Pi_{\text{dark},-}$ by $N$).
2. **Exact isolated runtime & Schur cross-check scope:** Scaling reports 5-trial medians in fresh isolated subprocesses with `tracemalloc` disabled during timing (`1.38 s`, IQR `0.014 s`, `231 MB` traced / `576 MB` [`0.56 GB`] clean RSS vs. `218.2 GB` dense), Schur cross-check explicitly scoped to $N \le 60$ (`frob_err = 3.99e-16`), plus automatic Schur fallback guard (`DEFAULT_GAP_TOL = 5e-5`) for tiny spectral gaps.
3. **Debunked/overclaimed items removed:** Debunked geometric CCW outlier claim removed (canonical CCW `2.62` vs. random `2.71 ± 0.24`, plus non-planar port-permutation sweeps); Mukai-21 hierarchy accurately framed (`ARI = 1.0` spectrally for all non-stationary methods); CRW stopping-time reframed as structural flatness across $T=1..100$; contrast never used as clustering-quality proxy; oracle parameters explicitly tagged; SEC 13F aligned to `2026-09-30` (`23` filers, `SH`-only XML filter, `5,485` unique equities, externally GICS-labeled 82-stock crowdedness panel pre-screened for specialist concentration with 40-perm label null $p = 0.0244$).
4. **Automated verification:** `python3 scripts/verify_doc_numbers.py` programmatically cross-checks every headline metric cited in `docs/thesis_expose.tex`, `docs/Nofil_Habib_CV_Research.tex`, `README.md`, `NOTES.md`, `docs/outreach_email.md`, and this report against saved `outputs/*.json` artifacts.
