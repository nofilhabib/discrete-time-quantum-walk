# Operator Conventions, Diagnostic Notes & Candid Empirical Discussion

This note documents the exact conventions implemented in this codebase against Kanae Mukai & Naomichi Hatano, *"Discrete-time quantum walk on complex networks for community detection"* (*Phys. Rev. Research* **2**, 023378, 2020; arXiv:2005.13104), together with the full 100-seed statistical results, baseline ablations, and candid failure boundaries saved in `outputs/*.json`.

---

## 1. Bridge Edges of the 21-Node Prototypical Graph

- **Mukai & Hatano (2020) Fig. 3(a):** `(7, 8), (6, 20), (14, 15)`
- Using `(7, 8), (6, 14), (20, 15)` instead leaves Community 3 disconnected (because `(20, 15)` is already on Community 3's outer 6-cycle) and yields $|E| = 38$, $D = 76$.
- Using Mukai & Hatano Fig. 3(a)'s bridges `(7, 8), (6, 20), (14, 15)` gives a connected, 3-fold symmetric triangle of communities with **$N = 21$, $|E| = 39$, $D = 78$** and reproduces the exact Grover $\pm 1$ eigenvalue multiplicities reported in Fig. 3(c) (**20** for $+1$ and **18** for $-1$).
- **Important hierarchy clarification:** Under spectral clustering on $A = \text{affinity\_from\_transition}(\bar{P})$ ($A_{ii} = 0$), **all non-stationary methods (Fourier DTQW, Grover DTQW, finite-$T$ Classical RW $T=15$, Direct $W$) reach `ARI = 1.000`** on Mukai-21 (whereas stationary `CRW (inf)` is flat $1/D$). Fourier leads specifically on Mukai's $q = 1/D = 1/78$ threshold (`Acc = 0.986`, `Recall = 1.000` vs. Grover `Acc = 0.957`, `Recall = 0.905`).

---

## 2. Hilbert Space & Degree Handling

Mukai & Hatano (Sec. II, Eqs. 1–9) use the **arc-based (port-labeled) Hilbert space** without zero-padding:
$$\mathcal{H} = \bigoplus_{i=1}^{N} \mathcal{H}_i, \qquad \dim(\mathcal{H}_i) = d_i = \deg(i), \qquad D = \sum_{i=1}^{N} d_i = 2M.$$
Each basis state $|i \to j\rangle$ sits on node $i$ pointing along the directed edge toward neighbor $j$. The flip-flop shift $S |i \to j\rangle = |j \to i\rangle$ (Eq. 8) naturally supports irregular degrees and dangling vertices without padding, and $U = S C$ with $C = \bigoplus_i C_i$.

---

## 3. Port Ordering Sensitivity of the Fourier Coin (Planar & Non-Planar)

In Mukai & Hatano Eq. (10), the local Fourier coin is
$$(C_i^F)_{a, b} = \frac{1}{\sqrt{d_i}} \exp\!\left(i \frac{2\pi a b}{d_i}\right), \qquad a, b \in \{0, \dots, d_i - 1\},$$
whose dynamics depend on arbitrary neighbor numbering, whereas the Grover / Weighted Grover (Szegedy) coin is strictly permutation-invariant.

### 3.1 Planar Mukai-21 (`outputs/port_ordering_sensitivity.json`, 50 random seeds)
All contrast values below are off-diagonal block contrast on $\bar{P}$ (reported descriptively, not as a proxy for clustering quality; all non-stationary methods reach spectral `ARI = 1.000` on Mukai-21):

| Port ordering | Distinct evals | Off-diag contrast on $\bar{P}$ | Mod-like | Mukai Acc ($q = 1/78$) | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ascending` (sorted neighbor IDs) | 78 / 78 | 2.67 | 0.2523 | 0.986 | 1.000 |
| `geometric` (canonical CCW angle around node) | 78 / 78 | **2.62** | 0.2480 | 0.981 | 1.000 |
| `degree_desc` (neighbor degree desc.) | 78 / 78 | 2.86 | 0.2710 | 0.981 | 1.000 |
| `random` (50 seeds, mean ± std) | 78 / 78 (all 50) | **2.71 ± 0.24** `[2.09, 3.22]` | **0.2558 ± 0.0214** | **0.9837 ± 0.0039** | **1.000** |
| **Port-averaged $\langle\bar{P}_{\text{random}}\rangle$** (50 seeds) | — | **2.69** | **0.2559** | **0.986** | **1.000** |
| `grover` (port-invariant control) | 26 / 78 | **3.89** | 0.3708 | 0.957 | 0.905 |

Mean relative Frobenius matrix dispersion across the 50 random seeds is **10.7%** (`max entrywise std = 0.00488`), and canonical geometric CCW (`2.62`) sits right near the random mean (`2.71 ± 0.24`). Degree-preserving null rewiring collapses Fourier off-diagonal contrast from `2.67 → 1.01`.

### 3.2 Non-Planar Port-Ordering Sweeps (`outputs/port_ordering_sensitivity.json`)
On non-planar graphs where no canonical cyclic ordering exists, port ambiguity directly hurts Fourier **spectral clustering ARI** (evaluated on $A = \text{affinity\_from\_transition}(\bar{P})$, $A_{ii} = 0$):
- **Non-planar unweighted seed-0 `[5, 15, 40]` ($N=60, M=127, D=254$, 50 random port permutations):** Fourier spectral `ARI = 0.334 ± 0.110` (`WorstF1 = 0.053 ± 0.113`, `12.3%` matrix dispersion; port-averaged $\langle\bar{P}\rangle$ gets `ARI = 0.324`) vs. port-invariant Weighted Grover **`ARI = 1.000`, `WorstF1 = 1.000`** (`max diff across seeds = 2.00e-15`).
- **Non-planar US Equities Stage 1 ($N=60, M=245, D=490$, 25 random port permutations):** Fourier spectral `ARI = 0.913 ± 0.043` (`WorstF1 = 0.887 ± 0.063`, `5.2%` dispersion; `ascending` drops to `0.831`, `degree_desc` `0.919`, `weight_desc` `0.959`, port-avg `0.919`) vs. port-invariant Weighted Grover **`ARI = 0.959`, `WorstF1 = 0.947`** (`max diff across seeds = 8.13e-13`).

---

## 4. Coin Initialization, Normalization & Degenerate Eigenprojectors

- **Incoherent ports (`init="incoherent_ports"`, default):** $\rho_i(0) = \frac{1}{d_i} P_i$. Combined with target-degree normalization $\bar{P}_{ij} = \bar{p}_{ij} / d_j$, this guarantees exact unweighted-degree detailed balance $d_i \bar{p}_{ij} = d_j \bar{p}_{ji}$ and automatic symmetry of $\bar{P}(\infty)$.
- **Weighted mixed (`init="weighted_mixed"`):** $\rho_i^{(w)}(0) = \frac{1}{s_i} W_i$ violates $s_i$-detailed balance and injects mass onto heavy inter-cluster bridges under over-coupling; requires explicit symmetrization $A = \frac{1}{2}(\bar{P}+\bar{P}^T)$.
- **Bright-only pure (`init="weighted_superposition"`):** $|w_i\rangle = \sum_{j \sim i}\sqrt{w_{ij}/s_i}|i \to j\rangle$ satisfies $\Pi_{\text{dark}}|w_i\rangle = 0$ identically, isolating the Bright Szegedy dynamics.
- **Degenerate eigenspaces:** Whenever $U$ has degenerate eigenvalues (e.g., Grover $\pm 1$), the naive Mukai Eq. (15) sum fails ($\|\bar{P}_{\text{exact}} - \bar{P}_{\text{naive}}\|_F = 0.215$ on Mukai-21). Exact $\bar{P}(\infty)$ requires orthogonal eigenspace projectors $\bar{p}(i \to l) = \sum_\alpha \operatorname{Tr}(P_l \Pi_\alpha \rho_i \Pi_\alpha)$.

---

## 5. US Equity Correlation Stress-Test, Block Bootstrap, Top-$k$ & SNR (`outputs/finance_stress_test_summary.json`, `outputs/snr_phase_transition.json`)

Evaluated on **60 liquid US equities across 6 GICS sectors** (`2022-01-04` to `2024-12-31`, $T_{\text{obs}} = 752$, cached in `data/us_sector_returns.csv`). Contrast is always reported explicitly on $A = \text{affinity\_from\_transition}(\bar{P})$ ($A_{ii} = 0$) as a descriptive property and **not** as a proxy for clustering quality (for instance, `Direct W` has the highest contrast `122.02` on Stage 1 yet lower spectral ARI `0.831`).

### 5.1 Stage 0, Stage 1 (RMT Denoised) & Stage 2 (Ledoit–Wolf Partial Correlation)
- **Stage 0 (Raw Pearson, MST $\cup$ Top-6, $M=251, D=502$):** Seven spectral methods (`Weighted Grover`, `Phase-Grover`, `Fourier`, `CRW T=15`, `CRW best T=3`, `Direct on W`) reach `ARI = 0.919` (`NMI = 0.939`), whereas `Reg. Spectral (tau=mean_s / 2*mean_s)` scores **`ARI = 0.880` (`NMI = 0.909`)** and `Squared-Evec Bright` drops to **`ARI = 0.231` (`NMI = 0.494`)**; unsupervised Louvain degrades on Fourier (`0.405`, 3 clusters) vs. Weighted Grover (`0.767`, 5 clusters).
- **Stage 1 (Market residualized + MP RMT clip $\lambda_+ = 1.64$ yielding 5 signal modes + $\gamma = 2$, MST $\cup$ Top-6, $M=245, D=490$):**
  - `Weighted Grover`, `Reg. Spectral (tau=mean_s / 2*mean_s)`, `1/R_eff`, `CRW (T=15 & oracle best T=3)`, `Bright-Only`, `Phase-Grover (oracle best 0.50pi)`, and `Fourier (weight_desc)` all reach **`ARI = 0.959` (`WF1 = 0.947`, `NMI = 0.969`)** on the full-sample $k=6$ graph.
  - **`Direct on W`** drops to `ARI = 0.831` (`WF1 = 0.750`).
  - **Classical `Squared-Eigenvector` ($\sum_k u_{ki}^2 u_{kj}^2$) collapses to `ARI = 0.399`** (`WF1 = 0.000`, `MF1 = 0.464`) on this real noisy correlation graph—demonstrating that the Bright approximation breaks down on real financial noise without Dark stabilization.
  - Off-diagonal contrast on $A$ (descriptive): Weighted Grover `28.64`, Bright-Only `10.71`, Dark-Only `61.46`, Fourier `4.18`, CRW($T=15$) `16.86`, Reg. Spectral `101.35`, Direct $W$ `122.02`.
- **Stage 1 Robustness — 500-Iteration Moving-Block Bootstrap (`block_length = 15`, `top_k = 6`, empirical 2.5%–97.5% quantile intervals):**
  - **`Reg. Spectral (tau=mean_s)`:** `ARI = 0.905` `[0.796, 0.959]`, `WF1 = 0.893` `[0.778, 0.947]` (paired ARI diff `Grover - Reg. Spec`: mean `-0.026`, median `0.000`, 95% diff CI `[-0.119, +0.039]` — strongly overlapping).
  - **`Full Weighted Grover`:** **`ARI = 0.879`** `[0.771, 0.959]`, `WF1 = 0.863` `[0.706, 0.947]`.
  - **`Classical RW (T=15)`:** `ARI = 0.876` `[0.774, 0.959]`, `WF1 = 0.847` `[0.597, 0.947]` (paired ARI diff `Grover - CRW`: mean `+0.004`, median `0.000`, 95% diff CI `[-0.080, +0.104]`).
  - **`Direct on W`:** `ARI = 0.869` `[0.788, 0.959]`, `WF1 = 0.836` `[0.571, 0.947]` (paired ARI diff `Grover - Direct W`: mean `+0.011`, median `0.000`, 95% diff CI `[-0.075, +0.118]`).
  - **`Bright-Only (|w_i>)` degrades sharply:** **`ARI = 0.740`** `[0.490, 0.919]`, `WF1 = 0.462` `[0.000, 0.905]` (paired ARI diff `Grover - Bright`: mean `+0.139`, median `+0.127`, 95% diff CI `[+0.000, +0.389]`).
- **Stage 1 Top-$k$ Sensitivity ($k \in \{3, 4, 5, 6, 8\}$):**
  - `Full Weighted Grover` and `Reg. Spectral (tau=mean_s)` hold **`ARI = 0.959`** across **all $k \in \{3, 4, 5, 6, 8\}$**.
  - `Bright-Only` drops to **`0.735`** at $k=8$; `CRW (T=15)` drops to `0.919` ($k=5$) and `0.855` ($k=8$); `Direct W` drops to `0.855` ($k=5$) and `0.831` ($k=6, 8$).
- **Stage 2 (Ledoit–Wolf Partial Correlation, canonical `clip_zero`, $M=213, D=426$, shrinkage `0.0201`):**
  - `Direct on W` and `Reg. Spectral` reach **`ARI = 0.842`** (`Louv = 0.922`, 6 clusters), slightly ahead of `Weighted Grover` **`ARI = 0.839`** (`Louv = 0.746`, 6 clusters) and `CRW (T=15)` `0.838`, while `Squared-Evec` collapses to `0.268`. (Under the `abs` sensitivity check, `M=209`, `Direct Louvain = 1.000`, `Reg. Spec = 0.885`, `Weighted Grover = 0.731`.)
- **Synthetic SNR Phase-Transition Sweep ($N=48$, 4 sectors, Stage 1 RMT):** All methods share essentially the same detectability transition ($T_{\text{obs}}/N = 1.5 \to 2.5$: ARI jumps `~0.72 → 0.977`, reaching `1.000` for $\ge 4.0$).

### 5.2 Spectral Structure of Phase-Grover & Lazy Self-Loops (`outputs/self_loop_alpha_sweep.json`)
- On **connected, non-bipartite simple graphs**, the rank-1 Weighted Grover coin yields an exact $(2N-1)$-dim Bright space (`119` on Stage 1) and a $(D-2N+1)$-dim Dark Subspace (`371 = 186 + 185` on Stage 1: $+1$ $\ker(B)$ of dim $M-N+1$ and $-1$ $\ker(|B|)$ of dim $M-N$).
- Sweeping Phase-Grover $\theta \in (0, 2\pi)$ lifts only a single Bright degeneracy (`120 → 121`) and stays smoothly $O((\theta-\pi)^2)$-continuous at $\theta \to \pi$ because $\Pi_{\text{dark},+} P_j |\pi\rangle = 0$.
- Adding $N$ weighted lazy self-loops ($w_{ii} = \alpha s_i$) leaves $\Pi_{\text{dark},+}$ strictly invariant while expanding $\Pi_{\text{dark},-}$ by $N$ (`185 → 245` on Stage 1), leaving Stage 1 Louvain unchanged at `#Louv = 5`, `ARI = 0.791` (Healthcare + Consumer Staples merged). Raising Louvain resolution to **oracle-selected `res = 1.15`** splits them (`ARI = 0.959`, `#Louv = 6`), which is **consistent with a resolution-limit effect**.

---

## 6. 100-Seed Multiscale `[5, 15, 40]` & Two-Regime Bright/Dark Ablation (`outputs/multiscale_benchmark_summary.json`, `outputs/bright_dark_ablation.json`)

### 6.1 Moderate Multiscale Coupling (Weighted `[5, 15, 40]`, 100 seeds; per-edge ratio `0.281`, total cut-weight ratio `0.018`, ASPL `1.00 / 2.05 / 3.77`)
CRW spectral ARI remains **flat across $T = 1\dots 100$** (`0.622 → 0.582`; `WorstF1` `0.430 → 0.339`), proving the failure of classical diffusion is structural across timescales rather than a bad choice of $T$.

| Model (Weighted `[5, 15, 40]`, 100 seeds, $A_{ii}=0$) | ARI (95% CI) | WorstF1 (95% CI) | MacroF1 |
| :--- | :---: | :---: | :---: |
| **Full Bright+Dark (`weighted_mixed`)** | **0.995** `[0.984, 1.000]` | **0.994** `[0.982, 1.000]` | 0.997 |
| **Bright Component (`incoherent_ports`)** | **0.990** `[0.974, 1.000]` | **0.986** `[0.967, 1.000]` | 0.993 |
| **Squared-Eigenvector ($\sum_k u_{ki}^2 u_{kj}^2$)** | **0.990** `[0.982, 0.997]` | **0.980** `[0.964, 0.992]` | 0.992 |
| **Bright-Only (`|w_i>` pure)** | **0.989** `[0.977, 0.999]` | **0.984** `[0.967, 0.997]` | 0.993 |
| **Full Bright+Dark (`incoherent_ports`, default)** | **0.971** `[0.946, 0.992]` | **0.958** `[0.922, 0.987]` | 0.980 |
| Lazy Grover ($\alpha = 0.5$) | 0.963 `[0.938, 0.985]` | 0.946 `[0.910, 0.978]` | 0.975 |
| Dense $1/R_{\text{eff}}$ Kernel | 0.788 `[0.739, 0.838]` | 0.703 `[0.632, 0.776]` | 0.854 |
| Reg. Spectral ($\tau = 2\bar{s}$) | 0.710 `[0.659, 0.759]` | 0.579 `[0.502, 0.655]` | 0.799 |
| Reg. Spectral ($\tau = \bar{s}$) | 0.704 `[0.654, 0.754]` | 0.566 `[0.489, 0.642]` | 0.793 |
| Oracle Std CRW (best $T=1$ of $T=1..100$, oracle) | 0.622 `[0.578, 0.670]` | 0.430 `[0.354, 0.506]` | 0.725 |
| Direct on $W$ | 0.616 `[0.572, 0.661]` | 0.417 `[0.342, 0.496]` | 0.718 |
| Dark-Only (`+1 & -1`, incoherent) | 0.487 `[0.471, 0.504]` | 0.121 `[0.086, 0.161]` | 0.584 |
| Fourier (`weight_desc`) | 0.378 `[0.339, 0.415]` | 0.056 `[0.033, 0.083]` | 0.530 |

*(Across the **100-seed** weighted `[5, 15, 40]` suite over **73 distinct** Lazy/Std RW configs deduplicated from 84 Cartesian configs, oracle Lazy/Std RW caps at **`ARI = 0.622 / WorstF1 = 0.433`** at $\gamma=0, T=2$ inst. [max ARI `0.622` at $T=1$, WF1 `0.430`]; in the separate 15-seed verification subset, oracle Lazy/Std RW reaches `0.651 / 0.472` vs. Weighted Grover `0.925 / 0.896`. On unweighted `[5, 15, 40]` across 100 seeds, Full Grover gets `0.740 / 0.599` [Lazy $\alpha=1.0$: `0.746 / 0.612`] vs. Bright-Only `0.711 / 0.485`, Squared-Evec `0.672 / 0.429`, Reg. Spec `0.477 / 0.171`, oracle CRW `0.467 / 0.079`, `1/R_eff` `0.464 / 0.081`, and Fourier `0.449 / 0.053`.)*

### 6.2 Bridge Over-Coupling Crossover (`w_out/w_in = 2.0, 3.0`, 100 seeds; total cut-weight ratio `0.125 / 0.187`)
At strong bridge over-coupling, `Dark` subspace activation produces a large, highly significant **ARI** crossover over Bright-Only, same-init Bright Component, Squared-Evec, and Regularized Spectral, while `WorstF1` is statistically tied among the top methods (and still far above `1/R_eff` and `Direct W`):

| Model (100 seeds) | `w_out/w_in = 2.0` (cut `0.125`) ARI / WF1 | `w_out/w_in = 3.0` (cut `0.187`) ARI / WF1 | Wilcoxon vs. Full (ARI $p$ at `2.0 / 3.0`) |
| :--- | :---: | :---: | :---: |
| **Full Bright+Dark (`incoherent_ports`)** | **0.583** `[0.535, 0.631]` / **0.349** | **0.562** `[0.511, 0.617]` / **0.376** | — |
| Bright Component (`incoherent_ports`) | 0.525 `[0.475, 0.577]` / 0.359 | 0.496 `[0.445, 0.550]` / 0.415 | $+0.058$ ($1.1\times 10^{-6}$) / $+0.066$ ($2.4\times 10^{-6}$) |
| Bright-Only (`|w_i>` pure) | 0.484 `[0.438, 0.528]` / 0.318 | 0.429 `[0.383, 0.478]` / 0.350 | $+0.099$ ($5.4\times 10^{-8}$) / $+0.133$ ($1.6\times 10^{-9}$) |
| Full (`weighted_mixed`) | 0.518 / 0.271 | 0.458 / 0.250 | (loads heavy bridges) |
| Squared-Eigenvector ($\sum_k u_{ki}^2 u_{kj}^2$) | 0.440 / 0.366 | 0.433 / 0.375 | $+0.143$ ($3.9\times 10^{-7}$) / $+0.129$ ($2.4\times 10^{-6}$) |
| Reg. Spectral ($\tau = \bar{s}$) | 0.368 / 0.261 | 0.310 / 0.310 | $+0.215$ ($1.7\times 10^{-12}$) / $+0.252$ ($1.7\times 10^{-13}$) |
| Reg. Spectral ($\tau = 2\bar{s}$) | 0.384 / 0.339 | 0.286 / 0.368 | — |
| Dense $1/R_{\text{eff}}$ Kernel | 0.276 / 0.058 | 0.208 / 0.066 | $+0.307$ ($5.3\times 10^{-14}$) / $+0.354$ ($1.5\times 10^{-16}$) |
| Direct on $W$ | 0.266 / 0.051 | 0.203 / 0.060 | — |

*(WorstF1 Wilcoxon Full vs. Bright-Only: $p = 0.184 / 0.231$; Full vs. Bright Component: $p = 0.786 / 0.440$ — statistically tied on WorstF1, whereas Full dominates global ARI and beats `1/R_eff` on both ARI and WorstF1 with $p \le 1.0\times 10^{-9}$.)*

---

## 7. Cleaned, Quarter-Aligned SEC EDGAR Form 13F Benchmark (`outputs/sec13f_benchmark_summary.json`)

### 7.1 Cleaning, Scope & Label-Null Audit
- **Raw CSV cache (`data/sec_13f_holdings.csv`, live-refreshed with `SH`-only XML filter & Baupost `<value>` unit fix):** `33,702` strictly `SH` holdings rows across `25` filers (`8,742` unique CUSIPs; `828` non-`SH` rows stripped at XML parse time).
- **Single-quarter alignment (`2026-09-30`):** Retains **`23` aligned filers** (`29,362` holdings rows, `8,337` unique CUSIPs), dropping `2` stale filers (`Vanguard: 2025-12-31`, `Pershing Square: 2026-03-31`; `4,340` rows).
- **Equity universe cleaning (on the `29,362` aligned-quarter rows):** Drops **`9` remaining debt-CUSIP rows** (`6` unique debt CUSIPs) and **`3,358` ETF/fund/warrant rows** (`2,035` unique CUSIPs), and merges **`382` dual-class issuer groups** $\to$ **`25,010` equity rows** across **`5,485` unique true equities** (`82/82` external GICS equities retained).
- **Selected stock universe ($N = 82$) & External GICS labels:** An **externally GICS-labeled 82-stock crowdedness panel pre-screened for specialist concentration** (`100%` GICS coverage: `15` Biotechnology, `23` Information Technology, `14` Financials, `30` Other Sectors). 40-permutation GICS label null tests yield **$p = 0.0244$** across Binary Biotech (`obs ARI 0.838 vs. null 0.008`), 4-group GICS (`0.188 vs. -0.002`), and Manager–Manager (`0.409 vs. 0.012`).
- **Post-normalization manager weighting (`manager_idf_cosine`, no inert stock-IDF):** Passive-giant energy share drops from **`0.1390` (raw) to `0.0952` (manager-IDF)**.

### 7.2 Empirical Results & Honest Boundaries
- **Binary External GICS Biotech (Stage 1 `manager_idf_cosine`, 15 Biotech vs. 67 Non-Biotech):**
  - **`Weighted Grover (a=0)` and `Lazy Grover (a=0.5)`:** **`ARI = 0.838`, `F1(Biotech) = 0.909`** (`15/15` recall, cluster size 18, `MacroF1 = 0.943`), matched by `CRW` (all $T = 2..80$) and `Fourier (weight_desc)`.
  - **`Dark-Only`:** `ARI = 0.789`, `F1 = 0.882` (confirming Dark subspace carries the Biotech clique signal).
  - **`Bright-Only`, `Bright Component`, `weighted_mixed`, `Squared-Evec`, `1/R_eff`, and `Direct W` all collapse to `ARI = -0.110` (`WF1 = 0.375`)**, and `Reg. Spectral (tau=mean_s / 2*mean_s)` collapses to `ARI = -0.101` (`WF1 = 0.390`).
- **4-Group External GICS (Stage 1, Honest Boundary):** `Weighted Grover` gets `ARI = 0.188` (`MF1 = 0.508`), slightly trailing `Reg. Spectral (tau=mean_s)` **`0.195`** (`MF1 = 0.559`; `tau=2*mean_s` `0.216`) and edging out `Direct W / CRW` (`0.174`), `Squared-Evec` (`0.146`), and `Bright-Only` (`0.134`).
- **Manager–Manager (23 aligned filers, 5 archetypes, Honest Boundary):** `Reg. Spectral (tau=mean_s)` leads at **`ARI = 0.450`** (`MF1 = 0.732`), ahead of `Weighted Grover` **`0.409`** (`MF1 = 0.529`), `Direct W` (`0.373`), `CRW` (`0.332`), `Fourier` (`0.321`), `Squared-Evec` (`0.283`), and `Bright-Only` (`0.268`).

---

## 8. Exact $N \times N$ Szegedy Solver & Verification (`outputs/pre_expose_verification/VERIFICATION_REPORT.md`)

See [`outputs/pre_expose_verification/VERIFICATION_REPORT.md`](outputs/pre_expose_verification/VERIFICATION_REPORT.md) (`101/101` unit tests passing) for the complete mathematical audit:
- Exact $O(N^3)$-time, $O(N^2)$-memory Szegedy solver (`src/dtqw/szegedy.py`) cross-checked against dense Schur decomposition for $N \le 60$ (`Frobenius err = 3.99e-16` on random $N=60$), with automatic Schur fallback guard for tiny spectral gaps (`min(1 - |lambda|) < gap_tol`) or pre-clip probability accuracy failures.
- Isolated-subprocess scaling at $N = 1000$ ($M = 60{,}504$, $D = 121{,}008$): median runtime **`1.38 s`** (5 trials with `tracemalloc` disabled, IQR **`0.014 s`**), **`231 MB`** traced / **`576 MB`** (**`0.56 GB`**) clean isolated subprocess RSS vs. **`218.2 GB`** for a single dense $D \times D$ complex128 matrix.
