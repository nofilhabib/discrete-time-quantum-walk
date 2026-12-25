# Discrete-Time Quantum Walks for Multiscale Community Detection

**Spectral Degeneracy, Dark Subspaces, and Multiscale Community Detection in Weighted Discrete-Time Quantum Walks**

A deterministic, reproducible Python research codebase reproducing **Mukai & Hatano** (*Phys. Rev. Research* **2**, 023378, 2020) and extending discrete-time quantum walk (DTQW) community detection to **weighted, non-planar, and multiscale complex networks**—including RMT-filtered US equity correlation graphs (with block bootstrap & top-$k$ robustness), 100-seed heterogeneous mixing-time benchmarks, and cleaned, quarter-aligned SEC EDGAR Form 13F institutional co-ownership networks evaluated against external GICS ground truth.

- **2-Page Research Proposal (PDF):** [`docs/thesis_expose.pdf`](docs/thesis_expose.pdf) ([LaTeX source](docs/thesis_expose.tex))
- **Pre-Exposé Mathematical Verification Report:** [`outputs/pre_expose_verification/VERIFICATION_REPORT.md`](outputs/pre_expose_verification/VERIFICATION_REPORT.md)
- **Detailed Research Notes & Diagnostics:** [`NOTES.md`](NOTES.md)
- **Automated Doc-Number Cross-Check:** [`scripts/verify_doc_numbers.py`](scripts/verify_doc_numbers.py)
- **Test Suite:** **101** offline-safe `pytest` unit tests covering unitarity, probability conservation, degenerate eigenprojectors, exact $N \times N$ Szegedy reduction (with Schur fallback guard), standalone $2M \times 2M$ brute-force checks, Effective Resistance & Foster identities, RMT/bootstrap pipelines, multiscale metrics, statistical helpers, and SEC 13F cleaning & external GICS verification.

---

## Core Finding

On Mukai & Hatano's unweighted planar 21-node graph, **all non-stationary methods (Fourier, Grover, finite-$T$ Classical RW, Direct $W$) reach `ARI = 1.000` under spectral clustering** on $A = \text{affinity\_from\_transition}(\bar{P})$ ($A_{ii} = 0$; stationary `CRW (inf)` is flat $1/D$), while the non-degenerate **Fourier coin** leads under Mukai's $q = 1/D$ threshold (`Acc = 0.984 ± 0.004` vs. Grover `0.957`) due to Grover's degenerate $\pm 1$ self-localization.

On **weighted, non-planar, multiscale networks**, Weighted Grover (Szegedy) walks outperform classical baselines through a sharp **two-regime spectral division of labor** (for connected, non-bipartite simple graphs under $\rho_i(0) = \frac{1}{d_i} P_i$, where $U = S C^{(w)}$ splits into a $(2N-1)$-dim Bright space and a $(D-2N+1)$-dim Dark subspace $\ker(B)\oplus\ker(|B|)$, with $N$ weighted self-loops expanding $\Pi_{\text{dark},-}$ by $N$):

1. **Non-planar port-ordering bias:** On Mukai-21, canonical CCW ordering gives Fourier off-diagonal contrast `2.62` vs. 50-seed random mean `2.71 ± 0.24` (`10.7%` dispersion; Grover strictly invariant at `3.89`). On **non-planar** graphs where no canonical cyclic ordering exists, arbitrary neighbor indexing degrades Fourier spectrally: across 50 random port permutations on the unweighted seed-0 `[5, 15, 40]` graph, Fourier gets `ARI = 0.334 ± 0.110` vs. Grover `1.000`; on US Equities Stage 1 (25 port permutations), Fourier gets `0.913 ± 0.043` vs. Weighted Grover `0.959` (`max diff across seeds = 8.13e-13`).
2. **Regime 1 — Moderate multiscale coupling (Bright Szegedy / Squared-Eigenvector mechanism, 100 seeds):** On weighted `[5, 15, 40]` (per-edge ratio `0.281`, total cut-weight ratio `0.018`), Classical RW spectral ARI stays **flat across $T = 1\dots 100$** (`0.622 → 0.582`; oracle best `WF1 = 0.430` at $T=1$), revealing a structural multiscale limitation across timescales rather than merely a poorly chosen stopping time $T$. Meanwhile, `Bright-Only` (`0.989 / 0.984`), `Bright Component` (`0.990 / 0.986`), and the classical **Squared-Eigenvector kernel** ($\sum_k u_{ki}^2 u_{kj}^2$, `0.990 / 0.980`) match `Full` Weighted Grover (`0.971 / 0.958`, `w_mixed` `0.995 / 0.994`), analytically explaining why the Bright Szegedy kernel outperforms `Reg. Spectral (tau=mean_s)` (`0.704 / 0.566`), dense `1/R_eff` (`0.788 / 0.703`), `73`-config Lazy/Std RW (100-seed oracle `0.622 / 0.433`), `Direct W` (`0.616 / 0.417`), and `Fourier` (`0.378 / 0.056`).
3. **Regime 2 — Over-coupling & noisy real networks (Dark subspace stabilization):**
   - *Bridge over-coupling (`w_out/w_in = 2.0, 3.0`; total cut-weight ratio `0.125 / 0.187`, 100 seeds):* `Full (incoh)` maintains `ARI = 0.583 / 0.562` vs. `Bright-Only` `0.484 / 0.429` ($p = 5.4\times 10^{-8}, 1.6\times 10^{-9}$), same-init `Bright Component` `0.525 / 0.496` ($+0.058/+0.066$, $p \le 2.4\times 10^{-6}$), and `Reg. Spectral (tau=mean_s)` `0.368 / 0.310` ($p \le 1.7\times 10^{-12}$). `WorstF1` is statistically tied across `Full` (`0.349 / 0.376`), `Bright-Only` (`0.318 / 0.350`), `Bright Component` (`0.359 / 0.415`), and `Reg. Spectral` (`0.261 / 0.310` at $\tau=\bar{s}$; `0.339 / 0.368` at $2\bar{s}$), while staying far above `1/R_eff` (`0.058 / 0.066`) and `Direct W` (`0.051 / 0.060`).
   - *Noisy US Equities (Stage 1 RMT, 500-iter moving-block bootstrap `B=15` & top-$k$):* `Squared-Evec` collapses (`ARI = 0.399`) and `Bright-Only` degrades (`0.740` `[0.490, 0.919]` bootstrap, `0.735` at $k=8$), whereas `Full Weighted Grover` holds **`0.879`** `[0.771, 0.959]` (bootstrap; paired diff vs. Bright `+0.139` `[+0.000, +0.389]`) and **`0.959`** across all $k \in \{3, 4, 5, 6, 8\}$. *Candid boundaries:* `Reg. Spectral` reaches `0.905` `[0.796, 0.959]` (paired diff vs. Grover `-0.026` `[-0.119, +0.039]`, strongly overlapping), `CRW (T=15)` gets `0.876` `[0.774, 0.959]`, `Direct W` gets `0.869` `[0.788, 0.959]`, and Stage 2 partial correlation (`clip_zero`) has Grover `0.839` vs. `Direct W / Reg. Spectral` `0.842`.
   - *Cleaned SEC EDGAR 13F (Aligned `2026-09-30`, 23 filers, `manager_idf_cosine`, External GICS):* After XML `SH`-only filtering (`828` non-`SH` rows stripped) and aligned-quarter cleaning (`29,362 → 25,010` rows: `9` debt, `3,358` ETF/fund/warrant, `382` dual-class merges → `5,485` unique equities), passive energy drops `0.1390 → 0.0952`. Evaluated on an externally GICS-labeled 82-stock crowdedness panel pre-screened for specialist concentration (40-perm GICS label null $p = 0.0244$), Binary Biotech reaches **`ARI = 0.838`, `F1 = 0.909`** (`15/15` recall, matched by `CRW` and `Fourier`; `Dark-Only = 0.789`), while `Bright-Only`, `Bright Component`, `Squared-Evec`, `Reg. Spectral`, `1/R_eff`, and `Direct W` all collapse to `ARI ≈ -0.11`. *Candid boundaries:* 4-group GICS (`0.188` vs. `Reg. Spec 0.195`) and Manager–Manager (`0.409` vs. `Reg. Spec 0.450`).
4. **Exact $N \times N$ Szegedy solver:** `src/dtqw/szegedy.py` is cross-checked against dense $D \times D$ Schur decomposition for $N \le 60$ (`Frobenius err = 3.99e-16` on random $N=60$, with an automatic Schur fallback guard for tiny spectral gaps) and solves $N = 1000$ ($M = 60{,}504, D = 121{,}008$) in isolated subprocesses in median **`1.38 s`** (5 trials, IQR `0.014 s`) using **`231 MB`** traced / **`576 MB`** (**`0.56 GB`**) isolated RSS vs. **`218.2 GB`** for a single dense $D \times D$ matrix.

---

## Summary of Verified Benchmarks

*(All clustering evaluated on identical $A = \text{affinity\_from\_transition}(\bar{P})$, $A_{ii} = 0$; oracle-selected parameters explicitly tagged.)*

| Benchmark | Setup | Weighted Grover / DTQW ($\rho_i=\frac{1}{d_i}P_i$) | Classical Baselines & Candid Boundaries |
| :--- | :--- | :--- | :--- |
| **1. Mukai-21 & Non-Planar Port Sweeps** | $N=21, D=78$ (50s); non-planar seed-0 `[5,15,40]` (50 perms) & Equities (25 perms) | Mukai-21: Grover $\pm 1$ (`20, 18`), inv. contrast `3.89`; Fourier CCW `2.62` vs. rand `2.71 ± 0.24` (`10.7%` disp.). Non-planar ARI: Grover `1.000 / 0.959` (max diff `8.13e-13`) vs. Fourier `0.334 / 0.913` | All non-stationary methods (incl. finite-$T$ CRW) reach `ARI = 1.0` spectrally on Mukai-21 (Fourier leads $q=1/D$ Acc `0.984 ± 0.004`); degree-rewired null drops Fourier contrast `2.67 → 1.01`. |
| **2. US Equities (Stage 1 & 2)** | 60 stocks, 6 GICS, $T_{\text{obs}}=752$, $\gamma=2$, $D=490$; 500-iter bootstrap (`B=15`), $k\in\{3..8\}$ | Stage 1: Full `ARI = 0.959` (all $k$), bootstrap `0.879` `[0.771, 0.959]`; `Bright-Only` drops to `0.740` (boot) / `0.735` ($k=8$); $371$-dim dark (`186 + 185`); Louvain `0.959` at oracle `res=1.15` | `Squared-Evec` collapses (`0.399`); `Direct W` `0.831` ($k=6$), boot `0.869`. *Boundaries:* `Reg. Spec` boot `0.905` `[0.796, 0.959]` (overlapping CI), `CRW` `0.876`; Stage 2 (`clip_zero`) Grover `0.839` vs. Direct/Reg. Spec `0.842`. |
| **3. Multiscale `[5, 15, 40]`** | $K_5$ + WS(15) + WS(40), **100 seeds**; mod. (`0.281`, cut `0.018`) & over-coupled (`2, 3`; cut `0.125, 0.187`) | **Moderate:** Full `0.971 / 0.958`, `w_mixed` `0.995 / 0.994`, Bright `0.989 / 0.984`, Bright-Comp `0.990 / 0.986`. **Over-coupled (`2/3`):** Full ARI `0.583 / 0.562` vs. Bright `0.484 / 0.429` (WF1 `0.349 / 0.376` vs. `0.318 / 0.350`) | **Moderate:** `Squared-Evec` `0.990 / 0.980`, `1/R_eff` `0.788 / 0.703`, `Reg. Spec` `0.704 / 0.566`, oracle Std CRW `0.622 / 0.430` (flat $T=1..100$; 73-cfg 100s Lazy-RW oracle `0.622 / 0.433`), `Direct W` `0.616 / 0.417`. **Over-coupled:** `Reg. Spec` ARI `0.368 / 0.310`, `1/R_eff` `0.276 / 0.208`. |
| **4. Cleaned SEC 13F (External GICS)** | Aligned `2026-09-30`, **23 filers**, **82-stock crowdedness panel** (`29,362 → 25,010` rows: `9` debt / `3,358` ETF-fund-warrant / `382` dual-class → `5,485` clean), `manager_idf_cosine` | Passive energy `0.1390 → 0.0952`; external GICS 40-perm null $p = 0.0244$. **Binary Biotech:** Full `ARI = 0.838`, `F1 = 0.909` (`15/15` recall), `Dark-Only = 0.789` | Biotech matched by CRW & Fourier; Bright-Only, Squared-Evec, Reg. Spec, `1/R_eff`, Direct $W$ all collapse (`ARI ≈ -0.11`). *Boundaries:* 4-group GICS (`0.188` vs. `Reg. Spec 0.195`), Mgr–Mgr (`0.409` vs. `0.450`). |

### Visual Highlights

![Multiscale Benchmark: Time-Scale-Invariant DTQW vs Classical RW](outputs/multiscale_rw_vs_dtqw.png)

![Port-Ordering Sensitivity Sweep on the 21-Node Mukai Network](outputs/port_ordering_sensitivity.png)

![60 US Equities Sector-Ordered Transition Matrices](outputs/finance_heatmaps.png)

---

## Repository Structure

```text
.
├── docs/
│   ├── thesis_expose.tex                # 2-page B.Sc. thesis proposal (LaTeX)
│   └── thesis_expose.pdf                # Compiled 2-page PDF proposal
├── src/dtqw/
│   ├── graph.py                         # Mukai 21-node graph, port ordering, lazy self-loops, rewiring
│   ├── operators.py                     # Hilbert space, Fourier, Grover, Weighted & Phase-Grover coins, S, U
│   ├── walk.py                          # Deterministic evolution, Schur eigenprojector P_bar(inf), P_bar(T), CRW
│   ├── szegedy.py                       # Exact O(N^3) / O(N^2) Szegedy N×N solver (w/ Schur fallback), dark projectors & R_eff
│   ├── baselines.py                     # Regularized Spectral (L_tau), Squared-Eigenvector Bright, deduplicated 73-cfg Lazy RW
│   ├── metrics.py                       # Degeneracy counts, contrast, Hungarian F1, kernel clustering & port sweeps
│   ├── finance.py                       # 60-stock US equity cache, synthetic factor model, RMT & Ledoit-Wolf graphs
│   ├── multiscale.py                    # Multiscale [5, 15, 40] heterogeneous mixing-time network generator
│   ├── sec13f.py                        # SEC EDGAR Form 13F-HR parser, quarter alignment, equity cleaning, external GICS
│   └── plots.py                         # Publication-style figure generators
├── scripts/
│   ├── _experiment_utils.py             # Shared provenance metadata, JSON sanitization, paired Wilcoxon & bootstrap helpers
│   ├── run_repro.py                     # 1. Mukai & Hatano (2020) 21-node reproduction
│   ├── run_port_ordering_sweep.py       # 2. Mukai-21 & non-planar Fourier port-ordering sensitivity sweeps
│   ├── run_finance_stress_test.py       # 3. 60-stock US equity benchmark (Stages 0-2, 500-iter bootstrap, top-k)
│   ├── run_snr_sweep.py                 # 4. Synthetic multi-factor SNR phase-transition sweep
│   ├── run_self_loop_sweep.py           # 5. Lazy self-loop alpha-sweep & Louvain resolution diagnostic
│   ├── run_multiscale_benchmark.py      # 6. 100-seed multiscale [5, 15, 40] weighted & unweighted benchmark
│   ├── run_13f_benchmark.py             # 7. Cleaned SEC EDGAR 13F Stock (External GICS) & Manager benchmark
│   ├── run_pre_expose_verification.py   # 8. Exact N×N isolated scaling, Phase-Grover, coupling & 73-config Lazy RW verification
│   ├── run_bright_dark_ablation.py      # 9. 100-seed Bright/Dark, Squared-Evec, Reg. Spectral & 1/R_eff ablation
│   └── verify_doc_numbers.py            # 10. Automated cross-check of all headline doc numbers against saved JSONs
├── tests/                               # 101 offline-safe pytest unit tests
├── data/
│   ├── us_sector_returns.csv            # Cached 60-stock US equity daily log-returns (2022–2024)
│   └── sec_13f_holdings.csv             # Cached SEC Form 13F-HR holdings (25 raw filers → 23 aligned 2026-09-30)
├── outputs/                             # Pre-generated JSON/CSV summaries & publication figures (PNG)
├── NOTES.md                             # Detailed technical notes & candid empirical discussion
├── pyproject.toml                       # Package & dependency specification
└── LICENSE                              # MIT License
```

---

## Quickstart & Reproducibility

### Installation
```bash
git clone https://github.com/nofilhabib/discrete-time-quantum-walk.git
cd discrete-time-quantum-walk
pip install -e ".[dev]"
```

### Run Offline Unit Tests & Doc Verification
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python3 -m pytest -q
python3 scripts/verify_doc_numbers.py
```

### Reproduce All Experiments
All empirical scripts read from the cached CSVs in `data/` by default (100% deterministic and offline-safe). Prefixing single-threaded BLAS flags avoids OpenMP contention during repeated eigendecompositions:

```bash
# 1. Mukai & Hatano (2020) 21-node reproduction & planar/non-planar port-ordering sweeps
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python3 scripts/run_repro.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python3 scripts/run_port_ordering_sweep.py --num-seeds 50

# 2. US 60-equity stress-test (Stages 0-2, bootstrap, top-k), synthetic SNR & lazy self-loop sweeps
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python3 scripts/run_finance_stress_test.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python3 scripts/run_snr_sweep.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python3 scripts/run_self_loop_sweep.py

# 3. 100-seed multiscale [5, 15, 40], cleaned SEC Form 13F, verification & Bright/Dark ablation
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python3 scripts/run_multiscale_benchmark.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python3 scripts/run_13f_benchmark.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python3 scripts/run_pre_expose_verification.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python3 scripts/run_bright_dark_ablation.py
```

*(Pass `--force-download` to `run_finance_stress_test.py` or `run_13f_benchmark.py` to refresh the local caches from `yfinance` / SEC EDGAR.)*

### Recompile the 2-Page Proposal
```bash
cd docs && tectonic -X compile thesis_expose.tex
```

---

## References
1. K. Mukai and N. Hatano, *Discrete-time quantum walk on complex networks for community detection*, Phys. Rev. Research **2**, 023378 (2020).
2. M. Szegedy, *Quantum speed-up of Markov chain based algorithms*, Proc. 45th IEEE FOCS, pp. 32–41 (2004).
3. Y. Higuchi, N. Konno, I. Sato, and E. Segawa, *Spectral and asymptotic properties of Grover walks on crystal lattices*, J. Funct. Anal. **267**, 4197–4235 (2014).
4. L. Laloux, P. Cizeau, J.-P. Bouchaud, and M. Potters, *Noise dressing of financial correlation matrices*, Phys. Rev. Lett. **83**, 1467 (1999).
5. V. A. Traag, L. Waltman, and N. J. van Eck, *From Louvain to Leiden: guaranteeing well-connected communities*, Sci. Rep. **9**, 5233 (2019).
