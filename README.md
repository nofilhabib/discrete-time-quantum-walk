# Discrete-Time Quantum Walks for Multiscale Community Detection

**Spectral Degeneracy, Dark Subspaces, and Multiscale Community Detection in Weighted Discrete-Time Quantum Walks**

A deterministic, reproducible Python research codebase reproducing **Mukai & Hatano** (*Phys. Rev. Research* **2**, 023378, 2020) and extending discrete-time quantum walk (DTQW) community detection to **weighted, non-planar, and multiscale complex networks**—including RMT-filtered US equity correlation graphs, heterogeneous mixing-time benchmarks, and live SEC EDGAR Form 13F institutional co-ownership networks.

- **2-Page Research Proposal (PDF):** [`docs/thesis_expose.pdf`](docs/thesis_expose.pdf) ([LaTeX source](docs/thesis_expose.tex))
- **Pre-Exposé Mathematical Verification Report:** [`outputs/pre_expose_verification/VERIFICATION_REPORT.md`](outputs/pre_expose_verification/VERIFICATION_REPORT.md)
- **Detailed Research Notes & Diagnostics:** [`NOTES.md`](NOTES.md)
- **Test Suite:** 56 offline-safe `pytest` unit tests covering unitarity, probability conservation, degenerate eigenprojectors, exact $N \times N$ Szegedy reduction, standalone $2M \times 2M$ brute-force checks, Effective Resistance identities, RMT pipelines, multiscale metrics, and 13F XML parsing.

---

## Core Finding

On unweighted planar graphs, Mukai & Hatano (2020) showed that a non-degenerate **Fourier coin** reveals communities while a **Grover coin** suffers from strong self-localization driven by its degenerate $\pm 1$ eigenspace.

On **weighted, non-planar, multiscale networks**, this hierarchy systematically reverses:
1. **Fourier port-ordering bias:** Local neighbor numbering is arbitrary on non-planar graphs, introducing **10.7%** relative matrix dispersion (`[2.09, 3.22]` off-diagonal contrast across 50 random port seeds on the 21-node graph) while ignoring edge weights.
2. **Two-regime spectral division of labor:** Once diagonal self-return is excluded in a kernel affinity $A = \frac{1}{2}(\bar{P}+\bar{P}^T)$ ($A_{ii}=0$), the **Weighted Grover (Szegedy) walk** ($\rho_i(0)=\frac{1}{d_i}P_i$) exhibits a clear two-regime reversal:
   - *Moderate coupling (`[5, 15, 40]`, Equity Stage 1):* Its coherent **Bright spectral kernel** drives the multiscale advantage over Fourier DTQWs (`0.062`), all 84 strength-normalized Classical/Lazy RW configs (`WorstF1 <= 0.472`), Direct $W$ (`0.515`), and dense $1/R_{\text{eff}}$ kernels (`0.738`) — reaching `WorstF1 = 0.989` Bright-only $|\psi_i^{(w)}\rangle$ and `0.896` full mixed (`1.000` weighted-mixed).
   - *Strong over-coupling ($w_{\text{out}}/w_{\text{in}} \ge 2.0$) & overlapping SEC 13F portfolios:* Its $(D-2N+1)$-dimensional cycle-localized **Dark Subspace** ($\ker(B)\oplus\ker(|B|)$, bridged to edge leverage scores via $(\Pi_{\text{dark},+})_{ee} = 1 - w_e R_{\text{eff}}(e)$) provides 3×–4× higher local contrast and stabilizes recovery (`ARI = 0.793/0.794` vs. Bright-only `0.526/0.565` and $1/R_{\text{eff}}$ `0.357/0.274`; SEC 13F `MacroF1 = 0.626` vs. Bright-only `0.519`).
3. **Exact $N \times N$ Szegedy solver & candid boundaries:** Our exact $N \times N$ Szegedy solver (`src/dtqw/szegedy.py`) matches full $D \times D$ Schur decomposition to $\le 3 \times 10^{-12}$ while scaling to $N = 1000$ ($D > 120{,}000$) in `1.20 s` and `238.7 MB` RAM without Krylov approximations. Weighted Grover wins strongly on RMT-cleaned sharpened equity weights (`ARI = 0.959` vs. Direct Spectral on $W$ `0.831`) and cleanly isolates the disjoint `Biotech_Clique` in real SEC Form 13F filings (`F1 = 0.923`, 12/12 pure vs. `0.875` for all baselines). Conversely, on sparse Ledoit–Wolf partial correlation matrices (`Direct Louvain ARI = 1.000`) and heavily overlapping multi-style portfolios, direct graph clustering or classical random walks remain stronger.

---

## Summary of Verified Benchmarks

| Benchmark | Setup | DTQW Result ($\bar{P}(\infty)$) | Classical Baselines & Boundaries |
| :--- | :--- | :--- | :--- |
| **1. Mukai Repro & Port Sweep** | $N=21$, $D=78$; 50 random port seeds | Exact $\pm 1$ Grover mult. (`20, 18`); Fourier contrast `2.71 ± 0.24` (`10.7%` disp.); geometric CCW `3.19` | Degree-rewired null collapses contrast `2.67 → 1.01`; port-averaged $\langle\bar{P}\rangle$ restores symmetry (`Acc = 0.986`). |
| **2. US Equities (Stage 1 RMT)** | 60 stocks, 6 GICS sectors, $T_{\text{obs}}=752$, $\gamma=2$, $D=490$ (5 MP signal modes) | W. Grover: contrast `28.64` vs. Fourier `4.18`; Spec. `ARI = 0.959`; $371$-dim dark space (`186 + 185`), $O((\theta-\pi)^2)$ cont. (`120 → 121`) | Direct Spec. on $W$ drops to `ARI = 0.831`; CRW best $T=3$ ties Spec. ARI. *Boundary:* Stage 2 Partial Corr. Direct Louvain = `1.000`. |
| **3. Multiscale `[5, 15, 40]`** | $K_5$ + WS(15) + WS(40), 15 seeds, ASPL `1.0 / 2.1 / 3.6`; upward $w_{\text{out}}/w_{\text{in}}$ sweep | **Moderate:** Bright $\|\psi_i^{(w)}\rangle$ `WorstF1 = 0.989`, full `0.896` (`weighted_mixed 1.000`; unw. Lazy `0.738`; Fourier `0.062/0.054`). **Over-coupled (`2–3`):** full `ARI = 0.793/0.794` vs. Bright `0.526/0.565` | 84 Classical/Lazy RW configs ($A_{ii}=0$): best `WorstF1 = 0.472`; Direct $W$ `0.515`; dense $1/R_{\text{eff}}$ `0.738` (collapses to `ARI = 0.274` at `3.0`). |
| **4. SEC EDGAR 13F Co-Ownership** | 25 filers (5 archetypes), $N=82$ stocks (`44/14/14/10`), TF-IDF vs. raw | TF-IDF cuts passive energy **25×**; W. Grover isolates `Biotech_Clique` at `F1 = 0.923` (12/12 pure vs. `0.875` all baselines) | *Boundary:* overlapping Tech/Value cliques favor CRW ($T=40$) / Direct $W$ (`MacroF1 = 0.678` vs. `0.626`); Manager–Manager `0.692` vs. `0.639`. |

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
│   ├── szegedy.py                       # Exact O(N^3) / O(N^2) Szegedy N×N solver, dark projectors & R_eff
│   ├── metrics.py                       # Degeneracy counts, contrast, Hungarian F1, kernel clustering benchmarks
│   ├── finance.py                       # 60-stock US equity cache, synthetic factor model, RMT & Ledoit-Wolf graphs
│   ├── multiscale.py                    # Multiscale [5, 15, 40] heterogeneous mixing-time network generator
│   ├── sec13f.py                        # SEC EDGAR Form 13F-HR XML fetcher, CSV cache & TF-IDF projections
│   └── plots.py                         # Publication-style figure generators
├── scripts/
│   ├── run_repro.py                     # 1. Mukai & Hatano (2020) 21-node reproduction
│   ├── run_port_ordering_sweep.py       # 2. 50-seed Fourier port-ordering sensitivity sweep
│   ├── run_finance_stress_test.py       # 3. 60-stock US equity correlation benchmark (Stages 0, 1, 2)
│   ├── run_snr_sweep.py                 # 4. Synthetic multi-factor SNR phase-transition sweep
│   ├── run_self_loop_sweep.py           # 5. Lazy self-loop alpha-sweep & Louvain resolution diagnostic
│   ├── run_multiscale_benchmark.py      # 6. Multiscale [5, 15, 40] weighted & unweighted benchmark
│   ├── run_13f_benchmark.py             # 7. Live/cached SEC EDGAR 13F Stock-Stock & Manager-Manager benchmark
│   ├── run_pre_expose_verification.py   # 8. Exact N×N scaling, Phase-Grover, coupling & Lazy RW verification
│   └── run_bright_dark_ablation.py      # 9. Bright-only vs. Dark-only vs. Full & 1/R_eff ablation suite
├── tests/
│   ├── test_dtqw.py                     # Core DTQW invariants, Mukai degeneracies & null-model tests
│   ├── test_finance.py                  # Phase-Grover unitarity, lazy self-loops & RMT graph tests
│   ├── test_multiscale.py               # Self-loop shift invariance, multiscale topology & Hungarian F1 tests
│   ├── test_13f.py                      # Offline 13F XML parser & TF-IDF co-ownership tests
│   └── test_pre_expose_verification.py  # Exact N×N Szegedy identities, Foster's theorem & detailed balance
├── data/
│   ├── us_sector_returns.csv            # Cached 60-stock US equity daily log-returns (2022–2024)
│   └── sec_13f_holdings.csv             # Cached SEC Form 13F-HR common-equity holdings (25 managers)
├── outputs/                             # Pre-generated publication figures (PNG)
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

### Run Offline Unit Tests
```bash
pytest -v
```

### Reproduce All Experiments
All empirical scripts read from the cached CSVs in `data/` by default (100% deterministic and offline-safe). On macOS with Anaconda/OpenBLAS, prefixing single-threaded BLAS flags prevents OpenMP thread contention during repeated Schur decompositions:

```bash
# 1. Mukai & Hatano (2020) 21-node reproduction & port-ordering sensitivity
python3 scripts/run_repro.py
python3 scripts/run_port_ordering_sweep.py --num-seeds 50

# 2. US 60-equity correlation stress-test, synthetic SNR sweep & lazy self-loop sweep
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/run_finance_stress_test.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/run_snr_sweep.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/run_self_loop_sweep.py

# 3. Multiscale [5, 15, 40] benchmark, SEC Form 13F & pre-exposé verification suite
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/run_multiscale_benchmark.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/run_13f_benchmark.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/run_pre_expose_verification.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/run_bright_dark_ablation.py
```

*(Pass `--force-download` to `run_finance_stress_test.py` or `run_13f_benchmark.py` to refresh the local caches from `yfinance` / SEC EDGAR.)*

### Recompile the 2-Page Proposal
```bash
cd docs && tectonic thesis_expose.tex
```

---

## References
1. K. Mukai and N. Hatano, *Discrete-time quantum walk on complex networks for community detection*, Phys. Rev. Research **2**, 023378 (2020).
2. M. Szegedy, *Quantum speed-up of Markov chain based algorithms*, Proc. 45th IEEE FOCS, pp. 32–41 (2004).
3. Y. Higuchi, N. Konno, I. Sato, and E. Segawa, *Spectral and asymptotic properties of Grover walks on crystal lattices*, J. Funct. Anal. **267**, 4197–4235 (2014).
4. L. Laloux, P. Cizeau, J.-P. Bouchaud, and M. Potters, *Noise dressing of financial correlation matrices*, Phys. Rev. Lett. **83**, 1467 (1999).
5. V. A. Traag, L. Waltman, and N. J. van Eck, *From Louvain to Leiden: guaranteeing well-connected communities*, Sci. Rep. **9**, 5233 (2019).
