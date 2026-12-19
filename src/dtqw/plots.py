"""Publication-style matplotlib visualizations for the DTQW community-detection experiment."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from dtqw.graph import CommunityGraph
from dtqw.metrics import DegeneracySummary, PortOrderingSweepResult, eigenvalue_degeneracy_summary
from dtqw.walk import UnitarySpectrum, spectral_decomposition_unitary

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "savefig.dpi": 220,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def plot_network_graph(
    graph: CommunityGraph,
    output_path: str | Path,
) -> Path:
    """Plot the 21-node, 3-community network with community colors, hubs, and bridge edges."""
    out = _ensure_parent(output_path)
    pos = graph.positions
    if pos is None:
        import networkx as nx

        pos = nx.spring_layout(graph.to_networkx(), seed=42)

    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    ax.set_aspect("equal")
    ax.axis("off")

    comm = graph.node_to_community
    hub_set = set(graph.hubs)

    # Draw intra-community edges first, then highlight inter-community bridge edges.
    for u, v in graph.edges:
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        if comm[u] == comm[v]:
            ax.plot([x0, x1], [y0, y1], color="#94a3b8", lw=1.4, zorder=1)
        else:
            ax.plot(
                [x0, x1],
                [y0, y1],
                color="#1e293b",
                lw=2.2,
                ls="--",
                zorder=2,
            )

    # Draw nodes with halo rings on hubs.
    for node in range(graph.num_nodes):
        x, y = pos[node]
        color = graph.community_colors.get(int(comm[node]), "#475569")
        is_hub = node in hub_set
        if is_hub:
            halo = Circle((x, y), radius=0.255, facecolor="none", edgecolor="#f59e0b", lw=2.6, zorder=3)
            ax.add_patch(halo)
            radius = 0.205
        else:
            radius = 0.175

        circ = Circle((x, y), radius=radius, facecolor=color, edgecolor="white", lw=1.6, zorder=4)
        ax.add_patch(circ)
        ax.text(
            x,
            y,
            str(graph.labels_1based[node]),
            color="white",
            ha="center",
            va="center",
            fontsize=9.5 if is_hub else 8.8,
            fontweight="bold",
            zorder=5,
        )

    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.65, max(xs) + 0.65)
    ax.set_ylim(min(ys) - 0.65, max(ys) + 0.75)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Community 1 (1–7)", markerfacecolor=graph.community_colors[0], markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Community 2 (8–14)", markerfacecolor=graph.community_colors[1], markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Community 3 (15–21)", markerfacecolor=graph.community_colors[2], markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Hubs (1, 13, 21)", markerfacecolor="#475569", markeredgecolor="#f59e0b", markeredgewidth=2.0, markersize=9.5),
        Line2D([0], [0], color="#1e293b", lw=2.0, ls="--", label="Bridge edges (7–8, 6–20, 14–15)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=2,
        frameon=False,
    )

    ax.set_title(
        f"Mukai–Hatano 3-Community Network (N = {graph.num_nodes}, |E| = {graph.num_edges}, D = {graph.num_directed_edges})",
        fontweight="bold",
        pad=10,
    )

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_port_ordering_sensitivity(
    sweep: PortOrderingSweepResult,
    graph: CommunityGraph,
    output_path: str | Path,
    vmax: float = 0.06,
) -> Path:
    """Plot 4-panel port-ordering sensitivity analysis for Fourier DTQW across random seeds.

    Panels:
      (a) Off-diagonal contrast ratio distribution across random seeds vs deterministic orderings
      (b) Mukai threshold accuracy Acc(q=1/D) distribution across random seeds vs baselines
      (c) Ensemble-averaged transition probability heatmap <P_bar_random(inf)>
      (d) Per-entry standard deviation heatmap Std_s[P_bar^(s)(inf)]
    """
    out = _ensure_parent(output_path)

    off_ratios = np.array([m.offdiag_contrast_ratio for m in sweep.random_metrics], dtype=float)
    accs = np.array([m.threshold_accuracy for m in sweep.random_metrics], dtype=float)
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.11, 0.11, size=len(off_ratios))

    fig, axes = plt.subplots(1, 4, figsize=(19.0, 4.7), constrained_layout=True)

    ref_styles = {
        "ascending": ("#2b6cb0", "--", "Ascending IDs"),
        "geometric": ("#0d9488", "-.", "Geometric (CCW)"),
        "degree_desc": ("#7c3aed", ":", "Degree desc."),
    }

    # Panel (a): Off-diagonal contrast ratio distribution
    ax = axes[0]
    bp = ax.boxplot(
        [off_ratios],
        positions=[0.0],
        widths=0.34,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0f172a", "linewidth": 2.0},
        boxprops={"facecolor": "#bfdbfe", "edgecolor": "#3b82f6", "linewidth": 1.2},
        whiskerprops={"color": "#475569", "linewidth": 1.2},
        capprops={"color": "#475569", "linewidth": 1.2},
    )
    _ = bp
    ax.scatter(jitter, off_ratios, s=22, color="#1d4ed8", alpha=0.65, zorder=3, label=f"Random ({sweep.num_random_seeds} seeds)")
    for key, (color, ls, lbl) in ref_styles.items():
        if key in sweep.deterministic_metrics:
            val = sweep.deterministic_metrics[key].offdiag_contrast_ratio
            ax.axhline(val, color=color, ls=ls, lw=1.8, label=f"{lbl} ({val:.2f})")
    ens_ratio = sweep.ensemble_mean_metrics.offdiag_contrast_ratio
    ax.axhline(ens_ratio, color="#d97706", ls="-", lw=2.0, label=f"Port-avg <P> ({ens_ratio:.2f})")
    ax.set_xticks([0.0])
    ax.set_xticklabels([f"Random\n(n={sweep.num_random_seeds})"])
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylabel("Off-diag contrast ratio (IntraOff / Inter)")
    ax.set_title("(a) Contrast Ratio Sensitivity", fontweight="bold", pad=8)
    ax.grid(True, axis="y", ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6, loc="lower right")

    # Panel (b): Mukai threshold accuracy Acc(q = 1/D)
    ax = axes[1]
    ax.boxplot(
        [accs],
        positions=[0.0],
        widths=0.34,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0f172a", "linewidth": 2.0},
        boxprops={"facecolor": "#bbf7d0", "edgecolor": "#16a34a", "linewidth": 1.2},
        whiskerprops={"color": "#475569", "linewidth": 1.2},
        capprops={"color": "#475569", "linewidth": 1.2},
    )
    ax.scatter(jitter, accs, s=22, color="#15803d", alpha=0.65, zorder=3, label=f"Random ({sweep.num_random_seeds} seeds)")
    for key, (color, ls, lbl) in ref_styles.items():
        if key in sweep.deterministic_metrics:
            val = sweep.deterministic_metrics[key].threshold_accuracy
            ax.axhline(val, color=color, ls=ls, lw=1.8, label=f"{lbl} ({val:.3f})")
    ens_acc = sweep.ensemble_mean_metrics.threshold_accuracy
    ax.axhline(ens_acc, color="#d97706", ls="-", lw=2.0, label=f"Port-avg <P> ({ens_acc:.3f})")
    g_acc = sweep.grover_metrics.threshold_accuracy
    ax.axhline(g_acc, color="#c53030", ls=(0, (3, 1, 1, 1)), lw=1.6, label=f"Grover inv. ({g_acc:.3f})")
    ax.set_xticks([0.0])
    ax.set_xticklabels([f"Random\n(n={sweep.num_random_seeds})"])
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(min(0.88, float(np.min(accs)) - 0.02), 1.005)
    ax.set_ylabel("Threshold accuracy Acc($q=1/D$)")
    ax.set_title("(b) Community Accuracy Sensitivity", fontweight="bold", pad=8)
    ax.grid(True, axis="y", ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6, loc="lower right")

    # Panel (c): Ensemble-averaged <P_bar_random(inf)>
    ax = axes[2]
    im_mean = ax.imshow(
        sweep.ensemble_mean_P,
        origin="upper",
        cmap="viridis",
        vmin=0.0,
        vmax=vmax,
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_title(f"(c) Port-Averaged $\\langle\\bar{{P}}\\rangle$ ({sweep.num_random_seeds} seeds)", fontweight="bold", pad=8)
    _annotate_heatmap_axes(ax, graph, show_ylabel=True)
    cbar_m = fig.colorbar(im_mean, ax=ax, fraction=0.046, pad=0.04, extend="max")
    cbar_m.set_label("$\\langle\\bar{P}(i \\to l)\\rangle$")

    # Panel (d): Entrywise Std_s[P_bar^(s)(inf)]
    ax = axes[3]
    im_std = ax.imshow(
        sweep.ensemble_std_P,
        origin="upper",
        cmap="magma",
        vmin=0.0,
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_title("(d) Entrywise Std $\\sigma[\\bar{P}(i \\to l)]$", fontweight="bold", pad=8)
    _annotate_heatmap_axes(ax, graph, show_ylabel=False)
    cbar_s = fig.colorbar(im_std, ax=ax, fraction=0.046, pad=0.04)
    cbar_s.set_label("Std across port seeds")

    fig.suptitle(
        f"Fourier DTQW Port-Ordering Sensitivity Sweep (N={graph.num_nodes}, D={graph.num_directed_edges}, {sweep.num_random_seeds} Random Seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _annotate_heatmap_axes(ax: plt.Axes, graph: CommunityGraph, show_ylabel: bool = True) -> None:
    """Apply 1-based ticks and community boundary dividers to an N x N transition heatmap."""
    N = graph.num_nodes
    ticks = np.arange(N)
    labels = [str(lbl) for lbl in graph.labels_1based]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.2)
    ax.set_xlabel("Final node l")
    if show_ylabel:
        ax.set_ylabel("Initial node i")

    # Community boundaries between consecutive community blocks
    comm = graph.node_to_community
    boundaries = [idx - 0.5 for idx in range(1, N) if comm[idx] != comm[idx - 1]]
    for b in boundaries:
        ax.axhline(b, color="white", lw=1.1, ls="--", alpha=0.85)
        ax.axvline(b, color="white", lw=1.1, ls="--", alpha=0.85)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#cbd5e1")
        spine.set_linewidth(0.8)


def plot_transition_heatmaps(
    P_fourier: np.ndarray,
    P_grover: np.ndarray,
    P_crw_inf: np.ndarray,
    P_crw_finite: np.ndarray,
    graph: CommunityGraph,
    output_path: str | Path,
    vmax: float = 0.06,
    crw_finite_T: int = 15,
) -> Path:
    """Plot side-by-side normalized transition probability heatmaps (colorbar 0..0.06)."""
    out = _ensure_parent(output_path)

    panels = [
        ("Fourier DTQW — $\\bar{P}(\\infty)$", P_fourier),
        ("Grover DTQW — $\\bar{P}(\\infty)$", P_grover),
        ("Classical RW — $\\bar{P}(\\infty) = 1/D$", P_crw_inf),
        (f"Classical RW — $\\bar{{P}}(T={crw_finite_T})$", P_crw_finite),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(18.2, 4.7), constrained_layout=True)
    im = None
    for idx, (title, mat) in enumerate(panels):
        ax = axes[idx]
        im = ax.imshow(
            mat,
            origin="upper",
            cmap="viridis",
            vmin=0.0,
            vmax=vmax,
            interpolation="nearest",
            aspect="equal",
        )
        ax.set_title(title, fontweight="bold", pad=8)
        _annotate_heatmap_axes(ax, graph, show_ylabel=(idx == 0))

    assert im is not None
    cbar = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.02, extend="max")
    cbar.set_label("Normalized transition probability $\\bar{P}(i \\to l)$", labelpad=10)
    q = 1.0 / float(graph.num_directed_edges)
    if 0.0 < q < vmax:
        cbar.ax.axhline(q, color="#f59e0b", lw=2.0)
        cbar.ax.annotate(
            f"$q=1/D$",
            xy=(0.0, q),
            xytext=(-0.25, q),
            xycoords=("axes fraction", "data"),
            textcoords=("axes fraction", "data"),
            color="#b45309",
            fontsize=7.8,
            fontweight="bold",
            ha="right",
            va="center",
        )

    fig.suptitle(
        "Normalized Infinite-Time-Averaged Transition Probability Heatmaps (Mukai & Hatano Convention)",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fourier_raw_vs_normalized(
    P_raw: np.ndarray,
    P_norm: np.ndarray,
    graph: CommunityGraph,
    output_path: str | Path,
    vmax_norm: float = 0.06,
) -> Path:
    """Plot Fourier raw p_bar (hub detection, Fig. 4a) alongside normalized P_bar (communities, Fig. 4b)."""
    out = _ensure_parent(output_path)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), constrained_layout=True)

    im0 = axes[0].imshow(P_raw, origin="upper", cmap="viridis", vmin=0.0, interpolation="nearest")
    axes[0].set_title("Fourier DTQW — Raw $\\bar{p}(i \\to l)$ (Hubs: 1, 13, 21)", fontweight="bold", pad=8)
    _annotate_heatmap_axes(axes[0], graph, show_ylabel=True)
    cbar0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    cbar0.set_label("$\\bar{p}(i \\to l)$")

    im1 = axes[1].imshow(
        P_norm, origin="upper", cmap="viridis", vmin=0.0, vmax=vmax_norm, interpolation="nearest"
    )
    axes[1].set_title("Fourier DTQW — Degree-Normalized $\\bar{P}(i \\to l) = \\bar{p}/k_l$", fontweight="bold", pad=8)
    _annotate_heatmap_axes(axes[1], graph, show_ylabel=False)
    cbar1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, extend="max")
    cbar1.set_label("$\\bar{P}(i \\to l)$")

    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_eigenvalue_spectrum(
    U_fourier: np.ndarray,
    U_grover: np.ndarray,
    output_path: str | Path,
    deg_tol: float = 1e-9,
    spec_fourier: UnitarySpectrum | None = None,
    spec_grover: UnitarySpectrum | None = None,
) -> Path:
    """Plot unit-circle eigenvalues and phase histogram for Fourier vs Grover walks (Mukai Fig. 3b-d)."""
    out = _ensure_parent(output_path)
    sf = spectral_decomposition_unitary(U_fourier, deg_tol=deg_tol) if spec_fourier is None else spec_fourier
    sg = spectral_decomposition_unitary(U_grover, deg_tol=deg_tol) if spec_grover is None else spec_grover
    df: DegeneracySummary = eigenvalue_degeneracy_summary(U_fourier, deg_tol=deg_tol, spectrum=sf)
    dg: DegeneracySummary = eigenvalue_degeneracy_summary(U_grover, deg_tol=deg_tol, spectrum=sg)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), constrained_layout=True)
    theta = np.linspace(0.0, 2.0 * np.pi, 400)

    for ax, spec, summary, title, color in [
        (axes[0], sf, df, f"Fourier Spectrum ({df.num_distinct}/{df.dim} distinct)", "#2b6cb0"),
        (axes[1], sg, dg, f"Grover Spectrum (+1: x{dg.multiplicity_plus_one}, -1: x{dg.multiplicity_minus_one})", "#c53030"),
    ]:
        ax.plot(np.cos(theta), np.sin(theta), color="#cbd5e1", lw=1.2, zorder=1)
        ax.axhline(0.0, color="#e2e8f0", lw=0.8, zorder=0)
        ax.axvline(0.0, color="#e2e8f0", lw=0.8, zorder=0)
        for rep, mult in summary.cluster_multiplicities:
            size = 24 + 14 * (mult - 1) if mult > 1 else 26
            edge = "#0f172a" if mult > 1 else "none"
            ax.scatter(
                [rep.real],
                [rep.imag],
                s=size,
                color=color,
                edgecolors=edge,
                linewidths=1.0,
                alpha=0.88,
                zorder=3,
            )
            if mult > 2:
                offset_x = -0.28 if rep.real > 0 else 0.10
                ax.annotate(
                    f"x{mult}",
                    (rep.real, rep.imag),
                    xytext=(rep.real + offset_x, rep.imag + 0.14),
                    fontsize=8.5,
                    fontweight="bold",
                    color="#0f172a",
                )
        ax.set_aspect("equal")
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_xlabel("Re($\\lambda$)")
        ax.set_ylabel("Im($\\lambda$)")
        ax.set_title(title, fontweight="bold")

    # Canonicalize phases at the -pi / +pi branch cut (eigenvalue -1) to +pi
    def _canon_phases(phases: np.ndarray) -> np.ndarray:
        return np.where(np.abs(phases + np.pi) < 1e-9, np.pi, phases)

    bins = np.linspace(-np.pi, np.pi, 21)
    axes[2].hist(
        _canon_phases(sf.phases), bins=bins, alpha=0.65, color="#2b6cb0", label="Fourier", edgecolor="white"
    )
    axes[2].hist(
        _canon_phases(sg.phases), bins=bins, alpha=0.55, color="#c53030", label="Grover", edgecolor="white"
    )
    axes[2].set_xlabel("Eigenphase $\\theta_\\mu$ (rad)")
    axes[2].set_ylabel("Count")
    axes[2].set_title("Eigenphase Distribution", fontweight="bold")
    axes[2].set_xticks([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi])
    axes[2].set_xticklabels(["$-\\pi$", "$-\\pi/2$", "$0$", "$\\pi/2$", "$\\pi$"])
    axes[2].legend(frameon=False)

    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_convergence(
    T_values: Sequence[int],
    errors_by_model: Mapping[str, np.ndarray],
    output_path: str | Path,
) -> Path:
    """Plot log-log convergence ``||P_bar(T) - P_bar(inf)||_F`` vs time horizon ``T``."""
    out = _ensure_parent(output_path)
    T_arr = np.asarray(T_values, dtype=float)

    style_map = {
        "Fourier DTQW": ("#2b6cb0", "o", "-"),
        "Grover DTQW": ("#c53030", "s", "-"),
        "Classical RW": ("#0d9488", "^", "--"),
    }

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    first_series = None
    for name, errs in errors_by_model.items():
        color, marker, ls = style_map.get(name, ("#475569", "d", "-"))
        ax.loglog(T_arr, errs, label=name, color=color, marker=marker, ls=ls, lw=1.8, ms=4.5)
        if first_series is None:
            first_series = np.asarray(errs, dtype=float)

    # Reference O(1/T) slope line anchored near the upper end of the plot
    if first_series is not None and len(T_arr) >= 2:
        anchor = float(first_series[0]) * float(T_arr[0]) * 1.4
        ref = anchor / T_arr
        ax.loglog(T_arr, ref, color="#64748b", ls=":", lw=1.4, label="$O(1/T)$ reference")

    ax.set_xlabel("Time window $T$")
    ax.set_ylabel("$\\|\\bar{P}(T) - \\bar{P}(\\infty)\\|_F$")
    ax.set_title("Convergence of Finite-Time Average $\\bar{P}(T)$ to $\\bar{P}(\\infty)$", fontweight="bold")
    ax.grid(True, which="both", ls=":", color="#e2e8f0", lw=0.8)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_port_ordering_sensitivity(
    sweep: PortOrderingSweepResult,
    graph: CommunityGraph,
    output_path: str | Path,
    vmax: float = 0.06,
) -> Path:
    """Plot 4-panel port-ordering sensitivity analysis for Fourier DTQW across random seeds.

    Panels:
      (a) Off-diagonal contrast ratio distribution across random seeds vs deterministic orderings
      (b) Mukai threshold accuracy Acc(q=1/D) distribution across random seeds vs baselines
      (c) Ensemble-averaged transition probability heatmap <P_bar_random(inf)>
      (d) Per-entry standard deviation heatmap Std_s[P_bar^(s)(inf)]
    """
    out = _ensure_parent(output_path)

    off_ratios = np.array([m.offdiag_contrast_ratio for m in sweep.random_metrics], dtype=float)
    accs = np.array([m.threshold_accuracy for m in sweep.random_metrics], dtype=float)
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.11, 0.11, size=len(off_ratios))

    fig, axes = plt.subplots(1, 4, figsize=(19.0, 4.7), constrained_layout=True)

    ref_styles = {
        "ascending": ("#2b6cb0", "--", "Ascending IDs"),
        "geometric": ("#0d9488", "-.", "Geometric (CCW)"),
        "degree_desc": ("#7c3aed", ":", "Degree desc."),
    }

    # Panel (a): Off-diagonal contrast ratio distribution
    ax = axes[0]
    bp = ax.boxplot(
        [off_ratios],
        positions=[0.0],
        widths=0.34,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0f172a", "linewidth": 2.0},
        boxprops={"facecolor": "#bfdbfe", "edgecolor": "#3b82f6", "linewidth": 1.2},
        whiskerprops={"color": "#475569", "linewidth": 1.2},
        capprops={"color": "#475569", "linewidth": 1.2},
    )
    _ = bp
    ax.scatter(jitter, off_ratios, s=22, color="#1d4ed8", alpha=0.65, zorder=3, label=f"Random ({sweep.num_random_seeds} seeds)")
    for key, (color, ls, lbl) in ref_styles.items():
        if key in sweep.deterministic_metrics:
            val = sweep.deterministic_metrics[key].offdiag_contrast_ratio
            ax.axhline(val, color=color, ls=ls, lw=1.8, label=f"{lbl} ({val:.2f})")
    ens_ratio = sweep.ensemble_mean_metrics.offdiag_contrast_ratio
    ax.axhline(ens_ratio, color="#d97706", ls="-", lw=2.0, label=f"Port-avg <P> ({ens_ratio:.2f})")
    ax.set_xticks([0.0])
    ax.set_xticklabels([f"Random\n(n={sweep.num_random_seeds})"])
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylabel("Off-diag contrast ratio (IntraOff / Inter)")
    ax.set_title("(a) Contrast Ratio Sensitivity", fontweight="bold", pad=8)
    ax.grid(True, axis="y", ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6, loc="lower right")

    # Panel (b): Mukai threshold accuracy Acc(q = 1/D)
    ax = axes[1]
    ax.boxplot(
        [accs],
        positions=[0.0],
        widths=0.34,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0f172a", "linewidth": 2.0},
        boxprops={"facecolor": "#bbf7d0", "edgecolor": "#16a34a", "linewidth": 1.2},
        whiskerprops={"color": "#475569", "linewidth": 1.2},
        capprops={"color": "#475569", "linewidth": 1.2},
    )
    ax.scatter(jitter, accs, s=22, color="#15803d", alpha=0.65, zorder=3, label=f"Random ({sweep.num_random_seeds} seeds)")
    for key, (color, ls, lbl) in ref_styles.items():
        if key in sweep.deterministic_metrics:
            val = sweep.deterministic_metrics[key].threshold_accuracy
            ax.axhline(val, color=color, ls=ls, lw=1.8, label=f"{lbl} ({val:.3f})")
    ens_acc = sweep.ensemble_mean_metrics.threshold_accuracy
    ax.axhline(ens_acc, color="#d97706", ls="-", lw=2.0, label=f"Port-avg <P> ({ens_acc:.3f})")
    g_acc = sweep.grover_metrics.threshold_accuracy
    ax.axhline(g_acc, color="#c53030", ls=(0, (3, 1, 1, 1)), lw=1.6, label=f"Grover inv. ({g_acc:.3f})")
    ax.set_xticks([0.0])
    ax.set_xticklabels([f"Random\n(n={sweep.num_random_seeds})"])
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(min(0.88, float(np.min(accs)) - 0.02), 1.005)
    ax.set_ylabel("Threshold accuracy Acc($q=1/D$)")
    ax.set_title("(b) Community Accuracy Sensitivity", fontweight="bold", pad=8)
    ax.grid(True, axis="y", ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6, loc="lower right")

    # Panel (c): Ensemble-averaged <P_bar_random(inf)>
    ax = axes[2]
    im_mean = ax.imshow(
        sweep.ensemble_mean_P,
        origin="upper",
        cmap="viridis",
        vmin=0.0,
        vmax=vmax,
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_title(f"(c) Port-Averaged $\\langle\\bar{{P}}\\rangle$ ({sweep.num_random_seeds} seeds)", fontweight="bold", pad=8)
    _annotate_heatmap_axes(ax, graph, show_ylabel=True)
    cbar_m = fig.colorbar(im_mean, ax=ax, fraction=0.046, pad=0.04, extend="max")
    cbar_m.set_label("$\\langle\\bar{P}(i \\to l)\\rangle$")

    # Panel (d): Entrywise Std_s[P_bar^(s)(inf)]
    ax = axes[3]
    im_std = ax.imshow(
        sweep.ensemble_std_P,
        origin="upper",
        cmap="magma",
        vmin=0.0,
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_title("(d) Entrywise Std $\\sigma[\\bar{P}(i \\to l)]$", fontweight="bold", pad=8)
    _annotate_heatmap_axes(ax, graph, show_ylabel=False)
    cbar_s = fig.colorbar(im_std, ax=ax, fraction=0.046, pad=0.04)
    cbar_s.set_label("Std across port seeds")

    fig.suptitle(
        f"Fourier DTQW Port-Ordering Sensitivity Sweep (N={graph.num_nodes}, D={graph.num_directed_edges}, {sweep.num_random_seeds} Random Seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
