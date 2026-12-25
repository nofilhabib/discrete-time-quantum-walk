"""Publication-style matplotlib visualizations for DTQW and financial network benchmarks."""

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
from dtqw.metrics import (
    DegeneracySummary,
    KernelBenchmarkRow,
    PortOrderingSweepResult,
    eigenvalue_degeneracy_summary,
)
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


def _log_space_band(mu: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positive multiplicative error band on a log axis: ``mu * exp(±sd / mu)`` (no arbitrary floor)."""
    safe_mu = np.maximum(np.asarray(mu, dtype=float), 1e-12)
    rel = np.clip(np.asarray(sd, dtype=float) / safe_mu, 0.0, 2.5)
    return safe_mu * np.exp(-rel), safe_mu * np.exp(rel)


def _pooled_offdiag_vmax(matrices: Sequence[np.ndarray], pct: float = 99.0) -> float:
    """Compute a pooled off-diagonal percentile ``vmax`` across side-by-side heatmaps."""
    vals = []
    for mat in matrices:
        arr = np.asarray(mat, dtype=float)
        off = arr[~np.eye(arr.shape[0], dtype=bool)]
        vals.append(off)
    pooled = np.concatenate(vals) if vals else np.array([1.0])
    return max(float(np.percentile(pooled, pct)), 1e-6)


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

    for u, v in graph.edges:
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        if comm[u] == comm[v]:
            ax.plot([x0, x1], [y0, y1], color="#94a3b8", lw=1.4, zorder=1)
        else:
            ax.plot([x0, x1], [y0, y1], color="#1e293b", lw=2.2, ls="--", zorder=2)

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
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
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
            "$q=1/D$",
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
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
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

    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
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

    def _canon_phases(phases: np.ndarray) -> np.ndarray:
        out = np.where(np.abs(phases + np.pi) < 1e-9, np.pi, phases)
        return np.where(np.abs(out) < 1e-9, 0.0, out)

    # Odd bin count (21 bins / 22 edges) centers one bin directly on 0.0 so +1 degeneracies do not split.
    bins = np.linspace(-np.pi, np.pi, 22)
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

    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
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
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out


def plot_port_ordering_sensitivity(
    sweep: PortOrderingSweepResult,
    graph: CommunityGraph,
    output_path: str | Path,
    vmax: float = 0.06,
) -> Path:
    """Plot 4-panel port-ordering sensitivity analysis for Fourier DTQW across random seeds."""
    out = _ensure_parent(output_path)

    off_ratios = np.array([m.offdiag_contrast_ratio for m in sweep.random_metrics], dtype=float)
    accs = np.array([m.threshold_accuracy for m in sweep.random_metrics], dtype=float)
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.11, 0.11, size=len(off_ratios))

    fig, axes = plt.subplots(1, 4, figsize=(19.0, 5.0), constrained_layout=True)

    ref_styles = {
        "ascending": ("#2b6cb0", "--", "Ascending IDs"),
        "geometric": ("#0d9488", "-.", "Geometric (CCW)"),
        "degree_desc": ("#7c3aed", ":", "Degree desc."),
    }

    ax = axes[0]
    ax.boxplot(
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
    ax.scatter(jitter, off_ratios, s=22, color="#1d4ed8", alpha=0.65, zorder=3, label=f"Random ({sweep.num_random_seeds} seeds)")
    for key, (color, ls, lbl) in ref_styles.items():
        if key in sweep.deterministic_metrics:
            val = sweep.deterministic_metrics[key].offdiag_contrast_ratio
            ax.axhline(val, color=color, ls=ls, lw=1.8, label=f"{lbl} ({val:.2f})")
    ens_ratio = sweep.ensemble_mean_metrics.offdiag_contrast_ratio
    ax.axhline(ens_ratio, color="#d97706", ls="-", lw=2.0, label=f"Port-avg <P> ({ens_ratio:.2f})")
    g_ratio = sweep.grover_metrics.offdiag_contrast_ratio
    ax.axhline(g_ratio, color="#c53030", ls=(0, (3, 1, 1, 1)), lw=1.6, label=f"Grover inv. ({g_ratio:.2f})")
    ax.set_xticks([0.0])
    ax.set_xticklabels([f"Random\n(n={sweep.num_random_seeds})"])
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(0.0, max(float(np.max(off_ratios)) * 1.15, ens_ratio * 1.15, g_ratio * 1.10))
    ax.set_ylabel("Off-diag contrast ratio (IntraOff / Inter)")
    ax.set_title("(a) Contrast Ratio Sensitivity", fontweight="bold", pad=8)
    ax.grid(True, axis="y", ls=":", color="#e2e8f0")
    leg_a = ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=1,
    )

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
    ax.set_ylim(0.94, 1.00)
    ax.set_ylabel("Threshold accuracy Acc($q=1/D$)")
    ax.set_title("(b) Community Accuracy Sensitivity", fontweight="bold", pad=8)
    ax.grid(True, axis="y", ls=":", color="#e2e8f0")
    leg_b = ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=1,
    )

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

    fig.savefig(out, bbox_inches="tight", bbox_extra_artists=(leg_a, leg_b), pad_inches=0.14)
    plt.close(fig)
    return out


def _annotate_sector_heatmap(
    ax: plt.Axes,
    graph: CommunityGraph,
    show_ylabel: bool = True,
    show_xlabel: bool = True,
) -> None:
    """Place sector block boundaries and centered sector labels on an N x N equity heatmap."""
    N = graph.num_nodes
    comm = graph.node_to_community
    boundaries = [idx - 0.5 for idx in range(1, N) if comm[idx] != comm[idx - 1]]
    for b in boundaries:
        ax.axhline(b, color="white", lw=1.1, ls="--", alpha=0.85)
        ax.axvline(b, color="white", lw=1.1, ls="--", alpha=0.85)

    centers: list[float] = []
    labels: list[str] = []
    for cid, nodes in sorted(graph.communities.items()):
        centers.append(0.5 * (nodes[0] + nodes[-1]))
        raw_name = (
            graph.community_names.get(cid, f"C{cid + 1}")
            if graph.community_names is not None
            else f"C{cid + 1}"
        )
        short = (
            raw_name.replace("Consumer Staples", "Staples")
            .replace("Technology", "Tech")
            .replace("Healthcare", "Health")
            .replace("Financials", "Fin.")
            .replace("Utilities", "Util.")
        )
        labels.append(short)

    if show_xlabel:
        ax.set_xticks(centers)
        ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.0)
    else:
        ax.set_xticks([])
    if show_ylabel:
        ax.set_yticks(centers)
        ax.set_yticklabels(labels, fontsize=8.0)
    else:
        ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#cbd5e1")
        spine.set_linewidth(0.8)


def plot_finance_heatmaps(
    stage0_by_name: Mapping[str, KernelBenchmarkRow],
    stage1_by_name: Mapping[str, KernelBenchmarkRow],
    graph0: CommunityGraph,
    graph1: CommunityGraph,
    output_path: str | Path,
) -> Path:
    """Plot 2x4 sector-ordered transition probability heatmaps: Stage 0 (Raw) vs. Stage 1 (Denoised)."""
    out = _ensure_parent(output_path)

    def _find(by_name: Mapping[str, KernelBenchmarkRow], prefix: str) -> KernelBenchmarkRow:
        for k, v in by_name.items():
            if k.startswith(prefix):
                return v
        raise KeyError(f"No benchmark row starting with {prefix!r}")

    col_specs = [
        ("Fourier DTQW (weight_desc)", "Fourier (weight_desc)"),
        ("Weighted Grover (Szegedy, pi)", "Weighted Grover ($\\theta=\\pi$)"),
        ("Phase-Grover (best=", "Best Phase-Grover"),
        ("Classical RW (T=15)", "Classical RW ($T=15$)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(18.2, 8.8), constrained_layout=True)

    for row_idx, (stage_lbl, by_name, graph) in enumerate(
        [("Stage 0: Raw Corr.", stage0_by_name, graph0), ("Stage 1: Market-Rem. + RMT", stage1_by_name, graph1)]
    ):
        row_items = [_find(by_name, prefix) for prefix, _ in col_specs]
        row_vmax = _pooled_offdiag_vmax([r.matrix for r in row_items], pct=99.0)
        im_last = None
        for col_idx, ((prefix, title_base), row) in enumerate(zip(col_specs, row_items)):
            ax = axes[row_idx, col_idx]
            mat = row.matrix.copy()
            im_last = ax.imshow(
                mat,
                origin="upper",
                cmap="viridis",
                vmin=0.0,
                vmax=row_vmax,
                interpolation="nearest",
                aspect="equal",
            )
            extra_lbl = ""
            if prefix.startswith("Phase-Grover") and "theta" in row.extra:
                extra_lbl = f" ($\\theta={row.extra['theta'] / np.pi:.2f}\\pi$)"
            ax.set_title(
                f"{title_base}{extra_lbl}\nARI={row.ari_spectral:.2f}, Contr={row.offdiag_contrast_ratio:.2f}",
                fontsize=9.5,
                fontweight="bold",
                pad=6,
            )
            _annotate_sector_heatmap(
                ax,
                graph,
                show_ylabel=(col_idx == 0),
                show_xlabel=(row_idx == 1),
            )
            if col_idx == 0:
                ax.set_ylabel(f"{stage_lbl}\nSector", fontweight="bold", fontsize=9.5)
        assert im_last is not None
        cbar = fig.colorbar(im_last, ax=axes[row_idx, :], fraction=0.016, pad=0.015, extend="max")
        cbar.set_label(f"Pooled scale (vmax={row_vmax:.4f})", fontsize=8.0)
        cbar.ax.tick_params(labelsize=7.4)

    fig.suptitle(
        "60 US Equities (6 GICS Sectors) — Sector-Ordered Transition Matrices $\\bar{P}(\\infty)$ (Pooled Row Color Scales)",
        fontsize=12.6,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out


def plot_phase_grover_sweep(
    phase_sweep: Sequence[tuple[float, KernelBenchmarkRow]],
    fourier_row: KernelBenchmarkRow,
    direct_row: KernelBenchmarkRow,
    output_path: str | Path,
) -> Path:
    """Plot ARI, NMI, Off-diagonal Contrast, and Distinct Eigenvalues vs. theta in (0, 2*pi)."""
    out = _ensure_parent(output_path)

    thetas_pi = np.array([th / np.pi for th, _ in phase_sweep], dtype=float)
    ari_spec = np.array([r.ari_spectral for _, r in phase_sweep], dtype=float)
    ari_louv = np.array([r.ari_louvain for _, r in phase_sweep], dtype=float)
    nmi_spec = np.array([r.nmi_spectral for _, r in phase_sweep], dtype=float)
    contrast = np.array([r.offdiag_contrast_ratio for _, r in phase_sweep], dtype=float)
    distinct = np.array([r.distinct_eigenvalues or 0 for _, r in phase_sweep], dtype=float)
    dim = phase_sweep[0][1].hilbert_dim or 1

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), constrained_layout=True)

    ax = axes[0]
    ax.plot(thetas_pi, ari_spec, "o-", color="#2b6cb0", lw=2.0, ms=5.5, label="Phase-Grover ARI (Spectral)")
    ax.plot(thetas_pi, nmi_spec, "s--", color="#0d9488", lw=1.7, ms=4.8, label="Phase-Grover NMI (Spectral)")
    ax.plot(thetas_pi, ari_louv, "^:", color="#d97706", lw=1.6, ms=4.8, label="Phase-Grover ARI (Louvain)")
    ax.axhline(fourier_row.ari_spectral, color="#7c3aed", ls="-.", lw=1.4, label=f"Fourier ARI ({fourier_row.ari_spectral:.2f})")
    ax.axhline(direct_row.ari_spectral, color="#334155", ls=":", lw=1.4, label=f"Direct W ARI ({direct_row.ari_spectral:.2f})")
    ax.axvline(1.0, color="#c53030", ls=":", lw=1.1, alpha=0.7)
    ax.set_xlabel("Phase angle $\\theta / \\pi$")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("(a) Sector Recovery vs. Phase $\\theta$", fontweight="bold")
    ax.grid(True, ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6, loc="lower center")

    ax = axes[1]
    ax.plot(thetas_pi, contrast, "o-", color="#c53030", lw=2.0, ms=5.5, label="Phase-Grover Off-diag Contrast")
    ax.axhline(fourier_row.offdiag_contrast_ratio, color="#7c3aed", ls="-.", lw=1.5, label=f"Fourier ({fourier_row.offdiag_contrast_ratio:.2f})")
    ax.axvline(1.0, color="#c53030", ls=":", lw=1.1, alpha=0.7)
    ax.set_xlabel("Phase angle $\\theta / \\pi$")
    ax.set_ylabel("Off-diagonal contrast (IntraOff / Inter)")
    ax.set_title("(b) Community Block Contrast vs. $\\theta$", fontweight="bold")
    ax.grid(True, ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)

    ax = axes[2]
    ax.plot(thetas_pi, distinct, "o-", color="#0f766e", lw=2.0, ms=5.5, label="Distinct eigenvalues")
    ax.axhline(dim, color="#475569", ls="--", lw=1.2, label=f"Full dimension D = {dim}")
    ax.axvline(1.0, color="#c53030", ls=":", lw=1.1, alpha=0.7, label="$\\theta=\\pi$ (Szegedy / Grover)")
    ax.set_xlabel("Phase angle $\\theta / \\pi$")
    ax.set_ylabel("Number of distinct eigenvalues")
    ax.set_title("(c) Spectral Degeneracy Lifting vs. $\\theta$", fontweight="bold")
    ax.grid(True, ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)

    fig.suptitle(
        "Stage 1 (Denoised Equity Network) — Weighted Phase-Grover Coin Sweep over $\\theta \\in (0, 2\\pi)$",
        fontsize=12.2,
        fontweight="bold",
        y=1.04,
    )
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out


def plot_finance_benchmark_bars(
    stage_benchmarks: Mapping[str, Sequence[KernelBenchmarkRow]],
    output_path: str | Path,
) -> Path:
    """Plot side-by-side ARI & NMI bar charts across Stage 0, Stage 1, and Partial Correlation."""
    out = _ensure_parent(output_path)
    stage_names = list(stage_benchmarks.keys())
    num_stages = len(stage_names)

    fig, axes = plt.subplots(1, num_stages, figsize=(6.2 * num_stages, 5.4), constrained_layout=True, sharey=True)
    if num_stages == 1:
        axes = [axes]

    for idx, stage_name in enumerate(stage_names):
        ax = axes[idx]
        rows = stage_benchmarks[stage_name]
        labels = []
        for r in rows:
            if r.name.startswith("Phase-Grover (best="):
                labels.append("Phase-Grover (best $\\theta$)")
            elif r.name.startswith("Classical RW (best T="):
                labels.append("Classical RW (best $T$)")
            else:
                labels.append(r.name)
        y = np.arange(len(labels))
        h = 0.26

        ari_s = [r.ari_spectral for r in rows]
        nmi_s = [r.nmi_spectral for r in rows]
        ari_l = [r.ari_louvain for r in rows]

        ax.barh(y - h, ari_s, height=h, color="#2b6cb0", label="ARI (Spectral, K=6)")
        ax.barh(y, nmi_s, height=h, color="#0d9488", label="NMI (Spectral, K=6)")
        ax.barh(y + h, ari_l, height=h, color="#d97706", label="ARI (Louvain, unsup.)")

        ax.set_yticks(y)
        if idx == 0:
            ax.set_yticklabels(labels, fontsize=8.4)
        ax.invert_yaxis()
        min_v = min(0.0, min(ari_s + nmi_s + ari_l))
        ax.set_xlim(min_v - 0.03 if min_v < 0.0 else 0.0, 1.12)
        ax.axvline(0.0, color="#64748b", lw=0.8)
        ax.set_xlabel("Score")
        ax.set_title(stage_name, fontweight="bold", pad=8)
        ax.grid(True, axis="x", ls=":", color="#e2e8f0")

        for yi, val in zip(y - h, ari_s):
            ax.text(min(val + 0.015, 1.03), yi, f"{val:.2f}", va="center", fontsize=7.2, color="#1e3a8a")

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=False,
        fontsize=9.2,
    )
    fig.suptitle(
        "US 60-Stock Sector Recovery: DTQW Variants vs. Classical RW & Direct Graph Clustering",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out


def plot_snr_phase_transition(
    obs_ratios: Sequence[float],
    ari_stats: Mapping[str, tuple[np.ndarray, np.ndarray]],
    contrast_stats: Mapping[str, tuple[np.ndarray, np.ndarray]],
    output_path: str | Path,
) -> Path:
    """Plot synthetic factor-model SNR sweep: ARI and Off-diagonal Contrast vs. T_obs / N."""
    out = _ensure_parent(output_path)
    x = np.asarray(obs_ratios, dtype=float)

    palette = [
        ("#7c3aed", "o", "-"),
        ("#c53030", "s", "-"),
        ("#2b6cb0", "D", "-"),
        ("#0d9488", "^", "--"),
        ("#334155", "v", ":"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), constrained_layout=True)

    for panel_idx, (stats, ylabel, title) in enumerate(
        [
            (ari_stats, "Adjusted Rand Index (ARI, Spectral)", "(a) Sector Recovery ARI vs. Observation Ratio"),
            (contrast_stats, "Off-diagonal Block Contrast (IntraOff / Inter)", "(b) Community Block Contrast vs. Observation Ratio"),
        ]
    ):
        ax = axes[panel_idx]
        for idx, (name, (mean_arr, std_arr)) in enumerate(stats.items()):
            color, marker, ls = palette[idx % len(palette)]
            ax.plot(x, mean_arr, marker=marker, ls=ls, color=color, lw=2.0, ms=5.5, label=name)
            if panel_idx == 1:
                low, high = _log_space_band(mean_arr, std_arr)
            else:
                low = np.clip(mean_arr - std_arr, 0.0, 1.0)
                high = np.clip(mean_arr + std_arr, 0.0, 1.0)
            ax.fill_between(x, low, high, color=color, alpha=0.14)
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{val:g}" for val in x])
        ax.set_xlabel("Observation ratio $T_{\\mathrm{obs}} / N$ (higher = higher SNR)")
        ax.set_ylabel(ylabel)
        if panel_idx == 0:
            ax.set_ylim(-0.02, 1.06)
        else:
            ax.set_yscale("log")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, which="both", ls=":", color="#e2e8f0")
        ax.legend(
            frameon=True,
            facecolor="white",
            framealpha=0.95,
            fontsize=8.0,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=2,
        )

    fig.suptitle(
        "Synthetic Multi-Factor SNR Phase Transition ($N=48$, 4 Sectors, $\\beta_m=0.6$, $\\beta_s=0.5$, Stage 1 RMT)",
        fontsize=12.0,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out


def plot_self_loop_alpha_sweep(
    alphas: Sequence[float],
    stage1_records: Mapping[str, Mapping[str, np.ndarray]],
    stage0_records: Mapping[str, Mapping[str, np.ndarray]],
    output_path: str | Path,
) -> Path:
    """Plot 3-panel lazy self-loop alpha-sweep on 60 US equities (Stage 1 primary, Stage 0 overlay).

    Panels:
      (a) Louvain ARI, Spectral ARI, and #Louv annotations vs. alpha
      (b) Off-diagonal Block Contrast vs. alpha
      (c) Self-Localization (Diag / IntraOff) and mean diagonal mass vs. alpha
    """
    out = _ensure_parent(output_path)
    x = np.arange(len(alphas), dtype=float)
    x_labels = [f"{a:g}" for a in alphas]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9), constrained_layout=True)

    wg1 = stage1_records["Weighted Grover"]
    f1 = stage1_records["Fourier (weight_desc)"]
    wg0 = stage0_records["Weighted Grover"]

    # Panel (a): ARI (Spectral & Louvain) + #Louv annotations
    ax = axes[0]
    ax.plot(x, wg1["ari_spectral"], "o-", color="#2b6cb0", lw=2.0, ms=5.5, label="Weighted Grover ARI (Spec, Stg1)")
    ax.plot(x, wg1["ari_louvain"], "s-", color="#c53030", lw=2.0, ms=5.5, label="Weighted Grover ARI (Louv, Stg1)")
    ax.plot(x, wg0["ari_louvain"], "s:", color="#ef4444", lw=1.4, ms=4.2, alpha=0.75, label="Weighted Grover ARI (Louv, Stg0)")
    ax.plot(x, f1["ari_spectral"], "^--", color="#0d9488", lw=1.6, ms=4.8, label="Fourier ARI (Spec, Stg1)")
    ax.plot(x, f1["ari_louvain"], "v:", color="#7c3aed", lw=1.6, ms=4.8, label="Fourier ARI (Louv, Stg1)")

    # Annotate #Louv above Weighted Grover Stage 1 Louvain curve
    for xi, yi, n_c in zip(x, wg1["ari_louvain"], wg1["num_louv"]):
        ax.annotate(
            f"k={int(n_c)}",
            (xi, yi),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=7.3,
            color="#991b1b",
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Lazy self-loop weight $\\alpha$ ($w_{ii} = \\alpha s_i$)")
    ax.set_ylabel("Adjusted Rand Index (ARI)")
    ax.set_ylim(0.0, 1.08)
    ax.set_title("(a) Sector Recovery & #Louv vs. $\\alpha$", fontweight="bold")
    ax.grid(True, ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.3, loc="lower left")

    # Panel (b): Off-diagonal Block Contrast vs. alpha
    ax = axes[1]
    ax.plot(x, wg1["offdiag_contrast"], "o-", color="#c53030", lw=2.1, ms=5.5, label="Weighted Grover (Stage 1)")
    ax.plot(x, wg0["offdiag_contrast"], "s--", color="#f97316", lw=1.7, ms=4.8, label="Weighted Grover (Stage 0)")
    ax.plot(x, f1["offdiag_contrast"], "^-", color="#0d9488", lw=1.8, ms=5.0, label="Fourier weight_desc (Stage 1)")
    ax.plot(
        x,
        stage0_records["Fourier (weight_desc)"]["offdiag_contrast"],
        "v:",
        color="#7c3aed",
        lw=1.5,
        ms=4.5,
        label="Fourier weight_desc (Stage 0)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Lazy self-loop weight $\\alpha$")
    ax.set_ylabel("Off-diagonal Block Contrast (IntraOff / Inter)")
    ax.set_ylim(0.0, None)
    ax.set_title("(b) Community Block Contrast vs. $\\alpha$", fontweight="bold")
    ax.grid(True, ls=":", color="#e2e8f0")
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
    )

    # Panel (c): Self-Localization (Diag/IntraOff) and mean diagonal mass
    ax = axes[2]
    l1 = ax.plot(x, wg1["self_loc"], "o-", color="#2b6cb0", lw=2.0, ms=5.5, label="Self-Loc: Grover (Stg1)")
    l2 = ax.plot(x, f1["self_loc"], "^--", color="#0d9488", lw=1.7, ms=4.8, label="Self-Loc: Fourier (Stg1)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Lazy self-loop weight $\\alpha$")
    ax.set_ylabel("Self-Localization ratio (Diag / IntraOff)", color="#1e3a8a")
    ax.tick_params(axis="y", labelcolor="#1e3a8a")
    ax.grid(True, ls=":", color="#e2e8f0")

    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#9a3412")
    l3 = ax2.plot(x, wg1["mean_diag"], "s:", color="#c53030", lw=1.9, ms=4.8, label="Mean diag $\\bar{P}_{ii}$: Grover (Stg1)")
    l4 = ax2.plot(x, f1["mean_diag"], "d:", color="#d97706", lw=1.6, ms=4.5, label="Mean diag $\\bar{P}_{ii}$: Fourier (Stg1)")
    ax2.set_ylabel("Mean normalized diagonal $\\frac{1}{N}\\sum_i \\bar{P}_{ii}$", color="#9a3412")
    ax2.tick_params(axis="y", labelcolor="#9a3412")

    lines = l1 + l2 + l3 + l4
    labels = [ln.get_label() for ln in lines]
    ax.legend(
        lines,
        labels,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
    )
    ax.set_title("(c) Self-Localization & Diagonal Mass vs. $\\alpha$", fontweight="bold")

    fig.suptitle(
        "60 US Equities — Lazy Self-Loop Sweep ($w_{ii} = \\alpha s_i$) for Weighted Grover & Fourier DTQW",
        fontsize=12.4,
        fontweight="bold",
        y=1.04,
    )
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out


def plot_multiscale_rw_vs_dtqw(
    T_values: Sequence[int],
    crw_curves: Mapping[str, tuple[np.ndarray, np.ndarray]],
    baselines: Mapping[str, Mapping[str, tuple[float, float]]],
    output_path: str | Path,
    weighted: bool = True,
    num_seeds: int = 100,
) -> Path:
    """Plot 3-panel multiscale [5, 15, 40] benchmark: Classical RW vs T against DTQW & Direct baselines."""
    out = _ensure_parent(output_path)
    T_arr = np.asarray(T_values, dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(18.8, 5.8), constrained_layout=True)

    # Panel (a): Global Spectral ARI & Louvain ARI vs T
    ax = axes[0]
    m_s, s_s = crw_curves["ari_spectral"]
    m_l, s_l = crw_curves["ari_louvain"]
    ax.plot(T_arr, m_s, "o-", color="#2b6cb0", lw=2.1, ms=5.0, label="CRW Spectral ARI(T)")
    ax.fill_between(T_arr, np.clip(m_s - s_s, 0, 1), np.clip(m_s + s_s, 0, 1), color="#2b6cb0", alpha=0.14)
    ax.plot(T_arr, m_l, "s--", color="#0d9488", lw=1.9, ms=4.6, label="CRW Louvain ARI(T)")
    ax.fill_between(T_arr, np.clip(m_l - s_l, 0, 1), np.clip(m_l + s_l, 0, 1), color="#0d9488", alpha=0.14)

    ref_spec_a = [
        ("Weighted Grover (a=0)", "#c53030", "-", "ari_spectral", "W. Grover Spec"),
        ("Lazy Grover (a=0.5)", "#ea580c", "-.", "ari_spectral", "Lazy Grover (0.5) Spec"),
        ("Fourier (weight_desc)", "#7c3aed", ":", "ari_spectral", "Fourier Spec"),
        ("Reg. Spectral (tau=mean_s)", "#0284c7", "--", "ari_spectral", "Reg. Spectral"),
        ("Direct on W", "#334155", (0, (3, 1, 1, 1)), "ari_spectral", "Direct W Spec"),
    ]
    for key, col, ls, metric, lbl in ref_spec_a:
        if key in baselines:
            val, _ = baselines[key][metric]
            ax.axhline(val, color=col, ls=ls, lw=1.6, label=f"{lbl} ({val:.3f})")
    ax.set_xscale("log")
    ax.set_xticks(T_arr)
    ax.set_xticklabels([str(int(t)) for t in T_arr], fontsize=7.8)
    ax.set_xlabel("Classical RW stopping time $T$")
    ax.set_ylabel("Adjusted Rand Index (ARI)")
    ax.set_ylim(0.0, 1.06)
    ax.set_title("(a) Global Spectral & Louvain ARI vs. $T$", fontweight="bold")
    ax.grid(True, which="both", ls=":", color="#e2e8f0")
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
    )

    # Panel (b): Per-community Spectral F1 (n=5, n=15, n=40) + Worst-Community F1 vs T
    # Offset overlapping f1_small (+0.008) vs worst_f1 (-0.008, open diamond) so both remain visible
    ax = axes[1]
    for key, col, marker, ls, lbl, y_off, mfc in [
        ("f1_small", "#e11d48", "o", "-", "CRW F1: Small (n=5)", 0.008, "#e11d48"),
        ("f1_medium", "#d97706", "s", "--", "CRW F1: Medium (n=15)", 0.0, "#d97706"),
        ("f1_large", "#2563eb", "^", "-.", "CRW F1: Large (n=40)", 0.0, "#2563eb"),
        ("worst_f1", "#0f172a", "D", "--", "CRW Worst-Comm F1", -0.008, "white"),
    ]:
        mu, sd = crw_curves[key]
        ax.plot(
            T_arr,
            np.clip(mu + y_off, 0.0, 1.0),
            marker=marker,
            markerfacecolor=mfc,
            ls=ls,
            color=col,
            lw=1.9 if key == "worst_f1" else 1.6,
            ms=4.8,
            zorder=4 if key == "worst_f1" else 3,
            label=lbl,
        )
        ax.fill_between(T_arr, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=col, alpha=0.09)

    for key, col, ls, lbl in [
        ("Weighted Grover (a=0)", "#c53030", ":", "W. Grover Worst-F1"),
        ("Fourier (weight_desc)", "#7c3aed", ":", "Fourier Worst-F1"),
        ("Reg. Spectral (tau=mean_s)", "#0284c7", "--", "Reg. Spectral Worst-F1"),
        ("Direct on W", "#475569", "-.", "Direct W Worst-F1"),
    ]:
        if key in baselines:
            val, _ = baselines[key]["worst_f1"]
            ax.axhline(val, color=col, ls=ls, lw=1.6, label=f"{lbl} ({val:.3f})")

    ax.set_xscale("log")
    ax.set_xticks(T_arr)
    ax.set_xticklabels([str(int(t)) for t in T_arr], fontsize=7.8)
    ax.set_xlabel("Classical RW stopping time $T$")
    ax.set_ylabel("Spectral F1 Score (Hungarian-matched)")
    ax.set_ylim(0.0, 1.06)
    ax.set_title("(b) Per-Community & Worst-Community F1 vs. $T$", fontweight="bold")
    ax.grid(True, which="both", ls=":", color="#e2e8f0")
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.0,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
    )

    # Panel (c): Per-community Block Contrast (n=5 vs n=40) vs T with proper log-space error bands
    ax = axes[2]
    T_c = T_arr
    for key, col, marker, ls, lbl in [
        ("contrast_small", "#e11d48", "o", "-", "CRW Contrast: Small (n=5)"),
        ("contrast_large", "#2563eb", "^", "-", "CRW Contrast: Large (n=40)"),
    ]:
        mu, sd = crw_curves[key]
        lo_band, hi_band = _log_space_band(mu, sd)
        ax.plot(T_c, mu, marker=marker, ls=ls, color=col, lw=2.0, ms=5.0, label=lbl)
        ax.fill_between(T_c, lo_band, hi_band, color=col, alpha=0.14)

    for key, col, ls, metric, lbl in [
        ("Weighted Grover (a=0)", "#c53030", "--", "contrast_small", "W. Grover n=5"),
        ("Weighted Grover (a=0)", "#1d4ed8", "--", "contrast_large", "W. Grover n=40"),
        ("Fourier (weight_desc)", "#7c3aed", ":", "contrast_small", "Fourier n=5"),
        ("Fourier (weight_desc)", "#0d9488", ":", "contrast_large", "Fourier n=40"),
    ]:
        if key in baselines:
            val, _ = baselines[key][metric]
            ax.axhline(val, color=col, ls=ls, lw=1.5, label=f"{lbl} ({val:.1f})")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(T_c)
    ax.set_xticklabels([str(int(t)) for t in T_c], fontsize=7.8)
    ax.set_xlabel("Classical RW stopping time $T$")
    ax.set_ylabel("Off-diagonal Block Contrast (log scale)")
    ax.set_title("(c) Mixing-Time Separation: Small (n=5) vs. Large (n=40)", fontweight="bold")
    ax.grid(True, which="both", ls=":", color="#e2e8f0")
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.1,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
    )

    mode_str = "Weighted" if weighted else "Unweighted"
    fig.suptitle(
        f"Multiscale Benchmark [5, 15, 40] ({mode_str}, {num_seeds} Seeds): Time-Scale-Invariant DTQW $\\bar{{P}}(\\infty)$ vs. Classical RW($T$)",
        fontsize=12.4,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out


def plot_multiscale_heatmaps(
    matrices: Sequence[tuple[str, np.ndarray]],
    graph: CommunityGraph,
    output_path: str | Path,
) -> Path:
    """Plot side-by-side ordered transition heatmaps on the multiscale [5, 15, 40] graph (pooled vmax)."""
    out = _ensure_parent(output_path)
    n_panels = len(matrices)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.5 * n_panels + 0.8, 4.7), constrained_layout=True)
    if n_panels == 1:
        axes = [axes]

    boundaries = [4.5, 19.5]
    centers = [2.0, 12.0, 39.5]
    labels = ["Small\n(n=5)", "Medium\n(n=15)", "Large\n(n=40)"]
    pooled_vmax = _pooled_offdiag_vmax([m for _, m in matrices], pct=99.0)

    im_last = None
    for idx, (title, mat) in enumerate(matrices):
        ax = axes[idx]
        im_last = ax.imshow(
            mat,
            origin="upper",
            cmap="viridis",
            vmin=0.0,
            vmax=pooled_vmax,
            interpolation="nearest",
            aspect="equal",
        )
        for b in boundaries:
            ax.axhline(b, color="white", lw=1.3, ls="--", alpha=0.9)
            ax.axvline(b, color="white", lw=1.3, ls="--", alpha=0.9)
        ax.set_xticks(centers)
        ax.set_xticklabels(labels, fontsize=8.0)
        if idx == 0:
            ax.set_yticks(centers)
            ax.set_yticklabels(labels, fontsize=8.0)
            ax.set_ylabel("Initial node block", fontweight="bold")
        else:
            ax.set_yticks([])
        ax.set_xlabel("Final node block")
        ax.set_title(title, fontweight="bold", fontsize=9.8, pad=8)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#cbd5e1")
            spine.set_linewidth(0.8)

    assert im_last is not None
    cbar = fig.colorbar(im_last, ax=axes, fraction=0.018, pad=0.018, extend="max")
    cbar.set_label(f"Pooled $\\bar{{P}}$ scale (vmax={pooled_vmax:.4f})", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5)

    fig.suptitle(
        "Multiscale [5, 15, 40] Network (Representative Seed) — Ordered Transition Probabilities $\\bar{P}$ (Pooled Scale)",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out


def _annotate_13f_group_axes(
    ax: plt.Axes,
    graph: CommunityGraph,
    show_ylabel: bool = True,
    show_xlabel: bool = True,
) -> None:
    """Draw group dividers and centered short group labels on a Stock-Stock 13F heatmap."""
    N = graph.num_nodes
    comm = graph.node_to_community
    boundaries = [idx - 0.5 for idx in range(1, N) if comm[idx] != comm[idx - 1]]
    for b in boundaries:
        ax.axhline(b, color="white", lw=1.2, ls="--", alpha=0.9)
        ax.axvline(b, color="white", lw=1.2, ls="--", alpha=0.9)

    centers: list[float] = []
    labels: list[str] = []
    short_map = {
        "Index_Core": "Index\nCore",
        "Biotech_Clique": "Biotech",
        "Tech_Growth_Clique": "Tech/\nTiger",
        "Value_Activist_Clique": "Value/\nActiv.",
        "Other_Sectors": "Other\nSectors",
        "Biotechnology": "Biotech\n(GICS)",
        "Information_Technology": "Info.\nTech",
        "Financials": "Finan-\ncials",
        "Non_Biotech": "Non-\nBiotech",
    }
    for cid, nodes in sorted(graph.communities.items()):
        if not nodes:
            continue
        centers.append(0.5 * (nodes[0] + nodes[-1]))
        raw = (
            graph.community_names.get(cid, f"G{cid}")
            if graph.community_names is not None
            else f"G{cid}"
        )
        labels.append(short_map.get(raw, raw))

    if show_xlabel:
        ax.set_xticks(centers)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.8)
    else:
        ax.set_xticks([])
    if show_ylabel:
        ax.set_yticks(centers)
        ax.set_yticklabels(labels, fontsize=7.8)
    else:
        ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#cbd5e1")
        spine.set_linewidth(0.8)


def plot_sec13f_stock_heatmaps(
    stage0_panels: Sequence[tuple[str, np.ndarray]],
    stage1_panels: Sequence[tuple[str, np.ndarray]],
    graph0: CommunityGraph,
    graph1: CommunityGraph,
    output_path: str | Path,
) -> Path:
    """Plot 2x4 Stock-Stock 13F heatmaps: Stage 0 (Raw) vs. Stage 1 (Manager-IDF, pooled row vmax)."""
    out = _ensure_parent(output_path)
    fig, axes = plt.subplots(2, 4, figsize=(18.4, 8.8), constrained_layout=True)

    for row_idx, (stage_lbl, panels, graph) in enumerate(
        [("Stage 0: Raw Co-Own.", stage0_panels, graph0), ("Stage 1: Manager-IDF (gamma=2)", stage1_panels, graph1)]
    ):
        row_vmax = _pooled_offdiag_vmax([m for _, m in panels], pct=99.0)
        im_last = None
        for col_idx, (title, mat) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            im_last = ax.imshow(
                mat,
                origin="upper",
                cmap="viridis",
                vmin=0.0,
                vmax=row_vmax,
                interpolation="nearest",
                aspect="equal",
            )
            ax.set_title(title, fontweight="bold", fontsize=9.5, pad=6)
            _annotate_13f_group_axes(
                ax,
                graph,
                show_ylabel=(col_idx == 0),
                show_xlabel=(row_idx == 1),
            )
            if col_idx == 0:
                ax.set_ylabel(f"{stage_lbl}\nExternal GICS Group", fontweight="bold", fontsize=9.2)
        assert im_last is not None
        cbar = fig.colorbar(im_last, ax=axes[row_idx, :], fraction=0.016, pad=0.015, extend="max")
        cbar.set_label(f"Pooled scale (vmax={row_vmax:.4f})", fontsize=8.0)
        cbar.ax.tick_params(labelsize=7.4)

    fig.suptitle(
        "SEC Form 13F Stock-Stock Co-Ownership Network (Aligned Single Quarter, External GICS) — Raw vs. Manager-IDF",
        fontsize=12.4,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out


def plot_sec13f_multiscale_rw_vs_dtqw(
    T_values: Sequence[int],
    crw_series: Mapping[str, np.ndarray],
    baselines: Mapping[str, Mapping[str, float]],
    output_path: str | Path,
    group_names: Mapping[int, str] | None = None,
) -> Path:
    """Plot Stock-Stock Stage 1 Per-Group F1, Worst-F1, and Global Metrics vs. Classical RW time T."""
    out = _ensure_parent(output_path)
    T_arr = np.asarray(T_values, dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.6), constrained_layout=True)

    # Panel (a): Per-Group F1 + Worst-Community F1 vs T
    ax = axes[0]
    default_names = {
        0: "Other Sectors",
        1: "Biotechnology (GICS)",
        2: "Info. Technology",
        3: "Financials",
    }
    gmap = default_names if group_names is None else {int(k): str(v).replace("_", " ") for k, v in group_names.items()}
    group_specs = [
        ("f1_0", "#2563eb", "o", "-", f"CRW F1: {gmap.get(0, 'G0')}"),
        ("f1_1", "#0d9488", "s", "--", f"CRW F1: {gmap.get(1, 'G1')}"),
        ("f1_2", "#7c3aed", "^", "-.", f"CRW F1: {gmap.get(2, 'G2')}"),
        ("f1_3", "#d97706", "v", ":", f"CRW F1: {gmap.get(3, 'G3')}"),
        ("worst_f1", "#0f172a", "D", "-", "CRW Worst-Group F1"),
    ]
    for key, col, marker, ls, lbl in group_specs:
        if key in crw_series:
            ax.plot(
                T_arr,
                crw_series[key],
                marker=marker,
                ls=ls,
                color=col,
                lw=2.1 if key == "worst_f1" else 1.6,
                ms=5.0,
                label=lbl,
            )

    for key, col, ls, lbl in [
        ("Weighted Grover (a=0)", "#c53030", "-", "W. Grover Worst-F1"),
        ("Lazy Grover (a=0.5)", "#ea580c", "--", "Lazy Grover (0.5) Worst-F1"),
        ("Fourier (weight_desc)", "#9333ea", ":", "Fourier Worst-F1"),
        ("Reg. Spectral (tau=mean_s)", "#0284c7", "--", "Reg. Spectral Worst-F1"),
        ("Direct on W", "#475569", "-.", "Direct W Worst-F1"),
    ]:
        if key in baselines:
            val = float(baselines[key]["worst_f1"])
            ax.axhline(val, color=col, ls=ls, lw=1.6, label=f"{lbl} ({val:.2f})")

    ax.set_xscale("log")
    ax.set_xticks(T_arr)
    ax.set_xticklabels([str(int(t)) for t in T_arr])
    ax.set_xlabel("Classical RW stopping time $T$")
    ax.set_ylabel("Spectral F1 Score (Hungarian-matched)")
    ax.set_ylim(0.0, 1.06)
    ax.set_title("(a) External GICS Per-Group & Worst-Group F1 vs. CRW $T$", fontweight="bold")
    ax.grid(True, which="both", ls=":", color="#e2e8f0")
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
    )

    # Panel (b): Global Spectral ARI, Macro F1, and Louvain ARI vs T
    ax = axes[1]
    ax.plot(T_arr, crw_series["ari_spectral"], "o-", color="#2b6cb0", lw=2.0, ms=5.2, label="CRW Spectral ARI(T)")
    ax.plot(T_arr, crw_series["macro_f1"], "s--", color="#0d9488", lw=1.9, ms=4.8, label="CRW Macro F1(T)")
    ax.plot(T_arr, crw_series["ari_louvain"], "^:", color="#d97706", lw=1.7, ms=4.8, label="CRW Louvain ARI(T)")

    for key, col, ls, lbl in [
        ("Weighted Grover (a=0)", "#c53030", "-", "W. Grover MacroF1"),
        ("Lazy Grover (a=0.5)", "#ea580c", "--", "Lazy Grover (0.5) MacroF1"),
        ("Fourier (weight_desc)", "#7c3aed", ":", "Fourier MacroF1"),
        ("Reg. Spectral (tau=mean_s)", "#0284c7", "--", "Reg. Spectral MacroF1"),
        ("Direct on W", "#334155", "-.", "Direct W MacroF1"),
    ]:
        if key in baselines:
            val = float(baselines[key]["macro_f1"])
            ax.axhline(val, color=col, ls=ls, lw=1.6, label=f"{lbl} ({val:.2f})")

    ax.set_xscale("log")
    ax.set_xticks(T_arr)
    ax.set_xticklabels([str(int(t)) for t in T_arr])
    ax.set_xlabel("Classical RW stopping time $T$")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.06)
    ax.set_title("(b) Global ARI & Macro-F1 vs. CRW $T$", fontweight="bold")
    ax.grid(True, which="both", ls=":", color="#e2e8f0")
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
    )

    fig.suptitle(
        "SEC Form 13F Stock-Stock (Stage 1 Manager-IDF, External GICS) — DTQW $\\bar{P}(\\infty)$ vs. CRW($T$)",
        fontsize=12.0,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out


def plot_sec13f_manager_benchmark(
    P_grover: np.ndarray,
    graph: CommunityGraph,
    model_rows: Sequence[tuple[str, Mapping[str, float]]],
    output_path: str | Path,
) -> Path:
    """Plot Manager-Manager Weighted Grover heatmap alongside ARI/MacroF1 benchmark bars."""
    out = _ensure_parent(output_path)
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 6.4), constrained_layout=True, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Manager-Manager Weighted Grover P_bar(inf) heatmap
    ax = axes[0]
    off_vals = P_grover[~np.eye(P_grover.shape[0], dtype=bool)]
    vmax = max(float(np.percentile(off_vals, 98.5)), 1e-6)
    im = ax.imshow(
        P_grover,
        origin="upper",
        cmap="viridis",
        vmin=0.0,
        vmax=vmax,
        interpolation="nearest",
        aspect="equal",
    )
    N = graph.num_nodes
    comm = graph.node_to_community
    boundaries = [idx - 0.5 for idx in range(1, N) if comm[idx] != comm[idx - 1]]
    for b in boundaries:
        ax.axhline(b, color="white", lw=1.3, ls="--", alpha=0.9)
        ax.axvline(b, color="white", lw=1.3, ls="--", alpha=0.9)

    names = list(graph.node_names) if graph.node_names is not None else [str(i + 1) for i in range(N)]
    ticks = np.arange(N)
    ax.set_xticks(ticks)
    ax.set_xticklabels(names, rotation=55, ha="right", fontsize=7.2)
    ax.set_yticks(ticks)
    ax.set_yticklabels(names, fontsize=7.4)
    ax.set_title("(a) Manager-Manager Weighted Grover $\\bar{P}(\\infty)$ (IDF-Cosine)", fontweight="bold", pad=8)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#cbd5e1")
        spine.set_linewidth(0.8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03, extend="max")
    cbar.set_label("$\\bar{P}(i \\to l)$")

    # Panel (b): Side-by-side ARI, Macro-F1, and Louvain ARI bar chart (strictly starting at 0.0)
    ax = axes[1]
    labels = [name for name, _ in model_rows]
    y = np.arange(len(labels))
    h = 0.25

    ari_s = [float(m["ari_spectral"]) for _, m in model_rows]
    mac_f1 = [float(m["macro_f1"]) for _, m in model_rows]
    ari_l = [float(m["ari_louvain"]) for _, m in model_rows]

    ax.barh(y - h, ari_s, height=h, color="#2b6cb0", label="Spectral ARI (K=5)")
    ax.barh(y, mac_f1, height=h, color="#0d9488", label="Spectral Macro-F1")
    ax.barh(y + h, ari_l, height=h, color="#d97706", label="Louvain ARI (unsup.)")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.12)
    ax.set_xlabel("Score")
    ax.set_title("(b) 5-Archetype Manager Recovery Across Models", fontweight="bold", pad=8)
    ax.grid(True, axis="x", ls=":", color="#e2e8f0")
    for yi, val in zip(y - h, ari_s):
        ax.text(min(val + 0.015, 1.04), yi, f"{val:.2f}", va="center", fontsize=7.4, color="#1e3a8a")
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8.0,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
    )

    fig.suptitle(
        f"SEC Form 13F Institutional Manager-Manager Portfolio Overlap Benchmark ({N} Aligned Filers, 5 Archetypes)",
        fontsize=12.4,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out
