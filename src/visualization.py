"""Matplotlib figures for PCA simplification and scenario clustering.

Visual identity: warm "parchment & aubergine" - a paper-toned surface, aubergine
ink instead of black, and a six-hue categorical palette (rust, jade, plum, ochre,
indigo, lavender) validated for colour-vision-deficiency separation across *all*
pairs, so it is safe on scatter plots. Every cluster also has its own marker
shape, so identity never relies on colour alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy

from src.clustering import ClusteringResult
from src.pca_pipeline import PCAResult

# ---- Design tokens ---------------------------------------------------------
SURFACE = "#FBF8F2"
INK = "#2B1D2A"
INK_2 = "#6F5E69"
GRID = "#E8DFD2"
AXIS = "#CBBFAF"

# Categorical slots (fixed order; never cycled past six)
RUST, JADE, PLUM, OCHRE, INDIGO, LAVENDER = (
    "#9A3412", "#1F8F6E", "#953A83", "#C4931C", "#4C51C7", "#A780E6",
)
SERIES = [RUST, JADE, PLUM, OCHRE, INDIGO, LAVENDER]
MARKERS = ["o", "s", "^", "D", "v", "P"]

DOMAIN_COLORS = {"Course": OCHRE, "Faculty": INDIGO, "Room": JADE, "Other": INK_2}

# Sequential (magnitude): one hue, light -> dark rust
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "parchment_rust", ["#F7EBDD", "#EDB896", "#C9653A", "#9A3412", "#4A1606"]
)
# Diverging (polarity): jade <- warm grey -> rust
DIV_CMAP = LinearSegmentedColormap.from_list(
    "jade_rust", ["#0F5C47", JADE, "#9CCBB9", "#EEE8E1", "#E3A587", RUST, "#5E1E09"]
)


def _series(i: int) -> str:
    return SERIES[i % len(SERIES)]


def _marker(i: int) -> str:
    return MARKERS[i % len(MARKERS)]


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlepad": 12,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "text.color": INK,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 9.5,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
        }
    )


def _suptitle(fig, title: str, subtitle: str) -> None:
    fig.text(0.01, 1.0, subtitle, fontsize=10, color=INK_2, ha="left", va="bottom",
             transform=offset_copy(fig.transFigure, fig=fig, y=4, units="points"))
    fig.text(0.01, 1.0, title, fontsize=15, fontweight="bold", color=INK, ha="left", va="bottom",
             transform=offset_copy(fig.transFigure, fig=fig, y=22, units="points"))


def _mark_k(ax, k: int, label: str, color: str = INK) -> None:
    ax.axvspan(k - 0.38, k + 0.38, color=color, alpha=0.07, lw=0, zorder=0)
    ax.annotate(
        label, xy=(k, 1.0), xycoords=("data", "axes fraction"), xytext=(0, -4),
        textcoords="offset points", ha="center", va="top", fontsize=8, color=color, fontweight="semibold",
        bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec="none"), zorder=6,
    )


def _pc_poles(pca_res: PCAResult, pc: str) -> tuple[str, str]:
    """Return (strongest negative feature, strongest positive feature) for a component."""
    ld = pca_res.loadings_df.set_index("feature")[pc]
    return ld.idxmin().replace("_", " "), ld.idxmax().replace("_", " ")


def _save(fig, out_path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)
    return out_path


# ---- 01 ---------------------------------------------------------------------
def plot_scree_and_parallel_analysis(pca_res: PCAResult, out_path: Path) -> Path:
    """Scree eigenvalues with Kaiser & parallel-analysis thresholds, plus cumulative variance."""
    _apply_style()
    vs = pca_res.variance_summary
    x = vs["component_index"].to_numpy()
    k = pca_res.n_components_selected
    show = min(len(x), 15)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    _suptitle(fig, "How many components carry real structure?",
              f"Parallel analysis keeps {pca_res.parallel_analysis_count}, Kaiser keeps {pca_res.kaiser_count}; "
              f"the selected k = {k} also matches where the conflict signal plateaus")

    ax1.plot(x[:show], vs["eigenvalue"][:show], "-o", color=RUST, ms=6, mec=SURFACE, mew=1.5, label="Observed eigenvalue", zorder=3)
    ax1.plot(x[:show], vs["parallel_analysis_p95"][:show], "-", color=INK_2, lw=1.4, label="Random-data 95th percentile")
    ax1.axhline(1.0, color=OCHRE, lw=1.2, label="Kaiser threshold (λ = 1)")
    _mark_k(ax1, k, f"k = {k}")
    ax1.set_title("Scree plot vs. Horn's parallel analysis")
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Eigenvalue")
    ax1.set_xticks(x[:show])
    ax1.legend(loc="upper right")

    cum_pct = 100.0 * vs["cumulative_variance_ratio"].to_numpy()
    indiv_pct = 100.0 * vs["explained_variance_ratio"].to_numpy()
    colors = [RUST if i < k else "#E6D6C6" for i in range(len(x))]
    ax2.bar(x, indiv_pct, color=colors, width=0.72, label="Variance per component")
    ax2.plot(x, cum_pct, "-", color=INK, lw=1.6, label="Cumulative variance")
    ax2.annotate(f"{cum_pct[k - 1]:.1f}% with {k} PCs", xy=(k, cum_pct[k - 1]), xytext=(k + 3, cum_pct[k - 1] - 18),
                 fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8))
    ax2.set_title("Explained variance")
    ax2.set_xlabel("Principal component")
    ax2.set_ylabel("Variance explained (%)")
    ax2.set_ylim(0, 105)
    ax2.set_xlim(0.4, len(x) + 0.6)
    ax2.legend(loc="center right")
    return _save(fig, out_path)


# ---- 02 ---------------------------------------------------------------------
def plot_loadings_and_biplot(pca_res: PCAResult, out_path: Path) -> Path:
    """Top feature loadings for PC1/PC2 and a loading-vector biplot coloured by domain."""
    _apply_style()
    load_df = pca_res.loadings_df
    v1 = 100.0 * pca_res.variance_summary.loc[0, "explained_variance_ratio"]
    v2 = 100.0 * pca_res.variance_summary.loc[1, "explained_variance_ratio"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.05, 1]})
    n1, p1 = _pc_poles(pca_res, "PC1")
    _, p2 = _pc_poles(pca_res, "PC2")
    _suptitle(fig, "What the first two components mean",
              f"PC1 runs from {n1} (negative) to {p1} (positive); PC2 is led by {p2}")

    mag = load_df["PC1"].abs() + load_df["PC2"].abs()
    top = load_df.loc[mag.sort_values(ascending=False).head(12).index].iloc[::-1]
    y = np.arange(len(top))
    ax1.barh(y + 0.19, top["PC1"], height=0.36, color=RUST, label="PC1 loading")
    ax1.barh(y - 0.19, top["PC2"], height=0.36, color=PLUM, label="PC2 loading")
    ax1.axvline(0, color=AXIS, lw=1)
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{f.replace('_', ' ')}  ·  {d}" for f, d in zip(top["feature"], top["domain"])], fontsize=8.5)
    ax1.set_xlabel("Loading (correlation with component)")
    ax1.set_title("Strongest features on PC1 and PC2")
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)

    theta = np.linspace(0, 2 * np.pi, 200)
    ax2.plot(np.cos(theta), np.sin(theta), color=GRID, lw=1)
    for domain in ["Course", "Faculty", "Room"]:
        sub = load_df[load_df["domain"] == domain]
        c = DOMAIN_COLORS[domain]
        for _, r in sub.iterrows():
            ax2.plot([0, r["PC1"]], [0, r["PC2"]], color=c, alpha=0.45, lw=1.1, zorder=2)
        ax2.scatter(sub["PC1"], sub["PC2"], color=c, s=44, edgecolor=SURFACE, linewidth=1.5,
                    label=f"{domain} constraints", zorder=3)
    placed: List[tuple] = []
    for _, r in load_df.loc[mag.sort_values(ascending=False).head(10).index].iterrows():
        # Skip a label whose anchor sits on top of one already drawn (avoids collisions)
        if any(abs(r["PC1"] - x) < 0.3 and abs(r["PC2"] - y) < 0.09 for x, y in placed) or len(placed) >= 7:
            continue
        placed.append((r["PC1"], r["PC2"]))
        # Positive side: label outward; negative side: label inward so it never hits the y-axis title
        ax2.annotate(r["feature"].replace("_", " "), xy=(r["PC1"], r["PC2"]),
                     xytext=(7, 4) if r["PC1"] >= 0 else (6, 7), textcoords="offset points",
                     fontsize=7.5, color=INK, ha="left",
                     bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.85))
    ax2.axhline(0, color=AXIS, lw=0.9)
    ax2.axvline(0, color=AXIS, lw=0.9)
    ax2.set_xlim(-1.15, 1.15)
    ax2.set_ylim(-1.15, 1.15)
    ax2.set_aspect("equal")
    ax2.set_xlabel(f"PC1 ({v1:.1f}% of variance)")
    ax2.set_ylabel(f"PC2 ({v2:.1f}% of variance)")
    ax2.set_title("Loading biplot by constraint domain")
    ax2.legend(loc="lower left")
    return _save(fig, out_path)


# ---- 03 ---------------------------------------------------------------------
def plot_conflict_signal_preservation(pca_res: PCAResult, out_path: Path) -> Path:
    """CV R² vs k (PCA vs PLS), per-component conflict correlation, per-target retention."""
    _apply_style()
    sig = pca_res.signal_preservation_df
    if sig.empty:
        return out_path
    k = pca_res.n_components_selected

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.9), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    _suptitle(fig, "Is the scheduling-conflict signal preserved?",
              f"With {k} components PCA keeps {100 * pca_res.signal_retention_ratio_linear:.1f}% of the full-space linear R² "
              f"and reaches {100 * pca_res.pca_vs_pls_ratio:.1f}% of supervised PLS - without ever seeing the conflict labels")

    s = sig[sig["n_components"] <= 15]
    ks = s["n_components"].to_numpy()
    ax1.plot(ks, s["cv_r2_linear"], "-o", color=RUST, mec=SURFACE, mew=1.2, label="PCA → Ridge (linear)")
    ax1.plot(ks, s["cv_r2_nonlinear"], "-s", color=JADE, mec=SURFACE, mew=1.2, label="PCA → Random forest")
    ax1.plot(ks, s["cv_r2_pls"], "-^", color=INDIGO, mec=SURFACE, mew=1.2, label="PLS (supervised benchmark)")
    ax1.axhline(pca_res.full_space_r2_linear, color=INK_2, lw=1.1)
    ax1.text(ks.max(), pca_res.full_space_r2_linear + 0.012, f"All 30 features, Ridge = {pca_res.full_space_r2_linear:.3f}",
             ha="right", fontsize=8, color=INK_2)
    _mark_k(ax1, k, f"selected k = {k}")
    ax1.set_title("Cross-validated R² by number of components")
    ax1.set_xlabel("Components kept")
    ax1.set_ylabel("5-fold CV R² (conflict index)")
    ax1.set_ylim(0, 1.0)
    ax1.set_xticks(ks)
    ax1.legend(loc="lower right")

    pc = pca_res.pc_conflict_df.head(10)
    colors = [RUST if sel else "#E6D6C6" for sel in pc["selected"]]
    ax2.bar(pc["component"], pc["conflict_corr"].abs(), color=colors, width=0.7)
    for i, v in enumerate(pc["conflict_corr"].abs()):
        if v > 0.15:
            ax2.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax2.set_title("Conflict signal carried by each component")
    ax2.set_ylabel("|correlation| with conflict index")
    ax2.set_ylim(0, 1.0)
    ax2.grid(axis="x", visible=False)
    ax2.legend(handles=[Line2D([], [], color=RUST, lw=8, label="kept"),
                        Line2D([], [], color="#E6D6C6", lw=8, label="dropped")], loc="upper right")

    tr = pca_res.target_retention_df
    if not tr.empty:
        y = np.arange(len(tr))
        ax3.barh(y + 0.2, tr["full_r2_linear"], height=0.38, color="#D9CBBB", label="All 30 features")
        ax3.barh(y - 0.2, tr["pca_r2_linear"], height=0.38, color=RUST, label=f"PCA-{k}")
        for i, r in tr.iterrows():
            ax3.text(r["pca_r2_linear"] + 0.01, i - 0.2, f"{100 * r['retention_linear']:.0f}%", va="center", fontsize=8, color=INK)
        ax3.set_yticks(y)
        ax3.set_yticklabels([t.replace("_", " ") for t in tr["target"]], fontsize=8.5)
        ax3.set_xlim(0, 1.12)
        ax3.set_xlabel("5-fold CV R² (Ridge)")
        ax3.set_title("Retention across every conflict outcome")
        ax3.grid(axis="y", visible=False)
        ax3.invert_yaxis()
        ax3.legend(loc="upper center", bbox_to_anchor=(0.4, -0.14), ncol=2)
    return _save(fig, out_path)


# ---- 04 ---------------------------------------------------------------------
def plot_clustering_metrics(clust_res: ClusteringResult, out_path: Path) -> Path:
    """Cluster-count selection: internal indices, stability, and external validation across k."""
    _apply_style()
    sw = clust_res.k_sweep_df
    ks = sw["k"].to_numpy()
    mk, ak = clust_res.macro_k, clust_res.optimal_k

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    _suptitle(fig, "Choosing the number of scenario clusters",
              f"k = {mk} is the strongest split (macro-regimes); GMM BIC picks k = {ak} finer archetypes. "
              "Ground-truth ARI is shown for validation only - it never chooses k")

    specs = [
        ("silhouette_score", "Silhouette (higher is better)", RUST),
        ("gmm_bic", "Gaussian-mixture BIC (lower is better)", PLUM),
        ("bootstrap_stability", "Bootstrap stability (ARI, 80% subsamples)", JADE),
    ]
    for ax, (col, title, color) in zip(axes[:3], specs):
        ax.plot(ks, sw[col], "-o", color=color, mec=SURFACE, mew=1.2)
        _mark_k(ax, mk, "macro", INK_2)
        _mark_k(ax, ak, "archetypes", INK)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("k")
        ax.set_xticks(ks)
    axes[2].axhline(0.8, color=INK_2, lw=1)
    axes[2].text(ks.min(), 0.805, "stability floor 0.80", fontsize=7.5, color=INK_2, va="bottom")

    ax = axes[3]
    if "ari_vs_regime" in sw.columns:
        ax.plot(ks, sw["ari_vs_regime"], "-o", color=RUST, mec=SURFACE, mew=1.2, label="vs. true scenario type")
    if "ari_vs_department" in sw.columns:
        ax.plot(ks, sw["ari_vs_department"], "-s", color=INDIGO, mec=SURFACE, mew=1.2, label="vs. department")
    _mark_k(ax, ak, "archetypes", INK)
    ax.set_title("What do the clusters recover? (ARI)", fontsize=10.5)
    ax.set_xlabel("k")
    ax.set_xticks(ks)
    ax.set_ylim(0, max(0.8, float(sw.filter(like="ari_vs").max().max()) + 0.1) if sw.filter(like="ari_vs").shape[1] else 1)
    ax.legend(loc="lower right")
    return _save(fig, out_path)


# ---- 05 ---------------------------------------------------------------------
def plot_scenario_clusters_in_pca(df: pd.DataFrame, pca_res: PCAResult, clust_res: ClusteringResult, out_path: Path) -> Path:
    """Scenario map in PC1-PC2: clusters (colour + shape) and conflict-index gradient."""
    _apply_style()
    scores = pca_res.reduced_scores
    labels = clust_res.labels
    v1 = 100.0 * pca_res.variance_summary.loc[0, "explained_variance_ratio"]
    v2 = 100.0 * pca_res.variance_summary.loc[1, "explained_variance_ratio"]
    prof = clust_res.cluster_profiles_df.set_index("cluster")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2))
    _suptitle(fig, "The scheduling-scenario map",
              f"{len(df)} department-term scenarios in the first two components - "
              f"{clust_res.optimal_k} archetypes nested in {clust_res.macro_k} macro-regimes")

    for cid in sorted(np.unique(labels)):
        m = labels == cid
        name = prof.loc[cid, "archetype"] if cid in prof.index else f"Cluster {cid}"
        ax1.scatter(scores[m, 0], scores[m, 1], color=_series(cid), marker=_marker(cid), s=38, alpha=0.9,
                    edgecolor=SURFACE, linewidth=0.9, label=f"C{cid} · {name} (n={m.sum()})", zorder=3)
        cx, cy = clust_res.centroids_pca[cid, 0], clust_res.centroids_pca[cid, 1]
        ax1.scatter(cx, cy, color=_series(cid), marker=_marker(cid), s=230, edgecolor=INK, linewidth=1.6, zorder=5)
        ax1.annotate(f"C{cid}", (cx, cy), xytext=(9, 7), textcoords="offset points", fontsize=10,
                     fontweight="bold", color=INK, zorder=6)
    ax1.axhline(0, color=AXIS, lw=0.8)
    ax1.axvline(0, color=AXIS, lw=0.8)
    ax1.set_title("Scenario archetypes (large marks = cluster centres)")
    n1, p1 = _pc_poles(pca_res, "PC1")
    n2, p2 = _pc_poles(pca_res, "PC2")
    ax1.set_xlabel(f"PC1 ({v1:.1f}%)   ←  {n1}   ·   {p1}  →")
    ax1.set_ylabel(f"PC2 ({v2:.1f}%)   ←  {n2}  ·  {p2}  →")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)

    if "scheduling_conflict_index" in df.columns:
        sc = ax2.scatter(scores[:, 0], scores[:, 1], c=df["scheduling_conflict_index"], cmap=SEQ_CMAP, s=40,
                         edgecolor=SURFACE, linewidth=0.7, zorder=3)
        cbar = fig.colorbar(sc, ax=ax2, fraction=0.045, pad=0.02)
        cbar.set_label("Scheduling conflict index", color=INK_2)
        cbar.outline.set_visible(False)
        corr2 = float(np.corrcoef(scores[:, 1], df["scheduling_conflict_index"])[0, 1])
        ax2.set_title(f"Conflict intensity across the map (r with PC2 = {corr2:+.2f})")
    ax2.axhline(0, color=AXIS, lw=0.8)
    ax2.axvline(0, color=AXIS, lw=0.8)
    ax2.set_xlabel(f"PC1 ({v1:.1f}%)")
    ax2.set_ylabel(f"PC2 ({v2:.1f}%)")
    return _save(fig, out_path)


# ---- 06 ---------------------------------------------------------------------
def plot_cluster_profile_heatmap(clust_res: ClusteringResult, out_path: Path) -> Path:
    """Standardized constraint drivers (diverging) and conflict outcomes (sequential) per archetype."""
    _apply_style()
    prof = clust_res.cluster_profiles_df.copy()
    z_cols = ["course_coupling_z", "lab_room_z", "faculty_scarcity_z", "scale_lecture_z"]
    z_labels = ["Course\ncoupling", "Lab & room\nbottleneck", "Faculty\nscarcity", "Scale &\nlecture load"]
    c_cols = [c for c in ["mean_scheduling_conflict_index", "mean_room_clash_rate",
                          "mean_faculty_overload_rate", "mean_unscheduled_course_risk"] if c in prof.columns]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, max(4.2, 0.85 * len(prof) + 2.2)),
                                   gridspec_kw={"width_ratios": [1.25, 1.0]})
    _suptitle(fig, "Archetype fingerprints",
              "Left: what drives each archetype (mean z-score, jade = below average, rust = above). "
              "Right: the conflict outcomes that follow")

    mat = prof[z_cols].to_numpy(float)
    lim = max(1.2, float(np.nanmax(np.abs(mat))))
    im1 = ax1.imshow(mat, cmap=DIV_CMAP, vmin=-lim, vmax=lim, aspect="auto")
    ax1.set_xticks(range(len(z_labels)))
    ax1.set_xticklabels(z_labels)
    ax1.set_yticks(range(len(prof)))
    ax1.set_yticklabels([f"C{r.cluster} · {r.archetype}" for r in prof.itertuples()])
    ax1.tick_params(length=0)
    ax1.grid(False)
    for s in ax1.spines.values():
        s.set_visible(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax1.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9, fontweight="semibold",
                     color=SURFACE if abs(v) > 0.6 * lim else INK)
    cb = fig.colorbar(im1, ax=ax1, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("Mean z-score", color=INK_2)

    if c_cols:
        mc = prof[c_cols].to_numpy(float)
        im2 = ax2.imshow(mc, cmap=SEQ_CMAP, vmin=float(mc.min()) - 0.05, vmax=float(mc.max()) + 0.02, aspect="auto")
        ax2.set_xticks(range(len(c_cols)))
        ax2.set_xticklabels([c.replace("mean_", "").replace("scheduling_", "").replace("_", "\n") for c in c_cols])
        ax2.set_yticks(range(len(prof)))
        ax2.set_yticklabels([f"C{r.cluster} (n={r.scenario_count})" for r in prof.itertuples()])
        ax2.tick_params(length=0)
        ax2.grid(False)
        for s in ax2.spines.values():
            s.set_visible(False)
        mid = (mc.min() + mc.max()) / 2
        for i in range(mc.shape[0]):
            for j in range(mc.shape[1]):
                ax2.text(j, i, f"{mc[i, j]:.3f}", ha="center", va="center", fontsize=9, fontweight="semibold",
                         color=SURFACE if mc[i, j] > mid else INK)
        cb2 = fig.colorbar(im2, ax=ax2, fraction=0.045, pad=0.02)
        cb2.outline.set_visible(False)
        cb2.set_label("Mean rate / index", color=INK_2)
    return _save(fig, out_path)


# ---- 07 ---------------------------------------------------------------------
def plot_regime_validation(clust_res: ClusteringResult, out_path: Path) -> Path:
    """Cross-tab of discovered archetypes vs. ground-truth scenario types (row %)."""
    _apply_style()
    ct = clust_res.regime_crosstab_df
    fig, ax = plt.subplots(figsize=(12, max(3.8, 0.8 * max(len(ct), 1) + 2.2)))
    if ct.empty:
        ax.text(0.5, 0.5, "No ground-truth scenario labels available", ha="center", va="center", color=INK_2)
        ax.axis("off")
        return _save(fig, out_path)

    _suptitle(fig, "Do the archetypes match the true scenario types?",
              f"ARI = {clust_res.regime_ari:.3f} against true scenario type vs. {clust_res.department_ari:.3f} against department - "
              "the clusters capture scheduling structure, not just which department a scenario came from")
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    im = ax.imshow(pct.to_numpy(), cmap=SEQ_CMAP, vmin=0, vmax=100, aspect="auto")
    prof = clust_res.cluster_profiles_df.set_index("cluster")
    ax.set_yticks(range(len(pct)))
    ax.set_yticklabels([f"C{c} · {prof.loc[c, 'archetype']}" for c in pct.index])
    ax.set_xticks(range(len(pct.columns)))
    ax.set_xticklabels([c.replace(" ", "\n", 1) for c in pct.columns])
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            v = pct.iat[i, j]
            if v >= 1:
                ax.text(j, i, f"{v:.0f}%\n({ct.iat[i, j]})", ha="center", va="center", fontsize=8.5,
                        color=SURFACE if v > 50 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("% of archetype's scenarios", color=INK_2)
    ax.set_xlabel("True scenario type (from the generator - used for validation only)")
    return _save(fig, out_path)


def generate_all_plots(df: pd.DataFrame, pca_res: PCAResult, clust_res: ClusteringResult, figures_dir: str | Path) -> List[Path]:
    """Generate and save all analytical figures for the pipeline."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    for old in fig_dir.glob("*.png"):
        old.unlink()
    return [
        plot_scree_and_parallel_analysis(pca_res, fig_dir / "01_pca_scree_and_parallel_analysis.png"),
        plot_loadings_and_biplot(pca_res, fig_dir / "02_pca_loadings_and_biplot.png"),
        plot_conflict_signal_preservation(pca_res, fig_dir / "03_conflict_signal_preservation.png"),
        plot_clustering_metrics(clust_res, fig_dir / "04_clustering_model_selection.png"),
        plot_scenario_clusters_in_pca(df, pca_res, clust_res, fig_dir / "05_scenario_clusters_pca_space.png"),
        plot_cluster_profile_heatmap(clust_res, fig_dir / "06_cluster_profiles_heatmap.png"),
        plot_regime_validation(clust_res, fig_dir / "07_archetype_vs_true_regime.png"),
    ]
