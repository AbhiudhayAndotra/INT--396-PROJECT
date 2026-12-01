"""Two-level clustering of PCA-reduced scheduling scenarios.

* **Macro level** - the top-level two-way split (k = 2). The sweep reports
  whether k = 2 is also the global silhouette optimum, which it usually is.
* **Archetype level** - the k >= 3 that minimises Gaussian-mixture BIC (a
  likelihood criterion that penalises extra clusters), restricted to k whose
  bootstrap stability is at least ``min_stability``. These are the finer
  scheduling archetypes nested inside the macro-regimes.

Ground-truth labels (``reference_regime``) and departments are used only for
*external validation* (ARI / NMI), never for choosing k.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from src.data_generator import (
    CONFLICT_TARGETS,
    COURSE_FEATURES,
    FACULTY_FEATURES,
    ROOM_FEATURES,
)

REGIME_COL = "reference_regime"
DEPT_COL = "department"


@dataclass
class ClusteringResult:
    """Container for clustering evaluation, labels, stability, and scenario profiles."""

    optimal_k: int
    macro_k: int
    labels: np.ndarray
    macro_labels: np.ndarray
    ward_labels: np.ndarray
    gmm_labels: np.ndarray
    centroids_pca: np.ndarray
    k_sweep_df: pd.DataFrame
    cluster_profiles_df: pd.DataFrame
    macro_profiles_df: pd.DataFrame
    domain_zscores_df: pd.DataFrame
    regime_crosstab_df: pd.DataFrame
    selection_rule: str
    silhouette_kmeans: float
    calinski_harabasz_kmeans: float
    davies_bouldin_kmeans: float
    macro_silhouette: float
    pca_vs_full_ari: float
    pca_vs_full_nmi: float
    kmeans_vs_ward_ari: float
    kmeans_vs_gmm_ari: float
    bootstrap_stability_ari: float
    cophenetic_correlation: float
    nesting_purity: float
    regime_ari: float
    regime_nmi: float
    department_ari: float
    department_nmi: float
    best_regime_k: Optional[int]
    global_best_silhouette_k: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bootstrap_stability(
    X: np.ndarray,
    k: int,
    base_labels: np.ndarray,
    n_bootstraps: int = 20,
    random_state: int = 42,
) -> float:
    """Mean ARI between full-data labels and labels refit on 80% subsamples."""
    rng = np.random.default_rng(random_state)
    n = X.shape[0]
    aris: List[float] = []
    for b in range(n_bootstraps):
        idx = np.sort(rng.choice(n, size=int(0.8 * n), replace=False))
        sub_labels = KMeans(n_clusters=k, n_init=10, random_state=random_state + b).fit_predict(X[idx])
        aris.append(adjusted_rand_score(base_labels[idx], sub_labels))
    return float(np.mean(aris))


def _domain_axes(scaled: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Composite structural axes: mean z-score over key features per axis."""
    available = set(feature_cols)

    def _mean(cols: List[str]) -> pd.Series:
        valid = [c for c in cols if c in available]
        return scaled[valid].mean(axis=1) if valid else pd.Series(0.0, index=scaled.index)

    return pd.DataFrame(
        {
            "course_coupling_z": _mean(["elective_overlap_density", "cross_dept_enrollment_rate",
                                        "multi_dept_shared_faculty_ratio", "campus_travel_gap_penalty"]),
            "lab_room_z": _mean(["lab_session_ratio", "specialized_lab_dependency",
                                 "room_utilization_pressure", "avg_weekly_contact_hours"]),
            "faculty_scarcity_z": _mean(["faculty_availability_scarcity", "unavailable_slot_fraction",
                                         "preferred_morning_slot_bias", "max_consecutive_hours_pressure"]),
            "scale_lecture_z": _mean(["num_courses", "max_concurrent_cohorts",
                                      "large_hall_bottleneck_ratio", "student_faculty_ratio"]),
            "course_domain_z": _mean(COURSE_FEATURES),
            "faculty_domain_z": _mean(FACULTY_FEATURES),
            "room_domain_z": _mean(ROOM_FEATURES),
        }
    )


def _infer_cluster_label_and_strategy(z_row: pd.Series) -> tuple[str, str]:
    """Derive a human-readable scenario archetype and scheduling strategy."""
    domain_scores = {
        "Course Coupling": float(z_row["course_coupling_z"]),
        "Lab & Room Bottleneck": float(z_row["lab_room_z"]),
        "Faculty Scarcity": float(z_row["faculty_scarcity_z"]),
        "Scale & Lecture Load": float(z_row["scale_lecture_z"]),
    }
    sorted_drivers = sorted(domain_scores.items(), key=lambda kv: kv[1], reverse=True)
    primary, primary_val = sorted_drivers[0]
    secondary, secondary_val = sorted_drivers[1]

    if primary_val < 0.25:
        return (
            "Low-Contention Balanced Regime",
            "Standard constraint solver with soft preference optimization and minimal slack buffering.",
        )
    if primary == "Lab & Room Bottleneck":
        if secondary == "Scale & Lecture Load" and secondary_val > 0.25:
            return (
                "High-Load Lab & Space Crunch",
                "Schedule specialized lab blocks first; stagger lab sections across afternoon/evening bands.",
            )
        return (
            "Specialized Lab & Infrastructure Bottleneck",
            "Pre-allocate constrained labs/studios before general classrooms; enforce room-type sharing pools.",
        )
    if primary == "Faculty Scarcity":
        if secondary == "Course Coupling" and secondary_val > 0.25:
            return (
                "Faculty-Constrained Cross-Dept Regime",
                "Lock shared-faculty windows early and relax morning-only soft preferences via split-day blocks.",
            )
        return (
            "Faculty Availability & Peak-Window Crunch",
            "Distribute peak-hour teaching across extended time bands; cap consecutive-hour blocks.",
        )
    if primary == "Course Coupling":
        if z_row["scale_lecture_z"] > 0.45 and z_row["faculty_scarcity_z"] < 0.0:
            return (
                "Large-Cohort Cross-Dept Elective Surge",
                "Batch high-enrollment cross-listed lectures into common blocks before assigning elective sections.",
            )
        if z_row["faculty_scarcity_z"] > 0.25 and z_row["lab_room_z"] < -0.5:
            return (
                "Faculty-Constrained Elective Coupling",
                "Use graph-coloring conflict cliques for cross-listed electives while protecting tight faculty windows.",
            )
        return (
            "Multi-Domain Interdisciplinary Pressure",
            "Co-optimize cross-departmental elective cliques, shared faculty windows, and lab/room contention jointly.",
        )
    # primary == "Scale & Lecture Load"
    if secondary == "Faculty Scarcity" and secondary_val > 0.5:
        return (
            "Peak-Load Faculty & Lecture Crunch",
            "Anchor large lectures in auditorium pools, then spread faculty load across extended bands; cap consecutive hours.",
        )
    return (
        "High-Enrollment Lecture Hall Crunch",
        "Anchor large-cohort lectures in auditorium pools first, then pack tutorials/electives around them.",
    )


def _dedupe(names: List[str]) -> List[str]:
    """Make archetype names unique by appending a variant suffix where needed."""
    seen: Dict[str, int] = {}
    out = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n} (variant {seen[n]})")
    return out


def _macro_name(z_row: pd.Series) -> str:
    lab = float(z_row["lab_room_z"])
    coupling = float(z_row["course_coupling_z"])
    return "Lab & Infrastructure-Led" if lab >= coupling else "Coupling & Enrollment-Led"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_clustering_pipeline(
    df: pd.DataFrame,
    pca_scores: np.ndarray,
    scaled_full_matrix: np.ndarray,
    feature_cols: List[str],
    k_range: range = range(2, 10),
    n_clusters_override: Optional[int] = None,
    min_stability: float = 0.85,
    random_state: int = 42,
) -> ClusteringResult:
    """Sweep k, choose macro + archetype levels, validate, and profile clusters."""
    has_regime = REGIME_COL in df.columns
    has_dept = DEPT_COL in df.columns

    sweep_rows: List[Dict[str, float | int]] = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=25, random_state=random_state)
        labels_k = km.fit_predict(pca_scores)
        gmm = GaussianMixture(n_components=k, n_init=5, random_state=random_state).fit(pca_scores)
        row: Dict[str, float | int] = {
            "k": int(k),
            "inertia": round(float(km.inertia_), 2),
            "silhouette_score": round(float(silhouette_score(pca_scores, labels_k)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(pca_scores, labels_k)), 2),
            "davies_bouldin": round(float(davies_bouldin_score(pca_scores, labels_k)), 4),
            "gmm_bic": round(float(gmm.bic(pca_scores)), 2),
            "bootstrap_stability": round(
                _bootstrap_stability(pca_scores, k, labels_k, random_state=random_state), 4
            ),
        }
        # External validation only - never used to pick k
        if has_regime:
            row["ari_vs_regime"] = round(float(adjusted_rand_score(df[REGIME_COL], labels_k)), 4)
        if has_dept:
            row["ari_vs_department"] = round(float(adjusted_rand_score(df[DEPT_COL], labels_k)), 4)
        sweep_rows.append(row)
    k_sweep_df = pd.DataFrame(sweep_rows)

    # ---- Level 1: macro-regimes (top-level two-way split) ----
    macro_k = 2
    global_best_sil_k = int(k_sweep_df.loc[k_sweep_df["silhouette_score"].idxmax(), "k"])

    # ---- Level 2: archetypes (lowest GMM BIC among stable k >= 3) ----
    if n_clusters_override is not None:
        optimal_k = int(n_clusters_override)
        selection_rule = "manual override"
    else:
        finer = k_sweep_df[k_sweep_df["k"] >= 3]
        stable = finer[finer["bootstrap_stability"] >= min_stability]
        if not stable.empty:
            optimal_k = int(stable.loc[stable["gmm_bic"].idxmin(), "k"])
            selection_rule = (
                f"lowest Gaussian-mixture BIC among k >= 3 with bootstrap stability >= {min_stability:.2f}"
            )
        elif not finer.empty:
            optimal_k = int(finer.loc[finer["bootstrap_stability"].idxmax(), "k"])
            selection_rule = "most stable k >= 3 (no k met the stability floor)"
        else:
            optimal_k = macro_k
            selection_rule = "macro level only"

    k_sweep_df["is_macro_k"] = k_sweep_df["k"] == macro_k
    k_sweep_df["is_archetype_k"] = k_sweep_df["k"] == optimal_k

    # ---- Final fits ----
    kmeans = KMeans(n_clusters=optimal_k, n_init=30, random_state=random_state)
    labels = kmeans.fit_predict(pca_scores)
    macro_labels = KMeans(n_clusters=macro_k, n_init=30, random_state=random_state).fit_predict(pca_scores)
    ward_labels = AgglomerativeClustering(n_clusters=optimal_k, linkage="ward").fit_predict(pca_scores)
    gmm_labels = GaussianMixture(n_components=optimal_k, n_init=10, random_state=random_state).fit_predict(pca_scores)
    full_labels = KMeans(n_clusters=optimal_k, n_init=30, random_state=random_state).fit_predict(scaled_full_matrix)

    sweep_row = k_sweep_df.loc[k_sweep_df["k"] == optimal_k]
    boot_ari = (
        float(sweep_row["bootstrap_stability"].iloc[0])
        if not sweep_row.empty
        else _bootstrap_stability(pca_scores, optimal_k, labels, random_state=random_state)
    )
    coph_corr, _ = cophenet(linkage(pca_scores, method="ward"), pdist(pca_scores))

    # Nesting: share of each archetype's scenarios that fall in its majority macro-regime
    nest = pd.crosstab(labels, macro_labels)
    nesting_purity = float(nest.max(axis=1).sum() / len(labels))
    archetype_to_macro = nest.idxmax(axis=1).to_dict()

    # External validation at the chosen archetype level
    nan = float("nan")
    regime_ari = regime_nmi = dept_ari = dept_nmi = nan
    best_regime_k: Optional[int] = None
    regime_crosstab_df = pd.DataFrame()
    if has_regime:
        regime_ari = float(adjusted_rand_score(df[REGIME_COL], labels))
        regime_nmi = float(normalized_mutual_info_score(df[REGIME_COL], labels))
        best_regime_k = int(k_sweep_df.loc[k_sweep_df["ari_vs_regime"].idxmax(), "k"])
        regime_crosstab_df = pd.crosstab(pd.Series(labels, name="cluster"), df[REGIME_COL].reset_index(drop=True))
    if has_dept:
        dept_ari = float(adjusted_rand_score(df[DEPT_COL], labels))
        dept_nmi = float(normalized_mutual_info_score(df[DEPT_COL], labels))

    # ---- Profiles ----
    X_std_df = pd.DataFrame(scaled_full_matrix, columns=feature_cols)
    axes = _domain_axes(X_std_df, feature_cols)
    axes["cluster"] = labels
    domain_zscores_df = axes.groupby("cluster", as_index=False).mean().round(4)

    macro_axes = _domain_axes(X_std_df, feature_cols)
    macro_axes["macro"] = macro_labels
    macro_z = macro_axes.groupby("macro").mean()
    macro_names = _dedupe([_macro_name(macro_z.loc[m]) for m in sorted(macro_z.index)])
    macro_name_map = dict(zip(sorted(macro_z.index), macro_names))

    work_df = df.reset_index(drop=True).copy()
    work_df["cluster"] = labels
    work_df["macro"] = macro_labels

    raw_names, strategies = [], []
    for cid in sorted(work_df["cluster"].unique()):
        z_row = domain_zscores_df[domain_zscores_df["cluster"] == cid].iloc[0]
        name, strategy = _infer_cluster_label_and_strategy(z_row)
        raw_names.append(name)
        strategies.append(strategy)
    names = _dedupe(raw_names)

    profile_rows: List[Dict[str, object]] = []
    for i, cid in enumerate(sorted(work_df["cluster"].unique())):
        sub = work_df[work_df["cluster"] == cid]
        z_row = domain_zscores_df[domain_zscores_df["cluster"] == cid].iloc[0]
        macro_id = int(archetype_to_macro[cid])
        row: Dict[str, object] = {
            "cluster": int(cid),
            "archetype": names[i],
            "macro_regime": int(macro_id),
            "macro_regime_name": macro_name_map[macro_id],
            "scenario_count": int(len(sub)),
            "share_pct": round(100.0 * len(sub) / len(work_df), 1),
            "top_departments": ", ".join(sub[DEPT_COL].value_counts().head(2).index) if has_dept else "",
            "dominant_regimes": ", ".join(sub[REGIME_COL].value_counts().head(2).index) if has_regime else "",
            "regime_purity": (
                round(float(sub[REGIME_COL].value_counts(normalize=True).iloc[0]), 4) if has_regime else nan
            ),
            "course_coupling_z": float(z_row["course_coupling_z"]),
            "lab_room_z": float(z_row["lab_room_z"]),
            "faculty_scarcity_z": float(z_row["faculty_scarcity_z"]),
            "scale_lecture_z": float(z_row["scale_lecture_z"]),
        }
        for col in CONFLICT_TARGETS:
            if col in sub.columns:
                row[f"mean_{col}"] = round(float(sub[col].mean()), 4)
        for col in ["num_courses", "lab_session_ratio", "cross_dept_enrollment_rate",
                    "faculty_availability_scarcity", "room_utilization_pressure", "large_hall_bottleneck_ratio"]:
            if col in sub.columns:
                row[f"mean_{col}"] = round(float(sub[col].mean()), 4)
        row["recommended_strategy"] = strategies[i]
        profile_rows.append(row)
    cluster_profiles_df = pd.DataFrame(profile_rows)

    macro_rows = []
    for m in sorted(work_df["macro"].unique()):
        sub = work_df[work_df["macro"] == m]
        r: Dict[str, object] = {
            "macro_regime": int(m),
            "name": macro_name_map[m],
            "scenario_count": int(len(sub)),
            "share_pct": round(100.0 * len(sub) / len(work_df), 1),
            "archetypes": ", ".join(
                f"C{c}" for c in sorted(cid for cid, mm in archetype_to_macro.items() if mm == m)
            ),
            "lab_room_z": round(float(macro_z.loc[m, "lab_room_z"]), 4),
            "course_coupling_z": round(float(macro_z.loc[m, "course_coupling_z"]), 4),
        }
        if "scheduling_conflict_index" in sub.columns:
            r["mean_scheduling_conflict_index"] = round(float(sub["scheduling_conflict_index"].mean()), 4)
        macro_rows.append(r)
    macro_profiles_df = pd.DataFrame(macro_rows)

    return ClusteringResult(
        optimal_k=optimal_k,
        macro_k=macro_k,
        labels=labels,
        macro_labels=macro_labels,
        ward_labels=ward_labels,
        gmm_labels=gmm_labels,
        centroids_pca=kmeans.cluster_centers_,
        k_sweep_df=k_sweep_df,
        cluster_profiles_df=cluster_profiles_df,
        macro_profiles_df=macro_profiles_df,
        domain_zscores_df=domain_zscores_df,
        regime_crosstab_df=regime_crosstab_df,
        selection_rule=selection_rule,
        silhouette_kmeans=round(float(silhouette_score(pca_scores, labels)), 4),
        calinski_harabasz_kmeans=round(float(calinski_harabasz_score(pca_scores, labels)), 2),
        davies_bouldin_kmeans=round(float(davies_bouldin_score(pca_scores, labels)), 4),
        macro_silhouette=round(float(silhouette_score(pca_scores, macro_labels)), 4),
        pca_vs_full_ari=round(float(adjusted_rand_score(full_labels, labels)), 4),
        pca_vs_full_nmi=round(float(normalized_mutual_info_score(full_labels, labels)), 4),
        kmeans_vs_ward_ari=round(float(adjusted_rand_score(labels, ward_labels)), 4),
        kmeans_vs_gmm_ari=round(float(adjusted_rand_score(labels, gmm_labels)), 4),
        bootstrap_stability_ari=round(boot_ari, 4),
        cophenetic_correlation=round(float(coph_corr), 4),
        nesting_purity=round(nesting_purity, 4),
        regime_ari=round(regime_ari, 4),
        regime_nmi=round(regime_nmi, 4),
        department_ari=round(dept_ari, 4),
        department_nmi=round(dept_nmi, 4),
        best_regime_k=best_regime_k,
        global_best_silhouette_k=global_best_sil_k,
    )
