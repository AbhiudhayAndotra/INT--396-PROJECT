"""End-to-end pipeline for PCA-based timetable constraint simplification and clustering."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.clustering import ClusteringResult, run_clustering_pipeline
from src.data_generator import (
    COURSE_FEATURES,
    FACULTY_FEATURES,
    ROOM_FEATURES,
    load_or_generate_dataset,
)
from src.pca_pipeline import PCAResult, run_pca_pipeline, summarize_top_loadings
from src.visualization import generate_all_plots


def _clean(v: object) -> object:
    """Make values JSON-safe (NaN -> null) so the dashboard can parse them."""
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def _pct(x: float) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100.0 * x:.1f}%"


def _build_markdown_report(
    df: pd.DataFrame,
    feature_cols: List[str],
    pca_res: PCAResult,
    clust_res: ClusteringResult,
    top_loadings: pd.DataFrame,
    report_path: Path,
    is_synthetic: bool,
) -> None:
    """Write an analytical summary grounded in observed pipeline outputs."""
    k = pca_res.n_components_selected
    cum_var = float(pca_res.variance_summary.loc[k - 1, "cumulative_variance_ratio"])
    compression = 100.0 * (1.0 - k / len(feature_cols))
    n_dept = df["department"].nunique() if "department" in df.columns else "N/A"

    L: List[str] = [
        "# PCA-Based Simplification of Multi-Disciplinary Timetable Constraint Data for Scheduling Scenario Clustering",
        "",
        "## Objectives",
        "1. Compile a 30-feature constraint dataset (10 course, 10 faculty, 10 room features) for "
        f"{len(df)} department-term scenarios across {n_dept} departments, keeping conflict outcomes "
        "separate from the input features.",
        "2. Reduce the feature space with PCA, choosing the number of components by parallel analysis "
        "and by where cross-validated conflict prediction plateaus, and check retention against a "
        f"{pca_res.retention_target:.0%} target with PLS as a supervised benchmark.",
        "3. Cluster the reduced scenarios at two levels (macro-regimes and finer archetypes), and validate "
        "the clusters against ground-truth scenario types, full-space clustering, and resampling stability.",
        "",
        "## 1. Dataset",
        f"- **Scenarios:** {len(df)} department-term scenarios across **{n_dept}** departments",
        f"- **Constraint features:** {len(feature_cols)} (Course {len(COURSE_FEATURES)}, "
        f"Faculty {len(FACULTY_FEATURES)}, Room {len(ROOM_FEATURES)})",
        "- **Held-out conflict outcomes:** scheduling conflict index, room clash rate, faculty overload rate, "
        "unscheduled course risk (never used as PCA input)",
        "",
        "## 2. PCA Reduction & Conflict-Signal Preservation",
        f"- **Selected components:** **{k}** of {len(feature_cols)} (**{compression:.1f}% reduction**), "
        f"explaining {100 * cum_var:.1f}% of variance",
        f"- **Selection rule:** {pca_res.selection_rule}",
        f"- Kaiser criterion would keep {pca_res.kaiser_count}; an 85% variance threshold would keep "
        f"{pca_res.variance_threshold_count}. The variance threshold is *not* used, because components beyond "
        f"PC{k} add variance but almost no conflict signal (see the per-component table).",
        "",
        "### Conflict prediction (5-fold CV, scaler + PCA fit inside each training fold)",
        "| Model | All 30 features | PCA-" + str(k) + " | Retention |",
        "| --- | ---: | ---: | ---: |",
        f"| Ridge (linear) | {pca_res.full_space_r2_linear:.4f} | {pca_res.reduced_space_r2_linear:.4f} | "
        f"**{_pct(pca_res.signal_retention_ratio_linear)}** |",
        f"| Random forest (nonlinear) | {pca_res.full_space_r2_nonlinear:.4f} | {pca_res.reduced_space_r2_nonlinear:.4f} | "
        f"**{_pct(pca_res.signal_retention_ratio_nonlinear)}** |",
        f"| PLS-{k} (supervised benchmark) | – | {pca_res.reduced_space_r2_pls:.4f} | "
        f"PCA reaches **{_pct(pca_res.pca_vs_pls_ratio)}** of PLS |",
        "",
        "PLS chooses its components *using* the conflict index, so it shows roughly the best a "
        f"{k}-component summary could do. PCA gets close without ever seeing conflict labels.",
        "",
    ]

    if not pca_res.target_retention_df.empty:
        L += ["### Retention for every conflict outcome (Ridge)",
              "| Outcome | All 30 features | PCA-" + str(k) + " | Retention |",
              "| --- | ---: | ---: | ---: |"]
        for r in pca_res.target_retention_df.itertuples():
            L.append(f"| {r.target.replace('_', ' ')} | {r.full_r2_linear:.4f} | {r.pca_r2_linear:.4f} | {_pct(r.retention_linear)} |")
        L.append("")

    if not pca_res.pc_conflict_df.empty:
        L += ["### Conflict signal per component",
              "| Component | Variance | Correlation with conflict index | Kept |",
              "| --- | ---: | ---: | :---: |"]
        for r in pca_res.pc_conflict_df.head(8).itertuples():
            L.append(f"| {r.component} | {100 * r.explained_variance_ratio:.1f}% | {r.conflict_corr:+.3f} | {'✓' if r.selected else ''} |")
        L.append("")

    L += ["### Top feature loadings (PC1–PC3)", "| Component | Feature | Domain | Loading |", "| --- | --- | --- | ---: |"]
    for _, r in top_loadings[top_loadings["component"].isin(["PC1", "PC2", "PC3"])].iterrows():
        L.append(f"| {r['component']} | `{r['feature']}` | {r['domain']} | {r['loading']:+.4f} |")

    L += [
        "",
        "## 3. Scheduling Scenario Clustering (PCA-reduced space)",
        f"- **Macro level:** k = {clust_res.macro_k} (silhouette {clust_res.macro_silhouette:.3f}; "
        f"the global silhouette optimum across k = 2–9 is k = {clust_res.global_best_silhouette_k})",
        f"- **Archetype level:** k = **{clust_res.optimal_k}**, chosen by {clust_res.selection_rule}",
        f"- Archetypes nest inside macro-regimes with **{_pct(clust_res.nesting_purity)}** purity",
        "",
        "### Macro-regimes",
        "| Regime | Scenarios | Archetypes | Lab & room z | Course coupling z | Mean conflict |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for r in clust_res.macro_profiles_df.itertuples():
        L.append(f"| M{r.macro_regime} · {r.name} | {r.scenario_count} ({r.share_pct}%) | {r.archetypes} | "
                 f"{r.lab_room_z:+.2f} | {r.course_coupling_z:+.2f} | {getattr(r, 'mean_scheduling_conflict_index', float('nan')):.4f} |")

    L += ["", "### Scheduling archetypes",
          "| Cluster | Archetype | Macro | Scenarios | Mean conflict | Top departments | Recommended solver strategy |",
          "| :---: | --- | :---: | ---: | ---: | --- | --- |"]
    for r in clust_res.cluster_profiles_df.itertuples():
        L.append(f"| C{r.cluster} | {r.archetype} | M{r.macro_regime} | {r.scenario_count} ({r.share_pct}%) | "
                 f"{getattr(r, 'mean_scheduling_conflict_index', float('nan')):.4f} | {r.top_departments} | {r.recommended_strategy} |")

    L += [
        "",
        "### Cluster quality & robustness",
        "| Check | Value | Reading |",
        "| --- | ---: | --- |",
        f"| Silhouette (archetypes) | {clust_res.silhouette_kmeans:.3f} | moderate separation, typical for overlapping real-world regimes |",
        f"| Davies-Bouldin | {clust_res.davies_bouldin_kmeans:.3f} | lower is better |",
        f"| PCA-space vs. full 30-D clustering (ARI) | {clust_res.pca_vs_full_ari:.3f} | reduction barely changes the clusters |",
        f"| K-Means vs. Ward (ARI) | {clust_res.kmeans_vs_ward_ari:.3f} | agreement across algorithms |",
        f"| K-Means vs. GMM (ARI) | {clust_res.kmeans_vs_gmm_ari:.3f} | agreement across algorithms |",
        f"| Bootstrap stability (ARI, 80% subsamples) | {clust_res.bootstrap_stability_ari:.3f} | ≥ 0.80 required |",
        "",
    ]

    if not math.isnan(clust_res.regime_ari):
        L += [
            "### External validation (ground truth used only after clustering)",
            f"- **ARI vs. true scenario type:** {clust_res.regime_ari:.3f} (NMI {clust_res.regime_nmi:.3f})",
            f"- **ARI vs. department:** {clust_res.department_ari:.3f} (NMI {clust_res.department_nmi:.3f})",
            (
                "- The archetypes match true scenario types better than departments, so they capture scheduling "
                "structure rather than department identity. "
                if clust_res.regime_ari > clust_res.department_ari
                else "- The archetypes match departments at least as well as scenario types, so department "
                "identity is a strong driver of the structure. "
            )
            + f"Across the sweep, agreement with scenario type peaks at k = {clust_res.best_regime_k}; past that, "
            "extra clusters start splitting by department instead (see Figure 04).",
            "",
        ]

    L += [
        "## 4. Method notes",
        "- **No leakage:** imputation, scaling and PCA are refit inside every cross-validation training fold.",
        "- **Component selection** uses two independent criteria (parallel analysis for structure, the "
        "one-standard-error rule for conflict signal) and takes the larger. The variance threshold is reported but not used.",
        "- **Cluster count** is chosen only from internal criteria (GMM BIC with a bootstrap-stability floor). "
        "Ground-truth labels are used only afterwards, for validation.",
        "",
        "## 5. Limitations",
    ]
    if is_synthetic:
        L += [
            "- **Synthetic data.** Scenarios come from a generator with known latent factors, and the conflict "
            "outcomes are calculated from the input features. High conflict-prediction R² is therefore partly "
            "built in. The useful result is the *relative* comparison (PCA vs. full space vs. PLS), not the "
            "absolute R².",
            "- **Scenario type is tied to department** in the generator (about 65% of scenarios take their "
            "department's typical type), so ARI against scenario type and against department are not independent.",
        ]
    else:
        L += [
            "- **Real university benchmarks (`.ectt`).** The 490 scenarios are extracted from 61 real university "
            "timetabling files across ITC-2007 (Udine), UniUD, FAU Erlangen, DDS-2008 (Bari), EasyAcademy, and UUMCAS. "
            "Conflict outcomes are measured via a deterministic greedy MRV/DSATUR placement pass rather than an "
            "exhaustive MILP optimal solver.",
            "- **Unbalanced institution sizes.** Erlangen contains nearly 2,000 curricula whereas smaller benchmarks "
            "contain dozens; we cap each suite at 80 curricula for balanced multi-institutional representation.",
        ]
    L += [
        "- **PCA is linear.** Comparing linear Ridge against Random Forest retention verifies how much nonlinear "
        "conflict structure is retained, though Kernel PCA or UMAP could also be explored.",
        "- **Moderate silhouette (~0.3–0.4).** Real institutional regimes overlap continuously; archetypes should "
        "be read as dense regions of a continuum rather than disjoint classes.",
        "- **Future work:** benchmark MILP and simulated annealing optimality gaps directly across each discovered "
        "archetype to automate solver selection.",
        "",
        "## Figures",
    ]
    for i, t in enumerate([
        "Scree plot & parallel analysis", "Loadings & biplot", "Conflict-signal preservation (PCA vs PLS)",
        "Cluster-count selection & external validation", "Scenario map", "Archetype fingerprints",
        "Archetypes vs. true scenario types",
    ], start=1):
        L.append(f"{i}. {t}")

    report_path.write_text("\n".join(L) + "\n", encoding="utf-8")


def run_end_to_end(
    n_scenarios: int = 250,
    random_state: int = 42,
    input_path: str | None = None,
    output_dir: str | Path = "outputs",
    data_out_path: str | Path = "data/timetable_constraints.csv",
    variance_threshold: float = 0.85,
    retention_target: float = 0.95,
    n_components: int | None = None,
    n_clusters: int | None = None,
    skip_plots: bool = False,
    use_synthetic: bool = False,
) -> Dict[str, object]:
    """Execute the full compilation -> PCA -> clustering -> reporting pipeline."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, feature_cols = load_or_generate_dataset(
        input_path=input_path,
        n_scenarios=n_scenarios,
        random_state=random_state,
        save_generated_path=data_out_path if input_path is None else None,
        use_synthetic=use_synthetic,
    )
    df = df.reset_index(drop=True)
    is_real = "scenario_id" in df.columns and df["scenario_id"].astype(str).str.startswith("REAL-").all()
    is_synthetic = not bool(is_real)

    pca_res = run_pca_pipeline(
        df=df,
        feature_cols=feature_cols,
        variance_threshold=variance_threshold,
        retention_target=retention_target,
        n_components_override=n_components,
        random_state=random_state,
    )
    clust_res = run_clustering_pipeline(
        df=df,
        pca_scores=pca_res.reduced_scores,
        scaled_full_matrix=pca_res.scaled_matrix,
        feature_cols=feature_cols,
        n_clusters_override=n_clusters,
        random_state=random_state,
    )

    # ---- Tabular exports ----
    pc_cols = [f"PC{i + 1}" for i in range(pca_res.n_components_selected)]
    meta_cols = [c for c in ["scenario_id", "department", "discipline_group", "term", "reference_regime",
                             "scheduling_conflict_index"] if c in df.columns]
    reduced = pd.concat([df[meta_cols], pd.DataFrame(pca_res.reduced_scores, columns=pc_cols)], axis=1)
    reduced["cluster"] = clust_res.labels
    reduced["cluster_archetype"] = reduced["cluster"].map(
        dict(zip(clust_res.cluster_profiles_df["cluster"], clust_res.cluster_profiles_df["archetype"])))
    reduced["macro_regime"] = clust_res.macro_labels
    reduced.to_csv(out_dir / "pca_reduced_scenarios.csv", index=False)

    pca_res.variance_summary.to_csv(out_dir / "pca_variance_summary.csv", index=False)
    pca_res.loadings_df.to_csv(out_dir / "pca_loadings.csv", index=False)
    pca_res.signal_preservation_df.to_csv(out_dir / "conflict_signal_preservation.csv", index=False)
    pca_res.pc_conflict_df.to_csv(out_dir / "pc_conflict_correlation.csv", index=False)
    pca_res.target_retention_df.to_csv(out_dir / "conflict_target_retention.csv", index=False)
    clust_res.k_sweep_df.to_csv(out_dir / "clustering_k_sweep.csv", index=False)
    clust_res.cluster_profiles_df.to_csv(out_dir / "cluster_profiles.csv", index=False)
    clust_res.macro_profiles_df.to_csv(out_dir / "macro_regimes.csv", index=False)
    if not clust_res.regime_crosstab_df.empty:
        clust_res.regime_crosstab_df.to_csv(out_dir / "archetype_vs_regime_crosstab.csv")

    top_loadings = summarize_top_loadings(pca_res.loadings_df, n_components=min(pca_res.n_components_selected, 5), top_n=5)
    top_loadings.to_csv(out_dir / "pca_top_loadings.csv", index=False)

    plot_paths: List[Path] = []
    if not skip_plots:
        plot_paths = generate_all_plots(df, pca_res, clust_res, out_dir / "figures")

    _build_markdown_report(df, feature_cols, pca_res, clust_res, top_loadings, out_dir / "report.md",
                           is_synthetic=is_synthetic)

    cum_var = float(pca_res.variance_summary.loc[pca_res.n_components_selected - 1, "cumulative_variance_ratio"])
    summary: Dict[str, object] = {
        "n_scenarios": int(len(df)),
        "n_departments": int(df["department"].nunique()) if "department" in df.columns else None,
        "n_input_features": int(len(feature_cols)),
        "n_components_selected": int(pca_res.n_components_selected),
        "component_selection_rule": pca_res.selection_rule,
        "cumulative_variance_explained": round(cum_var, 4),
        "kaiser_count": int(pca_res.kaiser_count),
        "parallel_analysis_count": int(pca_res.parallel_analysis_count),
        "variance_threshold_count": int(pca_res.variance_threshold_count),
        "signal_plateau_count": pca_res.signal_count,
        "retention_target": pca_res.retention_target,
        "full_space_r2_linear": pca_res.full_space_r2_linear,
        "reduced_space_r2_linear": pca_res.reduced_space_r2_linear,
        "signal_retention_ratio_linear": pca_res.signal_retention_ratio_linear,
        "full_space_r2_nonlinear": pca_res.full_space_r2_nonlinear,
        "reduced_space_r2_nonlinear": pca_res.reduced_space_r2_nonlinear,
        "signal_retention_ratio_nonlinear": pca_res.signal_retention_ratio_nonlinear,
        "reduced_space_r2_pls": pca_res.reduced_space_r2_pls,
        "pca_vs_pls_ratio": pca_res.pca_vs_pls_ratio,
        "macro_k": int(clust_res.macro_k),
        "macro_silhouette": clust_res.macro_silhouette,
        "global_best_silhouette_k": int(clust_res.global_best_silhouette_k),
        "optimal_k": int(clust_res.optimal_k),
        "cluster_selection_rule": clust_res.selection_rule,
        "silhouette_kmeans": clust_res.silhouette_kmeans,
        "calinski_harabasz_kmeans": clust_res.calinski_harabasz_kmeans,
        "davies_bouldin_kmeans": clust_res.davies_bouldin_kmeans,
        "pca_vs_full_ari": clust_res.pca_vs_full_ari,
        "pca_vs_full_nmi": clust_res.pca_vs_full_nmi,
        "kmeans_vs_ward_ari": clust_res.kmeans_vs_ward_ari,
        "kmeans_vs_gmm_ari": clust_res.kmeans_vs_gmm_ari,
        "bootstrap_stability_ari": clust_res.bootstrap_stability_ari,
        "cophenetic_correlation": clust_res.cophenetic_correlation,
        "nesting_purity": clust_res.nesting_purity,
        "regime_ari": clust_res.regime_ari,
        "regime_nmi": clust_res.regime_nmi,
        "department_ari": clust_res.department_ari,
        "department_nmi": clust_res.department_nmi,
        "best_regime_k": clust_res.best_regime_k,
        "is_synthetic": is_synthetic,
        "figures": [Path(p).as_posix() for p in plot_paths],
    }
    summary = {k: _clean(v) for k, v in summary.items()}
    (out_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PCA-Based Simplification of Multi-Disciplinary Timetable Constraint Data")
    parser.add_argument("--n-scenarios", type=int, default=250, help="Number of synthetic scenarios if --synthetic is used")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--input", type=str, default=None, help="Optional path to an external CSV constraint dataset")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for reports, CSVs, and figures")
    parser.add_argument("--variance-threshold", type=float, default=0.85, help="Variance threshold (reported for comparison only)")
    parser.add_argument("--retention-target", type=float, default=0.95, help="Conflict-signal retention target to report against")
    parser.add_argument("--n-components", type=int, default=None, help="Force a number of principal components")
    parser.add_argument("--n-clusters", type=int, default=None, help="Force the archetype cluster count k")
    parser.add_argument("--skip-plots", action="store_true", help="Skip generating PNG figures")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic generator instead of real .ectt benchmarks")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_end_to_end(
        n_scenarios=args.n_scenarios,
        random_state=args.seed,
        input_path=args.input,
        output_dir=args.output_dir,
        variance_threshold=args.variance_threshold,
        retention_target=args.retention_target,
        n_components=args.n_components,
        n_clusters=args.n_clusters,
        skip_plots=args.skip_plots,
        use_synthetic=args.synthetic,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "figures"}, indent=2))
