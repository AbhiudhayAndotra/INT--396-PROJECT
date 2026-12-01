"""Local HTTP dashboard server with step-by-step PCA, clustering, and simulation APIs."""

from __future__ import annotations

import argparse
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from main import _build_markdown_report, run_end_to_end
from src.clustering import run_clustering_pipeline
from src.data_generator import (
    ALL_CONSTRAINT_FEATURES,
    COURSE_FEATURES,
    FACULTY_FEATURES,
    ROOM_FEATURES,
    load_or_generate_dataset,
)
from src.pca_pipeline import run_pca_pipeline, summarize_top_loadings
from src.visualization import generate_all_plots


ROOT_DIR = Path(__file__).resolve().parent
DATA_CSV = ROOT_DIR / "data" / "timetable_constraints.csv"
OUT_DIR = ROOT_DIR / "outputs"
REDUCED_CSV = OUT_DIR / "pca_reduced_scenarios.csv"
PROFILES_CSV = OUT_DIR / "cluster_profiles.csv"
SUMMARY_JSON = OUT_DIR / "pipeline_summary.json"


def _json_safe(v: Any) -> Any:
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        fv = float(v)
        return None if (math.isnan(fv) or math.isinf(fv)) else fv
    return v


def _clean_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: _json_safe(v) for k, v in d.items()}


def _step_compile(
    n_scenarios: int = 250,
    seed: int = 42,
    use_synthetic: bool = False,
) -> Dict[str, Any]:
    """Step 1: Compile multi-disciplinary course, faculty, and room constraints."""
    df, feature_cols = load_or_generate_dataset(
        n_scenarios=n_scenarios,
        random_state=seed,
        save_generated_path=DATA_CSV,
        use_synthetic=use_synthetic,
    )
    dept_counts = (
        df["department"].value_counts().to_dict() if "department" in df.columns else {}
    )
    preview_cols = [
        c
        for c in [
            "scenario_id",
            "department",
            "term",
            "num_courses",
            "lab_session_ratio",
            "elective_overlap_density",
            "faculty_availability_scarcity",
            "room_utilization_pressure",
            "scheduling_conflict_index",
        ]
        if c in df.columns
    ]
    preview = [
        _clean_dict(row) for row in df[preview_cols].head(8).to_dict(orient="records")
    ]
    return {
        "status": "ok",
        "n_scenarios": int(len(df)),
        "n_departments": int(df["department"].nunique()) if "department" in df.columns else 0,
        "n_features": int(len(feature_cols)),
        "domains": {
            "Course": len(COURSE_FEATURES),
            "Faculty": len(FACULTY_FEATURES),
            "Room": len(ROOM_FEATURES),
        },
        "department_counts": dept_counts,
        "preview": preview,
    }


def _step_pca(
    n_components: int | None = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Step 2: Apply PCA and validate scheduling-conflict signal preservation."""
    if not DATA_CSV.exists():
        _step_compile(n_scenarios=250, seed=seed)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, feature_cols = load_or_generate_dataset(input_path=DATA_CSV)
    df = df.reset_index(drop=True)

    pca_res = run_pca_pipeline(
        df=df,
        feature_cols=feature_cols,
        n_components_override=n_components,
        random_state=seed,
    )

    pc_cols = [f"PC{i + 1}" for i in range(pca_res.n_components_selected)]
    meta_cols = [
        c
        for c in [
            "scenario_id",
            "department",
            "discipline_group",
            "term",
            "reference_regime",
            "scheduling_conflict_index",
        ]
        if c in df.columns
    ]
    # Export unclustered PCA projections (cluster = -1 until Step 3 runs)
    reduced = pd.concat(
        [df[meta_cols], pd.DataFrame(pca_res.reduced_scores, columns=pc_cols)], axis=1
    )
    reduced["cluster"] = -1
    reduced["ward_cluster"] = -1
    reduced["gmm_cluster"] = -1
    reduced["cluster_archetype"] = "Unclustered (Run Step 3)"
    reduced["macro_regime"] = -1
    reduced.to_csv(REDUCED_CSV, index=False)

    pca_res.variance_summary.to_csv(OUT_DIR / "pca_variance_summary.csv", index=False)
    pca_res.loadings_df.to_csv(OUT_DIR / "pca_loadings.csv", index=False)
    pca_res.signal_preservation_df.to_csv(OUT_DIR / "conflict_signal_preservation.csv", index=False)
    pca_res.pc_conflict_df.to_csv(OUT_DIR / "pc_conflict_correlation.csv", index=False)
    pca_res.target_retention_df.to_csv(OUT_DIR / "conflict_target_retention.csv", index=False)
    top_loadings = summarize_top_loadings(
        pca_res.loadings_df,
        n_components=min(pca_res.n_components_selected, 5),
        top_n=5,
    )
    top_loadings.to_csv(OUT_DIR / "pca_top_loadings.csv", index=False)

    cum_var = float(
        pca_res.variance_summary.loc[
            pca_res.n_components_selected - 1, "cumulative_variance_ratio"
        ]
    )
    partial_summary = _clean_dict(
        {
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
        }
    )
    return {
        "status": "ok",
        "summary": partial_summary,
        "scenarios": [_clean_dict(r) for r in reduced.to_dict(orient="records")],
        "signal": [_clean_dict(r) for r in pca_res.signal_preservation_df.to_dict(orient="records")],
        "pc_conflict": [_clean_dict(r) for r in pca_res.pc_conflict_df.to_dict(orient="records")],
        "target_retention": [_clean_dict(r) for r in pca_res.target_retention_df.to_dict(orient="records")],
        "top_loadings": [_clean_dict(r) for r in top_loadings.to_dict(orient="records")],
    }


def _step_cluster(
    n_components: int | None = None,
    n_clusters: int | None = None,
    seed: int = 42,
    skip_plots: bool = False,
) -> Dict[str, Any]:
    """Step 3: Cluster reduced PCA representations and generate reports/figures."""
    if not DATA_CSV.exists():
        _step_compile(n_scenarios=250, seed=seed)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, feature_cols = load_or_generate_dataset(input_path=DATA_CSV)
    df = df.reset_index(drop=True)

    # Reuse selected component count from Step 2 if override not explicitly supplied
    if n_components is None and REDUCED_CSV.exists():
        existing_red = pd.read_csv(REDUCED_CSV)
        pc_existing = [c for c in existing_red.columns if c.startswith("PC")]
        if len(pc_existing) >= 2 and len(existing_red) == len(df):
            n_components = len(pc_existing)

    pca_res = run_pca_pipeline(
        df=df,
        feature_cols=feature_cols,
        n_components_override=n_components,
        random_state=seed,
    )
    clust_res = run_clustering_pipeline(
        df=df,
        pca_scores=pca_res.reduced_scores,
        scaled_full_matrix=pca_res.scaled_matrix,
        feature_cols=feature_cols,
        n_clusters_override=n_clusters,
        random_state=seed,
    )

    pc_cols = [f"PC{i + 1}" for i in range(pca_res.n_components_selected)]
    meta_cols = [
        c
        for c in [
            "scenario_id",
            "department",
            "discipline_group",
            "term",
            "reference_regime",
            "scheduling_conflict_index",
        ]
        if c in df.columns
    ]
    reduced = pd.concat(
        [df[meta_cols], pd.DataFrame(pca_res.reduced_scores, columns=pc_cols)], axis=1
    )
    reduced["cluster"] = clust_res.labels
    reduced["ward_cluster"] = clust_res.ward_labels
    reduced["gmm_cluster"] = clust_res.gmm_labels
    reduced["cluster_archetype"] = reduced["cluster"].map(
        dict(zip(clust_res.cluster_profiles_df["cluster"], clust_res.cluster_profiles_df["archetype"]))
    )
    reduced["macro_regime"] = clust_res.macro_labels
    reduced.to_csv(REDUCED_CSV, index=False)

    pca_res.variance_summary.to_csv(OUT_DIR / "pca_variance_summary.csv", index=False)
    pca_res.loadings_df.to_csv(OUT_DIR / "pca_loadings.csv", index=False)
    pca_res.signal_preservation_df.to_csv(OUT_DIR / "conflict_signal_preservation.csv", index=False)
    pca_res.pc_conflict_df.to_csv(OUT_DIR / "pc_conflict_correlation.csv", index=False)
    pca_res.target_retention_df.to_csv(OUT_DIR / "conflict_target_retention.csv", index=False)
    clust_res.k_sweep_df.to_csv(OUT_DIR / "clustering_k_sweep.csv", index=False)
    clust_res.cluster_profiles_df.to_csv(PROFILES_CSV, index=False)
    clust_res.macro_profiles_df.to_csv(OUT_DIR / "macro_regimes.csv", index=False)
    if not clust_res.regime_crosstab_df.empty:
        clust_res.regime_crosstab_df.to_csv(OUT_DIR / "archetype_vs_regime_crosstab.csv")

    top_loadings = summarize_top_loadings(
        pca_res.loadings_df,
        n_components=min(pca_res.n_components_selected, 5),
        top_n=5,
    )
    top_loadings.to_csv(OUT_DIR / "pca_top_loadings.csv", index=False)

    plot_paths = []
    if not skip_plots:
        plot_paths = generate_all_plots(df, pca_res, clust_res, OUT_DIR / "figures")

    is_real = "scenario_id" in df.columns and df["scenario_id"].astype(str).str.startswith("REAL-").all()
    _build_markdown_report(
        df=df,
        feature_cols=feature_cols,
        pca_res=pca_res,
        clust_res=clust_res,
        top_loadings=top_loadings,
        report_path=OUT_DIR / "report.md",
        is_synthetic=not bool(is_real),
    )

    cum_var = float(
        pca_res.variance_summary.loc[
            pca_res.n_components_selected - 1, "cumulative_variance_ratio"
        ]
    )
    summary = _clean_dict(
        {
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
            "is_synthetic": not bool(is_real),
            "figures": [p.relative_to(ROOT_DIR).as_posix() for p in plot_paths],
        }
    )
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"status": "ok", "summary": summary}


def _build_simulator_context() -> Dict[str, Any]:
    """Fit scaler, PCA, Ridge conflict predictor, and centroids on current data."""
    if not DATA_CSV.exists() or not SUMMARY_JSON.exists() or not PROFILES_CSV.exists():
        run_end_to_end(output_dir=OUT_DIR, data_out_path=DATA_CSV)

    df = pd.read_csv(DATA_CSV)
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    profiles = pd.read_csv(PROFILES_CSV)
    reduced = pd.read_csv(REDUCED_CSV)

    feature_cols = [c for c in ALL_CONSTRAINT_FEATURES if c in df.columns]
    X_raw = df[feature_cols].to_numpy(dtype=float)

    n_comp = int(summary["n_components_selected"])
    prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X_scaled = prep.fit_transform(X_raw)
    pca = PCA(n_components=n_comp, random_state=42)
    scores = pca.fit_transform(X_scaled)

    labels = reduced["cluster"].to_numpy(dtype=int)
    unique_clusters = sorted(c for c in np.unique(labels).tolist() if c >= 0)
    centroids = (
        np.vstack([scores[labels == c].mean(axis=0) for c in unique_clusters])
        if unique_clusters
        else np.zeros((1, n_comp))
    )

    ridge = None
    if "scheduling_conflict_index" in df.columns:
        y = df["scheduling_conflict_index"].to_numpy(dtype=float)
        ridge = Ridge(alpha=1.0).fit(scores, y)

    means = {col: round(float(df[col].mean()), 4) for col in feature_cols}
    mins = {col: round(float(df[col].min()), 4) for col in feature_cols}
    maxs = {col: round(float(df[col].max()), 4) for col in feature_cols}

    return {
        "feature_cols": feature_cols,
        "prep": prep,
        "pca": pca,
        "ridge": ridge,
        "unique_clusters": unique_clusters,
        "centroids": centroids,
        "profiles": profiles.set_index("cluster").to_dict(orient="index"),
        "means": means,
        "mins": mins,
        "maxs": maxs,
    }


def _simulate_scenario(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Project custom constraint values into PCA space and classify archetype."""
    ctx = _build_simulator_context()
    feature_cols = ctx["feature_cols"]
    overrides = payload.get("features", payload)

    row = [float(overrides.get(col, ctx["means"][col])) for col in feature_cols]
    X_row = np.array([row], dtype=float)
    X_scaled = ctx["prep"].transform(X_row)
    pcs = ctx["pca"].transform(X_scaled)[0]

    dists = np.linalg.norm(ctx["centroids"] - pcs, axis=1)
    best_idx = int(np.argmin(dists))
    cluster_id = int(ctx["unique_clusters"][best_idx]) if ctx["unique_clusters"] else 0
    prof = ctx["profiles"].get(cluster_id, {})

    conflict_pred = None
    if ctx["ridge"] is not None:
        conflict_pred = float(np.clip(ctx["ridge"].predict([pcs])[0], 0.0, 1.0))

    if conflict_pred is None:
        risk_tier = "Unknown"
    elif conflict_pred < 0.55:
        risk_tier = "Low"
    elif conflict_pred < 0.68:
        risk_tier = "Moderate"
    elif conflict_pred < 0.76:
        risk_tier = "High"
    else:
        risk_tier = "Critical"

    return {
        "cluster": cluster_id,
        "archetype": prof.get("archetype", f"Cluster {cluster_id}"),
        "macro_regime": int(prof["macro_regime"]) if "macro_regime" in prof else None,
        "recommended_strategy": prof.get("recommended_strategy", ""),
        "top_departments": prof.get("top_departments", ""),
        "predicted_conflict_index": round(conflict_pred, 4) if conflict_pred is not None else None,
        "risk_tier": risk_tier,
        "pc_coordinates": {f"PC{i + 1}": round(float(v), 4) for i, v in enumerate(pcs)},
    }


class DashboardHandler(SimpleHTTPRequestHandler):
    """Serve workspace files and interactive PCA/clustering API endpoints."""

    def _send_json(self, data: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def do_GET(self) -> None:
        if self.path == "/api/defaults":
            try:
                ctx = _build_simulator_context()
                self._send_json(
                    {
                        "feature_cols": ctx["feature_cols"],
                        "means": ctx["means"],
                        "mins": ctx["mins"],
                        "maxs": ctx["maxs"],
                    }
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if self.path in ("/", "/index.html"):
            self.path = "/web/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        try:
            payload = self._read_json_body()
        except json.JSONDecodeError as exc:
            self._send_json({"error": f"Invalid JSON payload: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if self.path == "/api/step/compile":
            try:
                n_scenarios = max(80, min(800, int(payload.get("n_scenarios", 250))))
                seed = int(payload.get("seed", 42))
                use_synthetic = payload.get("dataset_mode", "real") == "synthetic"
                self._send_json(_step_compile(n_scenarios=n_scenarios, seed=seed, use_synthetic=use_synthetic))
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if self.path == "/api/step/pca":
            try:
                raw_nc = payload.get("n_components")
                n_components = int(raw_nc) if raw_nc not in (None, "", "auto") else None
                seed = int(payload.get("seed", 42))
                self._send_json(_step_pca(n_components=n_components, seed=seed))
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if self.path == "/api/step/cluster":
            try:
                raw_nc = payload.get("n_components")
                n_components = int(raw_nc) if raw_nc not in (None, "", "auto") else None
                raw_nk = payload.get("n_clusters")
                n_clusters = int(raw_nk) if raw_nk not in (None, "", "auto") else None
                seed = int(payload.get("seed", 42))
                skip_plots = bool(payload.get("skip_plots", False))
                self._send_json(
                    _step_cluster(
                        n_components=n_components,
                        n_clusters=n_clusters,
                        seed=seed,
                        skip_plots=skip_plots,
                    )
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if self.path == "/api/simulate":
            try:
                self._send_json(_simulate_scenario(payload))
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if self.path == "/api/run":
            try:
                n_scenarios = max(80, min(800, int(payload.get("n_scenarios", 250))))
                seed = int(payload.get("seed", 42))
                raw_nc = payload.get("n_components")
                n_components = int(raw_nc) if raw_nc not in (None, "", "auto") else None
                raw_nk = payload.get("n_clusters")
                n_clusters = int(raw_nk) if raw_nk not in (None, "", "auto") else None
                skip_plots = bool(payload.get("skip_plots", False))
                use_synthetic = payload.get("dataset_mode", "real") == "synthetic"
                res = _step_compile(n_scenarios=n_scenarios, seed=seed, use_synthetic=use_synthetic)
                _ = res
                out = _step_cluster(
                    n_components=n_components,
                    n_clusters=n_clusters,
                    seed=seed,
                    skip_plots=skip_plots,
                )
                self._send_json(out)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": f"Unknown endpoint: {self.path}"}, HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: object) -> None:
        return


def serve(host: str = "127.0.0.1", port: int = 8501) -> None:
    handler = partial(DashboardHandler, directory=str(ROOT_DIR))
    server = ThreadingHTTPServer((host, port), handler)
    print(f"Serving Timetable PCA Dashboard at http://localhost:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve local interactive PCA dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    serve(host=args.host, port=args.port)
