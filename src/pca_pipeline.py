"""PCA dimensionality reduction and scheduling-conflict signal validation.

Component selection combines two criteria:

* **Horn's parallel analysis** - keep components whose eigenvalue beats the
  95th percentile of eigenvalues from random data (structure, not noise).
* **Conflict-signal one-standard-error rule** - the smallest k whose
  cross-validated conflict-prediction R² is within one standard error of the
  best R² over all candidate k (Hastie, Tibshirani & Friedman, ESL §7.10).
  This finds where the conflict-signal curve plateaus without depending on a
  hard cut-off that noise can flip.

The selected k is the larger of the two, so the reduced space keeps both the
structural signal clustering needs and the conflict signal Objective 2 targets.
Retention against the full feature space is then reported and checked against
``retention_target`` (default 95%).

All cross-validated scores fit imputation, scaling, and PCA *inside* each
training fold (scikit-learn ``Pipeline``), so no test-fold information leaks
into the reduction step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_generator import (
    CONFLICT_TARGETS,
    COURSE_FEATURES,
    FACULTY_FEATURES,
    ROOM_FEATURES,
)


def get_feature_domain(feature_name: str) -> str:
    """Map a constraint feature name to its domain."""
    if feature_name in COURSE_FEATURES:
        return "Course"
    if feature_name in FACULTY_FEATURES:
        return "Faculty"
    if feature_name in ROOM_FEATURES:
        return "Room"
    return "Other"


@dataclass
class PCAResult:
    """Container for fitted PCA artifacts, selection metrics, and signal tests."""

    feature_names: List[str]
    scaled_matrix: np.ndarray
    full_scores: np.ndarray
    reduced_scores: np.ndarray
    n_components_selected: int
    selection_rule: str
    variance_summary: pd.DataFrame
    loadings_df: pd.DataFrame
    signal_preservation_df: pd.DataFrame
    pc_conflict_df: pd.DataFrame
    target_retention_df: pd.DataFrame
    kaiser_count: int
    parallel_analysis_count: int
    variance_threshold_count: int
    signal_count: Optional[int]
    retention_target: float
    full_space_r2_linear: float
    reduced_space_r2_linear: float
    full_space_r2_nonlinear: float
    reduced_space_r2_nonlinear: float
    reduced_space_r2_pls: float
    signal_retention_ratio_linear: float
    signal_retention_ratio_nonlinear: float
    pca_vs_pls_ratio: float


def _horn_parallel_analysis(
    n_samples: int,
    n_features: int,
    n_iter: int = 80,
    percentile: float = 95.0,
    random_state: int = 42,
) -> np.ndarray:
    """Compute random-matrix eigenvalue thresholds for Horn's parallel analysis."""
    rng = np.random.default_rng(random_state)
    random_eigs = np.zeros((n_iter, n_features), dtype=float)
    for i in range(n_iter):
        z = rng.standard_normal((n_samples, n_features))
        corr = np.corrcoef(z, rowvar=False)
        random_eigs[i] = np.linalg.eigvalsh(corr)[::-1]
    return np.percentile(random_eigs, percentile, axis=0)


def _base_steps() -> List[tuple]:
    return [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]


def _r2(y: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _evaluate_conflict_prediction(
    X_raw: np.ndarray,
    y: np.ndarray,
    n_components: Optional[int],
    random_state: int = 42,
    include_nonlinear: bool = True,
) -> Dict[str, float]:
    """Leakage-free 5-fold CV conflict prediction from raw features.

    ``n_components=None`` evaluates the full (unreduced) feature space. Otherwise
    PCA with ``n_components`` is fit inside each training fold. A PLS model with
    the same number of components is included as a supervised benchmark.
    """
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    reducer = (
        [("pca", PCA(n_components=n_components, random_state=random_state))]
        if n_components is not None
        else []
    )

    ridge = Pipeline(_base_steps() + reducer + [("model", Ridge(alpha=1.0))])
    y_lin = cross_val_predict(ridge, X_raw, y, cv=cv)
    fold_r2 = cross_val_score(ridge, X_raw, y, cv=cv, scoring="r2")
    out: Dict[str, float] = {
        "r2_linear": _r2(y, y_lin),
        "r2_linear_fold_mean": float(np.mean(fold_r2)),
        "r2_linear_fold_se": float(np.std(fold_r2, ddof=1) / np.sqrt(len(fold_r2))),
        "rmse_linear": float(np.sqrt(np.mean((y - y_lin) ** 2))),
        "spearman_linear": float(spearmanr(y, y_lin).statistic),
    }

    pls_k = n_components if n_components is not None else X_raw.shape[1]
    pls = Pipeline(_base_steps() + [("model", PLSRegression(n_components=pls_k, scale=False))])
    y_pls = np.ravel(cross_val_predict(pls, X_raw, y, cv=cv))
    out["r2_pls"] = _r2(y, y_pls)

    if include_nonlinear:
        rf = Pipeline(
            _base_steps()
            + reducer
            + [
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=60,
                        max_depth=8,
                        min_samples_leaf=4,
                        random_state=random_state,
                        n_jobs=1,
                    ),
                )
            ]
        )
        out["r2_nonlinear"] = _r2(y, cross_val_predict(rf, X_raw, y, cv=cv))
    return out


def run_pca_pipeline(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "scheduling_conflict_index",
    variance_threshold: float = 0.85,
    retention_target: float = 0.95,
    n_components_override: Optional[int] = None,
    random_state: int = 42,
) -> PCAResult:
    """Standardize constraint features, apply PCA, and verify conflict-signal retention."""
    X_raw = df[feature_cols].to_numpy(dtype=float)
    X_scaled = Pipeline(_base_steps()).fit_transform(X_raw)
    n_samples, n_features = X_scaled.shape
    max_k = min(n_features, 12)

    pca_full = PCA(n_components=None, random_state=random_state)
    full_scores = pca_full.fit_transform(X_scaled)

    # Eigenvalues of the correlation matrix (StandardScaler uses ddof=0; rescale to ddof=1)
    eigenvalues = pca_full.explained_variance_ * (n_samples / max(n_samples - 1, 1))
    pa_thresholds = _horn_parallel_analysis(n_samples, n_features, random_state=random_state)

    explained_ratio = pca_full.explained_variance_ratio_
    cumulative_ratio = np.cumsum(explained_ratio)

    kaiser_count = int(np.sum(eigenvalues > 1.0))
    # Parallel analysis keeps the leading run of components that beat the random threshold
    passes_pa = eigenvalues > pa_thresholds
    pa_count = int(np.argmin(passes_pa)) if not passes_pa.all() else n_features
    var_count = int(np.searchsorted(cumulative_ratio, variance_threshold) + 1)

    variance_summary = pd.DataFrame(
        {
            "component": [f"PC{i + 1}" for i in range(n_features)],
            "component_index": np.arange(1, n_features + 1),
            "eigenvalue": np.round(eigenvalues, 4),
            "parallel_analysis_p95": np.round(pa_thresholds, 4),
            "explained_variance_ratio": np.round(explained_ratio, 6),
            "cumulative_variance_ratio": np.round(cumulative_ratio, 6),
            "passes_kaiser": eigenvalues > 1.0,
            "passes_parallel_analysis": passes_pa,
        }
    )

    # Loadings: correlation-scaled eigenvectors = components_.T * sqrt(eigenvalue)
    loadings_matrix = pca_full.components_.T * np.sqrt(np.maximum(pca_full.explained_variance_, 0.0))
    pc_cols = [f"PC{i + 1}" for i in range(n_features)]
    loadings_df = pd.DataFrame(loadings_matrix, columns=pc_cols)
    loadings_df.insert(0, "domain", [get_feature_domain(f) for f in feature_cols])
    loadings_df.insert(0, "feature", feature_cols)

    has_target = target_col in df.columns
    signal_df = pd.DataFrame()
    pc_conflict_df = pd.DataFrame()
    target_retention_df = pd.DataFrame()
    signal_count: Optional[int] = None
    nan = float("nan")
    full_r2_lin = full_r2_rf = red_r2_lin = red_r2_rf = red_r2_pls = nan
    ret_lin = ret_rf = pca_vs_pls = nan

    if has_target:
        y = df[target_col].to_numpy(dtype=float)
        full = _evaluate_conflict_prediction(X_raw, y, None, random_state)
        full_r2_lin, full_r2_rf = full["r2_linear"], full["r2_nonlinear"]

        rows: List[Dict[str, float]] = []
        for k in sorted(set(range(1, max_k + 1)) | {min(15, n_features), n_features}):
            res = _evaluate_conflict_prediction(X_raw, y, k if k < n_features else None, random_state)
            rows.append(
                {
                    "n_components": k,
                    "cumulative_variance_ratio": round(float(cumulative_ratio[k - 1]), 4),
                    "cv_r2_linear": round(res["r2_linear"], 4),
                    "fold_r2_mean": round(res["r2_linear_fold_mean"], 4),
                    "fold_r2_se": round(res["r2_linear_fold_se"], 4),
                    "cv_rmse_linear": round(res["rmse_linear"], 4),
                    "cv_spearman_linear": round(res["spearman_linear"], 4),
                    "cv_r2_nonlinear": round(res["r2_nonlinear"], 4),
                    "cv_r2_pls": round(res["r2_pls"], 4),
                    "signal_retention_linear": round(res["r2_linear"] / max(full_r2_lin, 1e-6), 4),
                    "signal_retention_nonlinear": round(res["r2_nonlinear"] / max(full_r2_rf, 1e-6), 4),
                }
            )
        signal_df = pd.DataFrame(rows)

        # One-standard-error rule over the compact range k <= max_k: find where the
        # conflict-signal curve plateaus. Retention vs. the full space is reported separately.
        compact = signal_df[signal_df["n_components"] <= max_k]
        best_row = compact.loc[compact["fold_r2_mean"].idxmax()]
        one_se_floor = float(best_row["fold_r2_mean"] - best_row["fold_r2_se"])
        signal_df["within_one_se"] = (signal_df["n_components"] <= max_k) & (
            signal_df["fold_r2_mean"] >= one_se_floor
        )
        signal_count = int(signal_df.loc[signal_df["within_one_se"], "n_components"].min())

        # How much of the conflict signal each individual component carries
        pc_rows = []
        for i in range(max_k):
            r = float(np.corrcoef(full_scores[:, i], y)[0, 1])
            pc_rows.append(
                {
                    "component": f"PC{i + 1}",
                    "component_index": i + 1,
                    "explained_variance_ratio": round(float(explained_ratio[i]), 4),
                    "conflict_corr": round(r, 4),
                    "conflict_r2": round(r * r, 4),
                }
            )
        pc_conflict_df = pd.DataFrame(pc_rows)

    # ---- Component selection ----
    if n_components_override is not None:
        n_selected = int(np.clip(n_components_override, 2, n_features))
        selection_rule = "manual override"
    elif signal_count is not None:
        n_selected = int(np.clip(max(pa_count, signal_count), 2, max_k))
        selection_rule = (
            f"max(parallel analysis = {pa_count}, "
            f"conflict-signal plateau by one-standard-error rule = {signal_count})"
        )
    else:
        n_selected = int(np.clip(max(pa_count, 2), 2, max_k))
        selection_rule = f"parallel analysis = {pa_count} (no conflict target available)"

    if has_target:
        sel_row = signal_df.loc[signal_df["n_components"] == n_selected].iloc[0]
        red_r2_lin = float(sel_row["cv_r2_linear"])
        red_r2_rf = float(sel_row["cv_r2_nonlinear"])
        red_r2_pls = float(sel_row["cv_r2_pls"])
        ret_lin = float(sel_row["signal_retention_linear"])
        ret_rf = float(sel_row["signal_retention_nonlinear"])
        pca_vs_pls = red_r2_lin / max(red_r2_pls, 1e-6)
        pc_conflict_df["selected"] = pc_conflict_df["component_index"] <= n_selected

        # Retention for every conflict outcome, not only the composite index
        tr_rows = []
        for tgt in [t for t in CONFLICT_TARGETS if t in df.columns]:
            yt = df[tgt].to_numpy(dtype=float)
            f = _evaluate_conflict_prediction(X_raw, yt, None, random_state, include_nonlinear=False)
            r = _evaluate_conflict_prediction(X_raw, yt, n_selected, random_state, include_nonlinear=False)
            tr_rows.append(
                {
                    "target": tgt,
                    "full_r2_linear": round(f["r2_linear"], 4),
                    "pca_r2_linear": round(r["r2_linear"], 4),
                    "pls_r2": round(r["r2_pls"], 4),
                    "retention_linear": round(r["r2_linear"] / max(f["r2_linear"], 1e-6), 4),
                }
            )
        target_retention_df = pd.DataFrame(tr_rows)

    return PCAResult(
        feature_names=feature_cols,
        scaled_matrix=X_scaled,
        full_scores=full_scores,
        reduced_scores=full_scores[:, :n_selected],
        n_components_selected=n_selected,
        selection_rule=selection_rule,
        variance_summary=variance_summary,
        loadings_df=loadings_df,
        signal_preservation_df=signal_df,
        pc_conflict_df=pc_conflict_df,
        target_retention_df=target_retention_df,
        kaiser_count=kaiser_count,
        parallel_analysis_count=pa_count,
        variance_threshold_count=var_count,
        signal_count=signal_count,
        retention_target=retention_target,
        full_space_r2_linear=round(full_r2_lin, 4),
        reduced_space_r2_linear=round(red_r2_lin, 4),
        full_space_r2_nonlinear=round(full_r2_rf, 4),
        reduced_space_r2_nonlinear=round(red_r2_rf, 4),
        reduced_space_r2_pls=round(red_r2_pls, 4),
        signal_retention_ratio_linear=round(ret_lin, 4),
        signal_retention_ratio_nonlinear=round(ret_rf, 4),
        pca_vs_pls_ratio=round(pca_vs_pls, 4),
    )


def summarize_top_loadings(
    loadings_df: pd.DataFrame,
    n_components: int,
    top_n: int = 5,
) -> pd.DataFrame:
    """Return the strongest-loading features (by absolute value) for each selected PC."""
    rows: List[Dict[str, object]] = []
    for idx in range(1, n_components + 1):
        pc = f"PC{idx}"
        ordered = loadings_df.reindex(loadings_df[pc].abs().sort_values(ascending=False).index).head(top_n)
        for rank, (_, r) in enumerate(ordered.iterrows(), start=1):
            rows.append(
                {
                    "component": pc,
                    "rank": rank,
                    "feature": r["feature"],
                    "domain": r["domain"],
                    "loading": round(float(r[pc]), 4),
                }
            )
    return pd.DataFrame(rows)
