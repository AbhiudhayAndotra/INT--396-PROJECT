"""Unit and integration tests for the PCA timetable constraint pipeline."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from main import run_end_to_end
from src.clustering import run_clustering_pipeline
from src.data_generator import (
    ALL_CONSTRAINT_FEATURES,
    CONFLICT_TARGETS,
    generate_timetable_constraints,
)
from src.pca_pipeline import run_pca_pipeline

warnings.filterwarnings("ignore")


class TestTimetablePCAPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = generate_timetable_constraints(n_scenarios=220, random_state=42)
        cls.pca = run_pca_pipeline(cls.df, ALL_CONSTRAINT_FEATURES)
        cls.clust = run_clustering_pipeline(
            df=cls.df,
            pca_scores=cls.pca.reduced_scores,
            scaled_full_matrix=cls.pca.scaled_matrix,
            feature_cols=ALL_CONSTRAINT_FEATURES,
        )

    # ---- Objective 1: compilation ----
    def test_dataset_schema_and_determinism(self) -> None:
        df1 = generate_timetable_constraints(n_scenarios=120, random_state=7)
        df2 = generate_timetable_constraints(n_scenarios=120, random_state=7)
        self.assertEqual(len(df1), 120)
        self.assertTrue(df1.equals(df2))
        self.assertFalse(df1[ALL_CONSTRAINT_FEATURES + CONFLICT_TARGETS].isna().any().any())
        self.assertEqual(len(ALL_CONSTRAINT_FEATURES), 30)
        self.assertGreaterEqual(df1["department"].nunique(), 8)
        # Conflict outcomes are held out from the PCA input
        self.assertTrue(set(CONFLICT_TARGETS).isdisjoint(ALL_CONSTRAINT_FEATURES))

    # ---- Objective 2: reduction & signal preservation ----
    def test_component_selection_uses_parallel_analysis_and_signal(self) -> None:
        p = self.pca
        self.assertLess(p.n_components_selected, len(ALL_CONSTRAINT_FEATURES))
        self.assertGreaterEqual(p.n_components_selected, p.parallel_analysis_count)
        self.assertIsNotNone(p.signal_count)
        self.assertGreaterEqual(p.n_components_selected, p.signal_count)
        # Signal-guided selection is more compact than the 85% variance rule here
        self.assertLessEqual(p.n_components_selected, p.variance_threshold_count)

    def test_pca_scores_are_orthogonal(self) -> None:
        corr = np.corrcoef(self.pca.reduced_scores, rowvar=False)
        off_diag = corr - np.eye(self.pca.n_components_selected)
        self.assertLess(np.max(np.abs(off_diag)), 1e-10)

    def test_conflict_signal_is_preserved(self) -> None:
        p = self.pca
        self.assertGreater(p.signal_retention_ratio_linear, 0.90)
        self.assertGreater(p.signal_retention_ratio_nonlinear, 0.90)
        self.assertGreater(p.pca_vs_pls_ratio, 0.90)  # close to the supervised benchmark
        self.assertEqual(len(p.target_retention_df), len(CONFLICT_TARGETS))
        self.assertTrue((p.target_retention_df["retention_linear"] > 0.85).all())

    def test_dropped_components_carry_little_conflict_signal(self) -> None:
        pc = self.pca.pc_conflict_df
        kept = pc[pc["selected"]]["conflict_r2"].sum()
        dropped = pc[~pc["selected"]]["conflict_r2"].sum()
        self.assertGreater(kept, 5 * dropped)

    def test_cv_is_leakage_free(self) -> None:
        # Shuffled targets must give ~zero CV R²: if PCA/scaling leaked test data, this can drift positive
        rng = np.random.default_rng(0)
        df = self.df.copy()
        df["scheduling_conflict_index"] = rng.permutation(df["scheduling_conflict_index"].to_numpy())
        p = run_pca_pipeline(df, ALL_CONSTRAINT_FEATURES, n_components_override=4)
        self.assertLess(p.reduced_space_r2_linear, 0.1)

    # ---- Objective 3: clustering ----
    def test_two_level_clustering(self) -> None:
        c = self.clust
        self.assertEqual(c.macro_k, 2)
        self.assertGreaterEqual(c.optimal_k, 3)
        self.assertEqual(len(c.labels), len(self.df))
        self.assertGreater(c.nesting_purity, 0.85)
        self.assertGreaterEqual(c.bootstrap_stability_ari, 0.80)
        self.assertEqual(len(c.cluster_profiles_df), c.optimal_k)
        self.assertEqual(int(c.cluster_profiles_df["scenario_count"].sum()), len(self.df))
        self.assertEqual(c.cluster_profiles_df["archetype"].nunique(), c.optimal_k)

    def test_clusters_recover_scenario_structure(self) -> None:
        c = self.clust
        self.assertGreater(c.pca_vs_full_nmi, 0.70)
        self.assertGreater(c.regime_ari, 0.35)
        self.assertGreater(c.regime_ari, c.department_ari)

    def test_ground_truth_is_not_used_for_selection(self) -> None:
        df = self.df.drop(columns=["reference_regime"])
        c = run_clustering_pipeline(df, self.pca.reduced_scores, self.pca.scaled_matrix, ALL_CONSTRAINT_FEATURES)
        self.assertEqual(c.optimal_k, self.clust.optimal_k)
        self.assertTrue(math.isnan(c.regime_ari))

    # ---- End to end ----
    def test_end_to_end_cli_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            summary = run_end_to_end(
                n_scenarios=150,
                random_state=123,
                output_dir=tmp / "outputs",
                data_out_path=tmp / "data" / "constraints.csv",
            )
            for name in ["pca_reduced_scenarios.csv", "cluster_profiles.csv", "macro_regimes.csv",
                         "pc_conflict_correlation.csv", "conflict_target_retention.csv", "report.md",
                         "pipeline_summary.json", "archetype_vs_regime_crosstab.csv"]:
                self.assertTrue((tmp / "outputs" / name).exists(), name)
            self.assertTrue((tmp / "data" / "constraints.csv").exists())
            self.assertEqual(len(summary["figures"]), 7)
            for fig_path in summary["figures"]:
                self.assertTrue(Path(fig_path).exists())
            # Summary must be strict JSON (no NaN) so the dashboard can parse it
            json.loads((tmp / "outputs" / "pipeline_summary.json").read_text(encoding="utf-8"),
                       parse_constant=lambda c: self.fail(f"non-JSON constant {c}"))

    def test_real_ectt_dataset_pipeline(self) -> None:
        real_csv = Path("data/timetable_constraints.csv")
        if not real_csv.exists():
            self.skipTest("Real extracted CSV not present")
        import pandas as pd
        df_real = pd.read_csv(real_csv)
        self.assertGreaterEqual(len(df_real), 400)
        self.assertTrue(df_real["scenario_id"].astype(str).str.startswith("REAL-").all())
        self.assertFalse(df_real[ALL_CONSTRAINT_FEATURES + CONFLICT_TARGETS].isna().any().any())
        p = run_pca_pipeline(df_real, ALL_CONSTRAINT_FEATURES)
        self.assertLess(p.n_components_selected, len(ALL_CONSTRAINT_FEATURES))
        self.assertGreater(p.signal_retention_ratio_linear, 0.85)
        c = run_clustering_pipeline(df_real, p.reduced_scores, p.scaled_matrix, ALL_CONSTRAINT_FEATURES)
        self.assertGreaterEqual(c.optimal_k, 3)
        self.assertGreaterEqual(c.bootstrap_stability_ari, 0.80)


if __name__ == "__main__":
    unittest.main()
