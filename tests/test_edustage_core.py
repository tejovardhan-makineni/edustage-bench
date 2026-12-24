#!/usr/bin/env python3
"""Unit tests for EduStage-Bench statistical, optimal-transport, and causal-ML modules."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.download_microdata import (
    build_arg_parser,
    parse_countries_arg,
    raw_cache_path,
    resolve_piaac_candidate_urls,
    resolve_timss_stem_to_iso3,
)
from src.data.survey_stats import (
    build_timss_jrr_replicates,
    piaac_vemethod_factor,
    rubin_replicate_scalar,
    weighted_mean,
    weighted_mean_matrix,
    weighted_percentile_ranks,
)
from src.eval.validation_suite import cinelli_hazlett_sensitivity
from src.models.causal_forest_pareto import HonestCausalForest, compute_pareto_frontier_4d
from src.models.counterfactual_dml import (
    estimate_counterfactual_matrix,
    make_cluster_folds,
    resolve_pair_design_matrices,
)
from src.models.optimal_transport import batch_replicate_sinkhorn_expectations, log_sinkhorn, semi_relaxed_sinkhorn
from src.models.tabular_learners import select_shared_pair_columns


class TestEduStageCore(unittest.TestCase):
    def test_rubin_jrr_and_piaac_fay_factors(self) -> None:
        rng = np.random.default_rng(42)
        n = 400
        zones = np.repeat(np.arange(1, 21), n // 20)
        reps = np.tile(np.repeat(np.array([0, 1]), 10), 20)
        w0 = rng.uniform(0.5, 3.0, size=n)
        psu_effects = rng.normal(0.0, 0.8, size=(21, 2))
        cluster_shift = psu_effects[zones, reps]
        true_latent = rng.normal(0.0, 1.0, size=n) + cluster_shift
        pvs = np.column_stack([true_latent + rng.normal(0.0, 0.5, size=n) for _ in range(5)])

        w_rep, rfac = build_timss_jrr_replicates(w0, zones, reps)
        self.assertEqual(w_rep.shape[1], 40)
        rub = rubin_replicate_scalar(pvs, w0, w_rep, rfac, weighted_mean)

        pv_mean = pvs.mean(axis=1)
        naive_se = float(np.std(pv_mean, ddof=1) / np.sqrt(n))
        self.assertGreater(rub.se, naive_se * 1.25)

        # Verify exact PIAAC Cycle 2 Fay factor (VEFAYFAC = 0.3, R = 80 vs USA R = 44) and JK1/JK2
        self.assertAlmostEqual(piaac_vemethod_factor("FAY", n_reps=80, fay_k=0.3), 1.0 / (80.0 * 0.49), places=8)
        self.assertAlmostEqual(piaac_vemethod_factor("FAY", n_reps=44, fay_k=0.3), 1.0 / (44.0 * 0.49), places=8)
        self.assertAlmostEqual(piaac_vemethod_factor("JK1", n_reps=80), 79.0 / 80.0, places=8)
        self.assertAlmostEqual(piaac_vemethod_factor("JK2", n_reps=45), 1.0, places=8)

        # Verify NaN-safe weighted_mean_matrix
        y_nan = pvs.copy()
        y_nan[0, 0] = np.nan
        mm = weighted_mean_matrix(y_nan, w0[:, None])
        self.assertTrue(bool(np.all(np.isfinite(mm))))

    def test_log_and_semi_relaxed_sinkhorn_mass_conservation(self) -> None:
        rng = np.random.default_rng(7)
        a = rng.uniform(0.1, 2.0, size=30)
        b = rng.uniform(0.1, 2.0, size=25)
        a /= a.sum()
        b /= b.sum()
        xs = rng.normal(size=(30, 3))
        xt = rng.normal(size=(25, 3))
        C = ((xs[:, None, :] - xt[None, :, :]) ** 2).sum(axis=-1)
        for eps in (0.02, 0.05):
            res = log_sinkhorn(C, a, b, eps=eps)
            self.assertLess(res.marginal_err, 1e-10)
            self.assertAlmostEqual(float(res.coupling.sum()), 1.0, places=9)

        sr = semi_relaxed_sinkhorn(C, a, b, eps=0.05, tau_kl=0.50)
        self.assertLess(sr.marginal_err, 1e-10)
        self.assertAlmostEqual(float(sr.coupling.sum()), 1.0, places=9)

        # Verify batch replicate Sinkhorn has zero fixed-point drift at identical base weights for BOTH balanced & semi-relaxed
        yt = rng.normal(50.0, 10.0, size=(25, 4))
        for is_sr in (False, True):
            bo = batch_replicate_sinkhorn_expectations(
                C, a, b, a[:, None], b[:, None], yt, yt[:, :, None], {"all": np.ones(30, dtype=bool)}, semi_relaxed=is_sr
            )["all"]
            self.assertLess(float(np.max(np.abs(bo[1][:, 0] - bo[0]))), 1e-9)
            self.assertLess(float(np.max(np.abs(bo[2][:, 0] - bo[0]))), 1e-9)

    def test_doubly_robust_counterfactual_and_shared_column_positivity_guard(self) -> None:
        rng = np.random.default_rng(2027)
        n_a, n_b = 420, 420
        xa = rng.normal(-0.4, 1.0, size=(n_a, 4))
        xb = rng.normal(0.4, 1.0, size=(n_b, 4))
        # Simulate unadministered survey questionnaire on column 3 in Country A (100% NaN vs 3% NaN in B)
        xa[:, 3] = np.nan
        xb[rng.random(n_b) < 0.03, 3] = np.nan

        shared = select_shared_pair_columns(xa, xb, min_obs_rate=0.20)
        self.assertEqual(shared.tolist(), [0, 1, 2])

        wa = rng.uniform(0.8, 1.5, size=n_a)
        wb = rng.uniform(0.8, 1.5, size=n_b)
        ya_base = 0.6 * xa[:, 0] - 0.3 * xa[:, 1]
        yb_base = 0.80 + 0.6 * xb[:, 0] - 0.3 * xb[:, 1]

        Ya = np.column_stack([ya_base + rng.normal(0, 0.25, n_a) for _ in range(3)])
        Yb = np.column_stack([yb_base + rng.normal(0, 0.25, n_b) for _ in range(3)])
        sch_a = np.repeat(np.arange(21), n_a // 21)
        sch_b = np.repeat(np.arange(21, 42), n_b // 21)

        wrep_a = np.column_stack([wa * rng.choice([0.5, 1.5], size=n_a) for _ in range(20)])
        wrep_b = np.column_stack([wb * rng.choice([0.5, 1.5], size=n_b) for _ in range(20)])

        cdata = {
            "USA": {
                "X": xa,
                "Y_pvs": Ya,
                "w0": wa,
                "w_rep": wrep_a,
                "rep_factor": 1.0 / (20 * 0.25),
                "design_dof": 19.0,
                "school_ids": sch_a,
                "folds": make_cluster_folds(n_a, sch_a, n_folds=5),
            },
            "FIN": {
                "X": xb,
                "Y_pvs": Yb,
                "w0": wb,
                "w_rep": wrep_b,
                "rep_factor": 1.0 / (20 * 0.25),
                "design_dof": 19.0,
                "school_ids": sch_b,
                "folds": make_cluster_folds(n_b, sch_b, n_folds=5),
            },
        }
        out = estimate_counterfactual_matrix(cdata, ["USA", "FIN"], n_folds=5)
        inst_eff = out["decompositions"]["USA"]["FIN"]["institutional_effect"]
        ess_rat = out["overlap_ess_ratio"]["USA"]["FIN"]
        # With 3D mean shift ||mu_B - mu_A|| = 0.8*sqrt(3) = 1.39 SD, theoretical ESS is exp(-1.92) ~ 0.15
        # (whereas without the positivity guard on 100%-NaN col 3, ESS collapses to < 0.03!)
        self.assertGreater(ess_rat, 0.12, "Positivity guard failed: ESS collapsed due to unadministered column!")
        self.assertAlmostEqual(inst_eff, 0.80, delta=0.14)

    def test_honest_causal_forest_pareto_and_noncollinear_ovb(self) -> None:
        rng = np.random.default_rng(99)
        n = 560
        x0 = rng.normal(size=n)
        x1 = rng.normal(size=n)
        # Collinear composite column 2 = 0.55*x0 + 0.45*x1
        x2_comp = 0.55 * x0 + 0.45 * x1
        X = np.column_stack([x0, x1, x2_comp])
        T = (rng.random(n) < (1.0 / (1.0 + np.exp(-0.6 * x0)))).astype(int)
        true_tau = np.where(x0 < 0, 1.0, 0.2)
        Y = 0.5 * x0 + 0.3 * x1 + T * true_tau + rng.normal(0, 0.3, size=n)
        w = np.ones(n)
        schools = np.repeat(np.arange(28), n // 28)
        folds = make_cluster_folds(n, schools, n_folds=5)

        cf = HonestCausalForest(n_estimators=80, min_samples_leaf=20, seed=99)
        cf.fit(X, T, Y, w, folds, school_ids=schools)
        cates, cate_ses = cf.predict_cate_with_se(X)
        self.assertGreater(float(cates[x0 < -0.5].mean()), float(cates[x0 > 0.5].mean()) + 0.20)
        self.assertGreater(float(np.median(cate_ses)), 0.02, "Cluster-JK CATE SE appears artificially deflated!")

        # Verify smoothed SES-curve replicate variance propagation (no 1/N i.i.d. kernel deflation)
        idx1 = T == 1
        idx0 = T == 0
        X_pool_ord = np.vstack([X[idx1], X[idx0]])
        T_pool_ord = np.concatenate([np.ones(int(idx1.sum()), dtype=int), np.zeros(int(idx0.sum()), dtype=int)])
        Y_pool_ord = np.concatenate([Y[idx1], Y[idx0]])
        w_pool_ord = np.ones(len(Y_pool_ord))
        s_pool_ord = np.concatenate([schools[idx1], schools[idx0]])
        f_pool_ord = np.concatenate([folds[idx1], folds[idx0]])
        cf_ord = HonestCausalForest(n_estimators=60, min_samples_leaf=20, seed=101).fit(
            X_pool_ord, T_pool_ord, Y_pool_ord, w_pool_ord, f_pool_ord, school_ids=s_pool_ord
        )
        n1, n0 = int(idx1.sum()), int(idx0.sum())
        s1 = schools[idx1]
        s0 = schools[idx0]
        wrep1, rf1 = build_timss_jrr_replicates(np.ones(n1), (s1 // 2) + 1, s1 % 2)
        wrep0, rf0 = build_timss_jrr_replicates(np.ones(n0), (s0 // 2) + 1, s0 % 2)
        c_orig0, curve0, uvar_curve = cf_ord.predict_smoothed_curve_replicates(
            X_orig=X[idx0],
            ses_orig_val=X[idx0, 0],
            wc0=np.ones(n0),
            wcrep=wrep0,
            rfac_c=rf0,
            wcp0=np.ones(n1),
            wcprep=wrep1,
            rfac_cp=rf1,
            ses_grid=np.linspace(0.1, 0.9, 9),
        )
        self.assertEqual(len(c_orig0), n0)
        self.assertEqual(len(curve0), 9)
        self.assertGreater(float(np.min(np.sqrt(uvar_curve))), 0.025, "Smoothed curve replicate SE deflated!")

        pareto = compute_pareto_frontier_4d(
            {
                "FIN": {"m1": 0.4, "m2": 0.9, "m3": 0.95, "m4": 0.85},
                "JPN": {"m1": 0.9, "m2": 0.6, "m3": 0.5, "m4": 0.92},
                "DOM": {"m1": 0.1, "m2": 0.1, "m3": 0.1, "m4": 0.1},
            },
            ["m1", "m2", "m3", "m4"],
            se_by_country={
                "FIN": {"m1": 0.05, "m2": 0.05, "m3": 0.05, "m4": 0.05},
                "JPN": {"m1": 0.05, "m2": 0.05, "m3": 0.05, "m4": 0.05},
                "DOM": {"m1": 0.05, "m2": 0.05, "m3": 0.05, "m4": 0.05},
            },
            n_uncertainty_draws=200,
        )
        self.assertTrue(pareto["is_pareto_optimal"]["FIN"])
        self.assertTrue(pareto["is_pareto_optimal"]["JPN"])
        self.assertFalse(pareto["is_pareto_optimal"]["DOM"])
        self.assertGreater(pareto["pareto_frontier_prob_pct"]["FIN"], 95.0)

        sens = cinelli_hazlett_sensitivity(
            tau_est=0.55,
            se_est=0.05,
            dof=60,
            X_pair=X,
            D_pair=T,
            Y_pair=Y,
            w_pair=w,
            benchmark_col_idx=0,
            benchmark_name="books",
            exclude_collinear_cols=[2],
        )
        self.assertGreater(sens["observed_benchmark_r2_y"], 0.05, "Collinear composite exclusion failed!")
        self.assertGreater(sens["robustness_value_q1_pct"], 8.0)
        self.assertLess(sens["robustness_value_q1_pct"], 55.0)
        pcts = weighted_percentile_ranks(Y, w)
        self.assertAlmostEqual(float(np.nanmean(pcts)), 50.0, delta=0.5)

    def test_download_countries_cli_and_pairwise_student_ses_equivalence(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(["--countries", "usa,jpn,kor,deu,fin,swe,pol,gbr"])
        parsed = parse_countries_arg(args.countries)
        self.assertEqual(parsed, ["USA", "JPN", "KOR", "DEU", "FIN", "SWE", "POL", "GBR"])

        self.assertEqual(
            resolve_piaac_candidate_urls("USA", "piaac_cy1")[0],
            "https://webfs.oecd.org/piaac/cy1-puf-data/CSV/prgusap1_2012.csv",
        )
        self.assertEqual(
            resolve_piaac_candidate_urls("KOR", "piaac_cy2")[0],
            "https://webfs.oecd.org/piaac/cy2-puf-data/CSV/prgkorp2_csv.zip",
        )
        self.assertEqual(
            resolve_piaac_candidate_urls("SWE", "piaac_cy2")[0],
            "https://webfs.oecd.org/piaac/cy2-puf-data/CSV/prgswep2.csv",
        )
        stems = resolve_timss_stem_to_iso3(["USA", "GBR", "SWE"])
        self.assertEqual(stems["eng"], "GBR")
        self.assertEqual(stems["swe"], "SWE")
        self.assertTrue(raw_cache_path(Path("/tmp"), "pisa2022_stu", ["USA", "JPN"]).name.endswith("_5cnt.parquet"))
        self.assertIn("8cnt_", raw_cache_path(Path("/tmp"), "pisa2022_stu", parsed).name)

        # Verify pairwise shared 2-item student-reported SES switching when ASH parent_educ_3 (col 3) is unadministered
        rng = np.random.default_rng(123)
        xa_full = rng.normal(size=(100, 5))
        xa_full[:, 3] = np.nan  # US TIMSS ASH unadministered
        xb_full = rng.normal(size=(100, 5))
        xa_stu = xa_full.copy()
        xb_stu = xb_full.copy()
        xb_stu[:, 4] = xa_stu[:, 4].mean() + 0.1  # distinct 2-item student SES column
        da = {"X": xa_full, "X_student_ses": xa_stu}
        db = {"X": xb_full, "X_student_ses": xb_stu}
        xa_sel, xb_sel, variant, shared_cols = resolve_pair_design_matrices(da, db)
        self.assertEqual(variant, "student_ses")
        self.assertEqual(shared_cols, (0, 1, 2, 4))
        self.assertTrue(np.allclose(xb_sel[:, 4], xb_stu[:, 4]))
        _, _, variant_bb, shared_bb = resolve_pair_design_matrices(db, db)
        self.assertEqual(variant_bb, "full")
        self.assertEqual(shared_bb, (0, 1, 2, 3, 4))


if __name__ == "__main__":
    unittest.main()
