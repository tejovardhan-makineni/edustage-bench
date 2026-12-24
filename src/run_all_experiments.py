#!/usr/bin/env python3
"""
Master End-to-End Experimental Execution Suite for EduStage-Bench (`src/run_all_experiments.py`).

Executes all methodological & validation modules on harmonized official public-use microdata
(IEA TIMSS 2015 & 2019 Grade 4, OECD PISA 2018 & 2022 Age 15, OECD PIAAC Cycles 1 & 2 Ages 16-29):
  - Module 0: Survey Rigor & Variance Distortion Audit across all 6 waves (exact VEFAYFAC/VENREPS/JRR)
  - Module 1: Pillar 1 — Survey-Weighted Pseudo-Cohort Entropic Optimal Transport (Origin-Anchored
              Semi-Relaxed & Balanced Sinkhorn, ALL un-averaged PVs, full replicate Sinkhorn loops,
              and 5-year Birth-Cohort Age-Band Alignment Audit across 16-19, 20-24, and 25-29)
  - Module 2: Pillar 2 — 5x5 Doubly-Robust Counterfactual Policy Transport, Controlled Structural
              School-Lever Attribution, and Secondary Domain (Science -> Reading -> Literacy) Validation
  - Module 3: Pillar 3 — Cluster-Honest Causal Forest Origin-Threshold SES-Quartile Heterogeneity &
              De-Duplicated 4D Pareto Frontier with Rubin-Replicate Uncertainty Propagation
  - Module 4: All-PV Out-of-Fold Predictive Benchmarks (Within-Country & Pooled R^2), Nonparametric
              Chernozhukov-Cinelli-Hazlett DML OVB Sensitivity Bounds, and Pre/Post-Pandemic Stability.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.download_microdata import parse_countries_arg
from src.data.survey_stats import (
    RubinEstimate,
    combine_plausible_values,
    rubin_replicate_scalar,
    weighted_mean,
    weighted_mean_matrix,
    weighted_percentile_ranks,
    weighted_simple_slope,
)
from src.eval.validation_suite import (
    benchmark_predictive_models,
    cinelli_hazlett_sensitivity,
    evaluate_temporal_stability,
)
from src.models.causal_forest_pareto import (
    compute_pareto_frontier_4d,
    estimate_ses_quartile_heterogeneity,
)
from src.models.counterfactual_dml import (
    estimate_counterfactual_matrix,
    fit_cross_fitted_country_outcomes,
    make_cluster_folds,
    resolve_pair_design_matrices,
)
from src.models.optimal_transport import (
    batch_replicate_sinkhorn_expectations,
    compress_to_microstrata,
    transport_stage_pair,
)

COUNTRIES = ["USA", "JPN", "KOR", "DEU", "FIN"]


def holm_bonferroni(p_vals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down family-wise error adjustment."""
    items = sorted(p_vals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        p_corr = min(1.0, p * float(m - idx))
        running_max = max(running_max, p_corr)
        adj[k] = float(running_max)
    return adj


def difference_of_independent_rubin(r_tgt: RubinEstimate, r_src: RubinEstimate) -> dict[str, float]:
    """
    Exact difference `theta_tgt - theta_src` between two statistically independent cross-sectional
    survey waves, preserving each wave's full un-averaged Plausible-Value count (e.g., M1=5 vs M2=10)
    with Welch-Satterthwaite degrees of freedom.
    """
    diff = float(r_tgt.estimate - r_src.estimate)
    v1 = max(float(r_src.total_var), 1e-16)
    v2 = max(float(r_tgt.total_var), 1e-16)
    tot_v = v1 + v2
    se = float(np.sqrt(tot_v))
    df1 = max(float(r_src.df), 1.0)
    df2 = max(float(r_tgt.df), 1.0)
    df = float(max(1.0, (tot_v**2) / ((v1**2) / df1 + (v2**2) / df2)))
    t_crit = float(stats.t.ppf(0.975, df=df))
    t_stat = abs(diff) / max(se, 1e-15)
    p_val = float(2.0 * (1.0 - stats.t.cdf(t_stat, df=df)))
    return {
        "estimate": diff,
        "se": se,
        "ci_low": diff - t_crit * se,
        "ci_high": diff + t_crit * se,
        "within_var": float(r_src.within_var + r_tgt.within_var),
        "between_var": float(r_src.between_var + r_tgt.between_var),
        "total_var": tot_v,
        "fmi": float((tot_v - (r_src.within_var + r_tgt.within_var)) / tot_v),
        "df": df,
        "p_value": p_val,
    }


def _replicate_mean_se(
    vals: np.ndarray,
    w0: np.ndarray,
    w_rep: np.ndarray,
    rep_factor: float,
) -> tuple[float, float]:
    """Exact complex-survey weighted mean and BRR/JRR/JK replicate SE for a single non-PV variable."""
    col = np.asarray(vals, dtype=np.float64)[:, None]
    mu0 = float(weighted_mean_matrix(col, w0[:, None])[0, 0])
    if not np.isfinite(mu0):
        return float("nan"), 0.0
    murep = weighted_mean_matrix(col, w_rep)[0]
    valid_r = np.isfinite(murep)
    var_rep = float(rep_factor) * float(np.sum((murep[valid_r] - mu0) ** 2))
    return mu0, float(np.sqrt(max(var_rep, 1e-16)))


def _welch_satterthwaite_dof(vars_list: list[float], dofs_list: list[float]) -> float:
    """Welch-Satterthwaite effective degrees of freedom for a sum of independent survey/Barnard-Rubin components."""
    v_arr = np.maximum(np.asarray(vars_list, dtype=np.float64), 1e-16)
    d_arr = np.maximum(np.asarray(dofs_list, dtype=np.float64), 1.0)
    tot_v = float(np.sum(v_arr))
    denom = float(np.sum((v_arr**2) / d_arr))
    return float(max(1.0, (tot_v**2) / max(denom, 1e-30)))


def load_wave_country_dict(
    harm_dir: Path,
    wave: str,
    outcome_prefix: str = "pv_z_",
    seed: int = 2027,
    countries_order: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load harmonized Parquet wave into per-country structured NumPy arrays for modeling."""
    c_list = countries_order or COUNTRIES
    df = pd.read_parquet(harm_dir / f"{wave}.parquet")
    n_pvs = int(df["n_pvs"].iloc[0])
    n_reps = int(df["n_reps"].iloc[0])
    pv_cols = [f"{outcome_prefix}{m}" for m in range(1, n_pvs + 1)]
    pv_raw_cols = [f"pv_raw_{m}" for m in range(1, n_pvs + 1)]
    pv_pct_cols = [f"pv_pct_{m}" for m in range(1, n_pvs + 1)]
    pv_alt_cols = [f"pv_alt_z_{m}" for m in range(1, n_pvs + 1)]
    pv_alt_pct_cols = [f"pv_alt_pct_{m}" for m in range(1, n_pvs + 1)]
    rep_cols = [f"w_rep_{r:03d}" for r in range(1, n_reps + 1)]

    origin_cols = ["female", "immigrant_bg", "home_books_cat", "parent_educ_3", "harmonized_ses"]
    stu_ses_col = "student_ses_z" if "student_ses_z" in df.columns else "invariant_ses"
    student_origin_cols = ["female", "immigrant_bg", "home_books_cat", "parent_educ_3", stu_ses_col]
    inst_hr_col = "weekly_instructional_hours" if "weekly_instructional_hours" in df.columns else "weekly_study_hours"
    if df["stage"].iloc[0] == "adult_16_29":
        full_cols = origin_cols + ["belonging_z"]
        school_lever_cols = origin_cols
    else:
        full_cols = origin_cols + ["home_poss_z", "school_resource_z", "tracking_selectivity_z", "weekly_study_hours", "belonging_z"]
        school_lever_cols = origin_cols + ["school_resource_z", "tracking_selectivity_z", "school_mean_inst_hours"]

    out: dict[str, dict[str, Any]] = {}
    for c_idx, c in enumerate(c_list):
        sub = df.loc[df["country"] == c].reset_index(drop=True).copy()
        schools = sub["school_id"].astype(str).to_numpy()
        folds = make_cluster_folds(len(sub), schools, n_folds=5, seed=seed + c_idx)

        # Compute school-level mean formal instructional hours so structural school-lever attribution
        # never conditions on endogenous individual homework or post-treatment psychological belonging!
        if df["stage"].iloc[0] != "adult_16_29":
            sub["school_mean_inst_hours"] = sub.groupby("school_id")[inst_hr_col].transform("mean")

        # Strictly stage-invariant 4-coordinate childhood-origin vector for OT across TIMSS, PISA, PIAAC:
        # [female, immigrant_bg, childhood_books_0_1, invariant_ses_pct_global_0_1]
        # Uses only universally observed childhood features (excluding raw parent_educ_3 where US TIMSS is 0% observed)
        f_arr = sub["female"].to_numpy(dtype=np.float64)
        imm_arr = sub["immigrant_bg"].to_numpy(dtype=np.float64)
        bk_arr = sub["home_books_cat"].to_numpy(dtype=np.float64)
        inv_pct_col = "invariant_ses_pct_global" if "invariant_ses_pct_global" in sub.columns else "ses_pct_global"
        inv_pct_g = sub[inv_pct_col].to_numpy(dtype=np.float64) / 100.0

        def _clean_ot_coord(arr: np.ndarray, default_val: float, scale: float = 1.0) -> np.ndarray:
            med = float(np.nanmedian(arr)) if np.any(np.isfinite(arr)) else default_val
            filled = np.where(np.isfinite(arr), arr, med)
            return filled / scale

        X_ot = np.column_stack(
            [
                _clean_ot_coord(f_arr, 0.5, 1.0),
                _clean_ot_coord(imm_arr, 0.0, 1.0),
                _clean_ot_coord(bk_arr - 1.0, 2.0, 4.0),
                np.clip(_clean_ot_coord(inv_pct_g, 0.5, 1.0), 0.0, 1.0),
            ]
        )

        dof_val = float(sub["design_dof"].iloc[0]) if "design_dof" in sub.columns else float(max(n_reps - 1, 20))
        w0_arr = sub["w0"].to_numpy(dtype=np.float64)
        stu_ses_arr = sub[stu_ses_col].to_numpy(dtype=np.float64)
        stu_med = float(np.nanmedian(stu_ses_arr)) if np.any(np.isfinite(stu_ses_arr)) else 0.0
        stu_ses_pct = weighted_percentile_ranks(np.where(np.isfinite(stu_ses_arr), stu_ses_arr, stu_med), w0_arr)

        out[c] = {
            "df": sub,
            "n": len(sub),
            "X": sub[origin_cols].to_numpy(dtype=np.float64),
            "X_student_ses": sub[student_origin_cols].to_numpy(dtype=np.float64),
            "X_school_levers": sub[school_lever_cols].to_numpy(dtype=np.float64),
            "X_full": sub[full_cols].to_numpy(dtype=np.float64),
            "X_ot": X_ot,
            "origin_col_names": origin_cols,
            "school_lever_col_names": school_lever_cols,
            "full_col_names": full_cols,
            "Y_pvs": sub[pv_cols].to_numpy(dtype=np.float64),
            "Y_raw_pvs": sub[pv_raw_cols].to_numpy(dtype=np.float64),
            "Y_pct_pvs": sub[pv_pct_cols].to_numpy(dtype=np.float64),
            "Y_alt_pvs": sub[pv_alt_cols].to_numpy(dtype=np.float64),
            "Y_alt_pct_pvs": sub[pv_alt_pct_cols].to_numpy(dtype=np.float64) if all(col in sub.columns for col in pv_alt_pct_cols) else None,
            "w0": w0_arr,
            "w_rep": sub[rep_cols].to_numpy(dtype=np.float64),
            "rep_factor": float(sub["rep_factor"].iloc[0]),
            "design_dof": dof_val,
            "school_ids": schools,
            "folds": folds,
            "ses_z": sub["harmonized_ses"].to_numpy(dtype=np.float64),
            "student_ses_z": stu_ses_arr,
            "student_ses_pct": stu_ses_pct,
            "inv_ses_z": sub["invariant_ses"].to_numpy(dtype=np.float64),
            "ses_quartile": sub["ses_quartile"].to_numpy(dtype=int),
            "ses_pct": sub["ses_pct_within"].to_numpy(dtype=np.float64),
        }
    return out


# ---------------------------------------------------------------------------
# Module 0: Survey Rigor & Variance Distortion Audit (All 6 Waves)
# ---------------------------------------------------------------------------
def run_survey_rigor_audit(waves_data: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    audit: dict[str, Any] = {}
    for wname in ("timss2015", "timss2019", "pisa2018", "pisa2022", "piaac_cy1", "piaac_cy2"):
        wdict = waves_data[wname]
        cnt_rows: dict[str, Any] = {}
        se_ratios = []
        for c in COUNTRIES:
            d = wdict[c]
            Y_raw = d["Y_raw_pvs"]
            Y_z = d["Y_pvs"]
            w0 = d["w0"]
            wrep = d["w_rep"]
            rfac = d["rep_factor"]
            dof_c = d["design_dof"]
            ses = d["ses_z"]

            mu0 = weighted_mean_matrix(Y_raw, w0[:, None])[:, 0]
            murep = weighted_mean_matrix(Y_raw, wrep)
            uvars = rfac * np.sum((murep - mu0[:, None]) ** 2, axis=1)
            rub_mean = combine_plausible_values(mu0, uvars, dof_complete=dof_c)

            pv_avg = np.mean(Y_raw, axis=1)
            naive_iid_se = float(np.std(pv_avg, ddof=1) / np.sqrt(len(pv_avg)))
            unweighted_mean = float(np.mean(pv_avg))

            rub_slope = rubin_replicate_scalar(
                Y_z,
                w0,
                wrep,
                rfac,
                lambda y, w: weighted_simple_slope(ses, y, w),
                dof_complete=dof_c,
            )
            se_ratio = rub_mean.se / max(naive_iid_se, 1e-8)
            se_ratios.append(se_ratio)
            # Implied nominal alpha=0.05 two-sided Type-I false-positive rate when true SE is understated by se_ratio
            implied_fpr = float(2.0 * (1.0 - stats.norm.cdf(1.959964 / max(se_ratio, 1e-8))))

            cnt_rows[c] = {
                "n": d["n"],
                "n_schools_or_psus": int(len(np.unique(d["school_ids"]))),
                "rep_factor": round(rfac, 6),
                "design_dof": dof_c,
                "exact_raw_mean": round(rub_mean.estimate, 2),
                "exact_raw_se": round(rub_mean.se, 2),
                "naive_pv_avg_iid_se": round(naive_iid_se, 2),
                "se_underestimation_ratio": round(se_ratio, 2),
                "implied_type1_fpr_pct": round(100.0 * implied_fpr, 1),
                "unweighted_mean_bias": round(unweighted_mean - rub_mean.estimate, 2),
                "fmi_pct": round(100.0 * rub_mean.fmi, 1),
                "ses_gradient_sd": round(rub_slope.estimate, 3),
                "ses_gradient_se": round(rub_slope.se, 3),
            }
        mean_rat = float(np.mean(se_ratios))
        mean_fpr = float(2.0 * (1.0 - stats.norm.cdf(1.959964 / max(mean_rat, 1e-8))))
        audit[wname] = {
            "total_n": int(sum(cnt_rows[c]["n"] for c in COUNTRIES)),
            "mean_se_inflation_factor": round(mean_rat, 2),
            "max_se_inflation_factor": round(float(np.max(se_ratios)), 2),
            "implied_mean_type1_fpr_pct": round(100.0 * mean_fpr, 1),
            "countries": cnt_rows,
        }
    return audit


# ---------------------------------------------------------------------------
# Module 1: Pillar 1 — Survey-Weighted Pseudo-Cohort Optimal Transport
# ---------------------------------------------------------------------------
def _assemble_stage_rubin_from_batch(
    st1: dict[str, Any],
    d1_rfac: float,
    d2_rfac: float,
    d3_rfac: float,
    d1_dof: float,
    d2_dof: float,
    d3_dof: float,
    mask_cells: np.ndarray,
    b12_tuple: tuple[np.ndarray, np.ndarray, np.ndarray],
    b13_tuple: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, Any]:
    w_sub0 = st1["w0"][mask_cells]
    w_sub0_n = w_sub0 / np.sum(w_sub0)
    p1_m = (w_sub0_n[:, None] * st1["Y"][mask_cells]).sum(axis=0)
    w1_rep_sub = st1["w_rep"][mask_cells]
    w1_rep_n = w1_rep_sub / np.maximum(np.sum(w1_rep_sub, axis=0, keepdims=True), 1e-12)
    p1_rep = np.einsum("kmr,kr->mr", st1["Y_rep"][mask_cells], w1_rep_n)
    var1 = float(d1_rfac) * np.sum((p1_rep - p1_m[:, None]) ** 2, axis=1)
    r_p1 = combine_plausible_values(p1_m, var1, dof_complete=d1_dof)

    th2_0, th2_src, th2_tgt = b12_tuple
    var2 = float(d1_rfac) * np.sum((th2_src - th2_0[:, None]) ** 2, axis=1) + float(d2_rfac) * np.sum(
        (th2_tgt - th2_0[:, None]) ** 2, axis=1
    )
    r_p2 = combine_plausible_values(th2_0, var2, dof_complete=min(d1_dof, d2_dof))

    th3_0, th3_src, th3_tgt = b13_tuple
    var3 = float(d1_rfac) * np.sum((th3_src - th3_0[:, None]) ** 2, axis=1) + float(d3_rfac) * np.sum(
        (th3_tgt - th3_0[:, None]) ** 2, axis=1
    )
    r_p3 = combine_plausible_values(th3_0, var3, dof_complete=min(d1_dof, d3_dof))

    return {
        "p1_primary": r_p1.to_dict(),
        "p2_secondary": r_p2.to_dict(),
        "p3_adult": r_p3.to_dict(),
        "drift_primary_to_secondary": difference_of_independent_rubin(r_p2, r_p1),
        "drift_secondary_to_adult": difference_of_independent_rubin(r_p3, r_p2),
        "drift_primary_to_adult": difference_of_independent_rubin(r_p3, r_p1),
    }


def run_pillar1_optimal_transport(
    harm_dir: Path,
    waves_data: dict[str, dict[str, dict[str, Any]]],
    use_alt_domain: bool = False,
) -> dict[str, Any]:
    """
    Multi-Stage Entropic Optimal Transport linking Primary (TIMSS 2015 Grade 4)
      -> Secondary (PISA 2022 Age 15) -> Young Adulthood (PIAAC Cycle 2 Ages 16-29),
    using batch-vectorized BLAS Sinkhorn across ALL active replicates and ALL un-averaged PVs!
    """
    from scipy.spatial.distance import cdist

    s1_data = waves_data["timss2015"]
    s2_data = waves_data["pisa2022"]
    s3_data = waves_data["piaac_cy2"]
    feat_weights = np.array([1.0, 1.5, 2.5, 3.0], dtype=np.float64)
    fw_sqrt = np.sqrt(feat_weights)[None, :]
    y_key = "Y_alt_pct_pvs" if use_alt_domain else "Y_pct_pvs"

    trajectories: dict[str, Any] = {}
    ablation_accumulator: dict[str, list[dict[str, float]]] = {
        "semi_relaxed_eps0.05_main": [],
        "balanced_sinkhorn_eps0.02": [],
        "balanced_sinkhorn_eps0.05": [],
        "balanced_sinkhorn_eps0.10": [],
        "balanced_sinkhorn_eps0.25": [],
        "unweighted_sinkhorn": [],
        "greedy_1nn": [],
    }
    birth_cohort_bands: dict[str, dict[str, Any]] = {b: {} for b in ("16-19", "20-24", "25-29")}

    for c in COUNTRIES:
        d1, d2, d3 = s1_data[c], s2_data[c], s3_data[c]
        st1 = compress_to_microstrata(d1["X_ot"], d1[y_key], d1["w0"], d1["w_rep"], d1["ses_quartile"])
        st2 = compress_to_microstrata(d2["X_ot"], d2[y_key], d2["w0"], d2["w_rep"], d2["ses_quartile"])
        st3 = compress_to_microstrata(d3["X_ot"], d3[y_key], d3["w0"], d3["w_rep"], d3["ses_quartile"])

        C12 = cdist(st1["X"] * fw_sqrt, st2["X"] * fw_sqrt, metric="sqeuclidean")
        C13 = cdist(st1["X"] * fw_sqrt, st3["X"] * fw_sqrt, metric="sqeuclidean")

        t12_sr = transport_stage_pair(st1, st2, feature_weights=feat_weights, eps=0.05, method="semi_relaxed", tau_kl=0.50)
        t23_sr = transport_stage_pair(st2, st3, feature_weights=feat_weights, eps=0.05, method="semi_relaxed", tau_kl=0.50)
        t12_bal = transport_stage_pair(st1, st2, feature_weights=feat_weights, eps=0.05, method="sinkhorn")
        t23_bal = transport_stage_pair(st2, st3, feature_weights=feat_weights, eps=0.05, method="sinkhorn")

        all_mask = np.ones(st1["n_cells"], dtype=bool)
        sub_masks: dict[str, np.ndarray] = {"overall": all_mask}
        for q in (1, 2, 3, 4):
            qm = st1["q"] == q
            sub_masks[f"Q{q}"] = qm if np.any(qm) else all_mask

        # Single batch-BLAS Sinkhorn solve across all replicates and all 5 subgroups simultaneously!
        b12_sr = batch_replicate_sinkhorn_expectations(
            C12, st1["w0"], st2["w0"], st1["w_rep"], st2["w_rep"], st2["Y"], st2["Y_rep"], sub_masks, semi_relaxed=True
        )
        b13_sr = batch_replicate_sinkhorn_expectations(
            C13, st1["w0"], st3["w0"], st1["w_rep"], st3["w_rep"], st3["Y"], st3["Y_rep"], sub_masks, semi_relaxed=True
        )
        b12_bal = batch_replicate_sinkhorn_expectations(
            C12, st1["w0"], st2["w0"], st1["w_rep"], st2["w_rep"], st2["Y"], st2["Y_rep"], {"overall": all_mask}, semi_relaxed=False
        )
        b13_bal = batch_replicate_sinkhorn_expectations(
            C13, st1["w0"], st3["w0"], st1["w_rep"], st3["w_rep"], st3["Y"], st3["Y_rep"], {"overall": all_mask}, semi_relaxed=False
        )

        overall_sr = _assemble_stage_rubin_from_batch(
            st1, d1["rep_factor"], d2["rep_factor"], d3["rep_factor"], d1["design_dof"], d2["design_dof"], d3["design_dof"],
            all_mask, b12_sr["overall"], b13_sr["overall"]
        )
        overall_bal = _assemble_stage_rubin_from_batch(
            st1, d1["rep_factor"], d2["rep_factor"], d3["rep_factor"], d1["design_dof"], d2["design_dof"], d3["design_dof"],
            all_mask, b12_bal["overall"], b13_bal["overall"]
        )
        by_q = {
            f"Q{q}": _assemble_stage_rubin_from_batch(
                st1, d1["rep_factor"], d2["rep_factor"], d3["rep_factor"], d1["design_dof"], d2["design_dof"], d3["design_dof"],
                sub_masks[f"Q{q}"], b12_sr[f"Q{q}"], b13_sr[f"Q{q}"]
            )
            for q in (1, 2, 3, 4)
        }

        # Birth-Cohort 5-Year Age-Band Alignment Audit on PIAAC Cycle 2 (`16-19`, `20-24`, `25-29`)
        df3 = d3["df"]
        for band in ("16-19", "20-24", "25-29"):
            bm = (df3["age_band"] == band).to_numpy()
            if np.sum(bm) >= 30:
                st3_b = compress_to_microstrata(
                    d3["X_ot"][bm], d3[y_key][bm], d3["w0"][bm], d3["w_rep"][bm], d3["ses_quartile"][bm]
                )
                C13_b = cdist(st1["X"] * fw_sqrt, st3_b["X"] * fw_sqrt, metric="sqeuclidean")
                b13_band = batch_replicate_sinkhorn_expectations(
                    C13_b, st1["w0"], st3_b["w0"], st1["w_rep"], st3_b["w_rep"], st3_b["Y"], st3_b["Y_rep"],
                    {"overall": all_mask}, semi_relaxed=True
                )["overall"]
                th3b_0, th3b_src, th3b_tgt = b13_band
                var3b = float(d1["rep_factor"]) * np.sum((th3b_src - th3b_0[:, None]) ** 2, axis=1) + float(
                    d3["rep_factor"]
                ) * np.sum((th3b_tgt - th3b_0[:, None]) ** 2, axis=1)
                r_p3_b = combine_plausible_values(th3b_0, var3b, dof_complete=min(d1["design_dof"], d3["design_dof"]))
                birth_cohort_bands[band][c] = {
                    "n": int(np.sum(bm)),
                    "adult_percentile": round(r_p3_b.estimate, 2),
                    "adult_se": round(r_p3_b.se, 2),
                    "drift_from_primary_pp": round(r_p3_b.estimate - overall_sr["p1_primary"]["estimate"], 2),
                    "drift_from_secondary_pp": round(r_p3_b.estimate - overall_sr["p2_secondary"]["estimate"], 2),
                }

        w3 = d3["w0"]
        is_20_29 = df3["age_band"].isin(["20-24", "25-29"]).to_numpy()
        emp_rate_20_29, emp_se_20_29 = _replicate_mean_se(
            df3.loc[is_20_29, "employed"].to_numpy(),
            w3[is_20_29],
            d3["w_rep"][is_20_29],
            d3["rep_factor"],
        )
        is_25_29 = (df3["age_band"] == "25-29").to_numpy()
        tert_rate_25_29, tert_se_25_29 = _replicate_mean_se(
            df3.loc[is_25_29, "tertiary_attained"].to_numpy(),
            w3[is_25_29],
            d3["w_rep"][is_25_29],
            d3["rep_factor"],
        )
        earn_dec = df3["earnings_decile"].to_numpy(dtype=np.float64)
        wage_slope_rub = rubin_replicate_scalar(
            d3["Y_pvs"],
            w3,
            d3["w_rep"],
            d3["rep_factor"],
            lambda y, w: weighted_simple_slope(y, earn_dec, w),
            dof_complete=d3["design_dof"],
        )

        trajectories[c] = {
            "overall": overall_sr,
            "overall_cross_sectional_balanced": overall_bal,
            "by_ses_quartile": by_q,
            "ot_diagnostics": {
                "w_cost_12": round(t12_sr["sinkhorn"].wasserstein_cost, 5),
                "w_cost_23": round(t23_sr["sinkhorn"].wasserstein_cost, 5),
                "mean_smd_12": round(t12_sr["sinkhorn"].mean_smd, 4),
                "mean_smd_23": round(t23_sr["sinkhorn"].mean_smd, 4),
                "marginal_err_12": float(t12_bal["sinkhorn"].marginal_err),
                "marginal_err_23": float(t23_bal["sinkhorn"].marginal_err),
            },
            "workforce_translation_cy2": {
                "employment_rate_20_29_pct": round(100.0 * emp_rate_20_29, 1),
                "employment_rate_20_29_se_pct": round(100.0 * emp_se_20_29, 2),
                "tertiary_attainment_25_29_pct": round(100.0 * tert_rate_25_29, 1),
                "tertiary_attainment_25_29_se_pct": round(100.0 * tert_se_25_29, 2),
                "earnings_decile_gain_per_sd_skill": round(wage_slope_rub.estimate, 3),
                "earnings_decile_gain_se": round(wage_slope_rub.se, 3),
                "earnings_decile_gain_df": round(wage_slope_rub.df, 2),
            },
        }

        if not use_alt_domain:
            for ab_key, eps_v, unw, meth in [
                ("semi_relaxed_eps0.05_main", 0.05, False, "semi_relaxed"),
                ("balanced_sinkhorn_eps0.02", 0.02, False, "sinkhorn"),
                ("balanced_sinkhorn_eps0.05", 0.05, False, "sinkhorn"),
                ("balanced_sinkhorn_eps0.10", 0.10, False, "sinkhorn"),
                ("balanced_sinkhorn_eps0.25", 0.25, False, "sinkhorn"),
                ("unweighted_sinkhorn", 0.05, True, "sinkhorn"),
                ("greedy_1nn", 0.05, False, "1nn"),
            ]:
                ab_res = transport_stage_pair(
                    st2, st3, feature_weights=feat_weights, eps=eps_v, unweighted=unw, method=meth, tau_kl=0.50
                )
                ablation_accumulator[ab_key].append(
                    {
                        "w_cost": ab_res["sinkhorn"].wasserstein_cost,
                        "marginal_err": ab_res["sinkhorn"].marginal_err,
                        "cond_cov_rmse_sd": ab_res["sinkhorn"].mean_smd,
                    }
                )

    _ = harm_dir
    ablation_summary = (
        {
            k: {
                "mean_wasserstein_cost": round(float(np.mean([x["w_cost"] for x in v])), 5),
                "mean_marginal_tv_err": float(np.mean([x["marginal_err"] for x in v])),
                "mean_conditional_cov_mismatch_sd": round(float(np.mean([x["cond_cov_rmse_sd"] for x in v])), 4),
            }
            for k, v in ablation_accumulator.items()
            if v
        }
        if not use_alt_domain
        else {}
    )
    return {
        "countries": trajectories,
        "birth_cohort_age_band_audit": birth_cohort_bands,
        "ot_ablations": ablation_summary,
    }


# ---------------------------------------------------------------------------
# Module 2: Pillar 2 — Counterfactual Cross-Country Transport, School Levers & Alt Domain
# ---------------------------------------------------------------------------
def run_pillar2_counterfactual_dml(waves_data: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for wname in ("timss2015", "timss2019", "pisa2018", "pisa2022", "piaac_cy1", "piaac_cy2"):
        print(f"  [Pillar 2] Estimating 5x5 Doubly-Robust Counterfactual Matrix for {wname}...")
        cf = estimate_counterfactual_matrix(waves_data[wname], COUNTRIES, n_folds=5, seed=2027)
        us_p = {cp: cf["decompositions"]["USA"][cp]["institutional_p"] for cp in COUNTRIES if cp != "USA"}
        us_holm = holm_bonferroni(us_p)
        for cp, ph in us_holm.items():
            cf["decompositions"]["USA"][cp]["institutional_p_holm"] = ph
        out[wname] = cf

    # Controlled Structural School-Lever Attribution on Secondary (PISA 2022):
    # Strictly augments origin X with structural school-level levers ONLY:
    # [school_resource_z, tracking_selectivity_z, school_mean_inst_hours] (NO home_poss_z or belonging_z!)
    print("  [Pillar 2] Running Controlled Structural School-Lever Attribution on PISA 2022...")
    p22_med_data = {c: {**d, "X": d["X_school_levers"]} for c, d in waves_data["pisa2022"].items()}
    cf_direct_pedagogy = estimate_counterfactual_matrix(p22_med_data, COUNTRIES, n_folds=5, seed=2027)
    mediated_us: dict[str, Any] = {}
    for cp in COUNTRIES:
        if cp == "USA":
            continue
        tot_inst = out["pisa2022"]["decompositions"]["USA"][cp]["institutional_effect"]
        dir_inst = cf_direct_pedagogy["decompositions"]["USA"][cp]["institutional_effect"]
        ess_med = cf_direct_pedagogy["overlap_ess_ratio"]["USA"][cp]
        mediated_us[cp] = {
            "total_institutional_effect_sd": round(tot_inst, 4),
            "controlled_for_resources_tracking_hours_sd": round(dir_inst, 4),
            "observable_school_lever_component_sd": round(tot_inst - dir_inst, 4),
            "overlap_ess_ratio": round(ess_med, 4),
        }
    out["pisa2022_mediated_school_levers_from_USA"] = mediated_us

    # Secondary Cognitive Domain Validation: TIMSS 2019 Science -> PISA 2022 Reading -> PIAAC Cycle 2 Literacy
    print("  [Pillar 2] Running Secondary Cognitive Domain Validation (Science / Reading / Literacy)...")
    alt_domain: dict[str, Any] = {}
    for domain_label, wname in [
        ("primary_science_timss2019", "timss2019"),
        ("secondary_reading_pisa2022", "pisa2022"),
        ("adult_literacy_piaac_cy2", "piaac_cy2"),
    ]:
        alt_wdata = {c: {**d, "Y_pvs": d["Y_alt_pvs"]} for c, d in waves_data[wname].items()}
        cf_alt = estimate_counterfactual_matrix(alt_wdata, COUNTRIES, n_folds=5, seed=2027)
        us_p_alt = {cp: cf_alt["decompositions"]["USA"][cp]["institutional_p"] for cp in COUNTRIES if cp != "USA"}
        us_holm_alt = holm_bonferroni(us_p_alt)
        us_summary = {}
        for cp in COUNTRIES:
            if cp == "USA":
                continue
            dec_a = cf_alt["decompositions"]["USA"][cp]
            us_summary[cp] = {
                "counterfactual_mean_sd": round(cf_alt["doubly_robust"]["USA"][cp]["estimate"], 4),
                "institutional_effect_sd": round(dec_a["institutional_effect"], 4),
                "institutional_se": round(dec_a["institutional_se"], 4),
                "institutional_p_holm": us_holm_alt[cp],
                "compositional_effect_sd": round(dec_a["compositional_effect"], 4),
            }
        # Correlation across all 25 matrix cells between Math/Numeracy and Science/Reading/Literacy
        v_math = [out[wname]["doubly_robust"][c1][c2]["estimate"] for c1 in COUNTRIES for c2 in COUNTRIES]
        v_alt = [cf_alt["doubly_robust"][c1][c2]["estimate"] for c1 in COUNTRIES for c2 in COUNTRIES]
        alt_domain[domain_label] = {
            "usa_transport": us_summary,
            "cross_domain_25cell_pearson_r": round(float(np.corrcoef(v_math, v_alt)[0, 1]), 4),
            "cross_domain_25cell_spearman_rho": round(float(stats.spearmanr(v_math, v_alt).statistic), 4),
        }
    out["secondary_cognitive_domain_validation"] = alt_domain
    return out


# ---------------------------------------------------------------------------
# Module 3: Pillar 3 — Causal Forests & De-Duplicated 4D Pareto Frontier
# ---------------------------------------------------------------------------
def run_pillar3_heterogeneity_and_pareto(
    waves_data: dict[str, dict[str, dict[str, Any]]],
    pillar1: dict[str, Any],
    pillar2: dict[str, Any],
) -> dict[str, Any]:
    het_by_stage: dict[str, Any] = {}
    for stage_label, wname in [
        ("primary_timss2019", "timss2019"),
        ("secondary_pisa2022", "pisa2022"),
        ("adult_piaac_cy2", "piaac_cy2"),
    ]:
        print(f"  [Pillar 3] Fitting Cluster-Honest Causal Forests for {stage_label}...")
        models_w = fit_cross_fitted_country_outcomes(waves_data[wname], n_folds=5, seed=2027)
        het_by_stage[stage_label] = estimate_ses_quartile_heterogeneity(
            "USA", waves_data[wname], models_w, COUNTRIES, n_folds=5, seed=2027
        )

    # Compute raw components + Rubin SEs across all 5 countries for non-overlapping 4D Pareto evaluation:
    #   J1 (Skill_Mastery): 3-stage counterfactual mastery mean (1/3 sum_{s=1}^3 mu^(s)_{USA -> c'})
    #   J2 (Bottom_Q1_Equity_Mobility): 3-stage counterfactual achievement of US bottom-quartile Q1 students
    #   J3 (Study_Hour_WellBeing_Efficiency): Equal-weighted z-composite of PISA 2022 raw-equivalent proficiency
    #      per weekly total study+homework hour (500 + 100*mu^(2)_{USA->c'}) / hrs_pisa22 and 2-stage school belonging
    #   J4 (Adult_Retention_Workforce): Equal-weighted z-composite of Secondary->Adult cohort retention Delta P_{2->3},
    #      early-career ages 20-29 employment rate, and cognitive wage return beta_wage (NO triple-counted mu^(3)!)
    inst_hrs_g4, study_hrs_p22, bel_avg, ses_slopes = {}, {}, {}, {}
    bel_se: dict[str, float] = {}
    bel_dof: dict[str, float] = {}
    for c in COUNTRIES:
        d19, d22, d_ad = waves_data["timss2019"][c], waves_data["pisa2022"][c], waves_data["piaac_cy2"][c]
        h_g4 = weighted_mean(d19["df"]["weekly_instructional_hours"].to_numpy(), d19["w0"])
        h_22 = weighted_mean(d22["df"]["weekly_study_hours"].to_numpy(), d22["w0"])
        inst_hrs_g4[c] = h_g4 if np.isfinite(h_g4) else 25.0
        study_hrs_p22[c] = h_22 if np.isfinite(h_22) else 32.0

        b19, b19_se = _replicate_mean_se(
            d19["df"]["belonging_z"].to_numpy(), d19["w0"], d19["w_rep"], d19["rep_factor"]
        )
        b22, b22_se = _replicate_mean_se(
            d22["df"]["belonging_z"].to_numpy(), d22["w0"], d22["w_rep"], d22["rep_factor"]
        )
        if np.isfinite(b19) and np.isfinite(b22):
            bel_avg[c] = 0.5 * (b19 + b22)
            bel_se[c] = 0.5 * float(np.sqrt(b19_se**2 + b22_se**2))
            bel_dof[c] = _welch_satterthwaite_dof(
                [0.25 * (b19_se**2), 0.25 * (b22_se**2)],
                [float(d19["design_dof"]), float(d22["design_dof"])],
            )
        elif np.isfinite(b19):
            bel_avg[c], bel_se[c], bel_dof[c] = b19, b19_se, float(d19["design_dof"])
        else:
            bel_avg[c] = b22 if np.isfinite(b22) else 0.0
            bel_se[c] = b22_se if np.isfinite(b22) else 0.02
            bel_dof[c] = float(d22["design_dof"])

        # Rubin-pooled SES gradients across ALL Plausible Values
        sl_list = []
        for d_stage in (d19, d22, d_ad):
            rub_sl = rubin_replicate_scalar(
                d_stage["Y_pvs"], d_stage["w0"], d_stage["w_rep"], d_stage["rep_factor"],
                lambda y, w, sz=d_stage["ses_z"]: weighted_simple_slope(sz, y, w),
                dof_complete=d_stage["design_dof"],
            )
            sl_list.append(rub_sl.estimate)
        ses_slopes[c] = float(np.mean(sl_list))

    # Pre-extract sub-components across countries to standardize J3 and J4 sub-axes cleanly without magic shifts
    pisa_pts_per_hr, pisa_pts_per_hr_se, pisa_pts_dof = {}, {}, {}
    drift23_map, drift23_se_map, drift23_dof_map = {}, {}, {}
    emp_map, emp_se_map, emp_dof_map = {}, {}, {}
    wage_map, wage_se_map, wage_dof_map = {}, {}, {}

    for c in COUNTRIES:
        cf2_d = pillar2["pisa2022"]["doubly_robust"]["USA"][c]
        pisa_pts_per_hr[c] = (500.0 + 100.0 * float(cf2_d["estimate"])) / study_hrs_p22[c]
        pisa_pts_per_hr_se[c] = (100.0 * float(cf2_d["se"])) / study_hrs_p22[c]
        pisa_pts_dof[c] = float(cf2_d.get("df", waves_data["pisa2022"][c]["design_dof"]))

        d23_d = pillar1["countries"][c]["overall"]["drift_secondary_to_adult"]
        drift23_map[c] = float(d23_d["estimate"])
        drift23_se_map[c] = float(d23_d["se"])
        drift23_dof_map[c] = float(d23_d.get("df", waves_data["piaac_cy2"][c]["design_dof"]))

        wf = pillar1["countries"][c]["workforce_translation_cy2"]
        emp_map[c] = float(wf["employment_rate_20_29_pct"]) / 100.0
        emp_se_map[c] = float(wf["employment_rate_20_29_se_pct"]) / 100.0
        emp_dof_map[c] = float(waves_data["piaac_cy2"][c]["design_dof"])
        wage_map[c] = float(wf["earnings_decile_gain_per_sd_skill"])
        wage_se_map[c] = float(wf["earnings_decile_gain_se"])
        wage_dof_map[c] = float(wf.get("earnings_decile_gain_df", waves_data["piaac_cy2"][c]["design_dof"]))

    def _z_across_cnts(val_dict: dict[str, float], se_dict: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
        arr = np.array([val_dict[c] for c in COUNTRIES], dtype=np.float64)
        mu = float(np.mean(arr))
        sd = max(float(np.std(arr, ddof=0)), 1e-8)
        z_d = {c: (val_dict[c] - mu) / sd for c in COUNTRIES}
        z_se = {c: (se_dict[c] / sd) for c in COUNTRIES}
        return z_d, z_se

    z_pph, zse_pph = _z_across_cnts(pisa_pts_per_hr, pisa_pts_per_hr_se)
    z_bel, zse_bel = _z_across_cnts(bel_avg, bel_se)
    z_d23, zse_d23 = _z_across_cnts(drift23_map, drift23_se_map)
    z_emp, zse_emp = _z_across_cnts(emp_map, emp_se_map)
    z_wag, zse_wag = _z_across_cnts(wage_map, wage_se_map)

    metrics_4d: dict[str, dict[str, float]] = {}
    se_4d: dict[str, dict[str, float]] = {}
    dof_4d: dict[str, dict[str, float]] = {}
    ci95_half_4d: dict[str, dict[str, float]] = {}
    raw_diagnostics: dict[str, dict[str, float]] = {}

    for c in COUNTRIES:
        r1_d = pillar2["timss2019"]["doubly_robust"]["USA"][c]
        r2_d = pillar2["pisa2022"]["doubly_robust"]["USA"][c]
        r3_d = pillar2["piaac_cy2"]["doubly_robust"]["USA"][c]
        cf1, cf2, cf3 = float(r1_d["estimate"]), float(r2_d["estimate"]), float(r3_d["estimate"])
        mastery_3stage = (cf1 + cf2 + cf3) / 3.0
        mastery_se = float(np.sqrt(r1_d["se"] ** 2 + r2_d["se"] ** 2 + r3_d["se"] ** 2) / 3.0)
        mastery_dof = _welch_satterthwaite_dof(
            [(r1_d["se"] / 3.0) ** 2, (r2_d["se"] / 3.0) ** 2, (r3_d["se"] / 3.0) ** 2],
            [float(r1_d["df"]), float(r2_d["df"]), float(r3_d["df"])],
        )

        if c == "USA":
            q1_s1 = het_by_stage["primary_timss2019"]["FIN"]["quartiles"]["Q1"]
            q1_s2 = het_by_stage["secondary_pisa2022"]["FIN"]["quartiles"]["Q1"]
            q1_s3 = het_by_stage["adult_piaac_cy2"]["FIN"]["quartiles"]["Q1"]
            q1_vals = [q1_s1["factual_origin_mean"], q1_s2["factual_origin_mean"], q1_s3["factual_origin_mean"]]
            q1_ses = [q1_s1["factual_origin_se"], q1_s2["factual_origin_se"], q1_s3["factual_origin_se"]]
            q1_dofs = [
                float(q1_s1.get("factual_origin_df", waves_data["timss2019"]["USA"]["design_dof"])),
                float(q1_s2.get("factual_origin_df", waves_data["pisa2022"]["USA"]["design_dof"])),
                float(q1_s3.get("factual_origin_df", waves_data["piaac_cy2"]["USA"]["design_dof"])),
            ]
        else:
            q1_s1 = het_by_stage["primary_timss2019"][c]["quartiles"]["Q1"]
            q1_s2 = het_by_stage["secondary_pisa2022"][c]["quartiles"]["Q1"]
            q1_s3 = het_by_stage["adult_piaac_cy2"][c]["quartiles"]["Q1"]
            q1_vals = [q1_s1["counterfactual_mean"], q1_s2["counterfactual_mean"], q1_s3["counterfactual_mean"]]
            q1_ses = [q1_s1["counterfactual_se"], q1_s2["counterfactual_se"], q1_s3["counterfactual_se"]]
            q1_dofs = [
                float(q1_s1.get("counterfactual_df", q1_s1["df"])),
                float(q1_s2.get("counterfactual_df", q1_s2["df"])),
                float(q1_s3.get("counterfactual_df", q1_s3["df"])),
            ]

        q1_mean_3stage = float(np.mean(q1_vals))
        q1_se_3stage = float(np.sqrt(sum(s**2 for s in q1_ses)) / 3.0)
        q1_dof_3stage = _welch_satterthwaite_dof([(s / 3.0) ** 2 for s in q1_ses], q1_dofs)

        eff_wb = 0.5 * (z_pph[c] + z_bel[c])
        eff_wb_se = 0.5 * float(np.sqrt(zse_pph[c] ** 2 + zse_bel[c] ** 2))
        eff_wb_dof = _welch_satterthwaite_dof(
            [0.25 * (zse_pph[c] ** 2), 0.25 * (zse_bel[c] ** 2)],
            [pisa_pts_dof[c], bel_dof[c]],
        )

        ret_wf = (z_d23[c] + z_emp[c] + z_wag[c]) / 3.0
        ret_wf_se = float(np.sqrt(zse_d23[c] ** 2 + zse_emp[c] ** 2 + zse_wag[c] ** 2) / 3.0)
        ret_wf_dof = _welch_satterthwaite_dof(
            [(zse_d23[c] / 3.0) ** 2, (zse_emp[c] / 3.0) ** 2, (zse_wag[c] / 3.0) ** 2],
            [drift23_dof_map[c], emp_dof_map[c], wage_dof_map[c]],
        )

        metrics_4d[c] = {
            "Skill_Mastery": round(mastery_3stage, 4),
            "Bottom_Q1_Equity_Mobility": round(q1_mean_3stage, 4),
            "Study_Hour_WellBeing_Efficiency": round(eff_wb, 4),
            "Adult_Retention_Workforce": round(ret_wf, 4),
        }
        se_4d[c] = {
            "Skill_Mastery": round(mastery_se, 4),
            "Bottom_Q1_Equity_Mobility": round(q1_se_3stage, 4),
            "Study_Hour_WellBeing_Efficiency": round(eff_wb_se, 4),
            "Adult_Retention_Workforce": round(ret_wf_se, 4),
        }
        dof_4d[c] = {
            "Skill_Mastery": round(mastery_dof, 2),
            "Bottom_Q1_Equity_Mobility": round(q1_dof_3stage, 2),
            "Study_Hour_WellBeing_Efficiency": round(eff_wb_dof, 2),
            "Adult_Retention_Workforce": round(ret_wf_dof, 2),
        }
        ci95_half_4d[c] = {
            "Skill_Mastery": round(float(stats.t.ppf(0.975, df=mastery_dof)) * mastery_se, 4),
            "Bottom_Q1_Equity_Mobility": round(float(stats.t.ppf(0.975, df=q1_dof_3stage)) * q1_se_3stage, 4),
            "Study_Hour_WellBeing_Efficiency": round(float(stats.t.ppf(0.975, df=eff_wb_dof)) * eff_wb_se, 4),
            "Adult_Retention_Workforce": round(float(stats.t.ppf(0.975, df=ret_wf_dof)) * ret_wf_se, 4),
        }
        raw_diagnostics[c] = {
            "cf_primary_sd": round(cf1, 3),
            "cf_secondary_sd": round(cf2, 3),
            "cf_adult_sd": round(cf3, 3),
            "mastery_3stage_se": round(mastery_se, 3),
            "q1_cf_3stage_sd": round(q1_mean_3stage, 3),
            "q1_cf_3stage_se": round(q1_se_3stage, 3),
            "avg_ses_slope_sd": round(ses_slopes[c], 3),
            "primary_formal_inst_hours_wk": round(inst_hrs_g4[c], 2),
            "secondary_total_study_hours_wk": round(study_hrs_p22[c], 2),
            "pisa_pts_per_study_hour": round(pisa_pts_per_hr[c], 2),
            "belonging_z": round(bel_avg[c], 3),
            "belonging_se": round(bel_se[c], 4),
            "drift_sec_to_adult_pct": round(drift23_map[c], 2),
            "wage_decile_per_sd": round(wage_map[c], 3),
            "emp_rate_20_29_pct": round(100.0 * emp_map[c], 1),
            "emp_rate_20_29_se_pct": round(100.0 * emp_se_map[c], 2),
        }

    pareto = compute_pareto_frontier_4d(
        metrics_4d,
        [
            "Skill_Mastery",
            "Bottom_Q1_Equity_Mobility",
            "Study_Hour_WellBeing_Efficiency",
            "Adult_Retention_Workforce",
        ],
        se_by_country=se_4d,
        n_dirichlet_draws=10000,
        n_uncertainty_draws=2000,
        seed=2027,
    )
    return {
        "heterogeneity_from_USA": het_by_stage,
        "system_raw_diagnostics": raw_diagnostics,
        "system_4d_standard_errors": se_4d,
        "system_4d_dof": dof_4d,
        "system_4d_ci95_halfwidth": ci95_half_4d,
        "pareto_4d": pareto,
    }


# ---------------------------------------------------------------------------
# Module 4: Predictive Benchmarks, Nonparametric DML OVB Sensitivity & Temporal Stability
# ---------------------------------------------------------------------------
def run_module4_validation(
    waves_data: dict[str, dict[str, dict[str, Any]]],
    pillar2: dict[str, Any],
) -> dict[str, Any]:
    pred_benchmarks: dict[str, Any] = {}
    for label, wname in [
        ("Primary_TIMSS2019", "timss2019"),
        ("Secondary_PISA2022", "pisa2022"),
        ("Adult_PIAAC_Cy2", "piaac_cy2"),
    ]:
        print(f"  [Module 4] Running All-PV 5-Fold School-Grouped Predictive & Calibration Benchmark on {label}...")
        pred_benchmarks[label] = benchmark_predictive_models(label, waves_data[wname], seed=2027)

    # Chernozhukov et al. (2022/2024) DML Riesz-Representer & Cinelli-Hazlett OVB Sensitivity Bounds
    # Benchmark covariate: `home_books_cat` (index 2 in X_origin), EXCLUDING collinear composite `harmonized_ses` (index 4)!
    ovb_sensitivity: dict[str, dict[str, Any]] = {}
    for wname in ("timss2019", "pisa2022", "piaac_cy2"):
        ovb_sensitivity[wname] = {}
        d_us = waves_data[wname]["USA"]
        for cp in ("JPN", "KOR", "DEU", "FIN"):
            d_cp = waves_data[wname][cp]
            dec = pillar2[wname]["decompositions"]["USA"][cp]
            riesz_d = pillar2[wname]["riesz_diagnostics"]["USA"][cp]
            tau = float(dec["institutional_effect"])
            se = float(dec["institutional_se"])
            df_inst = float(dec.get("institutional_df", min(d_us["design_dof"], d_cp["design_dof"])))

            Xus_p, Xcp_p, _, _ = resolve_pair_design_matrices(d_us, d_cp, min_obs_rate=0.20)
            X_pair = np.vstack([Xcp_p, Xus_p])
            D_pair = np.concatenate([np.ones(d_cp["n"], dtype=int), np.zeros(d_us["n"], dtype=int)])
            Y_pair = np.vstack([d_cp["Y_pvs"], d_us["Y_pvs"]])  # All M Plausible Values!
            w_pair = np.concatenate(
                [
                    d_cp["w0"] / np.sum(d_cp["w0"]) * 0.5 * (d_cp["n"] + d_us["n"]),
                    d_us["w0"] / np.sum(d_us["w0"]) * 0.5 * (d_cp["n"] + d_us["n"]),
                ]
            )
            ovb_sensitivity[wname][f"USA_to_{cp}"] = cinelli_hazlett_sensitivity(
                tau_est=tau,
                se_est=se,
                dof=df_inst,
                X_pair=X_pair,
                D_pair=D_pair,
                Y_pair=Y_pair,
                w_pair=w_pair,
                benchmark_col_idx=2,  # home_books_cat
                benchmark_name="home_books_capital",
                exclude_collinear_cols=[4],  # Exclude composite `harmonized_ses` so books is never partialled against itself!
                dml_scale_S=float(riesz_d["dml_sensitivity_scale_S"]),
            )

    temporal = {
        "primary_timss_2015_vs_2019": evaluate_temporal_stability(
            "timss2015", "timss2019", pillar2["timss2015"], pillar2["timss2019"]
        ),
        "secondary_pisa_2018_vs_2022": evaluate_temporal_stability(
            "pisa2018", "pisa2022", pillar2["pisa2018"], pillar2["pisa2022"]
        ),
        "adult_piaac_cy1_vs_cy2": evaluate_temporal_stability(
            "piaac_cy1", "piaac_cy2", pillar2["piaac_cy1"], pillar2["piaac_cy2"]
        ),
    }

    return {
        "predictive_benchmarks": pred_benchmarks,
        "ovb_sensitivity": ovb_sensitivity,
        "temporal_stability": temporal,
    }


def main() -> None:
    global COUNTRIES
    parser = argparse.ArgumentParser(description="Run EduStage-Bench experiments.")
    parser.add_argument("--refresh-pillar1", action="store_true", help="Re-run Pillar 1 OT + 4D Pareto MC block using cached Pillar 2/3/4 models")
    parser.add_argument(
        "--countries",
        type=str,
        default=",".join(COUNTRIES),
        help="Comma-separated ISO-3 country codes to evaluate (default: USA,JPN,KOR,DEU,FIN)",
    )
    args = parser.parse_args()
    COUNTRIES = parse_countries_arg(args.countries)

    t0 = time.time()
    harm_dir = ROOT_DIR / "data" / "harmonized"
    out_dir = ROOT_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    req_waves = ["timss2015", "timss2019", "pisa2018", "pisa2022", "piaac_cy1", "piaac_cy2"]
    print("[LOAD] Loading all 6 harmonized survey waves...")
    waves_data = {w: load_wave_country_dict(harm_dir, w, countries_order=COUNTRIES) for w in req_waves}
    total_n = sum(sum(waves_data[w][c]["n"] for c in COUNTRIES) for w in req_waves)
    print(f"  Loaded {total_n:,} harmonized microdata respondents across 6 waves and {len(COUNTRIES)} countries.")

    if args.refresh_pillar1 and (out_dir / "master_results.json").exists():
        rigor = json.loads((out_dir / "survey_rigor_audit.json").read_text())
        p2 = json.loads((out_dir / "pillar2_counterfactual_dml.json").read_text())
        m4 = json.loads((out_dir / "validation_suite.json").read_text())

        p1 = run_pillar1_optimal_transport(harm_dir, waves_data, use_alt_domain=False)
        p1_alt = run_pillar1_optimal_transport(harm_dir, waves_data, use_alt_domain=True)
        p1["secondary_cognitive_domain_trajectories"] = {
            c: {
                "p1_science": round(p1_alt["countries"][c]["overall"]["p1_primary"]["estimate"], 2),
                "p2_reading": round(p1_alt["countries"][c]["overall"]["p2_secondary"]["estimate"], 2),
                "p3_literacy": round(p1_alt["countries"][c]["overall"]["p3_adult"]["estimate"], 2),
                "drift_13_pp": round(p1_alt["countries"][c]["overall"]["drift_primary_to_adult"]["estimate"], 2),
                "drift_13_se": round(p1_alt["countries"][c]["overall"]["drift_primary_to_adult"]["se"], 2),
            }
            for c in COUNTRIES
        }
        (out_dir / "pillar1_ot_trajectories.json").write_text(json.dumps(p1, indent=2))

        p3 = run_pillar3_heterogeneity_and_pareto(waves_data, p1, p2)
        (out_dir / "pillar3_causal_forest_pareto.json").write_text(json.dumps(p3, indent=2))
        master = {
            "total_harmonized_respondents": total_n,
            "runtime_seconds": round(time.time() - t0, 2),
            "survey_rigor_audit": rigor,
            "pillar1_ot": p1,
            "pillar2_counterfactual_dml": p2,
            "pillar3_causal_forest_pareto": p3,
            "validation_suite": m4,
        }
        (out_dir / "master_results.json").write_text(json.dumps(master, indent=2))
        print("[OK] Refreshed Pillar 1 and 4D Pareto outputs.")
        return

    print("\n[MODULE 0] Running Survey Rigor & Variance Distortion Audit across all 6 waves...")
    rigor = run_survey_rigor_audit(waves_data)
    (out_dir / "survey_rigor_audit.json").write_text(json.dumps(rigor, indent=2))

    print("\n[MODULE 1] Running Pillar 1 — Origin-Anchored & Balanced Survey-Weighted Sinkhorn OT...")
    p1 = run_pillar1_optimal_transport(harm_dir, waves_data, use_alt_domain=False)
    p1_alt = run_pillar1_optimal_transport(harm_dir, waves_data, use_alt_domain=True)
    p1["secondary_cognitive_domain_trajectories"] = {
        c: {
            "p1_science": round(p1_alt["countries"][c]["overall"]["p1_primary"]["estimate"], 2),
            "p2_reading": round(p1_alt["countries"][c]["overall"]["p2_secondary"]["estimate"], 2),
            "p3_literacy": round(p1_alt["countries"][c]["overall"]["p3_adult"]["estimate"], 2),
            "drift_13_pp": round(p1_alt["countries"][c]["overall"]["drift_primary_to_adult"]["estimate"], 2),
            "drift_13_se": round(p1_alt["countries"][c]["overall"]["drift_primary_to_adult"]["se"], 2),
        }
        for c in COUNTRIES
    }
    (out_dir / "pillar1_ot_trajectories.json").write_text(json.dumps(p1, indent=2))

    print("\n[MODULE 2] Running Pillar 2 — 5x5 Doubly-Robust Counterfactual Policy Transport & Secondary Domain...")
    p2 = run_pillar2_counterfactual_dml(waves_data)
    (out_dir / "pillar2_counterfactual_dml.json").write_text(json.dumps(p2, indent=2))

    print("\n[MODULE 3] Running Pillar 3 — Cluster-Honest Causal Forests & De-Duplicated 4D Pareto Frontier...")
    p3 = run_pillar3_heterogeneity_and_pareto(waves_data, p1, p2)
    (out_dir / "pillar3_causal_forest_pareto.json").write_text(json.dumps(p3, indent=2))

    print("\n[MODULE 4] Running All-PV Predictive Benchmarks, DML OVB Sensitivity & Temporal Stability...")
    m4 = run_module4_validation(waves_data, p2)
    (out_dir / "validation_suite.json").write_text(json.dumps(m4, indent=2))

    master = {
        "total_harmonized_respondents": total_n,
        "runtime_seconds": round(time.time() - t0, 2),
        "survey_rigor_audit": rigor,
        "pillar1_ot": p1,
        "pillar2_counterfactual_dml": p2,
        "pillar3_causal_forest_pareto": p3,
        "validation_suite": m4,
    }
    (out_dir / "master_results.json").write_text(json.dumps(master, indent=2))
    print(f"\n[COMPLETE] All EduStage-Bench experiments finished in {master['runtime_seconds']}s -> {out_dir}")


if __name__ == "__main__":
    main()
