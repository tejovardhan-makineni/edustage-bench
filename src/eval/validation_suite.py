#!/usr/bin/env python3
"""
Section 5 Validation, Robustness & Ablation Suite for EduStage-Bench (`src/eval/validation_suite.py`):
  1. Out-of-Fold Predictive & Calibration Benchmarks (HLM vs Honest Forest vs TabResAttnNet
     vs HistGBDT vs EduStage-Ensemble) evaluated across ALL M Plausible Values, reporting BOTH
     Within-Country R^2 and Pooled 5-Country R^2 alongside fold standard errors.
  2. Chernozhukov, Cinelli, Newey, Sharma & Syrgkanis (2022/2024) Nonparametric DML Riesz-Representer
     & Cinelli-Hazlett (2020) Omitted Variable Bias Sensitivity Bounds (using exact residual-Riesz
     scale S rather than replicate dof, and excluding collinear composite `harmonized_ses` when
     benchmarking against childhood `home_books_cat`) + VanderWeele & Ding (2017) E-values.
  3. Cross-Wave Pre/Post-Pandemic Temporal Stability Audit across all 25 counterfactual matrix cells.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from src.data.survey_stats import weighted_mean, weighted_quantiles, weighted_rmse_r2
from src.models.tabular_learners import (
    EduStageEnsembleRegressor,
    HierarchicalLinearModel,
    HonestForestRegressor,
    StochasticGBDTRegressor,
    TabResAttnNetRegressor,
    TunedMLPRegressor,
    make_gbdt_regressor,
    prepare_design_with_missing_masks,
    select_shared_pair_columns,
)


def ses_decile_calibration_ece(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ses: np.ndarray,
    w: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Survey-weighted mean absolute calibration error across SES deciles."""
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(ses) & np.isfinite(w) & (w > 0)
    yt, yp, s, wm = y_true[mask], y_pred[mask], ses[mask], w[mask]
    cuts = weighted_quantiles(s, wm, np.linspace(0.0, 1.0, n_bins + 1))
    cuts[0] -= 1e-6
    cuts[-1] += 1e-6
    total_w = np.sum(wm)
    ece = 0.0
    for b in range(n_bins):
        in_b = (s >= cuts[b]) & (s < cuts[b + 1])
        if np.sum(in_b) < 3:
            continue
        wb = wm[in_b]
        err = abs(weighted_mean(yt[in_b], wb) - weighted_mean(yp[in_b], wb))
        ece += (np.sum(wb) / total_w) * err
    return float(ece)


def benchmark_predictive_models(
    stage_name: str,
    country_data: dict[str, dict[str, Any]],
    seed: int = 2027,
) -> dict[str, Any]:
    """
    Evaluate 7 model families via 5-fold school-clustered cross-validation across ALL M Plausible Values:
      - HLM (Linear Mixed-Effects baseline; out-of-fold marginal fixed-effects prediction + school ICC on TIMSS/PISA)
      - HonestForest (Cluster-split Generalized/Honest Random Forest)
      - TunedMLP (L2-regularized early-stopped survey-weighted Multi-Layer Perceptron)
      - TabResAttnNet (Gated Feature-Attention Residual Tabular Neural Network)
      - StochasticGBDT (Tuned exact-split subsampled Stochastic Gradient Boosted Trees)
      - HistGBDT (Regularized Histogram Gradient Boosted Decision Trees)
      - EduStage_Ensemble (Simplex-stacked Ridge-Poly + HistGBDT + TabResAttnNet)
    """
    model_names = [
        "HLM",
        "HonestForest",
        "TunedMLP",
        "TabResAttnNet",
        "StochasticGBDT",
        "HistGBDT",
        "EduStage_Ensemble",
    ]
    agg_preds: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    agg_y: list[np.ndarray] = []
    agg_w: list[np.ndarray] = []
    agg_ses: list[np.ndarray] = []
    agg_folds: list[np.ndarray] = []
    per_country_icc: dict[str, float | None] = {}
    per_country_r2: dict[str, dict[str, float]] = {}

    is_adult_household = "adult" in stage_name.lower() or "piaac" in stage_name.lower()

    for c_idx, (cnt, d) in enumerate(country_data.items()):
        X = d["X_full"]
        Y_pvs = d["Y_pvs"]
        w0 = np.maximum(d["w0"], 1e-12)
        folds = d["folds"]
        schools = d["school_ids"]
        ses = d["ses_z"]
        n_folds = int(np.max(folds)) + 1
        m_eval = Y_pvs.shape[1]  # Evaluate ALL M Plausible Values (5 in TIMSS, 10 in PISA & PIAAC)!

        if not is_adult_household:
            icc_pvs = [
                HierarchicalLinearModel(l2_reg=1.0).fit(X, Y_pvs[:, m], w0, school_ids=schools).icc_
                for m in range(m_eval)
            ]
            per_country_icc[cnt] = round(float(np.mean(icc_pvs)), 4)
        else:
            per_country_icc[cnt] = None  # PIAAC samples households/PSUs rather than schools

        cnt_r2_acc: dict[str, list[float]] = {m: [] for m in model_names}

        for m in range(m_eval):
            ym = Y_pvs[:, m]
            oof = {mn: np.zeros(len(ym), dtype=np.float64) for mn in model_names}
            for k in range(n_folds):
                tr = folds != k
                te = folds == k

                m_hlm = HierarchicalLinearModel(l2_reg=1.0).fit(X[tr], ym[tr], w0[tr], school_ids=schools[tr])
                oof["HLM"][te] = m_hlm.predict(X[te])

                m_hf = HonestForestRegressor(
                    n_estimators=80, min_samples_leaf=25, seed=seed + 17 * c_idx + 3 * m + k
                )
                m_hf.fit(X[tr], ym[tr], w0[tr], school_ids=schools[tr])
                oof["HonestForest"][te] = m_hf.predict(X[te])

                m_mlp = TunedMLPRegressor(seed=seed + 23 * c_idx + 5 * m + k)
                m_mlp.fit(X[tr], ym[tr], w0[tr])
                oof["TunedMLP"][te] = m_mlp.predict(X[te])

                m_sgb = StochasticGBDTRegressor(seed=seed + 29 * c_idx + 11 * m + k, n_features=X.shape[1])
                m_sgb.fit(X[tr], ym[tr], w0[tr])
                oof["StochasticGBDT"][te] = m_sgb.predict(X[te])

                # EduStageEnsembleRegressor internally fits regularized HistGBDT, TabResAttnNet, and simplex stack!
                m_ens = EduStageEnsembleRegressor(
                    seed=seed + 31 * c_idx + 7 * m + k,
                    nn_epochs=15,
                )
                m_ens.fit(X[tr], ym[tr], sample_weight=w0[tr], school_ids=schools[tr])
                p_ens, _, p_gb, p_nn = m_ens.predict_components(X[te])
                oof["HistGBDT"][te] = p_gb
                oof["TabResAttnNet"][te] = p_nn
                oof["EduStage_Ensemble"][te] = p_ens

            w_norm = w0 / np.sum(w0)
            agg_y.append(ym)
            agg_w.append(w_norm)
            agg_ses.append(ses)
            agg_folds.append(folds)
            for mn in model_names:
                agg_preds[mn].append(oof[mn])
                _, r2_c = weighted_rmse_r2(ym, oof[mn], w0)
                cnt_r2_acc[mn].append(r2_c)

        per_country_r2[cnt] = {mn: float(np.mean(cnt_r2_acc[mn])) for mn in model_names}

    y_all = np.concatenate(agg_y)
    w_all = np.concatenate(agg_w)
    ses_all = np.concatenate(agg_ses)
    folds_all = np.concatenate(agg_folds)
    n_folds_global = int(np.max(folds_all)) + 1

    summary: dict[str, Any] = {}
    for mn in model_names:
        p_all = np.concatenate(agg_preds[mn])
        rmse, r2_pooled = weighted_rmse_r2(y_all, p_all, w_all)
        ece = ses_decile_calibration_ece(y_all, p_all, ses_all, w_all)
        within_r2 = float(np.mean([per_country_r2[c][mn] for c in per_country_r2]))

        # Compute 5-fold cluster jackknife SEs on RMSE, Pooled R^2, and ECE
        f_rmses, f_r2s, f_eces = [], [], []
        for k in range(n_folds_global):
            fk = folds_all == k
            rk, r2k = weighted_rmse_r2(y_all[fk], p_all[fk], w_all[fk])
            f_rmses.append(rk)
            f_r2s.append(100.0 * r2k)
            f_eces.append(ses_decile_calibration_ece(y_all[fk], p_all[fk], ses_all[fk], w_all[fk]))

        summary[mn] = {
            "weighted_rmse": round(rmse, 4),
            "weighted_rmse_se": round(float(np.std(f_rmses, ddof=1) / np.sqrt(n_folds_global)), 4),
            "weighted_r2_pct": round(100.0 * r2_pooled, 2),
            "weighted_r2_se": round(float(np.std(f_r2s, ddof=1) / np.sqrt(n_folds_global)), 2),
            "within_country_r2_pct": round(100.0 * within_r2, 2),
            "ses_decile_ece": round(ece, 4),
            "ses_decile_ece_se": round(float(np.std(f_eces, ddof=1) / np.sqrt(n_folds_global)), 4),
        }

    return {
        "stage": stage_name,
        "n_pvs_evaluated": int(Y_pvs.shape[1]),
        "models": summary,
        "school_icc_by_country": per_country_icc,
        "country_r2_by_model": per_country_r2,
    }


def cinelli_hazlett_sensitivity(
    tau_est: float,
    se_est: float,
    dof: float,
    X_pair: np.ndarray,
    D_pair: np.ndarray,
    Y_pair: np.ndarray,
    w_pair: np.ndarray,
    benchmark_col_idx: int,
    benchmark_name: str,
    exclude_collinear_cols: list[int] | None = None,
    dml_scale_S: float | None = None,
) -> dict[str, Any]:
    """
    Chernozhukov, Cinelli, Newey, Sharma & Syrgkanis (2022/2024) Nonparametric DML
    Riesz-Representer & Cinelli-Hazlett (2020, JRSS-B) Omitted Variable Bias Sensitivity Analysis
    + VanderWeele & Ding (2017) E-values.

    Fixes three classic pitfalls in complex-survey DML sensitivity analysis:
      1. Uses exact residual-Riesz scale `S = sqrt(E[resid_Y^2] * E[alpha^2])` (or exact WLS
         `sd(Y^{perp D,X}) / sd(D^{perp X})` when `dml_scale_S` is None) rather than plugging
         replicate `dof` into homoskedastic i.i.d. OLS `t^2 / (t^2 + df)` identities.
      2. Computes confidence-bound robustness `RV_{q=1, alpha=0.05}` from the exact Rubin-replicate
         confidence limit `max(|tau| - t_{dof, 0.975} * SE_Rubin, 0) / S`.
      3. Excludes composite indices derived from the benchmark covariate (`exclude_collinear_cols`,
         e.g., excluding `harmonized_ses` when benchmarking `home_books_cat`) alongside country-level
         unadministered covariates so benchmark partial-R^2 values are never collinearly zeroed out.
    """
    t_stat = abs(tau_est) / max(se_est, 1e-12)
    df = max(float(dof), 10.0)

    Y_mat = Y_pair[:, None] if Y_pair.ndim == 1 else Y_pair
    m_pvs = Y_mat.shape[1]

    # Restrict to covariates observed in BOTH groups (D=1 and D=0) and drop collinear composites
    excl_set = set(exclude_collinear_cols or [])
    idx1 = D_pair == 1
    idx0 = D_pair == 0
    shared_cols = set(int(c) for c in select_shared_pair_columns(X_pair[idx1], X_pair[idx0], min_obs_rate=0.20))
    shared_cols.add(int(benchmark_col_idx))

    X_imp, _, _ = prepare_design_with_missing_masks(X_pair)
    n_orig = X_pair.shape[1]
    X_num = X_imp[:, :n_orig]
    w_norm = np.maximum(w_pair, 1e-12)
    w_norm = w_norm / np.mean(w_norm)
    sw = np.sqrt(w_norm)

    keep_cols = [
        c for c in range(n_orig) if (c in shared_cols) and (c != benchmark_col_idx) and (c not in excl_set)
    ]
    Xj = X_num[:, benchmark_col_idx]
    X_minus = np.column_stack([np.ones(len(X_num)), X_num[:, keep_cols]]) if keep_cols else np.ones((len(X_num), 1))
    X_full_ctrl = np.column_stack([X_minus, Xj])
    D_flt = D_pair.astype(np.float64)

    def _residualize_wls(target_vec: np.ndarray, controls: np.ndarray) -> np.ndarray:
        Cw = controls * sw[:, None]
        tw = target_vec * sw
        gram = Cw.T @ Cw + 1e-5 * np.eye(controls.shape[1])
        return tw - Cw @ np.linalg.solve(gram, Cw.T @ tw)

    def _partial_r2_wls(target_vec: np.ndarray, focal_vec: np.ndarray, controls: np.ndarray) -> float:
        res_t = _residualize_wls(target_vec, controls)
        res_f = _residualize_wls(focal_vec, controls)
        denom = float(np.dot(res_t, res_t) * np.dot(res_f, res_f))
        if denom <= 1e-12:
            return 0.0
        corr = float(np.dot(res_t, res_f)) / np.sqrt(denom)
        return min(max(corr**2, 1e-6), 0.95)

    # Compute exact WLS residual ratio sd(Y^{perp D,X}) / sd(D^{perp X}) pooled across all M PVs
    res_d_full = _residualize_wls(D_flt, X_full_ctrl)
    sd_d_perp = float(np.sqrt(np.mean(res_d_full**2)))
    ctrl_full_with_d = np.column_stack([X_full_ctrl, D_flt])
    sd_y_perp_list = []
    r2_yx_list = []
    ctrl_minus_with_d = np.column_stack([X_minus, D_flt])
    for m in range(m_pvs):
        ym = np.where(np.isfinite(Y_mat[:, m]), Y_mat[:, m], float(np.nanmean(Y_mat[:, m])))
        res_y_m = _residualize_wls(ym, ctrl_full_with_d)
        sd_y_perp_list.append(float(np.sqrt(np.mean(res_y_m**2))))
        r2_yx_list.append(_partial_r2_wls(ym, Xj, ctrl_minus_with_d))

    wls_scale_S = float(np.mean(sd_y_perp_list)) / max(sd_d_perp, 1e-6)
    # Use cross-fitted DML Riesz-residual scale S when provided (Chernozhukov et al. 2022 Theorem 1),
    # otherwise exact WLS scale S = sd(Y^{perp D,X}) / sd(D^{perp X})!
    scale_S = float(dml_scale_S) if (dml_scale_S is not None and dml_scale_S > 1e-6) else wls_scale_S

    f_dml = abs(tau_est) / max(scale_S, 1e-8)
    r2_yd_x = (f_dml**2) / (1.0 + f_dml**2)

    def _rv_from_f(f_val: float) -> float:
        if f_val <= 0.0:
            return 0.0
        f2 = f_val**2
        return float(0.5 * (np.sqrt(f2**2 + 4.0 * f2) - f2))

    rv_q1 = _rv_from_f(f_dml)

    t_crit = float(stats.t.ppf(0.975, df=df))
    ci_lower_abs = max(abs(tau_est) - t_crit * se_est, 0.0)
    f_alpha = ci_lower_abs / max(scale_S, 1e-8)
    rv_q1_alpha = _rv_from_f(f_alpha)

    r2_dx_bench = _partial_r2_wls(D_flt, Xj, X_minus)
    r2_yx_bench = float(np.mean(r2_yx_list))

    k_bounds: dict[str, dict[str, float]] = {}
    for k_mult in (1, 2, 3):
        r2_dz = min(k_mult * r2_dx_bench, 0.85)
        r2_yz = min(k_mult * r2_yx_bench, 0.85)
        # Chernozhukov et al. (2022) / Cinelli & Hazlett (2020) bound: |Bias| <= S * sqrt(C_Y^2 * C_D^2 / (1 - C_D^2))
        bf = np.sqrt((r2_yz * r2_dz) / max(1.0 - r2_dz, 1e-6))
        max_bias = float(scale_S * bf)
        adj_est = tau_est - np.sign(tau_est) * max_bias if tau_est != 0 else 0.0
        sign_preserved = bool(np.sign(adj_est) == np.sign(tau_est) and abs(tau_est) > max_bias)
        k_bounds[f"{k_mult}x_{benchmark_name}"] = {
            "r2_dz_partial": round(r2_dz, 4),
            "r2_yz_partial": round(r2_yz, 4),
            "max_abs_bias": round(max_bias, 4),
            "worst_case_estimate": round(float(adj_est), 4),
            "direction_preserved": float(1.0 if sign_preserved else 0.0),
        }

    # VanderWeele & Ding (2017) E-value on pooled standardized outcome SD
    y0_clean = np.where(np.isfinite(Y_mat[:, 0]), Y_mat[:, 0], float(np.nanmean(Y_mat[:, 0])))
    sigma_y = float(np.sqrt(np.average((y0_clean - np.average(y0_clean, weights=w_norm)) ** 2, weights=w_norm)))
    cohen_d = abs(tau_est) / max(sigma_y, 1e-8)
    rr_equiv = float(np.exp(0.91 * cohen_d))
    e_val = float(rr_equiv + np.sqrt(max(rr_equiv * (rr_equiv - 1.0), 0.0)))

    ci_bound_d = ci_lower_abs / max(sigma_y, 1e-8)
    rr_ci = float(np.exp(0.91 * ci_bound_d))
    e_val_ci = float(rr_ci + np.sqrt(max(rr_ci * (rr_ci - 1.0), 0.0))) if ci_bound_d > 0 else 1.0

    return {
        "estimate": round(tau_est, 4),
        "se": round(se_est, 4),
        "t_stat": round(t_stat, 3),
        "dml_sensitivity_scale_S": round(scale_S, 4),
        "wls_sensitivity_scale_S": round(wls_scale_S, 4),
        "partial_r2_yd_given_x": round(r2_yd_x, 4),
        "robustness_value_q1_pct": round(100.0 * rv_q1, 2),
        "robustness_value_q1_alpha05_pct": round(100.0 * rv_q1_alpha, 2),
        "e_value_point": round(e_val, 3),
        "e_value_ci95": round(e_val_ci, 3),
        "benchmark_covariate": benchmark_name,
        "observed_benchmark_r2_d": round(r2_dx_bench, 4),
        "observed_benchmark_r2_y": round(r2_yx_bench, 4),
        "confounder_multipliers": k_bounds,
    }


def evaluate_temporal_stability(
    wave_a_name: str,
    wave_b_name: str,
    cf_matrix_a: dict[str, Any],
    cf_matrix_b: dict[str, Any],
    origin_cnt: str = "USA",
) -> dict[str, Any]:
    """Compare counterfactual institutional regime effects across pre- and post-shock survey waves."""
    countries = cf_matrix_a["countries"]
    vec_a_all: list[float] = []
    vec_b_all: list[float] = []
    for c in countries:
        for cp in countries:
            vec_a_all.append(float(cf_matrix_a["doubly_robust"][c][cp]["estimate"]))
            vec_b_all.append(float(cf_matrix_b["doubly_robust"][c][cp]["estimate"]))

    arr_a = np.asarray(vec_a_all)
    arr_b = np.asarray(vec_b_all)
    pearson_25 = float(np.corrcoef(arr_a, arr_b)[0, 1])
    spearman_25 = float(stats.spearmanr(arr_a, arr_b).statistic)
    mad_25 = float(np.mean(np.abs(arr_b - arr_a)))

    origin_effects: dict[str, dict[str, float]] = {}
    targets = [c for c in countries if c != origin_cnt]
    eff_a = []
    eff_b = []
    for cp in targets:
        ea = float(cf_matrix_a["decompositions"][origin_cnt][cp]["institutional_effect"])
        eb = float(cf_matrix_b["decompositions"][origin_cnt][cp]["institutional_effect"])
        eff_a.append(ea)
        eff_b.append(eb)
        origin_effects[cp] = {
            wave_a_name: round(ea, 4),
            wave_b_name: round(eb, 4),
            "drift": round(eb - ea, 4),
        }

    rank_corr_origin = float(stats.spearmanr([0.0] + eff_a, [0.0] + eff_b).statistic)

    return {
        "wave_a": wave_a_name,
        "wave_b": wave_b_name,
        "matrix_25cell_pearson_r": round(pearson_25, 4),
        "matrix_25cell_spearman_rho": round(spearman_25, 4),
        "matrix_25cell_mean_abs_drift_sd": round(mad_25, 4),
        "origin_ranking_spearman_rho": round(rank_corr_origin, 4),
        "origin_institutional_effects": origin_effects,
    }
