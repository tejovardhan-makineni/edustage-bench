#!/usr/bin/env python3
"""
Pillar 2: Counterfactual Cross-Country Distribution Transport (Doubly-Robust Causal ML / DML).

Estimates the 5x5 Counterfactual Transport Matrix:
    mu_{c -> c'} = E_{X ~ P_c}[ Y^{(c')} ]

Implements:
  - School-Clustered 5-Fold Cross-Fitted Doubly-Robust AIPW / DML Oaxaca-Blinder Decomposition
    using `EduStageEnsembleRegressor` (`Ridge + HistGBDT + TabResAttnNet`) fitted genuinely on
    EVERY Plausible Value draw `m = 1..M` (zero PV1 neural reuse!).
  - Pairwise Shared-Covariate Positivity Safeguard (`select_shared_pair_columns`): excludes
    covariates unadministered at the country level (e.g., US TIMSS `parent_educ_3` = 100% NaN)
    so administrative missingness never causes propensity collapse.
  - Exact propagation of M Plausible Values and R Replicate Weights (with per-country `design_dof`)
    for both Institutional Regime Effects (`Delta^inst`) and Compositional Endowment Effects (`Delta^comp`),
    plus Crump-Imbens `[0.10, 0.90]` overlap-trimmed sensitivity estimates.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold, KFold

from src.data.survey_stats import RubinEstimate, combine_plausible_values, weighted_mean_matrix
from src.models.tabular_learners import (
    EduStageEnsembleRegressor,
    fit_calibrated_propensity_oof,
    prepare_design_with_missing_masks,
    select_shared_pair_columns,
)


def make_cluster_folds(n: int, groups: np.ndarray | None, n_folds: int = 5, seed: int = 2027) -> np.ndarray:
    """Assign school-cluster-disjoint fold IDs in {0, ..., n_folds-1}."""
    folds = np.zeros(n, dtype=int)
    if groups is not None:
        g_str = np.asarray(groups).astype(str)
        n_uniq = len(np.unique(g_str))
        if n_uniq >= n_folds * 2:
            gkf = GroupKFold(n_splits=n_folds)
            for k, (_, te) in enumerate(gkf.split(np.zeros(n), groups=g_str)):
                folds[te] = k
            return folds
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(kf.split(np.zeros(n))):
        folds[te] = k
    return folds


def _fit_country_models_on_cols(
    X_full: np.ndarray,
    Y_pvs: np.ndarray,
    w0: np.ndarray,
    folds: np.ndarray,
    school_ids: np.ndarray | None,
    col_indices: tuple[int, ...],
    n_folds: int = 5,
    seed: int = 2027,
) -> dict[str, Any]:
    """Fit school-clustered cross-fitted `EduStageEnsembleRegressor` across ALL M Plausible Values on `col_indices`."""
    X = X_full[:, list(col_indices)]
    w = np.maximum(w0, 1e-12)
    n, m_pvs = Y_pvs.shape

    oof_preds = np.zeros((n, m_pvs), dtype=np.float64)
    oof_linear = np.zeros((n, m_pvs), dtype=np.float64)
    fold_ensembles: list[list[EduStageEnsembleRegressor]] = [[] for _ in range(m_pvs)]
    linear_models: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    stack_weights_acc: list[np.ndarray] = []

    for m in range(m_pvs):
        ym = Y_pvs[:, m]
        # Handle rare NaN outcome rows in secondary domain (e.g., 5 reading rows in PISA 2022)
        valid_y = np.isfinite(ym)
        ym_clean = np.where(valid_y, ym, float(np.average(ym[valid_y], weights=w[valid_y])))

        for k in range(n_folds):
            tr = (folds != k) & valid_y
            te = folds == k
            s_tr = school_ids[tr] if school_ids is not None else None
            ens = EduStageEnsembleRegressor(seed=seed + 37 * m + k, nn_epochs=15)
            ens.fit(X[tr], ym_clean[tr], sample_weight=w[tr], school_ids=s_tr)
            oof_preds[te, m] = ens.predict(X[te])
            fold_ensembles[m].append(ens)
            stack_weights_acc.append(ens.weights_)

        X_aug, cm, cs = prepare_design_with_missing_masks(X)
        X_des = np.column_stack([np.ones(n), X_aug])
        sw = np.sqrt((w / np.mean(w)) * valid_y.astype(np.float64))
        Xw = X_des * sw[:, None]
        yw = ym_clean * sw
        gram = Xw.T @ Xw + 1e-4 * np.eye(X_des.shape[1])
        beta = np.linalg.solve(gram, Xw.T @ yw)
        oof_linear[:, m] = X_des @ beta
        linear_models.append((beta, cm, cs))

    mean_stack_w = np.mean(np.vstack(stack_weights_acc), axis=0).tolist() if stack_weights_acc else [0.33, 0.33, 0.34]
    return {
        "col_indices": col_indices,
        "oof_preds": oof_preds,
        "oof_linear": oof_linear,
        "fold_ensembles": fold_ensembles,
        "linear_models": linear_models,
        "mean_stack_weights": mean_stack_w,
    }


def resolve_pair_design_matrices(
    d_a: dict[str, Any],
    d_b: dict[str, Any],
    min_obs_rate: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, str, tuple[int, ...]]:
    """
    Resolve aligned covariate matrices `(X_a, X_b, variant, shared_col_indices)` for country pair `(a, b)`.
    When one country omits parent-questionnaire items (e.g., US TIMSS omitting ASH `ASDHEDUP`/`ASBGHRL`
    so column 3 `parent_educ_3` is < 20% observed) and `X_student_ses` is available, BOTH countries
    condition on the shared 2-item student-reported SES composite (`X_student_ses`) so covariate
    measurement structure is strictly identical across regimes.
    """
    Xa = d_a["X"]
    Xb = d_b["X"]
    shared = tuple(int(i) for i in select_shared_pair_columns(Xa, Xb, min_obs_rate=min_obs_rate))
    if (
        "X_student_ses" in d_a
        and "X_student_ses" in d_b
        and Xa.shape[1] >= 5
        and (3 not in shared)
    ):
        Xa_s = d_a["X_student_ses"]
        Xb_s = d_b["X_student_ses"]
        shared_s = tuple(int(i) for i in select_shared_pair_columns(Xa_s, Xb_s, min_obs_rate=min_obs_rate))
        return Xa_s, Xb_s, "student_ses", shared_s
    return Xa, Xb, "full", shared


def fit_cross_fitted_country_outcomes(
    country_data: dict[str, dict[str, Any]],
    n_folds: int = 5,
    seed: int = 2027,
) -> dict[Any, dict[str, Any]]:
    """
    Cache cross-fitted outcome models for every `(target_country, variant, shared_col_tuple)` required by
    any country pair `(c, c')`, guaranteeing zero survey-omission positivity traps, identical pairwise SES
    measurement structure, and 100% per-PV fitting.
    Also exposes `models[(cnt, full_cols)]` and `models[cnt]` for convenience.
    """
    cache: dict[Any, dict[str, Any]] = {}
    countries = list(country_data.keys())

    # Collect required (variant, column_subset) pairs per target country c'
    needed_subsets: dict[str, set[tuple[str, tuple[int, ...]]]] = {c: set() for c in countries}
    for c in countries:
        d_c = country_data[c]
        full_tup = tuple(range(d_c["X"].shape[1]))
        needed_subsets[c].add(("full", full_tup))
        for orig in countries:
            if orig == c:
                continue
            _, _, variant, shared = resolve_pair_design_matrices(country_data[orig], d_c, min_obs_rate=0.20)
            needed_subsets[c].add((variant, shared))

    for idx_c, cnt in enumerate(countries):
        d = country_data[cnt]
        full_tup = tuple(range(d["X"].shape[1]))
        for sub_idx, (variant, col_tup) in enumerate(sorted(needed_subsets[cnt])):
            X_mat = d["X_student_ses"] if variant == "student_ses" else d["X"]
            fit_obj = _fit_country_models_on_cols(
                X_mat,
                d["Y_pvs"],
                d["w0"],
                d["folds"],
                d.get("school_ids"),
                col_tup,
                n_folds=n_folds,
                seed=seed + 100 * idx_c + 13 * sub_idx,
            )
            cache[(cnt, variant, col_tup)] = fit_obj
            if variant == "full":
                cache[(cnt, col_tup)] = fit_obj
                if col_tup == full_tup:
                    cache[cnt] = fit_obj
    return cache


def predict_cross_country_outcome(
    target_cnt_model: dict[str, Any],
    X_origin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict E[Y^{(c')} | X_origin] across all M Plausible Values for stacked ML ensemble and linear baseline."""
    cols = list(target_cnt_model["col_indices"])
    Xo = X_origin[:, cols]
    fold_ensembles = target_cnt_model["fold_ensembles"]
    m_pvs = len(fold_ensembles)
    n = len(Xo)
    ml_preds = np.zeros((n, m_pvs), dtype=np.float64)
    lin_preds = np.zeros((n, m_pvs), dtype=np.float64)

    for m in range(m_pvs):
        k_folds = len(fold_ensembles[m])
        acc = np.zeros(n, dtype=np.float64)
        for ens in fold_ensembles[m]:
            acc += ens.predict(Xo)
        ml_preds[:, m] = acc / float(k_folds)

        beta, cm, cs = target_cnt_model["linear_models"][m]
        X_aug, _, _ = prepare_design_with_missing_masks(Xo, cm, cs)
        X_des = np.column_stack([np.ones(n), X_aug])
        lin_preds[:, m] = X_des @ beta

    return ml_preds, lin_preds


def estimate_counterfactual_matrix(
    country_data: dict[str, dict[str, Any]],
    countries_order: list[str],
    n_folds: int = 5,
    seed: int = 2027,
) -> dict[str, Any]:
    """
    Compute the full 5x5 Counterfactual Transport Matrix `mu_{c -> c'}` with exact
    Rubin Plausible-Value + Independent Two-Country Replicate-Weight Variance,
    shared-covariate positivity protection, exact endowment SEs, and Crump `[0.10, 0.90]` overlap check.
    """
    models = fit_cross_fitted_country_outcomes(country_data, n_folds=n_folds, seed=seed)

    matrix_dr: dict[str, dict[str, Any]] = {c: {} for c in countries_order}
    matrix_gcomp: dict[str, dict[str, float]] = {c: {} for c in countries_order}
    matrix_ipw: dict[str, dict[str, float]] = {c: {} for c in countries_order}
    matrix_oaxaca_lin: dict[str, dict[str, float]] = {c: {} for c in countries_order}
    decompositions: dict[str, dict[str, Any]] = {c: {} for c in countries_order}
    overlap_diagnostics: dict[str, dict[str, float]] = {c: {} for c in countries_order}
    crump_overlap_effects: dict[str, dict[str, float]] = {c: {} for c in countries_order}
    riesz_diagnostics: dict[str, dict[str, dict[str, float]]] = {c: {} for c in countries_order}

    prop_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for i_c, c_a in enumerate(countries_order):
        for c_b in countries_order[i_c + 1 :]:
            da, db = country_data[c_a], country_data[c_b]
            Xa_p, Xb_p, _, _ = resolve_pair_design_matrices(da, db, min_obs_rate=0.20)
            e_a_on_a, e_a_on_b = fit_calibrated_propensity_oof(
                Xa_p, da["w0"], Xb_p, db["w0"], da["folds"], db["folds"], n_folds=n_folds, seed=seed
            )
            prop_cache[(c_a, c_b)] = (e_a_on_a, e_a_on_b)
            prop_cache[(c_b, c_a)] = (1.0 - e_a_on_b, 1.0 - e_a_on_a)

    factual_by_cnt: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, RubinEstimate]] = {}
    for c in countries_order:
        dc = country_data[c]
        Yc = dc["Y_pvs"]
        w0 = dc["w0"][:, None]
        wrep = dc["w_rep"]
        rfac = float(dc["rep_factor"])
        dof_c = float(dc.get("design_dof", max(wrep.shape[1] - 1, 20)))

        mu0 = weighted_mean_matrix(Yc, w0)[:, 0]
        murep = weighted_mean_matrix(Yc, wrep)
        u_vars = rfac * np.sum((murep - mu0[:, None]) ** 2, axis=1)
        rub = combine_plausible_values(mu0, u_vars, dof_complete=dof_c)
        factual_by_cnt[c] = (mu0, murep, u_vars, rub)

    for c in countries_order:
        dc = country_data[c]
        Xc, Yc, wc0, wcrep, rfac_c = dc["X"], dc["Y_pvs"], dc["w0"], dc["w_rep"], float(dc["rep_factor"])
        dof_c = float(dc.get("design_dof", max(wcrep.shape[1] - 1, 20)))
        mu_cc_pvs, murep_cc, _, rub_cc = factual_by_cnt[c]

        for cp in countries_order:
            if c == cp:
                matrix_dr[c][cp] = rub_cc.to_dict()
                matrix_gcomp[c][cp] = rub_cc.estimate
                matrix_ipw[c][cp] = rub_cc.estimate
                matrix_oaxaca_lin[c][cp] = rub_cc.estimate
                overlap_diagnostics[c][cp] = 1.0
                crump_overlap_effects[c][cp] = 0.0
                decompositions[c][cp] = {
                    "raw_gap": 0.0,
                    "raw_gap_se": 0.0,
                    "institutional_effect": 0.0,
                    "institutional_se": 0.0,
                    "institutional_ci": [0.0, 0.0],
                    "institutional_p": 1.0,
                    "compositional_effect": 0.0,
                    "compositional_se": 0.0,
                    "compositional_ci": [0.0, 0.0],
                    "crump_trimmed_institutional_effect": 0.0,
                }
                continue

            dcp = country_data[cp]
            Xcp, Ycp, wcp0, wcprep, rfac_cp = (
                dcp["X"],
                dcp["Y_pvs"],
                dcp["w0"],
                dcp["w_rep"],
                float(dcp["rep_factor"]),
            )
            dof_cp = float(dcp.get("design_dof", max(wcprep.shape[1] - 1, 20)))
            dof_pair = max(min(dof_c, dof_cp), 15.0)
            mu_cp_pvs, murep_cp, _, rub_cp = factual_by_cnt[cp]

            Xc_pair, Xcp_pair, variant, shared_tup = resolve_pair_design_matrices(dc, dcp, min_obs_rate=0.20)
            tgt_model = models[(cp, variant, shared_tup)]
            orig_model = models[(c, variant, shared_tup)]

            g_on_c, lin_on_c = predict_cross_country_outcome(tgt_model, Xc_pair)
            g_oof_cp = tgt_model["oof_preds"]
            resid_cp = Ycp - g_oof_cp

            e_on_c, e_on_cp = prop_cache[(c, cp)]
            odds_cp = e_on_cp / np.maximum(1.0 - e_on_cp, 1e-4)
            w_odds0 = wcp0 * odds_cp
            ess_ratio = float((np.sum(w_odds0) ** 2) / max(np.sum(w_odds0**2) * len(wcp0), 1e-12))
            overlap_diagnostics[c][cp] = ess_ratio

            # Store exact cross-fitted Riesz-representer & residual variance moments for Chernozhukov DML OVB bounds
            resid_c_oof = Yc - orig_model["oof_preds"]
            wc_prob = wc0 / np.sum(wc0)
            wcp_prob = wcp0 / np.sum(wcp0)
            # In equal-weighted 2-country pool (0.5 c, 0.5 c'), Riesz representer for Delta^inst_{c -> c'}
            # has alpha = -2 on i in c (weight 0.5*wc_prob) and alpha = +2*odds / E_{c'}[odds] on j in c' (weight 0.5*wcp_prob)
            mean_odds_cp = float(np.sum(wcp_prob * odds_cp))
            alpha_sq_pool = 0.5 * (4.0) + 0.5 * float(np.sum(wcp_prob * ((2.0 * odds_cp / max(mean_odds_cp, 1e-8)) ** 2)))
            sigma2_resid_pool = float(
                np.mean(
                    0.5 * np.sum(wc_prob[:, None] * (resid_c_oof**2), axis=0)
                    + 0.5 * np.sum(wcp_prob[:, None] * (resid_cp**2), axis=0)
                )
            )
            riesz_diagnostics[c][cp] = {
                "riesz_second_moment": alpha_sq_pool,
                "residual_y_second_moment": sigma2_resid_pool,
                "dml_sensitivity_scale_S": float(np.sqrt(max(alpha_sq_pool * sigma2_resid_pool, 1e-12))),
                "n_shared_features": float(len(shared_tup)),
            }

            # Crump, Hotz, Imbens & Mitnik (2009) [0.10, 0.90] overlap-trimmed institutional contrast
            in_ov_c = (e_on_c >= 0.10) & (e_on_c <= 0.90)
            in_ov_cp = (e_on_cp >= 0.10) & (e_on_cp <= 0.90)
            if np.sum(in_ov_c) >= 25 and np.sum(in_ov_cp) >= 25:
                t1_ov = weighted_mean_matrix(g_on_c[in_ov_c] - Yc[in_ov_c], wc0[in_ov_c, None])[:, 0]
                t2_ov = weighted_mean_matrix(resid_cp[in_ov_cp], w_odds0[in_ov_cp, None])[:, 0]
                crump_est = float(np.mean(t1_ov + t2_ov))
            else:
                # Smooth overlap-weighted ATO: h(x) = e(x)(1 - e(x))
                ow_c = wc0 * e_on_c * (1.0 - e_on_c)
                ow_cp = wcp0 * e_on_cp * (1.0 - e_on_cp)
                t1_ov = weighted_mean_matrix(g_on_c - Yc, ow_c[:, None])[:, 0]
                t2_ov = weighted_mean_matrix(resid_cp, ow_cp[:, None])[:, 0]
                crump_est = float(np.mean(t1_ov + t2_ov))
            crump_overlap_effects[c][cp] = crump_est

            term1_0 = weighted_mean_matrix(g_on_c, wc0[:, None])[:, 0]
            term2_0 = weighted_mean_matrix(resid_cp, w_odds0[:, None])[:, 0]
            dr_pvs = term1_0 + term2_0

            ipw_pvs = weighted_mean_matrix(Ycp, w_odds0[:, None])[:, 0]
            lin_pvs = weighted_mean_matrix(lin_on_c, wc0[:, None])[:, 0]

            term1_rep = weighted_mean_matrix(g_on_c, wcrep)
            var_c = rfac_c * np.sum((term1_rep - term1_0[:, None]) ** 2, axis=1)

            w_odds_rep = wcprep * odds_cp[:, None]
            term2_rep = weighted_mean_matrix(resid_cp, w_odds_rep)
            var_cp = rfac_cp * np.sum((term2_rep - term2_0[:, None]) ** 2, axis=1)

            rub_dr = combine_plausible_values(dr_pvs, var_c + var_cp, dof_complete=dof_pair)

            # Institutional Regime Effect Delta_inst(c -> c') = mu_{c -> c'} - mu_{c -> c}
            diff_c_0 = term1_0 - mu_cc_pvs
            diff_c_rep = term1_rep - murep_cc
            var_inst_c = rfac_c * np.sum((diff_c_rep - diff_c_0[:, None]) ** 2, axis=1)
            inst_pvs = dr_pvs - mu_cc_pvs
            rub_inst = combine_plausible_values(inst_pvs, var_inst_c + var_cp, dof_complete=dof_pair, null_value=0.0)

            # Compositional Endowment Effect Delta_comp(c -> c') = mu_{c' -> c'} - mu_{c -> c'}
            # Captures exact target-country replicate covariance between factual mu_{c'} and DR residual term2!
            diff_cp_0 = mu_cp_pvs - term2_0
            diff_cp_rep = murep_cp - term2_rep
            var_comp_cp = rfac_cp * np.sum((diff_cp_rep - diff_cp_0[:, None]) ** 2, axis=1)
            comp_pvs = mu_cp_pvs - dr_pvs
            rub_comp = combine_plausible_values(comp_pvs, var_c + var_comp_cp, dof_complete=dof_pair, null_value=0.0)

            # Raw bilateral gap mu_{c' -> c'} - mu_{c -> c}
            raw_pvs = mu_cp_pvs - mu_cc_pvs
            var_raw = factual_by_cnt[cp][2] + factual_by_cnt[c][2]
            rub_raw = combine_plausible_values(raw_pvs, var_raw, dof_complete=dof_pair, null_value=0.0)

            matrix_dr[c][cp] = rub_dr.to_dict()
            matrix_gcomp[c][cp] = float(np.mean(term1_0))
            matrix_ipw[c][cp] = float(np.mean(ipw_pvs))
            matrix_oaxaca_lin[c][cp] = float(np.mean(lin_pvs))
            decompositions[c][cp] = {
                "raw_gap": rub_raw.estimate,
                "raw_gap_se": rub_raw.se,
                "institutional_effect": rub_inst.estimate,
                "institutional_se": rub_inst.se,
                "institutional_ci": [rub_inst.ci_low, rub_inst.ci_high],
                "institutional_p": rub_inst.p_value,
                "institutional_df": rub_inst.df,
                "compositional_effect": rub_comp.estimate,
                "compositional_se": rub_comp.se,
                "compositional_ci": [rub_comp.ci_low, rub_comp.ci_high],
                "crump_trimmed_institutional_effect": round(crump_est, 4),
            }

    return {
        "countries": countries_order,
        "doubly_robust": matrix_dr,
        "g_computation": matrix_gcomp,
        "ipw_hajek": matrix_ipw,
        "parametric_oaxaca": matrix_oaxaca_lin,
        "decompositions": decompositions,
        "overlap_ess_ratio": overlap_diagnostics,
        "crump_overlap_trimmed": crump_overlap_effects,
        "riesz_diagnostics": riesz_diagnostics,
    }
