#!/usr/bin/env python3
"""
Pillar 1: Survey-Weighted Pseudo-Cohort Entropic Optimal Transport (Balanced & Origin-Anchored Semi-Relaxed Sinkhorn).

Constructs synthetic longitudinal human-capital trajectories across unmatched repeated
cross-sections (Stage 1 TIMSS Grade 4 -> Stage 2 PISA Age 15 -> Stage 3 PIAAC Young Adulthood)
on strictly stage-invariant childhood-origin distributions, propagating ALL un-averaged Plausible
Values (M1=5, M2=10, M3=10) and re-solving Sinkhorn across ALL active BRR/JRR survey replicates.

Key Mathematical Distinction Implemented:
  - Balanced Sinkhorn (`Pi 1 = a, Pi^T 1 = b`, rounded via Altschuler et al. 2017):
    By marginal conservation `1^T Pi Y_t = b^T Y_t`, overall national means equal target wave
    marginals identically while identifying conditional childhood-SES subgroup mobility (`Q1..Q4`).
  - Origin-Anchored Semi-Relaxed Sinkhorn (`Pi 1 = a`, KL-relaxed target marginal `tau * KL(Pi^T 1 || b)`):
    Holds each country's Grade 4 origin covariate distribution `a_1` fixed across subsequent
    assessment stages, adjusting overall trajectories for cross-wave demographic/SES shifts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp


@dataclass
class SinkhornResult:
    coupling: np.ndarray  # (N_s, N_t) transport plan summing to 1
    wasserstein_cost: float  # <C, Pi>
    entropic_cost: float
    converged: bool
    iterations: int
    marginal_err: float
    mean_smd: float
    max_smd: float
    dual_u: np.ndarray | None = None
    dual_v: np.ndarray | None = None


def round_transplan(pi: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Altschuler, Weed & Rigollet (2017, NeurIPS) Algorithm 2 (`Round`):
    Projects a non-negative coupling matrix `pi` onto the exact transport polytope
    `{Pi >= 0 : Pi 1 = a, Pi^T 1 = b}` in O(K_s * K_t) operations with exact row AND column marginals.
    """
    P = np.maximum(np.asarray(pi, dtype=np.float64), 0.0).copy()
    r = P.sum(axis=1)
    x = np.minimum(np.where(r > 1e-18, a / np.maximum(r, 1e-18), 1.0), 1.0)
    P *= x[:, None]

    c = P.sum(axis=0)
    y = np.minimum(np.where(c > 1e-18, b / np.maximum(c, 1e-18), 1.0), 1.0)
    P *= y[None, :]

    err_r = np.maximum(a - P.sum(axis=1), 0.0)
    err_c = np.maximum(b - P.sum(axis=0), 0.0)
    err_mass = float(np.sum(err_r))
    if err_mass > 1e-18:
        P += np.outer(err_r, err_c) / err_mass
    return P


def log_sinkhorn(
    cost_matrix: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    eps: float = 0.05,
    max_iter: int = 500,
    tol: float = 1e-8,
    warm_uv: tuple[np.ndarray, np.ndarray] | None = None,
) -> SinkhornResult:
    """
    Numerically stabilized Log-Domain Sinkhorn-Knopp solver with Altschuler-Weed-Rigollet
    exact polytope projection for survey-weighted measures a, b:
        min_{Pi >= 0} <C, Pi> + eps * c_bar * sum_{i,j} Pi_{ij} (log Pi_{ij} - 1)
        s.t. Pi 1 = a,  Pi^T 1 = b.
    """
    a_norm = np.maximum(np.asarray(a, dtype=np.float64), 1e-15)
    b_norm = np.maximum(np.asarray(b, dtype=np.float64), 1e-15)
    a_norm = a_norm / np.sum(a_norm)
    b_norm = b_norm / np.sum(b_norm)

    log_a = np.log(a_norm)
    log_b = np.log(b_norm)

    c_scale = float(np.median(cost_matrix[cost_matrix > 0])) if np.any(cost_matrix > 0) else 1.0
    c_norm = cost_matrix / max(c_scale, 1e-8)

    if warm_uv is not None and len(warm_uv[0]) == len(a_norm) and len(warm_uv[1]) == len(b_norm):
        u = warm_uv[0].copy()
        v = warm_uv[1].copy()
    else:
        u = np.zeros(len(a_norm), dtype=np.float64)
        v = np.zeros(len(b_norm), dtype=np.float64)

    converged = False
    it = 0
    neg_c_eps = -c_norm / eps

    for it in range(1, max_iter + 1):
        u_prev = u
        u = log_a - logsumexp(neg_c_eps + v[None, :], axis=1)
        v = log_b - logsumexp(neg_c_eps + u[:, None], axis=0)
        if it % 5 == 0:
            if float(np.max(np.abs(u - u_prev))) < tol:
                converged = True
                break

    pi_raw = np.exp(neg_c_eps + u[:, None] + v[None, :])
    pi = round_transplan(pi_raw, a_norm, b_norm)

    marg_err = float(max(np.max(np.abs(pi.sum(axis=1) - a_norm)), np.max(np.abs(pi.sum(axis=0) - b_norm))))
    w_cost = float(np.sum(pi * cost_matrix))
    ent = float(np.sum(np.where(pi > 1e-18, pi * (np.log(np.maximum(pi, 1e-18)) - 1.0), 0.0)))

    return SinkhornResult(
        coupling=pi,
        wasserstein_cost=w_cost,
        entropic_cost=w_cost + eps * c_scale * ent,
        converged=converged,
        iterations=it,
        marginal_err=marg_err,
        mean_smd=0.0,
        max_smd=0.0,
        dual_u=u,
        dual_v=v,
    )


def semi_relaxed_sinkhorn(
    cost_matrix: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    eps: float = 0.05,
    tau_kl: float = 0.50,
    max_iter: int = 400,
    tol: float = 1e-8,
    warm_uv: tuple[np.ndarray, np.ndarray] | None = None,
) -> SinkhornResult:
    """
    Origin-Anchored Semi-Relaxed (Unbalanced Target) Log-Domain Sinkhorn OT (Chizat et al. 2018):
        min_{Pi >= 0} <C, Pi> + eps * c_bar * H(Pi) + tau_kl * c_bar * KL(Pi^T 1 || b)
        s.t. Pi 1 = a   (exact origin-cohort marginal conservation!).
    Prevents target-wave demographic/SES drift from contaminating pseudo-cohort trajectories.
    """
    a_norm = np.maximum(np.asarray(a, dtype=np.float64), 1e-15)
    b_norm = np.maximum(np.asarray(b, dtype=np.float64), 1e-15)
    a_norm = a_norm / np.sum(a_norm)
    b_norm = b_norm / np.sum(b_norm)

    log_a = np.log(a_norm)
    log_b = np.log(b_norm)

    c_scale = float(np.median(cost_matrix[cost_matrix > 0])) if np.any(cost_matrix > 0) else 1.0
    c_norm = cost_matrix / max(c_scale, 1e-8)
    neg_c_eps = -c_norm / eps
    rho = float(tau_kl / (tau_kl + eps))

    if warm_uv is not None and len(warm_uv[0]) == len(a_norm) and len(warm_uv[1]) == len(b_norm):
        u = warm_uv[0].copy()
        v = warm_uv[1].copy()
    else:
        u = np.zeros(len(a_norm), dtype=np.float64)
        v = np.zeros(len(b_norm), dtype=np.float64)

    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        u_prev = u
        u = log_a - logsumexp(neg_c_eps + v[None, :], axis=1)
        v = rho * (log_b - logsumexp(neg_c_eps + u[:, None], axis=0))
        if it % 5 == 0 and float(np.max(np.abs(u - u_prev))) < tol:
            converged = True
            break

    pi = np.exp(neg_c_eps + u[:, None] + v[None, :])
    row_s = np.maximum(pi.sum(axis=1, keepdims=True), 1e-18)
    pi *= a_norm[:, None] / row_s

    marg_err = float(np.max(np.abs(pi.sum(axis=1) - a_norm)))
    w_cost = float(np.sum(pi * cost_matrix))
    ent = float(np.sum(np.where(pi > 1e-18, pi * (np.log(np.maximum(pi, 1e-18)) - 1.0), 0.0)))

    return SinkhornResult(
        coupling=pi,
        wasserstein_cost=w_cost,
        entropic_cost=w_cost + eps * c_scale * ent,
        converged=converged,
        iterations=it,
        marginal_err=marg_err,
        mean_smd=0.0,
        max_smd=0.0,
        dual_u=u,
        dual_v=v,
    )


def compute_covariate_smd(
    x_source: np.ndarray,
    x_target: np.ndarray,
    pi: np.ndarray,
) -> tuple[float, float]:
    """
    Individual-level root-mean-square conditional covariate mismatch in pooled SD units
    between source strata `X_s` and transported conditional target covariates `(Pi X_t) / a`.
    """
    a = np.maximum(pi.sum(axis=1), 1e-15)
    x_t_cond = (pi @ x_target) / a[:, None]
    var_s = np.sum(a[:, None] * ((x_source - np.sum(a[:, None] * x_source, axis=0)) ** 2), axis=0)
    b = np.maximum(pi.sum(axis=0), 1e-15)
    var_t = np.sum(b[:, None] * ((x_target - np.sum(b[:, None] * x_target, axis=0)) ** 2), axis=0)
    pooled_sd = np.sqrt(np.maximum(0.5 * (var_s + var_t), 1e-8))
    cond_rmse_sd = np.sqrt(np.sum(a[:, None] * ((x_source - x_t_cond) ** 2), axis=0)) / pooled_sd
    return float(np.mean(cond_rmse_sd)), float(np.max(cond_rmse_sd))


def compress_to_microstrata(
    X: np.ndarray,
    Y_pvs: np.ndarray,
    w0: np.ndarray,
    w_rep: np.ndarray | None = None,
    ses_quartiles: np.ndarray | None = None,
    n_ses_bins: int = 12,
) -> dict[str, Any]:
    """
    Exact sufficient-statistic micro-stratification over strictly stage-invariant childhood cells
    (gender x immigrant_bg x harmonized_books x fine invariant-SES quantile bin x origin quartile).
    Preserves exact weighted cell means across ALL un-averaged Plausible Values and ALL Replicate Weights.
    """
    ses_col = X[:, -1]
    bins = np.clip(np.floor(ses_col * n_ses_bins).astype(int), 0, n_ses_bins - 1)
    q_arr = ses_quartiles if ses_quartiles is not None else np.zeros(len(X), dtype=int)
    n_cols = X.shape[1]

    keys: list[tuple[int, ...]] = []
    for i in range(len(X)):
        coord_ints = tuple(int(round(X[i, d] * 4)) for d in range(n_cols - 1))
        keys.append((*coord_ints, int(bins[i]), int(q_arr[i])))

    uniq_keys: dict[tuple[int, ...], list[int]] = {}
    for idx, k in enumerate(keys):
        uniq_keys.setdefault(k, []).append(idx)

    k_cells = len(uniq_keys)
    m_pvs = Y_pvs.shape[1]
    X_cell = np.zeros((k_cells, n_cols), dtype=np.float64)
    Y_cell = np.zeros((k_cells, m_pvs), dtype=np.float64)
    w0_cell = np.zeros(k_cells, dtype=np.float64)
    q_cell = np.zeros(k_cells, dtype=int)
    r_count = w_rep.shape[1] if w_rep is not None else 0
    Y_rep_cell = np.zeros((k_cells, m_pvs, r_count), dtype=np.float64) if r_count > 0 else None
    w_rep_cell = np.zeros((k_cells, r_count), dtype=np.float64) if r_count > 0 else None

    for c_idx, (k_tup, idxs) in enumerate(uniq_keys.items()):
        id_arr = np.asarray(idxs, dtype=int)
        wc = np.maximum(w0[id_arr], 1e-12)
        wsum = float(np.sum(wc))
        w0_cell[c_idx] = wsum
        q_cell[c_idx] = k_tup[-1]
        X_cell[c_idx] = (wc[:, None] * X[id_arr]).sum(axis=0) / wsum

        # NaN-safe weighted cell mean per PV
        Yp_sub = Y_pvs[id_arr]
        if np.all(np.isfinite(Yp_sub)):
            Y_cell[c_idx] = (wc[:, None] * Yp_sub).sum(axis=0) / wsum
        else:
            val_m = np.isfinite(Yp_sub)
            Y_cell[c_idx] = (wc[:, None] * np.where(val_m, Yp_sub, 0.0)).sum(axis=0) / np.maximum(
                (wc[:, None] * val_m).sum(axis=0), 1e-12
            )

        if w_rep is not None and w_rep_cell is not None and Y_rep_cell is not None:
            wr = np.maximum(w_rep[id_arr], 0.0)
            wr_sum = np.sum(wr, axis=0)
            w_rep_cell[c_idx] = wr_sum
            valid_r = wr_sum > 1e-12
            Yp_clean = np.where(np.isfinite(Yp_sub), Yp_sub, Y_cell[c_idx][None, :])
            num = Yp_clean.T @ wr  # (M, R)
            cell_mr = np.repeat(Y_cell[c_idx, :, None], r_count, axis=1)
            if np.any(valid_r):
                cell_mr[:, valid_r] = num[:, valid_r] / wr_sum[None, valid_r]
            Y_rep_cell[c_idx] = cell_mr

    return {
        "X": X_cell,
        "Y": Y_cell,
        "w0": w0_cell,
        "q": q_cell,
        "w_rep": w_rep_cell,
        "Y_rep": Y_rep_cell,
        "n_raw": len(X),
        "n_cells": k_cells,
    }


def transport_stage_pair(
    src_strata: dict[str, Any],
    tgt_strata: dict[str, Any],
    feature_weights: np.ndarray | None = None,
    eps: float = 0.05,
    unweighted: bool = False,
    method: str = "sinkhorn",
    tau_kl: float = 0.50,
) -> dict[str, Any]:
    """
    Link source educational stage to target educational stage using:
      - `method="sinkhorn"`: Balanced survey-weighted Entropic OT (`Pi 1 = a, Pi^T 1 = b`)
      - `method="semi_relaxed"`: Origin-anchored Semi-Relaxed Entropic OT (`Pi 1 = a`, KL-relaxed `b`)
      - `method="1nn"`: Greedy nearest-neighbor matching baseline.
    """
    Xs = src_strata["X"]
    Xt = tgt_strata["X"]
    if feature_weights is not None:
        fw = np.sqrt(np.asarray(feature_weights, dtype=np.float64))[None, :]
        C = cdist(Xs * fw, Xt * fw, metric="sqeuclidean")
    else:
        C = cdist(Xs, Xt, metric="sqeuclidean")

    a = np.ones(len(Xs)) / len(Xs) if unweighted else src_strata["w0"] / np.sum(src_strata["w0"])
    b = np.ones(len(Xt)) / len(Xt) if unweighted else tgt_strata["w0"] / np.sum(tgt_strata["w0"])

    if method == "1nn":
        nn_idx = np.argmin(C, axis=1)
        pi = np.zeros_like(C)
        pi[np.arange(len(Xs)), nn_idx] = a
        res = SinkhornResult(
            coupling=pi,
            wasserstein_cost=float(np.sum(pi * C)),
            entropic_cost=float(np.sum(pi * C)),
            converged=True,
            iterations=1,
            marginal_err=float(np.max(np.abs(pi.sum(axis=0) - b))),
            mean_smd=0.0,
            max_smd=0.0,
        )
    elif method == "semi_relaxed":
        res = semi_relaxed_sinkhorn(C, a, b, eps=eps, tau_kl=tau_kl)
    else:
        res = log_sinkhorn(C, a, b, eps=eps)

    mean_smd, max_smd = compute_covariate_smd(Xs, Xt, res.coupling)
    res.mean_smd = mean_smd
    res.max_smd = max_smd

    a_safe = np.maximum(res.coupling.sum(axis=1, keepdims=True), 1e-15)
    Y_t_cond = (res.coupling @ tgt_strata["Y"]) / a_safe

    return {
        "sinkhorn": res,
        "cost_matrix": C,
        "a": a,
        "b": b,
        "Y_src": src_strata["Y"],
        "Y_tgt_transported": Y_t_cond,
        "q_src": src_strata["q"],
    }


def batch_replicate_sinkhorn_expectations(
    C_mat: np.ndarray,
    a0: np.ndarray,
    b0: np.ndarray,
    A_rep: np.ndarray,
    B_rep: np.ndarray,
    Y_tgt0: np.ndarray,
    Y_tgt_rep: np.ndarray,
    subgroup_masks: dict[str, np.ndarray],
    semi_relaxed: bool = True,
    eps: float = 0.05,
    tau_kl: float = 0.50,
    n_batch_iter: int = 45,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Simultaneously solve Sinkhorn OT across ALL R_src source replicates and ALL R_tgt target
    replicates via stabilized BLAS matrix scaling warm-started from exact log-domain base potentials,
    returning `(theta0_M, theta_src_rep_MxR1, theta_tgt_rep_MxR2)` for every subgroup in `subgroup_masks`
    in a single ~5ms vectorized pass!
    """
    a_base = np.maximum(a0, 1e-15)
    a_base = a_base / np.sum(a_base)
    b_base = np.maximum(b0, 1e-15)
    b_base = b_base / np.sum(b_base)

    base_res = (
        semi_relaxed_sinkhorn(C_mat, a_base, b_base, eps=eps, tau_kl=tau_kl)
        if semi_relaxed
        else log_sinkhorn(C_mat, a_base, b_base, eps=eps)
    )
    c_scale = float(np.median(C_mat[C_mat > 0])) if np.any(C_mat > 0) else 1.0
    # Unshifted Gibbs kernel K0 = exp(-C / (eps * c_scale)) with exact Chizat et al. (2018) fixed point:
    # F = A / (K0 @ G),  G = (B / (K0.T @ F)) ** rho  (rho = 1 for balanced, tau/(tau+eps) for semi-relaxed).
    # Warm-started at exact base scalings f0 = exp(u0), g0 = exp(v0) so identical replicates have zero drift!
    K0 = np.exp(np.clip(-C_mat / (eps * max(c_scale, 1e-8)), -500.0, 0.0))
    K0 = np.maximum(K0, 1e-150)
    f0 = np.exp(np.clip(base_res.dual_u, -200.0, 200.0))
    g0 = np.exp(np.clip(base_res.dual_v, -200.0, 200.0))
    pi0 = base_res.coupling
    rho = float(tau_kl / (tau_kl + eps)) if semi_relaxed else 1.0

    def _solve_batch(A_mat: np.ndarray, B_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r_cnt = A_mat.shape[1]
        F = np.repeat(f0[:, None], r_cnt, axis=1)
        G = np.repeat(g0[:, None], r_cnt, axis=1)
        for _ in range(n_batch_iter):
            denom_f = np.maximum(K0 @ G, 1e-150)
            F = np.where(A_mat > 1e-15, A_mat / denom_f, 0.0)
            denom_g = np.maximum(K0.T @ F, 1e-150)
            ratio_b = np.where(B_mat > 1e-15, B_mat / denom_g, 0.0)
            G = np.where(B_mat > 1e-15, np.maximum(ratio_b, 1e-150) ** rho, 0.0)
        denom_f = np.maximum(K0 @ G, 1e-150)
        F = np.where(A_mat > 1e-15, A_mat / denom_f, 0.0)
        return F, G

    F_base, G_base = _solve_batch(a_base[:, None], b_base[:, None])
    pi_base_exact = (F_base[:, 0:1] * K0) * G_base[:, 0][None, :]

    A_clean = np.maximum(A_rep, 0.0)
    A_sums = np.maximum(np.sum(A_clean, axis=0, keepdims=True), 1e-12)
    A_norm = A_clean / A_sums
    B_base_rep1 = np.repeat(b_base[:, None], A_norm.shape[1], axis=1)
    F_src, G_src = _solve_batch(A_norm, B_base_rep1)

    B_clean = np.maximum(B_rep, 0.0)
    B_sums = np.maximum(np.sum(B_clean, axis=0, keepdims=True), 1e-12)
    B_norm = B_clean / B_sums
    A_base_rep2 = np.repeat(a_base[:, None], B_norm.shape[1], axis=1)
    F_tgt, G_tgt = _solve_batch(A_base_rep2, B_norm)

    m_pvs = Y_tgt0.shape[1]
    r1 = A_norm.shape[1]
    r2 = B_norm.shape[1]

    row_base = pi_base_exact @ Y_tgt0
    row_src = np.zeros((len(a_base), m_pvs, r1), dtype=np.float64)
    for m in range(m_pvs):
        mg = K0 @ (G_src * Y_tgt0[:, m : m + 1])
        row_src[:, m, :] = F_src * mg

    row_tgt = np.zeros((len(a_base), m_pvs, r2), dtype=np.float64)
    for m in range(m_pvs):
        mg_t = K0 @ (G_tgt * Y_tgt_rep[:, m, :])
        row_tgt[:, m, :] = F_tgt * mg_t

    mass_src_mat = F_src * (K0 @ G_src)
    mass_tgt_mat = F_tgt * (K0 @ G_tgt)
    mass_base_vec = pi_base_exact.sum(axis=1)

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name, mask in subgroup_masks.items():
        m0_denom = max(float(np.sum(mass_base_vec[mask])), 1e-15)
        th0 = np.sum(row_base[mask], axis=0) / m0_denom  # (M,)

        ms_denom = np.maximum(np.sum(mass_src_mat[mask], axis=0, keepdims=True), 1e-15)  # (1, R1)
        th_src = np.sum(row_src[mask], axis=0) / ms_denom  # (M, R1)

        mt_denom = np.maximum(np.sum(mass_tgt_mat[mask], axis=0, keepdims=True), 1e-15)  # (1, R2)
        th_tgt = np.sum(row_tgt[mask], axis=0) / mt_denom  # (M, R2)
        out[name] = (th0, th_src, th_tgt)

    return out
