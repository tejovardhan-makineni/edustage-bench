#!/usr/bin/env python3
"""
Exact Complex-Survey Replicate-Weight & Rubin Plausible-Value Inference Engine
for EduStage-Bench (IEA TIMSS JRR, OECD PISA Fay-BRR, and OECD PIAAC JK1/JK2/Fay-BRR).

Implements:
  - Rubin's (1987) and Barnard-Rubin (1999) multiple-imputation combining rules across M Plausible Values
  - Official replicate-weight builders:
      * IEA TIMSS (2015/2019): Paired Jackknife Repeated Replication (JRR, factor = 0.5, dynamic zone allocation)
      * OECD PISA (2018/2022): Fay's Balanced Repeated Replication (R=80, k=0.5, factor = 1/20 = 0.05)
      * OECD PIAAC (Cycle 1 & Cycle 2): Per-country VEMETHOD, VENREPS, and VEFAYFAC (JK1, JK2, and Cycle 2 Fay k=0.3)
  - NaN-safe vectorized survey-weighted means, standard deviations, OLS/WLS slopes, quantiles,
    percentile ranks, and out-of-fold RMSE / R^2 / ECE calibration metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import stats


@dataclass
class RubinEstimate:
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    within_var: float
    between_var: float
    total_var: float
    fmi: float  # Fraction of missing (latent measurement) information
    df: float
    p_value: float

    def to_dict(self) -> dict[str, float]:
        return {
            "estimate": float(self.estimate),
            "se": float(self.se),
            "ci_low": float(self.ci_low),
            "ci_high": float(self.ci_high),
            "within_var": float(self.within_var),
            "between_var": float(self.between_var),
            "total_var": float(self.total_var),
            "fmi": float(self.fmi),
            "df": float(self.df),
            "p_value": float(self.p_value),
        }


def combine_plausible_values(
    pv_estimates: Sequence[float],
    pv_sampling_vars: Sequence[float],
    dof_complete: float = 60.0,
    null_value: float = 0.0,
) -> RubinEstimate:
    """Combine M Plausible-Value estimates and their replicate sampling variances via Rubin's rules."""
    est_arr = np.asarray(pv_estimates, dtype=np.float64)
    var_arr = np.asarray(pv_sampling_vars, dtype=np.float64)
    m = len(est_arr)
    if m == 0:
        raise ValueError("pv_estimates must be non-empty")

    theta_bar = float(np.mean(est_arr))
    u_bar = float(np.mean(var_arr))
    b_var = float(np.var(est_arr, ddof=1)) if m > 1 else 0.0
    total_var = max(u_bar + (1.0 + 1.0 / m) * b_var, 1e-16)
    se = float(np.sqrt(total_var))

    # Barnard-Rubin (1999) finite-design degrees of freedom
    gamma = ((1.0 + 1.0 / m) * b_var) / total_var if total_var > 0 and m > 1 else 0.0
    if gamma > 1e-9 and m > 1:
        nu_old = (m - 1.0) / (gamma**2)
    else:
        nu_old = 1e6
    dof_c = max(float(dof_complete), 1.0)
    nu_hat = ((dof_c + 1.0) / (dof_c + 3.0)) * dof_c * max(1.0 - gamma, 1e-6)
    df = float(max(1.0, (nu_old * nu_hat) / (nu_old + nu_hat))) if (nu_old + nu_hat) > 0 else dof_c

    t_crit = float(stats.t.ppf(0.975, df=df))
    t_stat = abs(theta_bar - null_value) / se if se > 1e-15 else 0.0
    p_val = float(2.0 * (1.0 - stats.t.cdf(t_stat, df=df)))

    return RubinEstimate(
        estimate=theta_bar,
        se=se,
        ci_low=theta_bar - t_crit * se,
        ci_high=theta_bar + t_crit * se,
        within_var=u_bar,
        between_var=b_var,
        total_var=total_var,
        fmi=float(gamma),
        df=df,
        p_value=p_val,
    )


# ---------------------------------------------------------------------------
# Vectorized Survey-Weighted Primitives
# ---------------------------------------------------------------------------
def weighted_mean(y: np.ndarray, w: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(w) & (w > 0)
    if not np.any(mask):
        return float("nan")
    w_m = w[mask]
    return float(np.dot(w_m, y[mask]) / np.sum(w_m))


def weighted_mean_matrix(Y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    NaN-safe BLAS weighted means across M outcome columns (N, M) and R weight columns (N, R):
    returns shape (M, R).
    """
    Y_arr = np.asarray(Y, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    if np.all(np.isfinite(Y_arr)):
        denom = np.maximum(np.sum(W_arr, axis=0, keepdims=True), 1e-12)
        return (Y_arr.T @ W_arr) / denom
    valid = np.isfinite(Y_arr)
    Y_clean = np.where(valid, Y_arr, 0.0)
    denom = np.maximum(valid.astype(np.float64).T @ W_arr, 1e-12)
    return (Y_clean.T @ W_arr) / denom


def weighted_std(y: np.ndarray, w: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(w) & (w > 0)
    if not np.any(mask):
        return float("nan")
    y_m, w_m = y[mask], w[mask]
    w_sum = np.sum(w_m)
    mu = np.dot(w_m, y_m) / w_sum
    var = np.dot(w_m, (y_m - mu) ** 2) / w_sum
    return float(np.sqrt(max(var, 1e-12)))


def weighted_quantiles(y: np.ndarray, w: np.ndarray, probs: Sequence[float]) -> np.ndarray:
    mask = np.isfinite(y) & np.isfinite(w) & (w > 0)
    if not np.any(mask):
        return np.full(len(probs), np.nan)
    y_m, w_m = y[mask], w[mask]
    order = np.argsort(y_m, kind="mergesort")
    y_s = y_m[order]
    w_s = w_m[order]
    cdf = (np.cumsum(w_s) - 0.5 * w_s) / np.sum(w_s)
    return np.interp(np.asarray(probs, dtype=np.float64), cdf, y_s)


def weighted_percentile_ranks(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Map values y to survey-weighted mid-rank percentiles in [0, 100]."""
    out = np.full(len(y), np.nan, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(w) & (w > 0)
    if not np.any(mask):
        return out
    y_m, w_m = y[mask], w[mask]
    order = np.argsort(y_m, kind="mergesort")
    w_s = w_m[order]
    mid_cdf = 100.0 * (np.cumsum(w_s) - 0.5 * w_s) / np.sum(w_s)
    ranks = np.empty_like(mid_cdf)
    ranks[order] = mid_cdf
    out[mask] = ranks
    return out


def weighted_simple_slope(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Survey-weighted bivariate regression slope Cov_w(x, y) / Var_w(x) (e.g., SES gradient)."""
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    if np.sum(mask) < 5:
        return float("nan")
    xm, ym, wm = x[mask], y[mask], w[mask]
    wsum = np.sum(wm)
    mx = np.dot(wm, xm) / wsum
    my = np.dot(wm, ym) / wsum
    dx = xm - mx
    vx = np.dot(wm, dx * dx)
    if vx <= 1e-12:
        return 0.0
    return float(np.dot(wm, dx * (ym - my)) / vx)


def weighted_rmse_r2(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(w) & (w > 0)
    yt, yp, wm = y_true[mask], y_pred[mask], w[mask]
    wsum = np.sum(wm)
    mse = float(np.dot(wm, (yt - yp) ** 2) / wsum)
    mu = float(np.dot(wm, yt) / wsum)
    tss = float(np.dot(wm, (yt - mu) ** 2) / wsum)
    r2 = 1.0 - mse / max(tss, 1e-12)
    return float(np.sqrt(mse)), float(r2)


# ---------------------------------------------------------------------------
# Official Replicate-Weight Matrix Builders
# ---------------------------------------------------------------------------
def build_timss_jrr_replicates(
    totwgt: np.ndarray,
    jkzone: np.ndarray,
    jkrep: np.ndarray,
    max_zones: int | None = None,
) -> tuple[np.ndarray, float]:
    """
    Construct official IEA TIMSS Paired Jackknife Repeated Replication (JRR) weight matrix.
    Each sampling zone h has two pseudo-PSUs (JKREP in {0, 1}), generating two paired
    replicates (doubling JKREP==1 / zeroing JKREP==0, and vice versa) with JRR factor 0.5.
    When `max_zones` is None (default) or >= max(jkzone), allocates `2 * max_zones` columns
    dynamically without folding zones, supporting any TIMSS country (including >75 zones).
    """
    valid_zones = jkzone[np.isfinite(jkzone) & (jkzone >= 1)].astype(int)
    h_max = int(np.max(valid_zones)) if len(valid_zones) > 0 else 1
    num_zones = max(h_max, max_zones) if max_zones is not None else max(h_max, 1)

    rep_w = np.repeat(totwgt[:, None].astype(np.float64), 2 * num_zones, axis=1)
    z_clean = np.where(np.isfinite(jkzone) & (jkzone >= 1), jkzone.astype(int), -1)
    r_clean = np.where(np.isfinite(jkrep), jkrep.astype(int), -1)

    for h in range(1, h_max + 1):
        col_pair = (h - 1) * 2
        in_z = z_clean == h
        if not np.any(in_z):
            continue
        rep0 = in_z & (r_clean == 0)
        rep1 = in_z & (r_clean == 1)
        # Orientation A: double JKREP==1, zero JKREP==0
        rep_w[rep0, col_pair] = 0.0
        rep_w[rep1, col_pair] *= 2.0
        # Orientation B: double JKREP==0, zero JKREP==1
        rep_w[rep1, col_pair + 1] = 0.0
        rep_w[rep0, col_pair + 1] *= 2.0

    return rep_w, 0.5


def piaac_vemethod_factor(vemethod: str, n_reps: int = 80, fay_k: float = 0.0) -> float:
    """
    Official OECD PIAAC Technical Report replicate variance factor by country
    `VEMETHOD` ('JK1', 'JK2', 'BRR', 'FAY'), active replicate count `VENREPS`,
    and Fay perturbation factor `VEFAYFAC` (e.g., `0.3` in PIAAC Cycle 2).
    """
    vm = (vemethod or "").strip().upper()
    r = max(float(n_reps), 1.0)
    if "JK1" in vm or vm == "1":
        return float(r - 1.0) / r
    if "JK2" in vm or vm == "2":
        return 1.0
    if "FAY" in vm or "BRR" in vm or vm in ("3", "4"):
        k = float(fay_k) if (np.isfinite(fay_k) and 0.0 < fay_k < 1.0) else 0.0
        return 1.0 / (r * ((1.0 - k) ** 2))
    return 1.0


def rubin_replicate_scalar(
    pv_cols: np.ndarray,
    w0: np.ndarray,
    w_rep: np.ndarray,
    rep_factor: float,
    estimator_fn: Callable[[np.ndarray, np.ndarray], float],
    dof_complete: float | None = None,
    null_value: float = 0.0,
) -> RubinEstimate:
    """
    Generic exact Rubin + Replicate-Weight inference wrapper for any scalar functional theta(y, w).
    pv_cols: shape (N, M)
    w0: shape (N,)
    w_rep: shape (N, R)
    """
    m = pv_cols.shape[1]
    r_count = w_rep.shape[1]
    pv_ests: list[float] = []
    pv_vars: list[float] = []
    for j in range(m):
        yj = pv_cols[:, j]
        th0 = estimator_fn(yj, w0)
        diffs_sq = 0.0
        for r in range(r_count):
            thr = estimator_fn(yj, w_rep[:, r])
            if np.isfinite(thr) and np.isfinite(th0):
                diffs_sq += (thr - th0) ** 2
        pv_ests.append(th0)
        pv_vars.append(rep_factor * diffs_sq)

    dof = float(dof_complete) if dof_complete is not None else float(max(r_count - 1, 15))
    return combine_plausible_values(pv_ests, pv_vars, dof_complete=dof, null_value=null_value)
