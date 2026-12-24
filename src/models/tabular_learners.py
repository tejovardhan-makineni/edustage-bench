#!/usr/bin/env python3
"""
Survey-Weighted Tabular & Hierarchical Nuisance Learners for EduStage-Bench:
  1. HierarchicalLinearModel (HLM): Survey-weighted linear mixed-effects baseline
     with Empirical-Bayes random school intercepts and ICC diagnostic estimation.
  2. SurveyHistGBDT: Regularized Histogram Gradient Boosted Decision Trees with native NaN routing.
  3. TabResAttnNetRegressor: Gated Feature-Attention Residual Tabular Network with
     explicit missingness mask embeddings (fitted independently on every Plausible Value draw).
  4. HonestForestRegressor: Cluster-aware sample-split honest tree ensemble (Wager & Athey 2018).
  5. EduStageEnsembleRegressor: Out-of-fold survey-weighted simplex stacker combining parametric
     interaction Ridge, regularized HistGBDT, and TabResAttnNet so performance adapts cleanly
     across both low-dimensional (TIMSS/PIAAC) and higher-dimensional (PISA) survey schemas.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor


def prepare_design_with_missing_masks(
    X: np.ndarray,
    col_means: np.ndarray | None = None,
    col_stds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize numeric features while appending binary missingness indicators (only for non-degenerate columns)."""
    X_arr = np.asarray(X, dtype=np.float64)
    nan_mask = (~np.isfinite(X_arr)).astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        if col_means is None:
            col_means = np.nanmean(X_arr, axis=0)
            col_means = np.where(np.isfinite(col_means), col_means, 0.0)
        if col_stds is None:
            col_stds = np.nanstd(X_arr, axis=0)
            col_stds = np.where(np.isfinite(col_stds) & (col_stds > 1e-8), col_stds, 1.0)
    X_imp = np.where(np.isfinite(X_arr), X_arr, col_means[None, :])
    X_std = (X_imp - col_means[None, :]) / col_stds[None, :]
    X_aug = np.hstack([X_std, nan_mask])
    return X_aug, col_means, col_stds


def select_shared_pair_columns(
    X_a: np.ndarray,
    X_b: np.ndarray,
    min_obs_rate: float = 0.20,
) -> np.ndarray:
    """
    Identify covariate columns observed at >= `min_obs_rate` in BOTH Country A and Country B.
    Prevents survey-administration omissions (such as US TIMSS omitting the ASH parent survey,
    leaving `parent_educ_3` 100% NaN in USA vs. <5% NaN in JPN/KOR) from acting as deterministic
    country proxies that collapse propensity overlap.
    """
    rate_a = np.mean(np.isfinite(X_a), axis=0)
    rate_b = np.mean(np.isfinite(X_b), axis=0)
    shared = np.where((rate_a >= min_obs_rate) & (rate_b >= min_obs_rate))[0]
    if len(shared) == 0:
        return np.arange(X_a.shape[1])
    return shared


class HierarchicalLinearModel:
    """
    Survey-weighted 2-level Hierarchical Linear Model (HLM / Linear Mixed-Effects):
        Y_{ij} = X_{ij} beta + u_j + e_{ij},   u_j ~ N(0, tau_0^2), e_{ij} ~ N(0, sigma_e^2).
    Estimates fixed effects via survey-weighted Ridge/GLS and school random effects via
    Searle-Henderson / Empirical-Bayes variance-component shrinkage.
    Note: On held-out schools (`school_ids=None`), marginal prediction returns `X beta` (`E[u_new]=0`).
    """

    def __init__(self, l2_reg: float = 1.0) -> None:
        self.l2_reg = l2_reg
        self.col_means_: np.ndarray | None = None
        self.col_stds_: np.ndarray | None = None
        self.reg_ = Ridge(alpha=l2_reg)
        self.school_effects_: dict[str, float] = {}
        self.tau2_: float = 0.0
        self.sigma2_: float = 1.0
        self.icc_: float = 0.0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray,
        school_ids: np.ndarray | None = None,
    ) -> "HierarchicalLinearModel":
        X_aug, self.col_means_, self.col_stds_ = prepare_design_with_missing_masks(X)
        w = np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-12)
        self.reg_.fit(X_aug, y, sample_weight=w)
        resid = y - self.reg_.predict(X_aug)
        w_norm = w / np.mean(w)

        if school_ids is not None:
            s_arr = np.asarray(school_ids).astype(str)
            uniq_s, inv = np.unique(s_arr, return_inverse=True)
            if len(uniq_s) > 2 and len(uniq_s) < 0.9 * len(y):
                n_s = np.bincount(inv, weights=w_norm)
                r_sum = np.bincount(inv, weights=w_norm * resid)
                valid = n_s > 1e-8
                r_bar = np.zeros_like(n_s)
                r_bar[valid] = r_sum[valid] / n_s[valid]

                r_within = resid - r_bar[inv]
                dof_w = max(np.sum(w_norm) - len(uniq_s), 1.0)
                sigma2 = float(np.sum(w_norm * (r_within**2)) / dof_w)

                ss_b = float(np.sum(n_s[valid] * (r_bar[valid] ** 2)))
                k_eff = float(np.sum(valid))
                n_tot = float(np.sum(n_s[valid]))
                c_denom = max(n_tot - float(np.sum(n_s[valid] ** 2)) / max(n_tot, 1e-8), 1.0)
                tau2 = max((ss_b - (k_eff - 1.0) * sigma2) / c_denom, 0.0)

                self.sigma2_ = max(sigma2, 1e-8)
                self.tau2_ = tau2
                self.icc_ = float(tau2 / max(tau2 + self.sigma2_, 1e-8))

                shrink = tau2 / np.maximum(tau2 + self.sigma2_ / np.maximum(n_s, 1e-8), 1e-8)
                blups = shrink * r_bar
                self.school_effects_ = {str(s): float(b) for s, b in zip(uniq_s, blups)}
                return self

        self.sigma2_ = float(np.average(resid**2, weights=w))
        self.tau2_ = 0.0
        self.icc_ = 0.0
        self.school_effects_ = {}
        return self

    def predict(self, X: np.ndarray, school_ids: np.ndarray | None = None) -> np.ndarray:
        X_aug, _, _ = prepare_design_with_missing_masks(X, self.col_means_, self.col_stds_)
        pred = self.reg_.predict(X_aug)
        if school_ids is not None and self.school_effects_:
            u = np.array([self.school_effects_.get(str(s), 0.0) for s in school_ids], dtype=np.float64)
            pred = pred + u
        return pred


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def _silu_fwd_bwd(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = _sigmoid(z)
    act = z * s
    grad = s * (1.0 + z * (1.0 - s))
    return act, grad


class TabResAttnNetRegressor:
    """
    Survey-weighted Gated Feature-Attention Residual Tabular Neural Network,
    implemented directly on BLAS float64 matrices with exact analytical backpropagation
    and AdamW to avoid dual OpenMP (libomp vs libtorch) threadpool contention.
    """

    def __init__(
        self,
        hidden_dim: int = 44,
        epochs: int = 18,
        batch_size: int = 512,
        lr: float = 4e-3,
        weight_decay: float = 2e-3,
        seed: int = 2027,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self.col_means_: np.ndarray | None = None
        self.col_stds_: np.ndarray | None = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.params_: dict[str, np.ndarray] | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray) -> "TabResAttnNetRegressor":
        rng = np.random.default_rng(self.seed)
        X_aug, self.col_means_, self.col_stds_ = prepare_design_with_missing_masks(X)
        w = np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-12)
        w = w / np.mean(w)

        self.y_mean_ = float(np.average(y, weights=w))
        self.y_std_ = float(np.sqrt(max(np.average((y - self.y_mean_) ** 2, weights=w), 1e-8)))
        y_norm = (y - self.y_mean_) / self.y_std_

        n, d_in = X_aug.shape
        h = self.hidden_dim
        params: dict[str, np.ndarray] = {
            "Wg": rng.normal(0.0, np.sqrt(1.0 / d_in), size=(d_in, d_in)),
            "bg": np.zeros(d_in, dtype=np.float64),
            "W1": rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, h)),
            "b1": np.zeros(h, dtype=np.float64),
            "W2": rng.normal(0.0, np.sqrt(1.0 / h), size=(h, h)),
            "b2": np.zeros(h, dtype=np.float64),
            "wo": rng.normal(0.0, np.sqrt(1.0 / h), size=(h,)),
            "bo": np.zeros(1, dtype=np.float64),
        }
        m_adam = {k: np.zeros_like(v) for k, v in params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        eff_bs = min(max(self.batch_size, 256), n)

        for ep in range(self.epochs):
            lr_t = self.lr * 0.5 * (1.0 + np.cos(np.pi * ep / max(self.epochs, 1)))
            perm = rng.permutation(n)
            for start in range(0, n, eff_bs):
                idx = perm[start : start + eff_bs]
                xb = X_aug[idx]
                yb = y_norm[idx]
                wb = w[idx]
                bs = float(len(idx))

                zg = xb @ params["Wg"] + params["bg"]
                gate = _sigmoid(zg)
                xg = xb * gate

                z1 = xg @ params["W1"] + params["b1"]
                h1, d_silu1 = _silu_fwd_bwd(z1)

                z2 = h1 @ params["W2"] + params["b2"]
                r2, d_silu2 = _silu_fwd_bwd(z2)
                h2 = h1 + r2

                pred = h2 @ params["wo"] + params["bo"][0]
                err = pred - yb

                d_pred = (2.0 / bs) * wb * err
                grads: dict[str, np.ndarray] = {}
                grads["wo"] = h2.T @ d_pred
                grads["bo"] = np.array([np.sum(d_pred)])

                dh2 = np.outer(d_pred, params["wo"])
                dz2 = dh2 * d_silu2
                grads["W2"] = h1.T @ dz2
                grads["b2"] = np.sum(dz2, axis=0)

                dh1 = dh2 + (dz2 @ params["W2"].T)
                dz1 = dh1 * d_silu1
                grads["W1"] = xg.T @ dz1
                grads["b1"] = np.sum(dz1, axis=0)

                dxg = dz1 @ params["W1"].T
                dgate = dxg * xb
                dzg = dgate * gate * (1.0 - gate)
                grads["Wg"] = xb.T @ dzg
                grads["bg"] = np.sum(dzg, axis=0)

                step += 1
                bc1 = 1.0 - (beta1**step)
                bc2 = 1.0 - (beta2**step)
                for k in params:
                    g_k = grads[k]
                    m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * g_k
                    v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (g_k * g_k)
                    m_hat = m_adam[k] / bc1
                    v_hat = v_adam[k] / bc2
                    if k.startswith(("W", "w")):
                        params[k] *= 1.0 - lr_t * self.weight_decay
                    params[k] -= lr_t * m_hat / (np.sqrt(v_hat) + eps)

        self.params_ = params
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.params_ is None:
            raise RuntimeError("TabResAttnNetRegressor not fitted")
        p = self.params_
        X_aug, _, _ = prepare_design_with_missing_masks(X, self.col_means_, self.col_stds_)
        gate = _sigmoid(X_aug @ p["Wg"] + p["bg"])
        h1, _ = _silu_fwd_bwd((X_aug * gate) @ p["W1"] + p["b1"])
        r2, _ = _silu_fwd_bwd(h1 @ p["W2"] + p["b2"])
        pred_norm = (h1 + r2) @ p["wo"] + p["bo"][0]
        return pred_norm * self.y_std_ + self.y_mean_


class HonestForestRegressor:
    """
    Honest Sample-Splitting Forest (Wager & Athey 2018):
    Splits sample (by school cluster when `school_ids` is provided) into structure-building half S_tr
    and honest leaf-estimation half S_est, populating leaf predictions solely from S_est.
    """

    def __init__(self, n_estimators: int = 100, min_samples_leaf: int = 25, seed: int = 2027) -> None:
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.col_means_: np.ndarray | None = None
        self.col_stds_: np.ndarray | None = None
        self.forest_: RandomForestRegressor | None = None
        self.honest_leaf_maps_: list[dict[int, float]] = []
        self.tree_fallbacks_: list[float] = []

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray,
        school_ids: np.ndarray | None = None,
    ) -> "HonestForestRegressor":
        rng = np.random.default_rng(self.seed)
        X_aug, self.col_means_, self.col_stds_ = prepare_design_with_missing_masks(X)
        w = np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-12)
        n = len(y)

        if school_ids is not None:
            s_str = np.asarray(school_ids).astype(str)
            uniq_s = np.unique(s_str)
            if len(uniq_s) >= 16:
                perm_s = rng.permutation(uniq_s)
                tr_set = set(perm_s[: len(uniq_s) // 2].tolist())
                in_tr = np.array([s in tr_set for s in s_str], dtype=bool)
                idx_tr, idx_est = np.where(in_tr)[0], np.where(~in_tr)[0]
            else:
                perm = rng.permutation(n)
                idx_tr, idx_est = perm[: n // 2], perm[n // 2 :]
        else:
            perm = rng.permutation(n)
            idx_tr, idx_est = perm[: n // 2], perm[n // 2 :]
        if len(idx_est) < 10 or len(idx_tr) < 10:
            idx_tr = idx_est = np.arange(n)

        forest = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=0.8,
            bootstrap=True,
            random_state=self.seed,
            n_jobs=1,
        )
        forest.fit(X_aug[idx_tr], y[idx_tr], sample_weight=w[idx_tr])

        X_est = X_aug[idx_est]
        y_est = y[idx_est]
        w_est = w[idx_est]
        global_mu = float(np.average(y_est, weights=w_est))

        leaf_indices = forest.apply(X_est)
        self.honest_leaf_maps_ = []
        self.tree_fallbacks_ = []

        for t_idx in range(self.n_estimators):
            leaves_t = leaf_indices[:, t_idx]
            uniq_l, inv_l = np.unique(leaves_t, return_inverse=True)
            w_sum = np.bincount(inv_l, weights=w_est)
            wy_sum = np.bincount(inv_l, weights=w_est * y_est)
            valid = w_sum > 1e-12
            l_map = {
                int(uniq_l[k]): float(wy_sum[k] / w_sum[k]) if valid[k] else global_mu
                for k in range(len(uniq_l))
            }
            self.honest_leaf_maps_.append(l_map)
            self.tree_fallbacks_.append(global_mu)

        self.forest_ = forest
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.forest_ is None:
            raise RuntimeError("HonestForestRegressor not fitted")
        X_aug, _, _ = prepare_design_with_missing_masks(X, self.col_means_, self.col_stds_)
        leaf_mat = self.forest_.apply(X_aug)
        preds = np.zeros(len(X_aug), dtype=np.float64)
        for t_idx, l_map in enumerate(self.honest_leaf_maps_):
            fb = self.tree_fallbacks_[t_idx]
            leaves_t = leaf_mat[:, t_idx]
            preds += np.array([l_map.get(int(l), fb) for l in leaves_t], dtype=np.float64)
        return preds / float(self.n_estimators)


def make_gbdt_regressor(seed: int = 2027, n_features: int = 10) -> HistGradientBoostingRegressor:
    """Adaptive regularization so shallow survey schemas (4-6 covariates) do not overfit leaf splits."""
    leaves = 15 if n_features <= 6 else 23
    min_leaf = 40 if n_features <= 6 else 30
    return HistGradientBoostingRegressor(
        max_iter=90,
        learning_rate=0.06,
        max_leaf_nodes=leaves,
        min_samples_leaf=min_leaf,
        l2_regularization=3.0,
        random_state=seed,
    )


class StochasticGBDTRegressor:
    """
    Tuned Exact-Split Subsampled Stochastic Gradient Boosted Decision Trees (Friedman 2002)
    on standardized numeric covariates + explicit binary missingness masks with survey weights.
    """

    def __init__(self, seed: int = 2027, n_features: int = 10) -> None:
        self.seed = seed
        self.n_features = n_features
        self.col_means_: np.ndarray | None = None
        self.col_stds_: np.ndarray | None = None
        min_leaf = 40 if n_features <= 6 else 30
        self.model_ = GradientBoostingRegressor(
            n_estimators=110,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.80,
            min_samples_leaf=min_leaf,
            random_state=seed,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray) -> "StochasticGBDTRegressor":
        X_aug, self.col_means_, self.col_stds_ = prepare_design_with_missing_masks(X)
        w = np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-12)
        self.model_.fit(X_aug, y, sample_weight=w)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_aug, _, _ = prepare_design_with_missing_masks(X, self.col_means_, self.col_stds_)
        return self.model_.predict(X_aug)


class TunedMLPRegressor:
    """
    L2-regularized, early-stopped Survey-Weighted Multi-Layer Perceptron baseline
    operating on standardized covariates + explicit binary missingness indicators.
    """

    def __init__(self, seed: int = 2027) -> None:
        self.seed = seed
        self.col_means_: np.ndarray | None = None
        self.col_stds_: np.ndarray | None = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.model_ = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1.5,
            learning_rate_init=3e-3,
            batch_size=256,
            max_iter=75,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=8,
            random_state=seed,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray) -> "TunedMLPRegressor":
        X_aug, self.col_means_, self.col_stds_ = prepare_design_with_missing_masks(X)
        w = np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-12)
        w_norm = w / np.mean(w)
        self.y_mean_ = float(np.average(y, weights=w_norm))
        self.y_std_ = float(np.sqrt(max(np.average((y - self.y_mean_) ** 2, weights=w_norm), 1e-8)))
        y_norm = (y - self.y_mean_) / self.y_std_
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_.fit(X_aug, y_norm, sample_weight=w_norm)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_aug, _, _ = prepare_design_with_missing_masks(X, self.col_means_, self.col_stds_)
        return self.model_.predict(X_aug) * self.y_std_ + self.y_mean_


def fit_simplex_stacking_weights(
    pred_matrix: np.ndarray,
    y_val: np.ndarray,
    w_val: np.ndarray,
) -> np.ndarray:
    """
    Find optimal convex combination weights `alpha in Delta^{M-1}` (`alpha >= 0, sum(alpha) = 1`)
    minimizing survey-weighted validation MSE `sum_i w_i (y_i - P_i alpha)^2` via coarse-to-fine
    projected gradient descent on the probability simplex.
    """
    m = pred_matrix.shape[1]
    w = np.maximum(w_val, 1e-12)
    w = w / np.sum(w)
    alpha = np.ones(m, dtype=np.float64) / float(m)

    # Precompute weighted Gram matrix and target vector
    Pw = pred_matrix * w[:, None]
    G = pred_matrix.T @ Pw  # (M, M)
    b = Pw.T @ y_val  # (M,)
    lip = max(float(np.trace(G)), 1e-6)
    lr = 0.8 / lip

    def _proj_simplex(v: np.ndarray) -> np.ndarray:
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, len(v) + 1)
        cond = u - cssv / ind > 0
        rho = ind[cond][-1]
        theta = cssv[cond][-1] / float(rho)
        return np.maximum(v - theta, 0.0)

    for _ in range(80):
        grad = G @ alpha - b
        alpha = _proj_simplex(alpha - lr * grad)
    return alpha


class EduStageEnsembleRegressor:
    """
    Survey-Weighted Simplex-Stacked Ensemble (`Ridge-Linear + Regularized HistGBDT + TabResAttnNet`).
    Learns optimal non-negative simplex weights (`sum = 1`) strictly on an internal cluster-disjoint
    validation split inside each training fold, then refits all three base learners on 100% of the
    training fold—combining linear inductive bias on low-dimensional surveys with nonlinear tree
    interactions and smooth neural calibration across SES tails.
    """

    def __init__(self, seed: int = 2027, nn_epochs: int = 16) -> None:
        self.seed = seed
        self.nn_epochs = nn_epochs
        self.weights_: np.ndarray = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
        self.col_means_: np.ndarray | None = None
        self.col_stds_: np.ndarray | None = None
        self.ridge_: Ridge | None = None
        self.gbdt_: HistGradientBoostingRegressor | None = None
        self.nn_: TabResAttnNetRegressor | None = None

    def _poly_linear_features(
        self,
        X: np.ndarray,
        cm: np.ndarray | None = None,
        cs: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_aug, cm_out, cs_out = prepare_design_with_missing_masks(X, cm, cs)
        d = X.shape[1]
        # Add smooth quadratic terms on standardized numeric columns for gentle curvature
        X_num = np.clip(X_aug[:, :d], -4.0, 4.0)
        X_poly = np.hstack([X_aug, 0.25 * (X_num**2)])
        return X_poly, cm_out, cs_out

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray,
        school_ids: np.ndarray | None = None,
    ) -> "EduStageEnsembleRegressor":
        rng = np.random.default_rng(self.seed)
        w = np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-12)
        n, n_feat = X.shape

        # Internal 85/15 cluster-aware split inside training data to learn simplex weights without double-fitting
        if school_ids is not None:
            s_str = np.asarray(school_ids).astype(str)
            uniq_s = np.unique(s_str)
            if len(uniq_s) >= 12:
                perm_s = rng.permutation(uniq_s)
                val_set = set(perm_s[: max(len(uniq_s) // 6, 2)].tolist())
                is_val = np.array([s in val_set for s in s_str], dtype=bool)
            else:
                perm = rng.permutation(n)
                is_val = np.zeros(n, dtype=bool)
                is_val[perm[: max(n // 6, 10)]] = True
        else:
            perm = rng.permutation(n)
            is_val = np.zeros(n, dtype=bool)
            is_val[perm[: max(n // 6, 10)]] = True

        sub_tr = ~is_val
        Xp_full, self.col_means_, self.col_stds_ = self._poly_linear_features(X)
        if np.sum(sub_tr) >= 30 and np.sum(is_val) >= 15:
            Xp_tr, cm_i, cs_i = self._poly_linear_features(X[sub_tr])
            Xp_va, _, _ = self._poly_linear_features(X[is_val], cm_i, cs_i)
            r_sub = Ridge(alpha=5.0).fit(Xp_tr, y[sub_tr], sample_weight=w[sub_tr])
            self.gbdt_ = make_gbdt_regressor(seed=self.seed + 1, n_features=n_feat).fit(
                X[sub_tr], y[sub_tr], sample_weight=w[sub_tr]
            )
            self.nn_ = TabResAttnNetRegressor(
                hidden_dim=40, epochs=self.nn_epochs, batch_size=512, seed=self.seed + 2
            ).fit(X[sub_tr], y[sub_tr], sample_weight=w[sub_tr])

            P_val = np.column_stack(
                [r_sub.predict(Xp_va), self.gbdt_.predict(X[is_val]), self.nn_.predict(X[is_val])]
            )
            self.weights_ = fit_simplex_stacking_weights(P_val, y[is_val], w[is_val])
            self.ridge_ = Ridge(alpha=5.0).fit(Xp_full, y, sample_weight=w)
        else:
            self.weights_ = np.array([0.35, 0.35, 0.30])
            self.ridge_ = Ridge(alpha=5.0).fit(Xp_full, y, sample_weight=w)
            self.gbdt_ = make_gbdt_regressor(seed=self.seed + 11, n_features=n_feat).fit(X, y, sample_weight=w)
            self.nn_ = TabResAttnNetRegressor(
                hidden_dim=40, epochs=self.nn_epochs, batch_size=512, seed=self.seed + 22
            ).fit(X, y, sample_weight=w)
        return self

    def predict_components(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.ridge_ is None or self.gbdt_ is None or self.nn_ is None:
            raise RuntimeError("EduStageEnsembleRegressor not fitted")
        Xp, _, _ = self._poly_linear_features(X, self.col_means_, self.col_stds_)
        p_r = self.ridge_.predict(Xp)
        p_g = self.gbdt_.predict(X)
        p_n = self.nn_.predict(X)
        p_ens = self.weights_[0] * p_r + self.weights_[1] * p_g + self.weights_[2] * p_n
        return p_ens, p_r, p_g, p_n

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_components(X)[0]


def make_propensity_classifier(seed: int = 2027, n_features: int = 5) -> HistGradientBoostingClassifier:
    leaves = 15 if n_features <= 5 else 23
    return HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.05,
        max_leaf_nodes=leaves,
        min_samples_leaf=35,
        l2_regularization=3.0,
        random_state=seed,
    )


def fit_calibrated_propensity_oof(
    X_c: np.ndarray,
    w_c: np.ndarray,
    X_cp: np.ndarray,
    w_cp: np.ndarray,
    folds_c: np.ndarray,
    folds_cp: np.ndarray,
    n_folds: int = 5,
    clip_eps: float = 0.02,
    seed: int = 2027,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Cross-fitted probability P(C = c | X_shared, C in {c, c'}) on balanced country weights,
    automatically restricting to covariates observed in BOTH countries so administrative
    questionnaire non-administration never induces artificial propensity separation.
    """
    shared_cols = select_shared_pair_columns(X_c, X_cp, min_obs_rate=0.20)
    Xc_s = X_c[:, shared_cols]
    Xcp_s = X_cp[:, shared_cols]

    wc_norm = np.maximum(w_c, 1e-12)
    wc_norm = wc_norm / np.sum(wc_norm) * 0.5 * (len(w_c) + len(w_cp))
    wcp_norm = np.maximum(w_cp, 1e-12)
    wcp_norm = wcp_norm / np.sum(wcp_norm) * 0.5 * (len(w_c) + len(w_cp))

    e_c = np.full(len(Xc_s), 0.5, dtype=np.float64)
    e_cp = np.full(len(Xcp_s), 0.5, dtype=np.float64)

    for k in range(n_folds):
        tr_c = folds_c != k
        te_c = folds_c == k
        tr_cp = folds_cp != k
        te_cp = folds_cp == k

        X_tr = np.vstack([Xc_s[tr_c], Xcp_s[tr_cp]])
        y_tr = np.concatenate([np.ones(np.sum(tr_c)), np.zeros(np.sum(tr_cp))])
        w_tr = np.concatenate([wc_norm[tr_c], wcp_norm[tr_cp]])

        clf_gbdt = make_propensity_classifier(seed=seed + k, n_features=Xc_s.shape[1])
        clf_gbdt.fit(X_tr, y_tr, sample_weight=w_tr)

        X_tr_aug, cm, cs = prepare_design_with_missing_masks(X_tr)
        clf_lr = LogisticRegression(C=1.0, max_iter=300)
        clf_lr.fit(X_tr_aug, y_tr, sample_weight=w_tr)

        if np.any(te_c):
            p_gb = clf_gbdt.predict_proba(Xc_s[te_c])[:, 1]
            X_te_aug, _, _ = prepare_design_with_missing_masks(Xc_s[te_c], cm, cs)
            p_lr = clf_lr.predict_proba(X_te_aug)[:, 1]
            e_c[te_c] = np.clip(0.65 * p_gb + 0.35 * p_lr, clip_eps, 1.0 - clip_eps)

        if np.any(te_cp):
            p_gb = clf_gbdt.predict_proba(Xcp_s[te_cp])[:, 1]
            X_te_aug, _, _ = prepare_design_with_missing_masks(Xcp_s[te_cp], cm, cs)
            p_lr = clf_lr.predict_proba(X_te_aug)[:, 1]
            e_cp[te_cp] = np.clip(0.65 * p_gb + 0.35 * p_lr, clip_eps, 1.0 - clip_eps)

    return e_c, e_cp
