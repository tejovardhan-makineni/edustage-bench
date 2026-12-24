#!/usr/bin/env python3
"""
Pillar 3: School-Clustered Honest Orthogonal Causal Forest & 4D Pareto Efficiency Frontier.

Implements:
  1. HonestCausalForest (Cluster-Honest Orthogonal R-Learner Forest, Athey, Tibshirani & Wager 2019;
     Nie & Wager 2021) with shared-covariate positivity filtering, school-cluster subsampling,
     and full M-Plausible-Value CATE curves + 95% confidence bands.
  2. Exact Doubly-Robust SES-Quartile Heterogeneous Institutional Effects (Q1..Q4) gating BOTH
     origin plug-in predictions and target DR residuals on the ORIGIN country's exact SES quartile
     thresholds (guaranteeing Neyman orthogonality across unequal national SES distributions).
  3. De-duplicated 4-Dimensional Pareto Efficiency Frontier & 10,000-Draw Dirichlet Societal
     Preference Simplex with 2,000-draw Monte Carlo Rubin-replicate uncertainty propagation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from sklearn.tree import DecisionTreeRegressor

from src.data.survey_stats import (
    combine_plausible_values,
    weighted_mean_matrix,
    weighted_percentile_ranks,
    weighted_quantiles,
)
from src.models.tabular_learners import (
    fit_calibrated_propensity_oof,
    make_gbdt_regressor,
    prepare_design_with_missing_masks,
    select_shared_pair_columns,
)


class HonestCausalForest:
    """
    School-Clustered Honest Orthogonal R-Learner Causal Forest:
      1. Cross-fits marginal outcome m_hat(X) and treatment propensity e_hat(X) across school-disjoint folds
         on shared observed covariates.
      2. For EACH tree b = 1..B, subsamples 80% of school-cluster groups and splits them 50/50 into
         disjoint structure-building clusters S_tr^(b) and honest leaf-estimation clusters S_est^(b)
         (S_tr^(b) cap S_est^(b) = empty), so every tree is 100% cluster-honest while all 100% of
         schools across both countries participate in honest leaf estimation across the forest.
      3. Computes Delete-1-Cluster-Group Jackknife standard errors for individual/functional CATE predictions
         and exact sparse-BLAS two-country BRR/JRR/JK replicate-weight sampling variances for smoothed
         SES-CATE curves (eliminating i.i.d. student kernel-sum SE deflation).
    """

    def __init__(
        self,
        n_estimators: int = 120,
        min_samples_leaf: int = 25,
        ridge_leaf: float = 0.25,
        n_jk_groups: int = 36,
        seed: int = 2027,
    ) -> None:
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.ridge_leaf = ridge_leaf
        self.n_jk_groups = n_jk_groups
        self.seed = seed
        self.shared_cols_: np.ndarray | None = None
        self.col_means_: np.ndarray | None = None
        self.col_stds_: np.ndarray | None = None
        self.active_cols_: np.ndarray | None = None
        self.trees_: list[DecisionTreeRegressor] = []
        self.leaf_tau_maps_: list[dict[int, float]] = []
        self.jk_leaf_tau_maps_: list[list[dict[int, float] | None]] = []
        self.n_eff_groups_: int = 0
        self.global_tau_: float = 0.0
        self.r_t_: np.ndarray | None = None
        self.r_y_: np.ndarray | None = None
        self.est_leaf_csr_: sparse.csr_matrix | None = None
        self.tree_leaf_offsets_: list[tuple[int, dict[int, int]]] = []

    def fit(
        self,
        X: np.ndarray,
        T: np.ndarray,
        Y: np.ndarray,
        sample_weight: np.ndarray,
        folds: np.ndarray,
        school_ids: np.ndarray | None = None,
    ) -> "HonestCausalForest":
        rng = np.random.default_rng(self.seed)
        n_tot = len(Y)
        idx1 = T == 1
        idx0 = T == 0
        self.shared_cols_ = select_shared_pair_columns(X[idx1], X[idx0], min_obs_rate=0.20)
        Xs = X[:, self.shared_cols_]

        X_aug, self.col_means_, self.col_stds_ = prepare_design_with_missing_masks(Xs)
        w = np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-12)
        w = w / np.mean(w)

        n_folds = int(np.max(folds)) + 1
        m_hat = np.zeros(n_tot, dtype=np.float64)
        for k in range(n_folds):
            tr = folds != k
            te = folds == k
            reg = make_gbdt_regressor(seed=self.seed + k, n_features=Xs.shape[1])
            reg.fit(Xs[tr], Y[tr], sample_weight=w[tr])
            m_hat[te] = reg.predict(Xs[te])

        e1, e0 = fit_calibrated_propensity_oof(
            Xs[idx1],
            w[idx1],
            Xs[idx0],
            w[idx0],
            folds[idx1],
            folds[idx0],
            n_folds=n_folds,
            clip_eps=0.03,
            seed=self.seed,
        )
        e_hat = np.zeros(n_tot, dtype=np.float64)
        e_hat[idx1] = e1
        e_hat[idx0] = e0

        r_y = Y - m_hat
        r_t = T.astype(np.float64) - e_hat
        self.r_y_ = r_y
        self.r_t_ = r_t
        r_t_clipped = np.where(r_t >= 0, np.maximum(r_t, 0.05), np.minimum(r_t, -0.05))
        pseudo_tau = r_y / r_t_clipped
        ortho_w = w * (r_t**2)
        num_vec_all = w * r_t * r_y
        den_vec_all = w * (r_t**2)

        self.global_tau_ = float(np.sum(num_vec_all) / max(np.sum(den_vec_all), 1e-8))

        # Assign every cluster (or pseudo-cluster) to one of G disjoint cluster jackknife blocks
        # stratified across T==1 and T==0 so every block spans both regimes cleanly.
        if school_ids is not None:
            s_str = np.asarray(school_ids).astype(str)
            c1 = rng.permutation(np.unique(s_str[idx1]))
            c0 = rng.permutation(np.unique(s_str[idx0]))
            n_g = min(self.n_jk_groups, max(min(len(c1), len(c0)), 8))
            if len(c1) >= 8 and len(c0) >= 8:
                c_to_g: dict[str, int] = {}
                for idx_c, cid in enumerate(c1):
                    c_to_g[str(cid)] = int(idx_c % n_g)
                for idx_c, cid in enumerate(c0):
                    if str(cid) not in c_to_g:
                        c_to_g[str(cid)] = int(idx_c % n_g)
                row_group = np.array([c_to_g[str(s)] for s in s_str], dtype=int)
            else:
                uniq_s = rng.permutation(np.unique(s_str))
                n_g = min(self.n_jk_groups, max(len(uniq_s), 6))
                c_to_g = {str(cid): int(i % n_g) for i, cid in enumerate(uniq_s)}
                row_group = np.array([c_to_g[str(s)] for s in s_str], dtype=int)
        else:
            n_g = min(self.n_jk_groups, 20)
            perm = rng.permutation(n_tot)
            row_group = np.zeros(n_tot, dtype=int)
            row_group[perm] = np.arange(n_tot) % n_g

        self.n_eff_groups_ = int(n_g)
        group_to_rows = [np.where(row_group == g)[0] for g in range(n_g)]

        col_var = np.var(X_aug, axis=0)
        self.active_cols_ = np.where(col_var > 1e-10)[0]
        if len(self.active_cols_) == 0:
            self.active_cols_ = np.arange(X_aug.shape[1])
        X_split = X_aug[:, self.active_cols_]

        self.trees_ = []
        self.leaf_tau_maps_ = []
        self.jk_leaf_tau_maps_ = [[] for _ in range(n_g)]
        self.tree_leaf_offsets_ = []

        csr_rows: list[np.ndarray] = []
        csr_cols: list[np.ndarray] = []
        global_leaf_cursor = 0

        n_sub_g = max(int(round(0.80 * n_g)), 4)
        half_sub = max(n_sub_g // 2, 2)

        for b in range(self.n_estimators):
            perm_g = rng.permutation(n_g)
            tr_groups = perm_g[:half_sub]
            est_groups = perm_g[half_sub:n_sub_g]
            tr_group_set = set(int(g) for g in tr_groups)
            est_group_set = set(int(g) for g in est_groups)

            tr_idx = np.concatenate([group_to_rows[int(g)] for g in tr_groups])
            est_idx = np.concatenate([group_to_rows[int(g)] for g in est_groups])

            tree = DecisionTreeRegressor(
                min_samples_leaf=self.min_samples_leaf,
                max_features=1.0,
                random_state=self.seed + b,
            )
            tree.fit(X_split[tr_idx], pseudo_tau[tr_idx], sample_weight=ortho_w[tr_idx])

            lb_est = tree.apply(X_split[est_idx])
            uniq_l, inv_l = np.unique(lb_est, return_inverse=True)
            n_leaves = len(uniq_l)
            num_est = num_vec_all[est_idx]
            den_est = den_vec_all[est_idx]
            num_l = np.bincount(inv_l, weights=num_est, minlength=n_leaves)
            den_l = np.bincount(inv_l, weights=den_est, minlength=n_leaves)
            tau_l = (num_l + self.ridge_leaf * self.global_tau_) / np.maximum(den_l + self.ridge_leaf, 1e-8)

            full_map = {int(uniq_l[j]): float(tau_l[j]) for j in range(n_leaves)}
            self.trees_.append(tree)
            self.leaf_tau_maps_.append(full_map)

            leaf_id_to_global = {int(uniq_l[j]): int(global_leaf_cursor + j) for j in range(n_leaves)}
            self.tree_leaf_offsets_.append((global_leaf_cursor, leaf_id_to_global))
            csr_rows.append(global_leaf_cursor + inv_l.astype(np.int32))
            csr_cols.append(est_idx.astype(np.int32))
            global_leaf_cursor += n_leaves

            # Precompute exact Delete-1-Cluster-Group Jackknife leaf maps for all g not in S_tr^(b)
            est_g_arr = row_group[est_idx]
            for g in range(n_g):
                if g in tr_group_set:
                    self.jk_leaf_tau_maps_[g].append(None)
                elif g not in est_group_set:
                    self.jk_leaf_tau_maps_[g].append(full_map)
                else:
                    mg = est_g_arr == g
                    num_g = np.bincount(inv_l[mg], weights=num_est[mg], minlength=n_leaves)
                    den_g = np.bincount(inv_l[mg], weights=den_est[mg], minlength=n_leaves)
                    tau_minus_g = ((num_l - num_g) + self.ridge_leaf * self.global_tau_) / np.maximum(
                        (den_l - den_g) + self.ridge_leaf, 1e-8
                    )
                    self.jk_leaf_tau_maps_[g].append(
                        {int(uniq_l[j]): float(tau_minus_g[j]) for j in range(n_leaves)}
                    )

        all_r = np.concatenate(csr_rows)
        all_c = np.concatenate(csr_cols)
        self.est_leaf_csr_ = sparse.csr_matrix(
            (np.ones(len(all_r), dtype=np.float64), (all_r, all_c)),
            shape=(global_leaf_cursor, n_tot),
        )
        return self

    def _build_query_leaf_csr(self, X: np.ndarray) -> sparse.csr_matrix:
        if not self.trees_ or self.shared_cols_ is None or self.active_cols_ is None or self.est_leaf_csr_ is None:
            raise RuntimeError("HonestCausalForest not fitted")
        Xs = X[:, self.shared_cols_]
        X_aug, _, _ = prepare_design_with_missing_masks(Xs, self.col_means_, self.col_stds_)
        X_sp = X_aug[:, self.active_cols_]
        n_q = len(X_sp)
        b_cnt = len(self.trees_)
        l_tot = self.est_leaf_csr_.shape[0]

        q_rows: list[np.ndarray] = []
        q_cols: list[np.ndarray] = []
        for tree, (_, l2g) in zip(self.trees_, self.tree_leaf_offsets_):
            lb = tree.apply(X_sp)
            mapped = np.array([l2g.get(int(l), -1) for l in lb], dtype=np.int32)
            valid = mapped >= 0
            if np.any(valid):
                q_rows.append(np.where(valid)[0].astype(np.int32))
                q_cols.append(mapped[valid])
        if not q_rows:
            return sparse.csr_matrix((n_q, l_tot), dtype=np.float64)
        rr = np.concatenate(q_rows)
        cc = np.concatenate(q_cols)
        return sparse.csr_matrix(
            (np.full(len(rr), 1.0 / float(b_cnt), dtype=np.float64), (rr, cc)),
            shape=(n_q, l_tot),
        )

    def predict_cate_with_se(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Predict CATE and school-cluster Delete-1-Group Jackknife standard errors across G disjoint
        school-cluster blocks (eliminating naive tree-count 1/sqrt(B) SE underestimation).
        """
        if not self.trees_ or self.shared_cols_ is None or self.active_cols_ is None:
            raise RuntimeError("HonestCausalForest not fitted")
        Xs = X[:, self.shared_cols_]
        X_aug, _, _ = prepare_design_with_missing_masks(Xs, self.col_means_, self.col_stds_)
        X_sp = X_aug[:, self.active_cols_]
        n_q = len(X_sp)
        b_cnt = len(self.trees_)

        leaf_ids_mat = np.zeros((n_q, b_cnt), dtype=np.int32)
        tree_preds = np.zeros((n_q, b_cnt), dtype=np.float64)
        for b, (tree, tmap) in enumerate(zip(self.trees_, self.leaf_tau_maps_)):
            lb = tree.apply(X_sp)
            leaf_ids_mat[:, b] = lb
            tree_preds[:, b] = np.array([tmap.get(int(l), self.global_tau_) for l in lb], dtype=np.float64)
        mean_pred = np.mean(tree_preds, axis=1)

        n_g = self.n_eff_groups_
        if n_g < 4:
            se_fallback = np.std(tree_preds, axis=1, ddof=1) / np.sqrt(max(b_cnt, 1))
            return mean_pred, se_fallback

        jk_preds = np.zeros((n_q, n_g), dtype=np.float64)
        for g in range(n_g):
            acc = np.zeros(n_q, dtype=np.float64)
            cnt = 0
            g_maps = self.jk_leaf_tau_maps_[g]
            for b in range(b_cnt):
                gmap = g_maps[b]
                if gmap is None:
                    continue
                lb = leaf_ids_mat[:, b]
                acc += np.array([gmap.get(int(l), self.global_tau_) for l in lb], dtype=np.float64)
                cnt += 1
            jk_preds[:, g] = (acc / float(cnt)) if cnt > 0 else mean_pred

        jk_bar = np.mean(jk_preds, axis=1, keepdims=True)
        jk_var = ((n_g - 1.0) / float(n_g)) * np.sum((jk_preds - jk_bar) ** 2, axis=1)
        return mean_pred, np.sqrt(np.maximum(jk_var, 1e-10))

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        if not self.trees_ or self.shared_cols_ is None or self.active_cols_ is None:
            raise RuntimeError("HonestCausalForest not fitted")
        Xs = X[:, self.shared_cols_]
        X_aug, _, _ = prepare_design_with_missing_masks(Xs, self.col_means_, self.col_stds_)
        X_sp = X_aug[:, self.active_cols_]
        b_cnt = len(self.trees_)
        acc = np.zeros(len(X_sp), dtype=np.float64)
        for tree, tmap in zip(self.trees_, self.leaf_tau_maps_):
            lb = tree.apply(X_sp)
            acc += np.array([tmap.get(int(l), self.global_tau_) for l in lb], dtype=np.float64)
        return acc / float(b_cnt)

    def predict_smoothed_curve_replicates(
        self,
        X_orig: np.ndarray,
        ses_orig_val: np.ndarray,
        wc0: np.ndarray,
        wcrep: np.ndarray,
        rfac_c: float,
        wcp0: np.ndarray,
        wcprep: np.ndarray,
        rfac_cp: float,
        ses_grid: np.ndarray,
        bandwidth_pct: float = 8.5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Propagate exact two-country BRR/JRR/JK replicate weights `(wcrep, wcprep)` simultaneously through:
          (1) every honest tree's R-learner leaf moments and global ridge shrinkage prior, and
          (2) the origin country's within-country SES percentile ranks and Gaussian kernel weights.
        Returns `(cate_orig_0, curve_0, u_var_curve)` for a single Plausible Value draw.
        """
        if self.est_leaf_csr_ is None or self.r_t_ is None or self.r_y_ is None:
            raise RuntimeError("HonestCausalForest not fitted")

        n_cp = len(wcp0)
        n_c = len(wc0)
        n_tot = n_cp + n_c
        scale_half = 0.5 * float(n_tot)

        # Normalize base and replicate pool weights so each country retains 0.5 pool share under every replicate
        w_cp0_p = (wcp0 / max(float(np.sum(wcp0)), 1e-12)) * scale_half
        w_c0_p = (wc0 / max(float(np.sum(wc0)), 1e-12)) * scale_half
        W_cp_rep_p = (wcprep / np.maximum(np.sum(wcprep, axis=0, keepdims=True), 1e-12)) * scale_half
        W_c_rep_p = (wcrep / np.maximum(np.sum(wcrep, axis=0, keepdims=True), 1e-12)) * scale_half

        # Mean-normalize matching `w = w / np.mean(w)` in fit() (since mean of 0.5*n_tot + 0.5*n_tot over n_tot is 1.0!)
        rt_cp, ry_cp = self.r_t_[:n_cp], self.r_y_[:n_cp]
        rt_c, ry_c = self.r_t_[n_cp:], self.r_y_[n_cp:]
        rtry_cp = rt_cp * ry_cp
        rt2_cp = rt_cp**2
        rtry_c = rt_c * ry_c
        rt2_c = rt_c**2

        S_est_cp = self.est_leaf_csr_[:, :n_cp]
        S_est_c = self.est_leaf_csr_[:, n_cp:]
        S_orig = self._build_query_leaf_csr(X_orig)
        row_mass = np.asarray(S_orig.sum(axis=1)).ravel()
        rem_mass = np.maximum(1.0 - row_mass, 0.0)

        num_cp0 = S_est_cp @ (w_cp0_p * rtry_cp)
        den_cp0 = S_est_cp @ (w_cp0_p * rt2_cp)
        num_c0 = S_est_c @ (w_c0_p * rtry_c)
        den_c0 = S_est_c @ (w_c0_p * rt2_c)

        g_num_cp0 = float(np.dot(w_cp0_p, rtry_cp))
        g_den_cp0 = float(np.dot(w_cp0_p, rt2_cp))
        g_num_c0 = float(np.dot(w_c0_p, rtry_c))
        g_den_c0 = float(np.dot(w_c0_p, rt2_c))
        tau_glob_0 = (g_num_cp0 + g_num_c0) / max(g_den_cp0 + g_den_c0, 1e-8)

        lam = self.ridge_leaf
        tau_leaf_0 = (num_cp0 + num_c0 + lam * tau_glob_0) / np.maximum(den_cp0 + den_c0 + lam, 1e-8)
        cate_orig_0 = (S_orig @ tau_leaf_0) + rem_mass * tau_glob_0

        # Build base Gaussian kernel matrix K_0: shape (G_grid, N_c)
        centers = (ses_grid * 100.0)[:, None]  # (G_grid, 1)
        med_s = float(np.nanmedian(ses_orig_val)) if np.any(np.isfinite(ses_orig_val)) else 0.0
        s_clean = np.where(np.isfinite(ses_orig_val), ses_orig_val, med_s)
        pct_0 = weighted_percentile_ranks(s_clean, wc0)
        kern_0 = np.exp(-0.5 * (((pct_0[None, :] - centers) / bandwidth_pct) ** 2)) * wc0[None, :]
        K_0 = kern_0 / np.maximum(np.sum(kern_0, axis=1, keepdims=True), 1e-12)
        curve_0 = K_0 @ cate_orig_0

        # 1. Target-country replicate perturbations (R_cp replicates in one sparse-BLAS pass)
        num_cp_rep = S_est_cp @ (W_cp_rep_p * rtry_cp[:, None]) + num_c0[:, None]
        den_cp_rep = S_est_cp @ (W_cp_rep_p * rt2_cp[:, None]) + den_c0[:, None]
        tau_glob_cp = (rtry_cp @ W_cp_rep_p + g_num_c0) / np.maximum(rt2_cp @ W_cp_rep_p + g_den_c0, 1e-8)
        tau_leaf_cp = (num_cp_rep + lam * tau_glob_cp[None, :]) / np.maximum(den_cp_rep + lam, 1e-8)
        KS_0 = K_0 @ S_orig  # dense (G_grid, L_tot)
        k_rem_0 = K_0 @ rem_mass  # (G_grid,)
        curve_cp_rep = (KS_0 @ tau_leaf_cp) + np.outer(k_rem_0, tau_glob_cp)
        var_cp_curve = float(rfac_cp) * np.sum((curve_cp_rep - curve_0[:, None]) ** 2, axis=1)

        # 2. Origin-country replicate perturbations (propagating wcrep through BOTH honest leaves AND SES kernel)
        num_c_rep = num_cp0[:, None] + S_est_c @ (W_c_rep_p * rtry_c[:, None])
        den_c_rep = den_cp0[:, None] + S_est_c @ (W_c_rep_p * rt2_c[:, None])
        tau_glob_c = (g_num_cp0 + rtry_c @ W_c_rep_p) / np.maximum(g_den_cp0 + rt2_c @ W_c_rep_p, 1e-8)
        tau_leaf_c = (num_c_rep + lam * tau_glob_c[None, :]) / np.maximum(den_c_rep + lam, 1e-8)
        cate_orig_c_rep = (S_orig @ tau_leaf_c) + np.outer(rem_mass, tau_glob_c)  # (N_c, R_c)

        r_c_cnt = wcrep.shape[1]
        curve_c_rep = np.zeros((len(ses_grid), r_c_cnt), dtype=np.float64)
        order_s = np.argsort(s_clean, kind="mergesort")
        wcrep_sorted = wcrep[order_s]
        w_sums = np.maximum(np.sum(wcrep_sorted, axis=0, keepdims=True), 1e-12)
        mid_cdfs = 100.0 * (np.cumsum(wcrep_sorted, axis=0) - 0.5 * wcrep_sorted) / w_sums
        pct_c_rep = np.empty_like(mid_cdfs)
        pct_c_rep[order_s] = mid_cdfs
        for r_idx in range(r_c_cnt):
            kr = np.exp(-0.5 * (((pct_c_rep[:, r_idx][None, :] - centers) / bandwidth_pct) ** 2)) * wcrep[:, r_idx][None, :]
            kr_norm = kr / np.maximum(np.sum(kr, axis=1, keepdims=True), 1e-12)
            curve_c_rep[:, r_idx] = kr_norm @ cate_orig_c_rep[:, r_idx]
        var_c_curve = float(rfac_c) * np.sum((curve_c_rep - curve_0[:, None]) ** 2, axis=1)

        return cate_orig_0, curve_0, var_c_curve + var_cp_curve


def _origin_ses_quartile_masks(
    ses_origin: np.ndarray,
    w_origin: np.ndarray,
    ses_target: np.ndarray,
    w_target: np.ndarray,
) -> tuple[np.ndarray, dict[int, np.ndarray], dict[int, np.ndarray]]:
    """
    Compute survey-weighted SES quartile thresholds strictly on the ORIGIN country distribution
    and partition BOTH origin and target respondents using those exact same covariate thresholds.
    """
    valid_o = np.isfinite(ses_origin) & (w_origin > 0)
    med_o = float(weighted_quantiles(ses_origin[valid_o], w_origin[valid_o], [0.5])[0]) if np.any(valid_o) else 0.0
    so_fill = np.where(np.isfinite(ses_origin), ses_origin, med_o)

    valid_t = np.isfinite(ses_target) & (w_target > 0)
    med_t = float(weighted_quantiles(ses_target[valid_t], w_target[valid_t], [0.5])[0]) if np.any(valid_t) else med_o
    st_fill = np.where(np.isfinite(ses_target), ses_target, med_t)

    cuts = weighted_quantiles(so_fill, w_origin, [0.25, 0.50, 0.75])
    bounds = [-np.inf, float(cuts[0]), float(cuts[1]), float(cuts[2]), np.inf]

    masks_o: dict[int, np.ndarray] = {}
    masks_t: dict[int, np.ndarray] = {}
    for q in (1, 2, 3, 4):
        lo, hi = bounds[q - 1], bounds[q]
        if q == 1:
            masks_o[q] = so_fill <= hi
            masks_t[q] = st_fill <= hi
        else:
            masks_o[q] = (so_fill > lo) & (so_fill <= hi)
            masks_t[q] = (st_fill > lo) & (st_fill <= hi)
    return cuts, masks_o, masks_t


def estimate_ses_quartile_heterogeneity(
    origin_cnt: str,
    country_data: dict[str, dict[str, Any]],
    models_by_cnt: dict[Any, dict[str, Any]],
    countries_order: list[str],
    n_folds: int = 5,
    seed: int = 2027,
) -> dict[str, Any]:
    """
    Estimate Conditional Institutional Regime Effects across origin SES quartiles (Q1..Q4)
    using ALL M Plausible Values and exact origin-threshold Doubly-Robust subgroup scores.
    """
    from src.models.counterfactual_dml import predict_cross_country_outcome, resolve_pair_design_matrices

    dc = country_data[origin_cnt]
    Yc, wc0, wcrep, rfac_c = dc["Y_pvs"], dc["w0"], dc["w_rep"], float(dc["rep_factor"])
    dof_c = float(dc.get("design_dof", max(wcrep.shape[1] - 1, 20)))

    results: dict[str, Any] = {}
    ses_grid = np.linspace(0.05, 0.95, 19)

    for cp in countries_order:
        if cp == origin_cnt:
            continue
        dcp = country_data[cp]
        Ycp, wcp0, wcprep, rfac_cp = (
            dcp["Y_pvs"],
            dcp["w0"],
            dcp["w_rep"],
            float(dcp["rep_factor"]),
        )
        dof_cp = float(dcp.get("design_dof", max(wcprep.shape[1] - 1, 20)))
        dof_pair = max(min(dof_c, dof_cp), 15.0)

        Xc, Xcp, variant, shared_tup = resolve_pair_design_matrices(dc, dcp, min_obs_rate=0.20)
        ses_c_vec = dc.get("student_ses_z", dc["ses_z"]) if variant == "student_ses" else dc["ses_z"]
        ses_cp_vec = dcp.get("student_ses_z", dcp["ses_z"]) if variant == "student_ses" else dcp["ses_z"]

        # Fit Cluster-Honest Causal Forest across ALL M Plausible Values with exact two-country
        # BRR/JRR/JK replicate-weight propagation + Barnard-Rubin finite-df 95% confidence bands!
        m_cf = Yc.shape[1]
        X_pool = np.vstack([Xcp, Xc])
        T_pool = np.concatenate([np.ones(len(Xcp), dtype=int), np.zeros(len(Xc), dtype=int)])
        w_pool = np.concatenate(
            [
                wcp0 / np.sum(wcp0) * 0.5 * (len(wcp0) + len(wc0)),
                wc0 / np.sum(wc0) * 0.5 * (len(wcp0) + len(wc0)),
            ]
        )
        folds_pool = np.concatenate([dcp["folds"], dc["folds"]])
        schools_pool = np.concatenate([dcp["school_ids"].astype(str), dc["school_ids"].astype(str)])

        cate_on_c_pvs = np.zeros((len(Xc), m_cf), dtype=np.float64)
        pv_curves = np.zeros((len(ses_grid), m_cf), dtype=np.float64)
        pv_curve_uvars = np.zeros((len(ses_grid), m_cf), dtype=np.float64)
        for m in range(m_cf):
            Y_pool_m = np.concatenate([Ycp[:, m], Yc[:, m]])
            cf = HonestCausalForest(n_estimators=100, min_samples_leaf=30, seed=seed + 13 * m)
            cf.fit(X_pool, T_pool, Y_pool_m, w_pool, folds_pool, school_ids=schools_pool)
            c_m, curve_m, uvar_m = cf.predict_smoothed_curve_replicates(
                X_orig=Xc,
                ses_orig_val=ses_c_vec,
                wc0=wc0,
                wcrep=wcrep,
                rfac_c=rfac_c,
                wcp0=wcp0,
                wcprep=wcprep,
                rfac_cp=rfac_cp,
                ses_grid=ses_grid,
                bandwidth_pct=8.5,
            )
            cate_on_c_pvs[:, m] = c_m
            pv_curves[:, m] = curve_m
            pv_curve_uvars[:, m] = uvar_m

        cate_mean_c = np.mean(cate_on_c_pvs, axis=1)

        curve_vals: list[float] = []
        curve_se_vals: list[float] = []
        curve_ci_low_vals: list[float] = []
        curve_ci_high_vals: list[float] = []
        for g_idx in range(len(ses_grid)):
            rub_g = combine_plausible_values(
                pv_curves[g_idx],
                pv_curve_uvars[g_idx],
                dof_complete=dof_pair,
                null_value=0.0,
            )
            curve_vals.append(float(rub_g.estimate))
            curve_se_vals.append(float(rub_g.se))
            curve_ci_low_vals.append(float(rub_g.ci_low))
            curve_ci_high_vals.append(float(rub_g.ci_high))

        # Exact Origin-Threshold Doubly-Robust Subgroup CATE per Origin SES Quartile q in {1, 2, 3, 4}
        if (cp, variant, shared_tup) in models_by_cnt:
            tgt_model = models_by_cnt[(cp, variant, shared_tup)]
        elif (cp, shared_tup) in models_by_cnt:
            tgt_model = models_by_cnt[(cp, shared_tup)]
        else:
            tgt_model = models_by_cnt[cp]

        g_on_c, _ = predict_cross_country_outcome(tgt_model, Xc)
        resid_cp = Ycp - tgt_model["oof_preds"]
        _, e_on_cp = fit_calibrated_propensity_oof(
            Xc, wc0, Xcp, wcp0, dc["folds"], dcp["folds"], n_folds=n_folds, seed=seed
        )
        odds_cp = e_on_cp / np.maximum(1.0 - e_on_cp, 1e-4)

        cuts_orig, masks_c, masks_cp = _origin_ses_quartile_masks(ses_c_vec, wc0, ses_cp_vec, wcp0)

        quartile_stats: dict[str, Any] = {}
        q_pvs_store: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        for q in (1, 2, 3, 4):
            mc = masks_c[q]
            mcp = masks_cp[q]
            wc_q0 = wc0[mc][:, None]
            wc_qrep = wcrep[mc]
            wcp_q0 = (wcp0[mcp] * odds_cp[mcp])[:, None]
            wcp_qrep = wcprep[mcp] * odds_cp[mcp, None]

            y_fact_0 = weighted_mean_matrix(Yc[mc], wc_q0)[:, 0]
            y_fact_rep = weighted_mean_matrix(Yc[mc], wc_qrep)

            t1_0 = weighted_mean_matrix(g_on_c[mc], wc_q0)[:, 0]
            t1_rep = weighted_mean_matrix(g_on_c[mc], wc_qrep)

            if np.sum(mcp) >= 10 and np.sum(wcp_q0) > 1e-12:
                t2_0 = weighted_mean_matrix(resid_cp[mcp], wcp_q0)[:, 0]
                t2_rep = weighted_mean_matrix(resid_cp[mcp], wcp_qrep)
                var_cp_q = rfac_cp * np.sum((t2_rep - t2_0[:, None]) ** 2, axis=1)
            else:
                t2_0 = np.zeros_like(t1_0)
                t2_rep = np.zeros((len(t1_0), wcprep.shape[1]))
                var_cp_q = np.zeros_like(t1_0)

            diff_c_0 = t1_0 - y_fact_0
            diff_c_rep = t1_rep - y_fact_rep
            var_c_q = rfac_c * np.sum((diff_c_rep - diff_c_0[:, None]) ** 2, axis=1)
            var_cf_c_q = rfac_c * np.sum((t1_rep - t1_0[:, None]) ** 2, axis=1)

            tau_q_pvs = diff_c_0 + t2_0
            rub_q = combine_plausible_values(
                tau_q_pvs,
                var_c_q + var_cp_q,
                dof_complete=dof_pair,
                null_value=0.0,
            )
            cf_level_pvs = t1_0 + t2_0
            rub_cf_level = combine_plausible_values(
                cf_level_pvs,
                var_cf_c_q + var_cp_q,
                dof_complete=dof_pair,
                null_value=0.0,
            )
            var_fact_q = rfac_c * np.sum((y_fact_rep - y_fact_0[:, None]) ** 2, axis=1)
            rub_fact = combine_plausible_values(y_fact_0, var_fact_q, dof_complete=dof_c, null_value=0.0)

            cf_q_mean = float(np.average(cate_mean_c[mc], weights=wc0[mc]))
            quartile_stats[f"Q{q}"] = {
                **rub_q.to_dict(),
                "causal_forest_cate": cf_q_mean,
                "factual_origin_mean": float(rub_fact.estimate),
                "factual_origin_se": float(rub_fact.se),
                "factual_origin_df": float(rub_fact.df),
                "counterfactual_mean": float(rub_cf_level.estimate),
                "counterfactual_se": float(rub_cf_level.se),
                "counterfactual_df": float(rub_cf_level.df),
                "target_subgroup_n": int(np.sum(mcp)),
            }
            q_pvs_store[q] = (tau_q_pvs, diff_c_rep - diff_c_0[:, None], t2_rep - t2_0[:, None])

        tau_q1, dc_q1, dcp_q1 = q_pvs_store[1]
        tau_q4, dc_q4, dcp_q4 = q_pvs_store[4]
        eq_pvs = tau_q1 - tau_q4
        var_eq = rfac_c * np.sum((dc_q1 - dc_q4) ** 2, axis=1) + rfac_cp * np.sum((dcp_q1 - dcp_q4) ** 2, axis=1)
        rub_eq = combine_plausible_values(eq_pvs, var_eq, dof_complete=dof_pair, null_value=0.0)

        results[cp] = {
            "origin_ses_quartile_cutoffs": [round(float(x), 4) for x in cuts_orig],
            "ses_variant": variant,
            "quartiles": quartile_stats,
            "q1_minus_q4_mobility_gain": rub_eq.to_dict(),
            "ses_grid_pct": (ses_grid * 100.0).tolist(),
            "causal_forest_curve": curve_vals,
            "causal_forest_curve_se": curve_se_vals,
            "causal_forest_curve_ci_low": curve_ci_low_vals,
            "causal_forest_curve_ci_high": curve_ci_high_vals,
        }

    return results


def compute_pareto_frontier_4d(
    metrics_by_country: dict[str, dict[str, float]],
    objective_keys: list[str],
    se_by_country: dict[str, dict[str, float]] | None = None,
    n_dirichlet_draws: int = 10000,
    n_uncertainty_draws: int = 2000,
    seed: int = 2027,
) -> dict[str, Any]:
    """
    Evaluate the 4-Dimensional Pareto Efficiency Frontier, Dirichlet Preference-Simplex
    Optimality Shares, and Rubin-Replicate Posterior Uncertainty Intervals across countries.
    """
    countries = list(metrics_by_country.keys())
    n_c = len(countries)
    n_obj = len(objective_keys)
    raw_mat = np.array([[metrics_by_country[c][k] for k in objective_keys] for c in countries], dtype=np.float64)

    means = np.mean(raw_mat, axis=0)
    stds = np.maximum(np.std(raw_mat, axis=0, ddof=0), 1e-8)
    z_mat = (raw_mat - means[None, :]) / stds[None, :]
    mins = np.min(raw_mat, axis=0)
    maxs = np.max(raw_mat, axis=0)
    radar_mat = 100.0 * (raw_mat - mins[None, :]) / np.maximum(maxs[None, :] - mins[None, :], 1e-8)

    def _pareto_check(mat: np.ndarray) -> tuple[dict[str, bool], dict[str, list[str]]]:
        p_opt: dict[str, bool] = {}
        dom_by: dict[str, list[str]] = {}
        for i, ci in enumerate(countries):
            d_list: list[str] = []
            for j, cj in enumerate(countries):
                if i == j:
                    continue
                if np.all(mat[j] >= mat[i] - 1e-12) and np.any(mat[j] > mat[i] + 1e-9):
                    d_list.append(cj)
            dom_by[ci] = d_list
            p_opt[ci] = len(d_list) == 0
        return p_opt, dom_by

    pareto_optimal, dominated_by = _pareto_check(raw_mat)

    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(n_obj), size=n_dirichlet_draws)
    utilities = weights @ z_mat.T
    winners = np.argmax(utilities, axis=1)
    max_u = np.max(utilities, axis=1, keepdims=True)
    regrets = np.mean(max_u - utilities, axis=0)

    win_shares = {countries[i]: float(100.0 * np.mean(winners == i)) for i in range(n_c)}

    # Propagate Rubin-replicate estimation SEs through Pareto dominance & Dirichlet simplex!
    frontier_prob_pct = {c: (100.0 if pareto_optimal[c] else 0.0) for c in countries}
    win_share_ci95 = {c: [win_shares[c], win_shares[c]] for c in countries}
    if se_by_country is not None and n_uncertainty_draws > 0:
        se_mat = np.array([[max(se_by_country[c].get(k, 0.0), 0.0) for k in objective_keys] for c in countries])
        # Subsample 2,500 Dirichlet weights per posterior draw for fast exact joint integration
        w_sub = weights[: min(2500, n_dirichlet_draws)]
        mc_wins = np.zeros((n_uncertainty_draws, n_c), dtype=np.float64)
        mc_front = np.zeros((n_uncertainty_draws, n_c), dtype=np.float64)
        for b in range(n_uncertainty_draws):
            draw_raw = raw_mat + rng.normal(0.0, 1.0, size=raw_mat.shape) * se_mat
            p_b, _ = _pareto_check(draw_raw)
            for i, ci in enumerate(countries):
                mc_front[b, i] = 1.0 if p_b[ci] else 0.0
            m_b = np.mean(draw_raw, axis=0)
            s_b = np.maximum(np.std(draw_raw, axis=0, ddof=0), 1e-8)
            z_b = (draw_raw - m_b[None, :]) / s_b[None, :]
            u_b = w_sub @ z_b.T
            win_b = np.argmax(u_b, axis=1)
            for i in range(n_c):
                mc_wins[b, i] = 100.0 * np.mean(win_b == i)
        for i, ci in enumerate(countries):
            frontier_prob_pct[ci] = round(float(100.0 * np.mean(mc_front[:, i])), 1)
            lo_w, hi_w = np.percentile(mc_wins[:, i], [2.5, 97.5])
            win_share_ci95[ci] = [round(float(lo_w), 1), round(float(hi_w), 1)]

    archetypes = {
        "Balanced_Planner": [0.25, 0.25, 0.25, 0.25],
        "Academic_Mastery_First": [0.55, 0.15, 0.15, 0.15],
        "Disadvantaged_Equity_First": [0.15, 0.55, 0.15, 0.15],
        "Efficiency_WellBeing_First": [0.15, 0.15, 0.55, 0.15],
        "Workforce_Retention_First": [0.15, 0.15, 0.15, 0.55],
    }
    archetype_rankings: dict[str, list[dict[str, Any]]] = {}
    for aname, w_vec in archetypes.items():
        w_arr = np.asarray(w_vec, dtype=np.float64)
        scores = z_mat @ w_arr
        order = np.argsort(-scores)
        archetype_rankings[aname] = [
            {"rank": int(r + 1), "country": countries[idx], "utility_z": float(scores[idx])}
            for r, idx in enumerate(order)
        ]

    return {
        "countries": countries,
        "objectives": objective_keys,
        "raw_scores": {countries[i]: {objective_keys[d]: float(raw_mat[i, d]) for d in range(n_obj)} for i in range(n_c)},
        "z_scores": {countries[i]: {objective_keys[d]: float(z_mat[i, d]) for d in range(n_obj)} for i in range(n_c)},
        "radar_0_100": {countries[i]: {objective_keys[d]: float(radar_mat[i, d]) for d in range(n_obj)} for i in range(n_c)},
        "is_pareto_optimal": pareto_optimal,
        "pareto_frontier_prob_pct": frontier_prob_pct,
        "dominated_by": dominated_by,
        "dirichlet_win_share_pct": win_shares,
        "dirichlet_win_share_ci95": win_share_ci95,
        "expected_simplex_regret_z": {countries[i]: float(regrets[i]) for i in range(n_c)},
        "policy_archetype_rankings": archetype_rankings,
    }
