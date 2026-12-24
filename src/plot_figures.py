#!/usr/bin/env python3
"""
Publication-Grade Vector Figure Suite for EduStage-Bench (`src/plot_figures.py`).

Renders 4 Okabe-Ito colorblind-safe vector PDFs in `paper/figures/`:
  - `fig1_ot_trajectories.pdf`: Survey-weighted Origin-Anchored Sinkhorn Optimal Transport
    trajectories (TIMSS 2015 Grade 4 -> PISA 2022 Age 15 -> PIAAC Cycle 2 Ages 16-29) overall
    and stratified by Bottom-25% (Q1) vs Top-25% (Q4) SES quartiles with 95% Rubin CIs.
  - `fig2_counterfactual_heatmap.pdf`: 5x5 Doubly-Robust Counterfactual Policy Transport
    heatmaps across Primary (TIMSS 2019), Secondary (PISA 2022), and Young Adulthood (PIAAC Cy2)
    + ML Oaxaca-Blinder decomposition with 95% Rubin CIs on both institutional & endowment components.
  - `fig3_pareto_frontier.pdf`: Cluster-Honest Causal Forest SES heterogeneity curves with 95% CI
    bands, 4D Normalized Trade-Off Polygon (with full 5-country legend), and Dirichlet Optimality Shares.
  - `fig4_sensitivity_temporal.pdf`: Chernozhukov-Cinelli-Hazlett DML OVB sensitivity bounds
    (non-collinear 1x-3x home literary capital) + Pre/Post-Pandemic Cross-Wave Concordance.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

COUNTRIES = ["USA", "JPN", "KOR", "DEU", "FIN"]
COUNTRY_LABELS = {
    "USA": "United States",
    "JPN": "Japan",
    "KOR": "South Korea",
    "DEU": "Germany",
    "FIN": "Finland",
}
PALETTE = {
    "USA": "#D55E00",  # Vermilion
    "JPN": "#0072B2",  # Blue
    "KOR": "#CC79A7",  # Reddish Purple
    "DEU": "#E69F00",  # Orange/Gold
    "FIN": "#009E73",  # Bluish Green
}
MARKERS = {"USA": "o", "JPN": "s", "KOR": "^", "DEU": "D", "FIN": "P"}
LINESTYLES = {"USA": "-", "JPN": "-", "KOR": "--", "DEU": "-.", "FIN": "-"}


def _ci_half(rub_dict: dict) -> float:
    if "ci_low" in rub_dict and "ci_high" in rub_dict:
        return 0.5 * float(rub_dict["ci_high"] - rub_dict["ci_low"])
    return 1.96 * float(rub_dict["se"])


def plot_fig1_ot_trajectories(master: dict, fig_dir: Path) -> None:
    p1 = master["pillar1_ot"]["countries"]
    fig = plt.figure(figsize=(10.5, 3.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.12, 1.18], wspace=0.29)

    stages_x = np.array([0, 1, 2])
    stage_names = ["Primary\n(TIMSS 15 G4)", "Secondary\n(PISA 22, 15)", "Young Adult\n(PIAAC Cy2)"]

    # Panel (a): Overall Origin-Anchored Sinkhorn Trajectories (with exact Barnard-Rubin 95% CIs)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.axhline(50.0, color="#888888", linestyle=":", linewidth=0.9, zorder=1)
    for c in COUNTRIES:
        ov = p1[c]["overall"]
        ys = [ov["p1_primary"]["estimate"], ov["p2_secondary"]["estimate"], ov["p3_adult"]["estimate"]]
        cis = [_ci_half(ov["p1_primary"]), _ci_half(ov["p2_secondary"]), _ci_half(ov["p3_adult"])]
        ax0.errorbar(
            stages_x,
            ys,
            yerr=cis,
            label=f"{c} ({COUNTRY_LABELS[c]})",
            color=PALETTE[c],
            marker=MARKERS[c],
            linestyle=LINESTYLES[c],
            linewidth=2.0,
            markersize=5.8,
            capsize=2.6,
            zorder=3,
        )
    ax0.set_xticks(stages_x)
    ax0.set_xticklabels(stage_names)
    ax0.set_ylabel("5-Country Equal-Senate Percentile")
    ax0.set_ylim(24, 76)
    ax0.set_title("(a) Origin-Anchored Cohort Trajectories", fontweight="bold", pad=8)
    ax0.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel (b): Disadvantaged Bottom-25% SES (Q1, solid) vs Affluent Top-25% SES (Q4, dotted) WITH 95% CIs
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.axhline(50.0, color="#888888", linestyle=":", linewidth=0.9, zorder=1)
    for c in COUNTRIES:
        q1 = p1[c]["by_ses_quartile"]["Q1"]
        q4 = p1[c]["by_ses_quartile"]["Q4"]
        y_q1 = [q1["p1_primary"]["estimate"], q1["p2_secondary"]["estimate"], q1["p3_adult"]["estimate"]]
        ci_q1 = [_ci_half(q1["p1_primary"]), _ci_half(q1["p2_secondary"]), _ci_half(q1["p3_adult"])]
        y_q4 = [q4["p1_primary"]["estimate"], q4["p2_secondary"]["estimate"], q4["p3_adult"]["estimate"]]
        ci_q4 = [_ci_half(q4["p1_primary"]), _ci_half(q4["p2_secondary"]), _ci_half(q4["p3_adult"])]
        ax1.errorbar(
            stages_x,
            y_q1,
            yerr=ci_q1,
            color=PALETTE[c],
            marker=MARKERS[c],
            linestyle="-",
            linewidth=2.0,
            markersize=5.4,
            capsize=2.2,
            zorder=4,
        )
        ax1.errorbar(
            stages_x,
            y_q4,
            yerr=ci_q4,
            color=PALETTE[c],
            marker=MARKERS[c],
            linestyle=":",
            linewidth=1.15,
            markersize=3.8,
            capsize=1.8,
            alpha=0.58,
            zorder=2,
        )
    ax1.set_xticks(stages_x)
    ax1.set_xticklabels(stage_names)
    ax1.set_ylabel("Percentile ($Q_1$ Solid vs. $Q_4$ Dotted)")
    ax1.set_ylim(13, 87)
    ax1.set_title("(b) SES Mobility Drift ($Q_1$ vs. $Q_4$, 95% CI)", fontweight="bold", pad=8)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel (c): Stage-to-Stage Human Capital Gain / Leakage (Delta_{1->2} vs Delta_{2->3})
    ax2 = fig.add_subplot(gs[0, 2])
    y_pos = np.arange(len(COUNTRIES))
    bar_h = 0.35
    d12 = [p1[c]["overall"]["drift_primary_to_secondary"]["estimate"] for c in COUNTRIES]
    d12_ci = [_ci_half(p1[c]["overall"]["drift_primary_to_secondary"]) for c in COUNTRIES]
    d23 = [p1[c]["overall"]["drift_secondary_to_adult"]["estimate"] for c in COUNTRIES]
    d23_ci = [_ci_half(p1[c]["overall"]["drift_secondary_to_adult"]) for c in COUNTRIES]

    ax2.axvline(0.0, color="#444444", linewidth=1.0)
    ax2.barh(
        y_pos - bar_h / 2,
        d12,
        height=bar_h,
        xerr=d12_ci,
        color="#56B4E9",
        edgecolor="#1f4e78",
        linewidth=0.7,
        capsize=2.2,
        label=r"Primary $\to$ Secondary ($\Delta P_{1\to 2}$)",
    )
    ax2.barh(
        y_pos + bar_h / 2,
        d23,
        height=bar_h,
        xerr=d23_ci,
        color="#009E73",
        edgecolor="#005a42",
        linewidth=0.7,
        capsize=2.2,
        label=r"Secondary $\to$ Adult ($\Delta P_{2\to 3}$)",
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(COUNTRIES)
    ax2.set_ylim(5.45, -0.55)
    min_x = min(min(d - e for d, e in zip(d12, d12_ci)), min(d - e for d, e in zip(d23, d23_ci))) - 3.0
    max_x = max(max(d + e for d, e in zip(d12, d12_ci)), max(d + e for d, e in zip(d23, d23_ci))) + 3.0
    ax2.set_xlim(min(min_x, -22.0), max(max_x, 21.0))
    ax2.set_xlabel("Percentile Drift (Percentage Points)")
    ax2.set_title("(c) Stage-to-Stage Gain vs. Leakage", fontweight="bold", pad=8)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.0, borderpad=0.32)
    ax2.grid(axis="x", alpha=0.25, linestyle="--")

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.03),
        ncol=5,
        frameon=False,
        fontsize=8.1,
    )
    fig.subplots_adjust(top=0.83, bottom=0.16, left=0.06, right=0.98)
    fig.savefig(fig_dir / "fig1_ot_trajectories.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_counterfactual_heatmap(master: dict, fig_dir: Path) -> None:
    p2 = master["pillar2_counterfactual_dml"]
    fig = plt.figure(figsize=(10.8, 3.65))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 1.0, 0.16, 1.32], wspace=0.21)

    panels = [
        ("(a) Primary (TIMSS 2019 G4)", "timss2019"),
        ("(b) Secondary (PISA 2022, 15)", "pisa2022"),
        ("(c) Young Adult (PIAAC Cy2)", "piaac_cy2"),
    ]
    im_ref = None
    for idx, (title, wname) in enumerate(panels):
        ax = fig.add_subplot(gs[0, idx])
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        mat = np.zeros((5, 5))
        for i, c_orig in enumerate(COUNTRIES):
            for j, c_inst in enumerate(COUNTRIES):
                mat[i, j] = p2[wname]["doubly_robust"][c_orig][c_inst]["estimate"]

        im_ref = ax.imshow(mat, cmap="RdYlBu", vmin=-0.65, vmax=0.65, aspect="equal")
        ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=0.85)
        ax.tick_params(which="minor", bottom=False, left=False)
        for i in range(5):
            for j in range(5):
                val = mat[i, j]
                txt_col = "white" if abs(val) > 0.40 else "#111111"
                weight = "bold" if i == j else "normal"
                label_str = f"[{val:+.2f}]" if i == j else f"{val:+.2f}"
                fsize = 6.6 if i == j else 7.0
                ax.text(j, i, label_str, ha="center", va="center", color=txt_col, fontsize=fsize, fontweight=weight)
        ax.set_xticks(range(5))
        ax.set_xticklabels(COUNTRIES, rotation=28, ha="right")
        ax.set_yticks(range(5))
        ax.set_yticklabels(COUNTRIES if idx == 0 else [""] * 5)
        if idx == 0:
            ax.set_ylabel("Student Origin Population ($P_c$)")
        ax.set_xlabel("Institutional Regime ($c'$)")
        ax.set_title(title, fontweight="bold", pad=7)

    # Panel (d): ML Oaxaca-Blinder Decomposition for US-Origin Population (with 95% CIs on ALL components!)
    axd = fig.add_subplot(gs[0, 4])
    targets = ["JPN", "KOR", "DEU", "FIN"]
    x_pos = np.arange(len(targets))
    w_bar = 0.20

    def _dec_ci(d_obj: dict, key_ci: str, key_se: str) -> float:
        if key_ci in d_obj and len(d_obj[key_ci]) == 2:
            return 0.5 * float(d_obj[key_ci][1] - d_obj[key_ci][0])
        return 1.96 * float(d_obj.get(key_se, 0.0))

    d_sec = p2["pisa2022"]["decompositions"]["USA"]
    d_ad = p2["piaac_cy2"]["decompositions"]["USA"]

    inst_sec = [d_sec[t]["institutional_effect"] for t in targets]
    inst_sec_ci = [_dec_ci(d_sec[t], "institutional_ci", "institutional_se") for t in targets]
    comp_sec = [d_sec[t]["compositional_effect"] for t in targets]
    comp_sec_ci = [_dec_ci(d_sec[t], "compositional_ci", "compositional_se") for t in targets]

    inst_ad = [d_ad[t]["institutional_effect"] for t in targets]
    inst_ad_ci = [_dec_ci(d_ad[t], "institutional_ci", "institutional_se") for t in targets]
    comp_ad = [d_ad[t]["compositional_effect"] for t in targets]
    comp_ad_ci = [_dec_ci(d_ad[t], "compositional_ci", "compositional_se") for t in targets]

    axd.axhline(0.0, color="#444444", linewidth=0.9)
    axd.bar(x_pos - 1.5 * w_bar, inst_sec, width=w_bar, yerr=inst_sec_ci, color="#0072B2", capsize=1.8, label="Inst. Regime (Age 15)")
    axd.bar(x_pos - 0.5 * w_bar, comp_sec, width=w_bar, yerr=comp_sec_ci, color="#E69F00", alpha=0.9, capsize=1.8, label="SES Endow. (Age 15)")
    axd.bar(x_pos + 0.5 * w_bar, inst_ad, width=w_bar, yerr=inst_ad_ci, color="#009E73", capsize=1.8, label="Inst. Regime (Adult)")
    axd.bar(x_pos + 1.5 * w_bar, comp_ad, width=w_bar, yerr=comp_ad_ci, color="#56B4E9", alpha=0.9, capsize=1.8, label="SES Endow. (Adult)")

    axd.set_xticks(x_pos)
    axd.set_xticklabels([f"USA$\\to${t}" for t in targets], rotation=15)
    axd.set_ylim(-0.22, 1.32)
    axd.set_ylabel("Effect Size (Pooled SD, 95% CI)")
    axd.set_title("(d) Oaxaca-Blinder ML Decomposition", fontweight="bold", pad=7)
    axd.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.4, ncol=1)
    axd.grid(axis="y", alpha=0.25, linestyle="--")

    if im_ref is not None:
        cbar_ax = fig.add_axes([0.08, 0.03, 0.55, 0.035])
        cb = fig.colorbar(im_ref, cax=cbar_ax, orientation="horizontal")
        cb.set_label(r"Counterfactual Mean Proficiency $\hat{\mu}_{c \to c'}$ (SD Units; Diagonal $[ \cdot ]$ = Factual)", fontsize=7.9)

    fig.subplots_adjust(bottom=0.22, top=0.88, left=0.06, right=0.98)
    fig.savefig(fig_dir / "fig2_counterfactual_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_pareto_frontier(master: dict, fig_dir: Path) -> None:
    p3 = master["pillar3_causal_forest_pareto"]
    het_sec = p3["heterogeneity_from_USA"]["secondary_pisa2022"]
    het_ad = p3["heterogeneity_from_USA"]["adult_piaac_cy2"]
    pareto = p3["pareto_4d"]

    fig = plt.figure(figsize=(11.3, 3.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.14, 1.06, 1.16], wspace=0.42)

    # Panel (a): Cluster-Honest Causal Forest CATE Curves WITH Barnard-Rubin 95% Confidence Bands
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9)
    for cp in ["JPN", "KOR", "DEU", "FIN"]:
        grid = np.asarray(het_sec[cp]["ses_grid_pct"])
        c_sec = np.asarray(het_sec[cp]["causal_forest_curve"])
        se_sec = np.asarray(het_sec[cp].get("causal_forest_curve_se", np.zeros_like(c_sec)))
        lo_sec = np.asarray(het_sec[cp].get("causal_forest_curve_ci_low", c_sec - 1.96 * se_sec))
        hi_sec = np.asarray(het_sec[cp].get("causal_forest_curve_ci_high", c_sec + 1.96 * se_sec))

        c_ad = np.asarray(het_ad[cp]["causal_forest_curve"])
        se_ad = np.asarray(het_ad[cp].get("causal_forest_curve_se", np.zeros_like(c_ad)))
        lo_ad = np.asarray(het_ad[cp].get("causal_forest_curve_ci_low", c_ad - 1.96 * se_ad))
        hi_ad = np.asarray(het_ad[cp].get("causal_forest_curve_ci_high", c_ad + 1.96 * se_ad))

        ax0.fill_between(grid, lo_sec, hi_sec, color=PALETTE[cp], alpha=0.11)
        ax0.plot(grid, c_sec, color=PALETTE[cp], linestyle="-", linewidth=1.9)
        ax0.fill_between(grid, lo_ad, hi_ad, color=PALETTE[cp], alpha=0.07)
        ax0.plot(grid, c_ad, color=PALETTE[cp], linestyle="--", linewidth=1.35, alpha=0.85)

    ax0.set_xlabel("Origin Student SES Percentile (USA)")
    ax0.set_ylabel(r"Conditional Regime Gain $\hat{\tau}_{\mathrm{USA}\to c'}(s)$ (SD)")
    ax0.set_ylim(-0.32, 1.22)
    ax0.set_title("(a) Honest Causal Forest CATE (95% CI)", fontweight="bold", pad=8)
    ax0.text(
        5.5,
        1.11,
        "Solid: Age 15  |  Dashed: Adult",
        fontsize=7.0,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.78},
    )
    ax0.grid(alpha=0.25, linestyle="--")

    # Panel (b): 4D Radar Trade-Off Chart (Polar) with inner r=0 ring (rorigin=-25) so r=0 vertices never collapse to a point
    ax1 = fig.add_subplot(gs[0, 1], polar=True)
    obj_keys = pareto["objectives"]
    short_labels = ["3-Stage\nMastery", "Bottom-$Q_1$ Mobility", "Study-Time &\nBelonging", "Retention & Workforce"]
    angles = np.linspace(0, 2 * np.pi, len(obj_keys), endpoint=False).tolist()
    angles += angles[:1]

    radar_handles = []
    radar_labels = []
    for c in COUNTRIES:
        vals = [pareto["radar_0_100"][c][k] for k in obj_keys]
        vals += vals[:1]
        is_front = pareto["is_pareto_optimal"][c]
        lw = 2.15 if is_front else 1.85
        ls = "-" if is_front else "--"
        zord = 6 if c == "USA" else (5 if not is_front else 4)
        (ln,) = ax1.plot(
            angles,
            vals,
            color=PALETTE[c],
            linewidth=lw,
            linestyle=ls,
            marker=MARKERS[c],
            markersize=4.8,
            markeredgecolor="white",
            markeredgewidth=0.55,
            zorder=zord,
        )
        radar_handles.append(ln)
        radar_labels.append(f"{c} ({COUNTRY_LABELS[c]})")
        ax1.fill(angles, vals, color=PALETTE[c], alpha=0.09 if is_front else 0.06, zorder=2)

    ax1.set_rorigin(-25)
    ax1.set_rlabel_position(32)
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(short_labels, fontsize=7.3)
    ax1.tick_params(axis="x", pad=11)
    # Anchor the 4 cardinal polar labels strictly outward from the r=100 boundary ring to prevent marker collision
    xtick_objs = ax1.get_xticklabels()
    if len(xtick_objs) == 4:
        xtick_objs[0].set_horizontalalignment("left")   # 0 rad (East: 3-Stage Mastery)
        xtick_objs[1].set_verticalalignment("bottom")   # pi/2 rad (North: Bottom-Q1 Mobility)
        xtick_objs[2].set_horizontalalignment("right")  # pi rad (West: Study-Time & Belonging)
        xtick_objs[3].set_verticalalignment("top")      # 3pi/2 rad (South: Retention & Workforce)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_yticklabels(["0", "25", "50", "75", ""], fontsize=6.3, color="#555555")
    ax1.set_rmin(0)
    ax1.set_rmax(106)
    ax1.set_title("(b) 4D Normalized Trade-Offs", fontweight="bold", y=1.25, pad=4)

    # Panel (c): 10,000-Draw Dirichlet Preference Optimality Shares (ticks strictly <= 100%!)
    ax2 = fig.add_subplot(gs[0, 2])
    shares = [pareto["dirichlet_win_share_pct"][c] for c in COUNTRIES]
    ci_map = pareto.get("dirichlet_win_share_ci95", {c: [pareto["dirichlet_win_share_pct"][c]] * 2 for c in COUNTRIES})
    regrets = [pareto["expected_simplex_regret_z"][c] for c in COUNTRIES]
    order = np.argsort(np.asarray([-shares[i] - (0.01 if pareto["is_pareto_optimal"][COUNTRIES[i]] else 0.0) + 1e-4 * regrets[i] for i in range(len(COUNTRIES))]))
    ord_cnts = [COUNTRIES[i] for i in order]
    ord_shares = [shares[i] for i in order]
    ord_regrets = [regrets[i] for i in order]
    ord_cols = [PALETTE[c] for c in ord_cnts]

    y_idx = np.arange(len(ord_cnts))
    bars = ax2.barh(y_idx, ord_shares, color=ord_cols, edgecolor="#222222", linewidth=0.7, height=0.55)
    for bar, sh, rg, c in zip(bars, ord_shares, ord_regrets, ord_cnts):
        star = "*" if pareto["is_pareto_optimal"][c] else ""
        ci_lo, ci_hi = ci_map[c]
        if sh > 0.05 or pareto["is_pareto_optimal"][c]:
            lbl = f"{sh:.1f}%{star} [{ci_lo:.0f}–{ci_hi:.0f}%]"
        else:
            lbl = f"{sh:.1f}% (regret {rg:.2f})"
        ax2.text(
            min(sh + 1.5, 92.0) if sh < 72.0 else max(sh - 2.0, 2.0),
            bar.get_y() + bar.get_height() / 2,
            lbl,
            va="center",
            ha="left" if sh < 72.0 else "right",
            color="#111111" if sh < 72.0 else "white",
            fontweight="bold" if sh >= 72.0 else "normal",
            fontsize=7.1,
        )
    ax2.set_yticks(y_idx)
    ax2.set_yticklabels(ord_cnts)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 103.0)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Dirichlet Preference-Simplex Win Share (%)")
    ax2.set_title("(c) Pareto Win Share (* = Frontier, 95% CI)", fontweight="bold", pad=8)
    ax2.grid(axis="x", alpha=0.25, linestyle="--")

    fig.legend(
        radar_handles,
        radar_labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.05),
        ncol=5,
        frameon=False,
        fontsize=8.0,
    )
    fig.subplots_adjust(top=0.81, bottom=0.17, left=0.06, right=0.98)
    pos1 = ax1.get_position()
    ax1.set_position([pos1.x0 + 0.015, pos1.y0 + 0.01, pos1.width - 0.03, pos1.height - 0.11])
    fig.savefig(fig_dir / "fig3_pareto_frontier.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_sensitivity_temporal(master: dict, fig_dir: Path) -> None:
    val = master["validation_suite"]
    ovb_sec = val["ovb_sensitivity"]["pisa2022"]
    ovb_ad = val["ovb_sensitivity"]["piaac_cy2"]
    p2 = master["pillar2_counterfactual_dml"]

    fig = plt.figure(figsize=(10.2, 3.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.08], wspace=0.27)

    # Panel (a): Non-Collinear Chernozhukov-Cinelli-Hazlett DML Confounding Bounds (0x..3x Home Books Capital)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.axhline(0.0, color="#222222", linestyle="--", linewidth=1.1)
    mults = np.array([0, 1, 2, 3])
    mult_labels = ["Unconfounded\n($0\\times$)", "$1\\times$ Books\nCapital", "$2\\times$ Books\nCapital", "$3\\times$ Books\nCapital"]

    all_y = []
    for cp, stage_tag, ovb_dict, ls in [
        ("JPN", "Age 15", ovb_sec, "-"),
        ("KOR", "Age 15", ovb_sec, "-"),
        ("JPN", "Adult", ovb_ad, "--"),
        ("FIN", "Adult", ovb_ad, "--"),
        ("DEU", "Adult", ovb_ad, "--"),
    ]:
        entry = ovb_dict[f"USA_to_{cp}"]
        ys = [
            entry["estimate"],
            entry["confounder_multipliers"]["1x_home_books_capital"]["worst_case_estimate"],
            entry["confounder_multipliers"]["2x_home_books_capital"]["worst_case_estimate"],
            entry["confounder_multipliers"]["3x_home_books_capital"]["worst_case_estimate"],
        ]
        all_y.extend(ys)
        rv = entry["robustness_value_q1_pct"]
        ax0.plot(
            mults,
            ys,
            color=PALETTE[cp],
            marker=MARKERS[cp],
            linestyle=ls,
            linewidth=1.9,
            markersize=5.4,
            label=f"USA$\\to${cp} ({stage_tag}, $RV={rv:.1f}\\%$)",
        )
    ax0.set_xticks(mults)
    ax0.set_xticklabels(mult_labels)
    ylo = min(min(all_y) - 0.12, -0.25)
    yhi = max(max(all_y) + 0.72, 1.54)
    ax0.set_ylim(ylo, yhi)
    ax0.set_ylabel("Worst-Case Adjusted Regime Effect (SD)")
    ax0.set_title("(a) Nonparametric DML Omitted-Confounder Bounds", fontweight="bold", pad=8)
    ax0.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.6, ncol=2)
    ax0.grid(alpha=0.25, linestyle="--")

    # Panel (b): Pre- vs. Post-Pandemic 25-Cell Counterfactual Matrix Concordance
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot([-0.75, 0.75], [-0.75, 0.75], color="#777777", linestyle=":", linewidth=1.1, label="Identity ($y = x$)")
    wave_pairs = [
        ("TIMSS 2015 vs. 2019", "timss2015", "timss2019", "#56B4E9", "o", val["temporal_stability"]["primary_timss_2015_vs_2019"]),
        ("PISA 2018 vs. 2022", "pisa2018", "pisa2022", "#D55E00", "s", val["temporal_stability"]["secondary_pisa_2018_vs_2022"]),
        ("PIAAC Cy1 vs. Cy2", "piaac_cy1", "piaac_cy2", "#009E73", "^", val["temporal_stability"]["adult_piaac_cy1_vs_cy2"]),
    ]
    for label, wa, wb, col, mk, st_info in wave_pairs:
        xs, ys = [], []
        for c in COUNTRIES:
            for cp in COUNTRIES:
                xs.append(p2[wa]["doubly_robust"][c][cp]["estimate"])
                ys.append(p2[wb]["doubly_robust"][c][cp]["estimate"])
        r_val = st_info["matrix_25cell_pearson_r"]
        rho_val = st_info["matrix_25cell_spearman_rho"]
        ax1.scatter(
            xs,
            ys,
            color=col,
            marker=mk,
            s=32,
            alpha=0.82,
            edgecolors="#222222",
            linewidths=0.4,
            label=f"{label} ($r={r_val:.2f}, \\rho={rho_val:.2f}$)",
        )
    ax1.set_xlim(-0.72, 0.72)
    ax1.set_ylim(-0.72, 0.72)
    ax1.set_xlabel(r"Earlier-Wave Counterfactual $\hat{\mu}_{c \to c'}$ (SD)")
    ax1.set_ylabel(r"Later-Wave Counterfactual $\hat{\mu}_{c \to c'}$ (SD)")
    ax1.set_title("(b) Cross-Wave & Post-Pandemic Stability", fontweight="bold", pad=8)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.1)
    ax1.grid(alpha=0.25, linestyle="--")

    fig.subplots_adjust(top=0.88, bottom=0.18, left=0.07, right=0.98)
    fig.savefig(fig_dir / "fig4_sensitivity_temporal.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    master = json.loads((root / "outputs" / "master_results.json").read_text())
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_ot_trajectories(master, fig_dir)
    plot_fig2_counterfactual_heatmap(master, fig_dir)
    plot_fig3_pareto_frontier(master, fig_dir)
    plot_fig4_sensitivity_temporal(master, fig_dir)
    print(f"[OK] Rendered 4 vector PDF figures into {fig_dir}")


if __name__ == "__main__":
    main()
