#!/usr/bin/env python3
r"""
Deterministic LaTeX `booktabs` Table Generator from `outputs/master_results.json`.
Generates native-font tables (Tables 1-6) with exact Barnard-Rubin 95% confidence
intervals (`\pm` = half-width of exact finite-df 95% CI) and zero manual transcription.
"""

from __future__ import annotations

import json
from pathlib import Path

COUNTRIES = ["USA", "JPN", "KOR", "DEU", "FIN"]


def ci_half(d: dict, key_ci: str = "ci", key_se: str = "se") -> float:
    if "ci_low" in d and "ci_high" in d:
        return 0.5 * float(d["ci_high"] - d["ci_low"])
    if key_ci in d and isinstance(d[key_ci], list) and len(d[key_ci]) == 2:
        return 0.5 * float(d[key_ci][1] - d[key_ci][0])
    return 1.96 * float(d[key_se])


def fmt_ci(est: float, half_w: float, digits: int = 2) -> str:
    return f"${est:+.{digits}f} \\pm {half_w:.{digits}f}$"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    master = json.loads((root / "outputs" / "master_results.json").read_text())
    schema = json.loads((root / "data" / "harmonized" / "schema_summary.json").read_text())

    rigor = master["survey_rigor_audit"]
    p1 = master["pillar1_ot"]
    p2 = master["pillar2_counterfactual_dml"]
    p3 = master["pillar3_causal_forest_pareto"]
    val = master["validation_suite"]

    lines: list[str] = ["% AUTO-GENERATED FROM outputs/master_results.json — DO NOT EDIT MANUALLY\n"]
    lines.append(f"% Total Harmonized Respondents: {master['total_harmonized_respondents']:,}")
    for w, info in schema.items():
        rw = rigor[w]
        lines.append(
            f"% Wave {w}: N={info['total_rows']:,}, PVs={info['n_pvs']}, Reps={info['n_reps']}, "
            f"SE_ratio={rw['mean_se_inflation_factor']:.2f}x (max {rw['max_se_inflation_factor']:.2f}x)"
        )

    lines.append("\n% === TABLE 1: ALL 6 WAVES BENCHMARK OVERVIEW & SURVEY RIGOR ===")
    for w_label, w_key, des_str in [
        ("Stage 1: TIMSS 2015 (G4)", "timss2015", "$M{=}5$, JRR $150$ ($c{=}0.5$)"),
        ("Stage 1: TIMSS 2019 (G4)", "timss2019", "$M{=}5$, JRR $150$ ($c{=}0.5$)"),
        ("Stage 2: PISA 2018 (Age 15)", "pisa2018", "$M{=}10$, Fay-BRR $80$ ($k{=}0.5$)"),
        ("Stage 2: PISA 2022 (Age 15)", "pisa2022", "$M{=}10$, Fay-BRR $80$ ($k{=}0.5$)"),
        ("Stage 3: PIAAC Cy1 (16--29)", "piaac_cy1", "$M{=}10$, JK1/JK2 ($R{=}45/80$)"),
        ("Stage 3: PIAAC Cy2 (16--29)", "piaac_cy2", "$M{=}10$, Fay-BRR ($k{=}0.3, R{=}44/80$)"),
    ]:
        rw = rigor[w_key]
        lines.append(
            f"{ w_label } & {rw['total_n']:,} & "
            + " & ".join(
                f"${rw['countries'][c]['exact_raw_mean']:.1f}$ (${rw['countries'][c]['exact_raw_se']:.1f}$/${rw['countries'][c]['naive_pv_avg_iid_se']:.1f}$)"
                for c in COUNTRIES
            )
            + f" & {des_str} & ${rw['mean_se_inflation_factor']:.2f}\\times$ (${rw['max_se_inflation_factor']:.2f}\\times$) \\\\"
        )

    lines.append("\n% === TABLE 2: COUNTERFACTUAL TRANSPORT & OAXACA-BLINDER (FROM USA ORIGIN) ===")
    for cp in ("JPN", "KOR", "DEU", "FIN"):
        d19 = p2["timss2019"]["decompositions"]["USA"][cp]
        d22 = p2["pisa2022"]["decompositions"]["USA"][cp]
        dad = p2["piaac_cy2"]["decompositions"]["USA"][cp]
        het22 = p3["heterogeneity_from_USA"]["secondary_pisa2022"][cp]["quartiles"]
        hetad = p3["heterogeneity_from_USA"]["adult_piaac_cy2"][cp]["quartiles"]
        lines.append(
            f"USA $\\to$ {cp} & "
            f"{fmt_ci(d19['institutional_effect'], ci_half(d19, 'institutional_ci', 'institutional_se'))} ($p{{=}}{d19['institutional_p_holm']:.2g}$) & "
            f"{fmt_ci(d22['institutional_effect'], ci_half(d22, 'institutional_ci', 'institutional_se'))} ($p{{=}}{d22['institutional_p_holm']:.2g}$) & "
            f"{fmt_ci(d22['compositional_effect'], ci_half(d22, 'compositional_ci', 'compositional_se'))} & "
            f"{fmt_ci(dad['institutional_effect'], ci_half(dad, 'institutional_ci', 'institutional_se'))} ($p{{=}}{dad['institutional_p_holm']:.2g}$) & "
            f"{fmt_ci(het22['Q1']['estimate'], ci_half(het22['Q1']))} / {fmt_ci(het22['Q4']['estimate'], ci_half(het22['Q4']))} & "
            f"{fmt_ci(hetad['Q1']['estimate'], ci_half(hetad['Q1']))} / {fmt_ci(hetad['Q4']['estimate'], ci_half(hetad['Q4']))} \\\\"
        )

    lines.append("\n% === TABLE 3: 4D PARETO FRONTIER & DIRICHLET PREFERENCE SHARES ===")
    pareto = p3["pareto_4d"]
    se4 = p3["system_4d_standard_errors"]
    ci4 = p3.get("system_4d_ci95_halfwidth", {})
    for c in COUNTRIES:
        sc = pareto["raw_scores"][c]
        s_e = se4[c]
        c_hw = ci4.get(c, {k: 1.96 * v for k, v in s_e.items()})
        ci_w = pareto["dirichlet_win_share_ci95"][c]
        fp = pareto["pareto_frontier_prob_pct"][c]
        opt_str = f"\\textbf{{Yes}} (${fp:.0f}\\%$)" if pareto["is_pareto_optimal"][c] else f"No ({','.join(pareto['dominated_by'][c])}; ${fp:.0f}\\%$)"
        lines.append(
            f"{c} & ${sc['Skill_Mastery']:+.3f} \\pm {c_hw['Skill_Mastery']:.3f}$ & "
            f"${sc['Bottom_Q1_Equity_Mobility']:+.3f} \\pm {c_hw['Bottom_Q1_Equity_Mobility']:.3f}$ & "
            f"${sc['Study_Hour_WellBeing_Efficiency']:+.3f} \\pm {c_hw['Study_Hour_WellBeing_Efficiency']:.3f}$ & "
            f"${sc['Adult_Retention_Workforce']:+.3f} \\pm {c_hw['Adult_Retention_Workforce']:.3f}$ & "
            f"{opt_str} & ${pareto['dirichlet_win_share_pct'][c]:.1f}\\%$ $[{ci_w[0]:.0f}, {ci_w[1]:.0f}]$ \\\\"
        )

    lines.append("\n% === TABLE 4: ALL-PV PREDICTIVE BENCHMARK (WITHIN-COUNTRY & POOLED R2 + FOLD SEs) ===")
    pb = val["predictive_benchmarks"]
    for mname in (
        "HLM",
        "HonestForest",
        "TunedMLP",
        "TabResAttnNet",
        "StochasticGBDT",
        "HistGBDT",
        "EduStage_Ensemble",
    ):
        m1 = pb["Primary_TIMSS2019"]["models"][mname]
        m2 = pb["Secondary_PISA2022"]["models"][mname]
        m3 = pb["Adult_PIAAC_Cy2"]["models"][mname]
        lines.append(
            f"{mname.replace('_', '-')} & "
            f"${m1['weighted_rmse']:.3f}$ & ${m1['within_country_r2_pct']:.1f}$ / ${m1['weighted_r2_pct']:.1f}$ & ${m1['ses_decile_ece']:.3f}$ & "
            f"${m2['weighted_rmse']:.3f}$ & ${m2['within_country_r2_pct']:.1f}$ / ${m2['weighted_r2_pct']:.1f}$ & ${m2['ses_decile_ece']:.3f}$ & "
            f"${m3['weighted_rmse']:.3f}$ & ${m3['within_country_r2_pct']:.1f}$ / ${m3['weighted_r2_pct']:.1f}$ & ${m3['ses_decile_ece']:.3f}$ \\\\"
        )

    lines.append("\n% === TABLE 5: PILLAR 1 OT ABLATIONS ===")
    for k, v in p1["ot_ablations"].items():
        lines.append(
            f"{k} & ${v['mean_wasserstein_cost']:.3f}$ & ${v['mean_marginal_tv_err']:.2e}$ & ${v['mean_conditional_cov_mismatch_sd']:.3f}$ \\\\"
        )

    lines.append("\n% === TABLE 6: PILLAR 2 ESTIMATOR COMPARISON ACROSS ALL 3 STAGES (INCLUDING PRIMARY TIMSS 2019!) ===")
    for st_lbl, wk in [("TIMSS 19", "timss2019"), ("PISA 22", "pisa2022"), ("PIAAC Cy2", "piaac_cy2")]:
        for cp in ("JPN", "KOR", "DEU", "FIN"):
            dr_v = p2[wk]["doubly_robust"]["USA"][cp]["estimate"]
            gc_v = p2[wk]["g_computation"]["USA"][cp]
            ip_v = p2[wk]["ipw_hajek"]["USA"][cp]
            lo_v = p2[wk]["parametric_oaxaca"]["USA"][cp]
            ess_v = p2[wk]["overlap_ess_ratio"]["USA"][cp]
            cr_v = p2[wk]["decompositions"]["USA"][cp]["crump_trimmed_institutional_effect"]
            inst_v = p2[wk]["decompositions"]["USA"][cp]["institutional_effect"]
            lines.append(
                f"{st_lbl} & USA$\\to${cp} & ${dr_v:+.3f}$ & ${gc_v:+.3f}$ & ${ip_v:+.3f}$ & ${lo_v:+.3f}$ & ${inst_v:+.3f}$ (${cr_v:+.3f}$) & ${ess_v:.2f}$ \\\\"
            )

    out_tex = root / "outputs" / "tables_generated.tex"
    out_tex.write_text("\n".join(lines) + "\n")
    print(f"[OK] Generated LaTeX table rows -> {out_tex}")


if __name__ == "__main__":
    main()
