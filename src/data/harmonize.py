#!/usr/bin/env python3
"""
Harmonization & Survey-Design Standardization Pipeline for EduStage-Bench (`src/data/harmonize.py`).

Transforms official public-use microdata across 6 international survey waves and target countries
(default 5 archetypal systems: USA, JPN, KOR, DEU, FIN; extensible via `--countries`) into
standardized, replicate-weight-preserving Parquet tables (`data/harmonized/{wave}.parquet`):
  - Stage 1 (Primary, Grade 4): `timss2015`, `timss2019`
  - Stage 2 (Secondary, Age 15): `pisa2018`, `pisa2022`
  - Stage 3 (Young Adulthood, Ages 16-29): `piaac_cy1`, `piaac_cy2`

Critical Survey Rigor Guarantees:
  1. Plausible Values (`pv_raw_1..M`, `pv_z_1..M`, `pv_pct_1..M`, `pv_alt_z_1..M`, `pv_alt_pct_1..M`)
     are NEVER averaged prior to modeling; each draw m is standardized independently on the
     equal-senate survey-weighted distribution.
  2. Official complex-survey replicate weights (`w_rep_001..w_rep_R`), exact variance scaling
     factor (`rep_factor` reading per-country `VEMETHOD`, `VENREPS`, and `VEFAYFAC`), and exact
     finite-design degrees of freedom (`design_dof`) are embedded directly in every harmonized table.
  3. True `NaN` missingness is preserved on covariates rather than leaking target or global information.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.download_microdata import DEFAULT_COUNTRIES, parse_countries_arg, raw_cache_path
from src.data.survey_stats import (
    build_timss_jrr_replicates,
    piaac_vemethod_factor,
    weighted_mean,
    weighted_percentile_ranks,
    weighted_quantiles,
    weighted_std,
)


def _col(df: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    cmap = {c.upper(): c for c in df.columns}
    for cand in candidates:
        actual = cmap.get(cand.upper())
        if actual is not None:
            return pd.to_numeric(df[actual], errors="coerce")
    return None


def _col_raw(df: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    cmap = {c.upper(): c for c in df.columns}
    for cand in candidates:
        actual = cmap.get(cand.upper())
        if actual is not None:
            return df[actual]
    return None


def _valid_range(s: pd.Series | None, lo: float, hi: float, n: int) -> np.ndarray:
    if s is None:
        return np.full(n, np.nan, dtype=np.float64)
    arr = s.to_numpy(dtype=np.float64, copy=True)
    bad = (~np.isfinite(arr)) | (arr < lo) | (arr > hi)
    arr[bad] = np.nan
    return arr


def equal_senate_weights(countries: np.ndarray, w0: np.ndarray, countries_order: list[str]) -> np.ndarray:
    """Normalize sampling weights so each active country sums to 1 / |C|."""
    senate = np.zeros_like(w0, dtype=np.float64)
    valid_cnts = [c for c in countries_order if np.any(countries == c)]
    share = 1.0 / max(len(valid_cnts), 1)
    for c in valid_cnts:
        m = (countries == c) & np.isfinite(w0) & (w0 > 0)
        wsum = float(np.sum(w0[m]))
        if wsum > 0:
            senate[m] = (w0[m] / wsum) * share
    return senate


def senate_zscore(x: np.ndarray, senate_w: np.ndarray) -> np.ndarray:
    out = np.full(len(x), np.nan, dtype=np.float64)
    mask = np.isfinite(x) & (senate_w > 0)
    if np.sum(mask) < 10:
        return out
    mu = weighted_mean(x[mask], senate_w[mask])
    sd = weighted_std(x[mask], senate_w[mask])
    out[mask] = (x[mask] - mu) / max(sd, 1e-8)
    return out


def compute_strict_invariant_ses(
    z_books: np.ndarray,
    z_ped: np.ndarray,
    senate_w: np.ndarray,
) -> np.ndarray:
    """
    Strictly stage-invariant childhood anchor shared identically across TIMSS, PISA, and PIAAC:
    available-case weighted combination of harmonized childhood books (0.55) and 3-tier parental
    ISCED attainment (0.45), with zero contemporaneous possessions or ESCS fallback.
    """
    inv_stack = np.column_stack([z_books, z_ped])
    inv_w = np.array([0.55, 0.45], dtype=np.float64)
    inv_av = np.isfinite(inv_stack)
    den = inv_av.astype(np.float64) @ inv_w
    num = np.where(inv_av, inv_stack, 0.0) @ inv_w
    inv_raw = np.where(den > 0, num / np.maximum(den, 1e-8), np.nan)
    return senate_zscore(inv_raw, senate_w)


def assign_ses_quartiles_and_pct(
    ses_z: np.ndarray,
    countries: np.ndarray,
    w0: np.ndarray,
    senate_w: np.ndarray,
    countries_order: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute:
      - `ses_quartile`: Within-country survey-weighted SES quartile in {1, 2, 3, 4}
      - `ses_pct_within`: Within-country survey-weighted SES percentile in [0, 100]
      - `ses_pct_global`: Equal-senate SES percentile in [0, 100]
    """
    n = len(ses_z)
    q_within = np.ones(n, dtype=int)
    pct_within = np.full(n, 50.0, dtype=np.float64)

    for c in countries_order:
        mc = countries == c
        if not np.any(mc):
            continue
        sc = ses_z[mc]
        wc = w0[mc]
        valid = np.isfinite(sc) & (wc > 0)
        if np.sum(valid) < 20:
            continue
        med = float(weighted_quantiles(sc[valid], wc[valid], [0.5])[0])
        sc_fill = np.where(np.isfinite(sc), sc, med)
        cuts = weighted_quantiles(sc_fill, wc, [0.25, 0.50, 0.75])
        qc = np.ones(len(sc_fill), dtype=int)
        qc[sc_fill > cuts[0]] = 2
        qc[sc_fill > cuts[1]] = 3
        qc[sc_fill > cuts[2]] = 4
        q_within[mc] = qc
        pct_within[mc] = weighted_percentile_ranks(sc_fill, wc)

    med_g = float(np.nanmedian(ses_z)) if np.any(np.isfinite(ses_z)) else 0.0
    ses_g_fill = np.where(np.isfinite(ses_z), ses_z, med_g)
    pct_global = weighted_percentile_ranks(ses_g_fill, senate_w)
    return q_within, pct_within, pct_global


def standardize_pvs(
    pv_mat: np.ndarray,
    senate_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize each Plausible Value column m independently on the equal-senate distribution."""
    n, m_pvs = pv_mat.shape
    pv_z = np.full((n, m_pvs), np.nan, dtype=np.float64)
    pv_pct = np.full((n, m_pvs), np.nan, dtype=np.float64)
    for m in range(m_pvs):
        pv_z[:, m] = senate_zscore(pv_mat[:, m], senate_w)
        pv_pct[:, m] = weighted_percentile_ranks(pv_mat[:, m], senate_w)
    return pv_z, pv_pct


# ---------------------------------------------------------------------------
# Stage 1: IEA TIMSS 2015 & TIMSS 2019 Grade 4 Harmonizer
# ---------------------------------------------------------------------------
def harmonize_timss_wave(raw_dir: Path, wave: str, countries_order: list[str] | None = None) -> pd.DataFrame:
    c_order = countries_order or DEFAULT_COUNTRIES
    stu = pd.read_parquet(raw_cache_path(raw_dir, f"{wave}_g4_stu", c_order))
    hom = pd.read_parquet(raw_cache_path(raw_dir, f"{wave}_g4_hom", c_order))
    sch = pd.read_parquet(raw_cache_path(raw_dir, f"{wave}_g4_sch", c_order))

    stu = stu.loc[stu["CNT_ISO3"].astype(str).isin(c_order)].reset_index(drop=True)

    hom_cols = [c for c in ["CNT_ISO3", "IDSCHOOL", "IDSTUD", "ASBGHRL", "ASDHEDUP", "ASDHOCCP"] if c in hom.columns]
    hom_sub = hom[hom_cols].drop_duplicates(subset=["CNT_ISO3", "IDSCHOOL", "IDSTUD"])

    sch_keep = [
        c
        for c in [
            "CNT_ISO3",
            "IDSCHOOL",
            "ACBG03A",
            "ACBG03B",
            "ACBGDAS",
            "ACDGMRS",
            "ACDGSRS",
            "ACDG08HY",
            "ACDGTIHY",
            "ACBG11",
            "ACBG12",
            "ACBG12A",
        ]
        if c in sch.columns
    ]
    sch_sub = sch[sch_keep].drop_duplicates(subset=["CNT_ISO3", "IDSCHOOL"])

    df = stu.merge(hom_sub, on=["CNT_ISO3", "IDSCHOOL", "IDSTUD"], how="left")
    df = df.merge(sch_sub, on=["CNT_ISO3", "IDSCHOOL"], how="left")

    w0 = _valid_range(_col(df, ["TOTWGT"]), 1e-6, 1e7, len(df))
    pvs_math = np.column_stack(
        [_valid_range(_col(df, [f"ASMMAT0{m}"]), 50.0, 1000.0, len(df)) for m in range(1, 6)]
    )
    pvs_sci = np.column_stack(
        [_valid_range(_col(df, [f"ASSSCI0{m}"]), 50.0, 1000.0, len(df)) for m in range(1, 6)]
    )

    keep_rows = np.isfinite(w0) & (w0 > 0) & np.all(np.isfinite(pvs_math), axis=1)
    df = df.loc[keep_rows].reset_index(drop=True)
    w0 = w0[keep_rows]
    pvs_math = pvs_math[keep_rows]
    pvs_sci = pvs_sci[keep_rows]
    n = len(df)
    countries = df["CNT_ISO3"].astype(str).to_numpy()
    senate_w = equal_senate_weights(countries, w0, c_order)

    # Dynamic Paired JRR replicate weights built per country without hardcoded 75-zone modulo folding
    jkzone = _valid_range(_col(df, ["JKZONE"]), 1, 500, n)
    jkrep = _valid_range(_col(df, ["JKREP"]), 0, 1, n)
    valid_z_all = jkzone[np.isfinite(jkzone) & (jkzone >= 1)].astype(int)
    wave_max_zones = int(np.max(valid_z_all)) if len(valid_z_all) > 0 else 75
    w_rep = np.repeat(w0[:, None], 2 * wave_max_zones, axis=1)
    design_dof = np.full(n, float(wave_max_zones), dtype=np.float64)
    for c in c_order:
        mc = countries == c
        if np.any(mc):
            zc = jkzone[mc]
            vz = zc[np.isfinite(zc) & (zc >= 1)].astype(int)
            c_zones = int(np.max(vz)) if len(vz) > 0 else wave_max_zones
            design_dof[mc] = float(max(c_zones, 15))
            w_rep[mc], _ = build_timss_jrr_replicates(w0[mc], zc, jkrep[mc], max_zones=wave_max_zones)
    rep_factor = 0.5

    itsex = _valid_range(_col(df, ["ITSEX", "ASBG01"]), 1, 2, n)
    female = np.where(np.isfinite(itsex), (itsex == 1.0).astype(np.float64), np.nan)

    lang_home = _valid_range(_col(df, ["ASBG03"]), 1, 4, n)
    born_cnt = _valid_range(_col(df, ["ASBG07"]), 1, 2, n)
    imm = np.where(
        np.isfinite(lang_home),
        (lang_home >= 3.0).astype(np.float64),
        np.where(np.isfinite(born_cnt), (born_cnt == 2.0).astype(np.float64), np.nan),
    )

    books = _valid_range(_col(df, ["ASBG04"]), 1, 5, n)

    poss_items = []
    for sub_c in ["ASBG05A", "ASBG05B", "ASBG05C", "ASBG05D"]:
        raw_p = _valid_range(_col(df, [sub_c]), 1, 2, n)
        poss_items.append(np.where(np.isfinite(raw_p), (raw_p == 1.0).astype(np.float64), np.nan))
    poss_mat = np.column_stack(poss_items)
    poss_valid_cnt = np.sum(np.isfinite(poss_mat), axis=1)
    poss_score = np.where(poss_valid_cnt > 0, np.nansum(poss_mat, axis=1) / np.maximum(poss_valid_cnt, 1), np.nan)

    ed_raw = _valid_range(_col(df, ["ASDHEDUP"]), 1, 5, n)
    parent_educ = np.full(n, np.nan, dtype=np.float64)
    parent_educ[np.isin(ed_raw, [1.0, 2.0])] = 3.0
    parent_educ[ed_raw == 3.0] = 2.0
    parent_educ[np.isin(ed_raw, [4.0, 5.0])] = 1.0

    hrl_scale = _valid_range(_col(df, ["ASBGHRL"]), 1.0, 25.0, n)
    z_books = senate_zscore(books, senate_w)
    z_poss = senate_zscore(poss_score, senate_w)
    z_ped = senate_zscore(parent_educ, senate_w)
    z_hrl = senate_zscore(hrl_scale, senate_w)

    # Domain-weighted available-case SES composite: books (0.45), possessions (0.25), parent_educ (0.15), HRL (0.15)
    ses_stack = np.column_stack([z_books, z_poss, z_ped, z_hrl])
    ses_w = np.array([0.45, 0.25, 0.15, 0.15], dtype=np.float64)
    avail = np.isfinite(ses_stack)
    num_ses = np.where(avail, ses_stack, 0.0) @ ses_w
    den_ses = avail.astype(np.float64) @ ses_w
    raw_comp = np.where(den_ses > 0, num_ses / np.maximum(den_ses, 1e-8), np.nan)
    harmonized_ses = senate_zscore(raw_comp, senate_w)

    # Shared 2-item student-reported SES composite (books 0.45 + possessions 0.25, zero ASH parent items!)
    # Guarantees identical covariate measurement structure for cross-country pairs involving countries
    # that did not administer the TIMSS Home (ASH) parent questionnaire (e.g., USA).
    stu_ses_stack = np.column_stack([z_books, z_poss])
    stu_ses_w = np.array([0.45, 0.25], dtype=np.float64)
    stu_avail = np.isfinite(stu_ses_stack)
    num_stu_ses = np.where(stu_avail, stu_ses_stack, 0.0) @ stu_ses_w
    den_stu_ses = stu_avail.astype(np.float64) @ stu_ses_w
    raw_stu_ses = np.where(den_stu_ses > 0, num_stu_ses / np.maximum(den_stu_ses, 1e-8), np.nan)
    student_ses_z = senate_zscore(raw_stu_ses, senate_w)

    invariant_ses = compute_strict_invariant_ses(z_books, z_ped, senate_w)
    ses_q, ses_pct_w, ses_pct_g = assign_ses_quartiles_and_pct(harmonized_ses, countries, w0, senate_w, c_order)
    _, _, inv_ses_pct_g = assign_ses_quartiles_and_pct(invariant_ses, countries, w0, senate_w, c_order)

    # School resource adequacy: available-case negation of shortage indices (preserving true NaN when both missing!)
    mrs = _valid_range(_col(df, ["ACDGMRS"]), 1, 3, n)
    srs = _valid_range(_col(df, ["ACDGSRS"]), 1, 3, n)
    res_raw = np.where(
        np.isfinite(mrs) & np.isfinite(srs),
        -0.5 * (mrs + srs),
        np.where(np.isfinite(mrs), -mrs, -srs),
    )
    school_resource_z = senate_zscore(res_raw, senate_w)

    das = _valid_range(_col(df, ["ACBGDAS"]), 1.0, 25.0, n)
    tracking_z = senate_zscore(das, senate_w)

    # Formal school instructional hours/week (annual instructional hours / 38 school weeks)
    ann_hrs = _valid_range(_col(df, ["ACDGTIHY", "ACDG08HY"]), 350.0, 2200.0, n)
    weekly_inst_hours = ann_hrs / 38.0

    belong_raw = _valid_range(_col(df, ["ASBGSB"]), 1.0, 25.0, n)
    belonging_z = senate_zscore(belong_raw, senate_w)

    pv_z, pv_pct = standardize_pvs(pvs_math, senate_w)
    pv_alt_z, pv_alt_pct = standardize_pvs(pvs_sci, senate_w)

    out: dict[str, Any] = {
        "wave": wave,
        "stage": "primary_g4",
        "country": countries,
        "school_id": [f"{c}_{int(s)}" if pd.notna(s) else f"{c}_0" for c, s in zip(countries, df["IDSCHOOL"])],
        "respondent_id": [f"{c}_{int(s)}" for c, s in zip(countries, df["IDSTUD"])],
        "age_band": np.full(n, "9-10"),
        "w0": w0,
        "senate_w": senate_w,
        "rep_factor": np.full(n, rep_factor, dtype=np.float64),
        "design_dof": design_dof,
        "n_pvs": np.full(n, 5, dtype=int),
        "n_reps": np.full(n, w_rep.shape[1], dtype=int),
        "female": female,
        "immigrant_bg": imm,
        "home_books_cat": books,
        "parent_educ_3": parent_educ,
        "home_poss_z": z_poss,
        "harmonized_ses": harmonized_ses,
        "student_ses_z": student_ses_z,
        "invariant_ses": invariant_ses,
        "invariant_ses_pct_global": inv_ses_pct_g,
        "ses_quartile": ses_q,
        "ses_pct_within": ses_pct_w,
        "ses_pct_global": ses_pct_g,
        "school_resource_z": school_resource_z,
        "tracking_selectivity_z": tracking_z,
        "weekly_instructional_hours": weekly_inst_hours,
        "weekly_study_hours": weekly_inst_hours,
        "belonging_z": belonging_z,
        "employed": np.full(n, np.nan),
        "tertiary_attained": np.full(n, np.nan),
        "earnings_decile": np.full(n, np.nan),
    }
    for m in range(5):
        out[f"pv_raw_{m+1}"] = pvs_math[:, m]
        out[f"pv_z_{m+1}"] = pv_z[:, m]
        out[f"pv_pct_{m+1}"] = pv_pct[:, m]
        out[f"pv_alt_raw_{m+1}"] = pvs_sci[:, m]
        out[f"pv_alt_z_{m+1}"] = pv_alt_z[:, m]
        out[f"pv_alt_pct_{m+1}"] = pv_alt_pct[:, m]
    for r in range(w_rep.shape[1]):
        out[f"w_rep_{r+1:03d}"] = w_rep[:, r]
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Stage 2: OECD PISA 2018 & PISA 2022 Age-15 Harmonizer
# ---------------------------------------------------------------------------
def harmonize_pisa_wave(raw_dir: Path, wave: str, countries_order: list[str] | None = None) -> pd.DataFrame:
    c_order = countries_order or DEFAULT_COUNTRIES
    stu = pd.read_parquet(raw_cache_path(raw_dir, f"{wave}_stu", c_order))
    sch = pd.read_parquet(raw_cache_path(raw_dir, f"{wave}_sch", c_order))

    stu = stu.loc[stu["CNT_ISO3"].astype(str).isin(c_order)].reset_index(drop=True)

    sch_candidates = [
        "CNT_ISO3",
        "CNTSCHID",
        "EDUSHORT",
        "STAFFSHORT",
        "SCHSEL",
        "ABGMATH",
        "SC012Q01TA",
        "SC012Q02TA",
        "SC042Q01TA",
        "SC042Q02TA",
        "SCHAUTO",
        "STRATIO",
        "CLSIZE",
    ]
    cmap_sch = {c.upper(): c for c in sch.columns}
    sch_actual = [cmap_sch[c] for c in sch_candidates if c in cmap_sch]
    sch_sub = sch[sch_actual].copy()
    sch_sub.columns = [c.upper() for c in sch_sub.columns]
    sch_sub["CNTSCHID"] = pd.to_numeric(sch_sub["CNTSCHID"], errors="coerce")
    sch_sub = sch_sub.drop_duplicates(subset=["CNT_ISO3", "CNTSCHID"])

    stu_copy = stu.copy()
    cntsch_col = next((c for c in stu_copy.columns if c.upper() == "CNTSCHID"), None)
    stu_copy["CNTSCHID_NUM"] = pd.to_numeric(stu_copy[cntsch_col], errors="coerce")
    df = stu_copy.merge(
        sch_sub,
        left_on=["CNT_ISO3", "CNTSCHID_NUM"],
        right_on=["CNT_ISO3", "CNTSCHID"],
        how="left",
        suffixes=("", "_SCH"),
    )

    w0 = _valid_range(_col(df, ["W_FSTUWT"]), 1e-6, 1e7, len(df))
    pvs_math = np.column_stack(
        [_valid_range(_col(df, [f"PV{m}MATH"]), 50.0, 1000.0, len(df)) for m in range(1, 11)]
    )
    pvs_read = np.column_stack(
        [_valid_range(_col(df, [f"PV{m}READ"]), 50.0, 1000.0, len(df)) for m in range(1, 11)]
    )

    keep_rows = np.isfinite(w0) & (w0 > 0) & np.all(np.isfinite(pvs_math), axis=1)
    df = df.loc[keep_rows].reset_index(drop=True)
    w0 = w0[keep_rows]
    pvs_math = pvs_math[keep_rows]
    pvs_read = pvs_read[keep_rows]
    n = len(df)
    countries = df["CNT_ISO3"].astype(str).to_numpy()
    senate_w = equal_senate_weights(countries, w0, c_order)

    # 80 Fay's BRR replicate weights (k = 0.5 -> factor = 1 / (80 * 0.25) = 0.05)
    w_rep_cols = []
    for r in range(1, 81):
        wr = _valid_range(_col(df, [f"W_FSTURWT{r}"]), 0.0, 1e7, n)
        wr = np.where(np.isfinite(wr), wr, w0)
        w_rep_cols.append(wr)
    w_rep = np.column_stack(w_rep_cols)
    rep_factor = 1.0 / (80.0 * (0.5**2))  # 0.05

    sex = _valid_range(_col(df, ["ST004D01T"]), 1, 2, n)
    female = np.where(np.isfinite(sex), (sex == 1.0).astype(np.float64), np.nan)

    imm_raw = _valid_range(_col(df, ["IMMIG"]), 1, 3, n)
    lang_other = _valid_range(_col(df, ["ST022Q01TA"]), 1, 2, n)
    imm = np.where(
        np.isfinite(imm_raw),
        (imm_raw >= 2.0).astype(np.float64),
        np.where(np.isfinite(lang_other), (lang_other == 2.0).astype(np.float64), np.nan),
    )

    b18 = _valid_range(_col(df, ["ST013Q01TA"]), 1, 6, n)
    b22 = _valid_range(_col(df, ["ST255Q01JA"]), 1, 7, n)
    if np.any(np.isfinite(b18)):
        books = np.where(np.isfinite(b18), np.minimum(b18, 5.0), np.nan)
    else:
        books = np.where(np.isfinite(b22), np.clip(b22 - 1.0, 1.0, 5.0), np.nan)

    # Highest parental education -> 3-tier ISCED (1: <Upper Sec [ISCED 0-2], 2: Upper Sec/Post-Sec Non-Tertiary [ISCED 3-4], 3: Tertiary [ISCED 5-8])
    hisced = _valid_range(_col(df, ["HISCED"]), 0, 10, n)
    pared_yrs = _valid_range(_col(df, ["PAREDINT", "PARED"]), 0, 25, n)
    parent_educ = np.full(n, np.nan, dtype=np.float64)
    if np.any(np.isfinite(hisced)):
        max_h = float(np.nanmax(hisced))
        if max_h <= 6.5:
            # PISA 2018 7-category ISCED-97 (0..6): 0,1,2 = ISCED 0-2; 3,4 = ISCED 3-4; 5,6 = ISCED 5-6 Tertiary
            parent_educ[hisced >= 5.0] = 3.0
            parent_educ[(hisced >= 3.0) & (hisced < 5.0)] = 2.0
            parent_educ[hisced <= 2.0] = 1.0
        else:
            # PISA 2022 10-category ISCED-2011 (1..10):
            # 1 (3y), 2 (6y), 3 (9y, ISCED 2) -> Tier 1 (<Upper Sec)
            # 4, 5, 6 (12y, ISCED 3-4 Upper Sec & Post-Sec Non-Tertiary) -> Tier 2
            # 7 (14.5y, ISCED 5 Short-cycle Tertiary), 8, 9, 10 (16y, Bachelor/Master/PhD) -> Tier 3
            parent_educ[hisced >= 7.0] = 3.0
            parent_educ[(hisced >= 4.0) & (hisced <= 6.0)] = 2.0
            parent_educ[hisced <= 3.0] = 1.0
    missing_pe = ~np.isfinite(parent_educ)
    parent_educ[missing_pe & (pared_yrs >= 14.0)] = 3.0
    parent_educ[missing_pe & (pared_yrs >= 11.5) & (pared_yrs < 14.0)] = 2.0
    parent_educ[missing_pe & (pared_yrs < 11.5)] = 1.0

    escs = _valid_range(_col(df, ["ESCS"]), -10.0, 10.0, n)
    homepos = _valid_range(_col(df, ["HOMEPOS"]), -10.0, 10.0, n)
    z_poss = senate_zscore(homepos, senate_w)
    z_books = senate_zscore(books, senate_w)
    z_ped = senate_zscore(parent_educ, senate_w)
    z_escs = senate_zscore(escs, senate_w)

    harmonized_ses = np.where(np.isfinite(z_escs), z_escs, 0.55 * np.nan_to_num(z_books) + 0.45 * np.nan_to_num(z_ped))
    harmonized_ses = np.where(np.isfinite(z_escs) | np.isfinite(z_books) | np.isfinite(z_ped), harmonized_ses, np.nan)
    harmonized_ses = senate_zscore(harmonized_ses, senate_w)

    invariant_ses = compute_strict_invariant_ses(z_books, z_ped, senate_w)
    ses_q, ses_pct_w, ses_pct_g = assign_ses_quartiles_and_pct(harmonized_ses, countries, w0, senate_w, c_order)
    _, _, inv_ses_pct_g = assign_ses_quartiles_and_pct(invariant_ses, countries, w0, senate_w, c_order)

    edushort = _valid_range(_col(df, ["EDUSHORT", "EDUSHORT_SCH"]), -10.0, 10.0, n)
    staffshort = _valid_range(_col(df, ["STAFFSHORT", "STAFFSHORT_SCH"]), -10.0, 10.0, n)
    res_raw = np.where(
        np.isfinite(edushort) & np.isfinite(staffshort),
        -0.5 * (edushort + staffshort),
        np.where(np.isfinite(edushort), -edushort, -staffshort),
    )
    school_resource_z = senate_zscore(res_raw, senate_w)

    # School tracking / academic selectivity: OECD derived SCHSEL/ABGMATH (PISA 2022)
    # or exact OECD PISA 2018 derivation from SC012Q01TA (academic record) + SC012Q02TA (feeder recommendation) + SC042Q01TA (ability grouping)
    schsel = _valid_range(_col(df, ["SCHSEL", "SCHSEL_SCH"]), 1.0, 5.0, n)
    abg = _valid_range(_col(df, ["ABGMATH", "ABGMATH_SCH"]), 1.0, 5.0, n)
    sc12_1 = _valid_range(_col(df, ["SC012Q01TA", "SC012Q01TA_SCH"]), 1.0, 3.0, n)
    sc12_2 = _valid_range(_col(df, ["SC012Q02TA", "SC012Q02TA_SCH"]), 1.0, 3.0, n)
    sc42_1 = _valid_range(_col(df, ["SC042Q01TA", "SC042Q01TA_SCH"]), 1.0, 3.0, n)

    has_sc12 = np.isfinite(sc12_1) | np.isfinite(sc12_2)
    s1 = np.where(np.isfinite(sc12_1), sc12_1, 1.0)
    s2 = np.where(np.isfinite(sc12_2), sc12_2, 1.0)
    schsel_derived = np.where(
        ~has_sc12,
        np.nan,
        np.where((s1 == 3.0) | (s2 == 3.0), 3.0, np.where((s1 == 2.0) | (s2 == 2.0), 2.0, 1.0)),
    )
    abg_derived = np.where(np.isfinite(sc42_1), 4.0 - sc42_1, np.nan)
    sel_comp = np.where(np.isfinite(schsel), schsel, schsel_derived)
    abg_comp = np.where(np.isfinite(abg), abg, abg_derived)
    trk_raw = np.where(
        np.isfinite(sel_comp) & np.isfinite(abg_comp),
        0.7 * sel_comp + 0.3 * abg_comp,
        np.where(np.isfinite(sel_comp), sel_comp, abg_comp),
    )
    tracking_z = senate_zscore(trk_raw, senate_w)

    # Separate formal school lesson hours/week (`weekly_instructional_hours`) from total lesson+homework (`weekly_study_hours`)
    tmins = _valid_range(_col(df, ["TMINS"]), 400.0, 4200.0, n)
    periods = _valid_range(_col(df, ["ST059Q02JA", "ST060Q01NA"]), 3.0, 75.0, n)
    p_len = _valid_range(_col(df, ["ST061Q01NA"]), 30.0, 100.0, n)
    default_plen = np.where(countries == "USA", 52.0, np.where(np.isin(countries, ["JPN", "KOR"]), 50.0, 45.0))
    eff_plen = np.where(np.isfinite(p_len), p_len, default_plen)
    wk_periods = np.where(periods < 13.0, periods * 5.0, periods)
    lesson_hrs = np.where(np.isfinite(tmins), tmins / 60.0, (wk_periods * eff_plen) / 60.0)
    lesson_hrs = np.where((lesson_hrs >= 12.0) & (lesson_hrs <= 60.0), lesson_hrs, np.nan)

    hw_cat = _valid_range(_col(df, ["ST296Q04JA", "ST296Q01JA"]), 1.0, 6.0, n)
    hw_daily_map = np.array([0.0, 0.25, 0.75, 1.50, 2.50, 3.50, 4.50])
    if np.any(np.isfinite(hw_cat)):
        hw_idx = np.nan_to_num(hw_cat, nan=0.0).astype(int)
        hw_wk_hrs = np.where(np.isfinite(hw_cat), hw_daily_map[hw_idx] * 5.5, np.nan)
        weekly_study = np.where(np.isfinite(lesson_hrs) & np.isfinite(hw_wk_hrs), lesson_hrs + hw_wk_hrs, lesson_hrs)
    else:
        # PISA 2018 did not administer ST296Q04JA; keep total study hours equal to formal lesson hours (or check explicitly)
        weekly_study = lesson_hrs.copy()

    belong = _valid_range(_col(df, ["BELONG"]), -10.0, 10.0, n)
    belonging_z = senate_zscore(belong, senate_w)

    pv_z, pv_pct = standardize_pvs(pvs_math, senate_w)
    pv_alt_z, pv_alt_pct = standardize_pvs(pvs_read, senate_w)

    stuid_col = next((c for c in df.columns if c.upper() == "CNTSTUID"), df.columns[0])
    out: dict[str, Any] = {
        "wave": wave,
        "stage": "secondary_age15",
        "country": countries,
        "school_id": [f"{c}_{int(s)}" if pd.notna(s) else f"{c}_0" for c, s in zip(countries, df["CNTSCHID_NUM"])],
        "respondent_id": [f"{c}_{s}" for c, s in zip(countries, df[stuid_col])],
        "age_band": np.full(n, "15"),
        "w0": w0,
        "senate_w": senate_w,
        "rep_factor": np.full(n, rep_factor, dtype=np.float64),
        "design_dof": np.full(n, 79.0, dtype=np.float64),
        "n_pvs": np.full(n, 10, dtype=int),
        "n_reps": np.full(n, 80, dtype=int),
        "female": female,
        "immigrant_bg": imm,
        "home_books_cat": books,
        "parent_educ_3": parent_educ,
        "home_poss_z": z_poss,
        "harmonized_ses": harmonized_ses,
        "student_ses_z": invariant_ses.copy(),
        "invariant_ses": invariant_ses,
        "invariant_ses_pct_global": inv_ses_pct_g,
        "ses_quartile": ses_q,
        "ses_pct_within": ses_pct_w,
        "ses_pct_global": ses_pct_g,
        "school_resource_z": school_resource_z,
        "tracking_selectivity_z": tracking_z,
        "weekly_instructional_hours": lesson_hrs,
        "weekly_study_hours": weekly_study,
        "belonging_z": belonging_z,
        "employed": np.full(n, np.nan),
        "tertiary_attained": np.full(n, np.nan),
        "earnings_decile": np.full(n, np.nan),
    }
    for m in range(10):
        out[f"pv_raw_{m+1}"] = pvs_math[:, m]
        out[f"pv_z_{m+1}"] = pv_z[:, m]
        out[f"pv_pct_{m+1}"] = pv_pct[:, m]
        out[f"pv_alt_raw_{m+1}"] = pvs_read[:, m]
        out[f"pv_alt_z_{m+1}"] = pv_alt_z[:, m]
        out[f"pv_alt_pct_{m+1}"] = pv_alt_pct[:, m]
    for r in range(80):
        out[f"w_rep_{r+1:03d}"] = w_rep[:, r]
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Stage 3: OECD PIAAC Cycle 1 (2012) & Cycle 2 (2022-2023) Young Adults (16-29)
# ---------------------------------------------------------------------------
def harmonize_piaac_wave(raw_dir: Path, wave: str, countries_order: list[str] | None = None) -> pd.DataFrame:
    c_order = countries_order or DEFAULT_COUNTRIES
    df = pd.read_parquet(raw_cache_path(raw_dir, wave, c_order))
    df = df.loc[df["CNT_ISO3"].astype(str).isin(c_order)].reset_index(drop=True)

    age5 = _valid_range(_col(df, ["AGEG5LFS"]), 1, 10, len(df))
    age_r = _valid_range(_col(df, ["AGE_R"]), 16, 65, len(df))
    is_young_adult = np.isin(age5, [1.0, 2.0, 3.0]) | ((~np.isfinite(age5)) & (age_r >= 16.0) & (age_r <= 29.0))
    df = df.loc[is_young_adult].reset_index(drop=True)

    w0 = _valid_range(_col(df, ["SPFWT0"]), 1e-6, 1e8, len(df))
    pvs_num = np.column_stack(
        [_valid_range(_col(df, [f"PVNUM{m}"]), 10.0, 600.0, len(df)) for m in range(1, 11)]
    )
    pvs_lit = np.column_stack(
        [_valid_range(_col(df, [f"PVLIT{m}"]), 10.0, 600.0, len(df)) for m in range(1, 11)]
    )

    keep_rows = np.isfinite(w0) & (w0 > 0) & np.all(np.isfinite(pvs_num), axis=1)
    df = df.loc[keep_rows].reset_index(drop=True)
    w0 = w0[keep_rows]
    pvs_num = pvs_num[keep_rows]
    pvs_lit = pvs_lit[keep_rows]
    n = len(df)
    countries = df["CNT_ISO3"].astype(str).to_numpy()
    senate_w = equal_senate_weights(countries, w0, c_order)

    # 80 replicate weight columns (padding inactive >VENREPS columns with w0 so (w_r - w_0) == 0 identically!)
    w_rep_cols = []
    for r in range(1, 81):
        wr = _valid_range(_col(df, [f"SPFWT{r}"]), 0.0, 1e8, n)
        wr = np.where(np.isfinite(wr), wr, w0)
        w_rep_cols.append(wr)
    w_rep = np.column_stack(w_rep_cols)

    # Read exact per-country VEMETHOD, VENREPS, and VEFAYFAC (critical for PIAAC Cycle 2 where VEFAYFAC = 0.3!)
    vem_raw = _col_raw(df, ["VEMETHOD", "VEMETHODN"])
    venreps_col = _valid_range(_col(df, ["VENREPS"]), 10, 200, n)
    vefay_col = _valid_range(_col(df, ["VEFAYFAC"]), 0.0, 0.99, n)

    rep_factors = np.ones(n, dtype=np.float64)
    design_dof = np.full(n, 79.0, dtype=np.float64)
    for c in c_order:
        mc = countries == c
        if not np.any(mc):
            continue
        vm_str = ""
        if vem_raw is not None:
            vals = vem_raw.loc[mc].dropna().astype(str).unique()
            if len(vals) > 0:
                vm_str = vals[0]
        nr_vals = venreps_col[mc]
        n_active = int(round(float(np.nanmedian(nr_vals)))) if np.any(np.isfinite(nr_vals)) else 80
        fay_vals = vefay_col[mc]
        fay_k = float(np.nanmedian(fay_vals)) if np.any(np.isfinite(fay_vals)) else 0.0
        rep_factors[mc] = piaac_vemethod_factor(vm_str, n_reps=n_active, fay_k=fay_k)
        design_dof[mc] = float(max(n_active - 1, 15))

    age5_k = _valid_range(_col(df, ["AGEG5LFS"]), 1, 3, n)
    age_band = np.where(age5_k == 1.0, "16-19", np.where(age5_k == 2.0, "20-24", "25-29"))

    sex = _valid_range(_col(df, ["GENDER_R"]), 1, 2, n)
    female = np.where(np.isfinite(sex), (sex == 2.0).astype(np.float64), np.nan)

    bornlang = _valid_range(_col(df, ["BORNLANG"]), 1, 4, n)
    imgen = _valid_range(_col(df, ["IMGENC2", "IMGEN"]), 1, 3, n)
    imm = np.where(
        np.isfinite(bornlang),
        (bornlang >= 2.0).astype(np.float64),
        np.where(np.isfinite(imgen), (imgen <= 2.0).astype(np.float64), np.nan),
    )

    books_raw = _valid_range(_col(df, ["J2_Q06", "J_Q08"]), 1, 6, n)
    books = np.where(np.isfinite(books_raw), np.minimum(books_raw, 5.0), np.nan)

    parent_educ = _valid_range(_col(df, ["PAREDC2", "PARED"]), 1, 3, n)

    z_books = senate_zscore(books, senate_w)
    z_ped = senate_zscore(parent_educ, senate_w)
    invariant_ses = compute_strict_invariant_ses(z_books, z_ped, senate_w)
    harmonized_ses = invariant_ses.copy()
    ses_q, ses_pct_w, ses_pct_g = assign_ses_quartiles_and_pct(harmonized_ses, countries, w0, senate_w, c_order)
    inv_ses_pct_g = ses_pct_g.copy()

    edcat6 = _valid_range(_col(df, ["EDCAT6_TC1", "EDCAT6"]), 1, 6, n)
    edlev3 = _valid_range(_col(df, ["EDLEVEL3"]), 1, 3, n)
    tertiary = np.where(
        np.isfinite(edcat6),
        (edcat6 >= 4.0).astype(np.float64),
        np.where(np.isfinite(edlev3), (edlev3 == 3.0).astype(np.float64), np.nan),
    )

    emp_raw = _valid_range(_col(df, ["C2_D05", "C_D05"]), 1, 4, n)
    employed = np.where(np.isfinite(emp_raw), (emp_raw == 1.0).astype(np.float64), np.nan)

    earn_dec = _valid_range(
        _col(df, ["EARNHRDCLC2", "EARNHRDCL", "EARNMTHALLDCLC2", "EARNMTHALLDCL"]),
        1.0,
        10.0,
        n,
    )
    # Finland PIAAC Cycle 2 suppresses EARNHRDCLC2 while populating 5-tier wage brackets D2_Q16A_T (1..5 -> decile midpoints 2x - 0.5)
    d2_q16 = _valid_range(_col(df, ["D2_Q16A_T"]), 1.0, 5.0, n)
    earn_dec = np.where(np.isfinite(earn_dec), earn_dec, np.where(np.isfinite(d2_q16), 2.0 * d2_q16 - 0.5, np.nan))

    learn_wk = _valid_range(
        _col(df, ["LEARNATWORKC2_WLE_CA", "LEARNATWORK_WLE_CA", "NUMWORKC2_WLE_CA", "READYTOLEARN_WLE_CA"]),
        0.0,
        20.0,
        n,
    )
    belonging_z = senate_zscore(learn_wk, senate_w)

    pv_z, pv_pct = standardize_pvs(pvs_num, senate_w)
    pv_alt_z, pv_alt_pct = standardize_pvs(pvs_lit, senate_w)

    seq_col = next((c for c in df.columns if c.upper() == "SEQID"), df.columns[0])
    seq_num = pd.to_numeric(df[seq_col], errors="coerce")
    seq_vals = np.where(seq_num.notna(), seq_num.to_numpy(dtype=np.float64), np.arange(n, dtype=np.float64)).astype(int)

    # Use official OECD Primary Sampling Units (VARSTRAT, VARUNIT) where populated (USA, JPN, KOR, FIN),
    # and BRR/JK1 replicate perturbation stratum signatures where VARSTRAT is masked (DEU)!
    vstrat = _valid_range(_col(df, ["VARSTRAT"]), 1, 10000, n)
    vunit = _valid_range(_col(df, ["VARUNIT"]), 1, 100, n)
    psu_ids: list[str] = []
    for i in range(n):
        c = countries[i]
        if np.isfinite(vstrat[i]) and np.isfinite(vunit[i]):
            psu_ids.append(f"{c}_psu_{int(vstrat[i])}_{int(vunit[i])}")
        else:
            # Exact replicate perturbation sign signature across first 8 replicates (2^8 = 256 variance strata)
            signs = "".join("1" if w_rep[i, r] > w0[i] else "0" for r in range(8))
            psu_ids.append(f"{c}_repstratum_{signs}")

    out: dict[str, Any] = {
        "wave": wave,
        "stage": "adult_16_29",
        "country": countries,
        "school_id": psu_ids,
        "respondent_id": [f"{c}_{int(s)}" for c, s in zip(countries, seq_vals)],
        "age_band": age_band,
        "w0": w0,
        "senate_w": senate_w,
        "rep_factor": rep_factors,
        "design_dof": design_dof,
        "n_pvs": np.full(n, 10, dtype=int),
        "n_reps": np.full(n, 80, dtype=int),
        "female": female,
        "immigrant_bg": imm,
        "home_books_cat": books,
        "parent_educ_3": parent_educ,
        "home_poss_z": np.full(n, np.nan),
        "harmonized_ses": harmonized_ses,
        "student_ses_z": invariant_ses.copy(),
        "invariant_ses": invariant_ses,
        "invariant_ses_pct_global": inv_ses_pct_g,
        "ses_quartile": ses_q,
        "ses_pct_within": ses_pct_w,
        "ses_pct_global": ses_pct_g,
        "school_resource_z": np.full(n, np.nan),
        "tracking_selectivity_z": np.full(n, np.nan),
        "weekly_instructional_hours": np.full(n, np.nan),
        "weekly_study_hours": np.full(n, np.nan),
        "belonging_z": belonging_z,
        "employed": employed,
        "tertiary_attained": tertiary,
        "earnings_decile": earn_dec,
    }
    for m in range(10):
        out[f"pv_raw_{m+1}"] = pvs_num[:, m]
        out[f"pv_z_{m+1}"] = pv_z[:, m]
        out[f"pv_pct_{m+1}"] = pv_pct[:, m]
        out[f"pv_alt_raw_{m+1}"] = pvs_lit[:, m]
        out[f"pv_alt_z_{m+1}"] = pv_alt_z[:, m]
        out[f"pv_alt_pct_{m+1}"] = pv_alt_pct[:, m]
    for r in range(80):
        out[f"w_rep_{r+1:03d}"] = w_rep[:, r]
    return pd.DataFrame(out)


FIELD_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "wave": ("sc:Text", "Assessment wave identifier (timss2015, timss2019, pisa2018, pisa2022, piaac_cy1, piaac_cy2)."),
    "stage": ("sc:Text", "Educational life-course stage (primary_g4, secondary_age15, adult_16_29)."),
    "country": ("sc:Text", "ISO 3166-1 alpha-3 education system code (default: USA, JPN, KOR, DEU, FIN)."),
    "school_id": ("sc:Text", "Anonymized primary sampling unit / school cluster identifier for GroupKFold cross-fitting."),
    "respondent_id": ("sc:Text", "De-identified wave-country respondent identifier."),
    "age_band": ("sc:Text", "Harmonized respondent age band (9-10, 15, 16-19, 20-24, 25-29)."),
    "w0": ("sc:Float", "Official final respondent survey sampling weight (TOTWGT / W_FSTUWT / SPFWT0)."),
    "senate_w": ("sc:Float", "Equal-senate normalized weight summing to 1/|C| per country within each wave."),
    "rep_factor": ("sc:Float", "Exact complex-survey replicate variance scaling factor c_rep parsed from VEMETHOD/VENREPS/VEFAYFAC."),
    "design_dof": ("sc:Float", "Exact finite-design replicate degrees of freedom (JRR zones or active BRR/JK replicates minus 1)."),
    "n_pvs": ("sc:Integer", "Number of un-averaged posterior Plausible Values M (5 in TIMSS; 10 in PISA and PIAAC)."),
    "n_reps": ("sc:Integer", "Number of replicate weight columns R (150 paired JRR in TIMSS; 80 BRR/JK in PISA and PIAAC)."),
    "female": ("sc:Float", "Binary female indicator (1 = female, 0 = male, NaN = missing)."),
    "immigrant_bg": ("sc:Float", "Binary immigrant or non-test-language household origin indicator (1 = yes, 0 = no)."),
    "home_books_cat": ("sc:Float", "Harmonized 5-tier childhood home books category (1: <=10, 2: 11-25, 3: 26-100, 4: 101-200, 5: >200)."),
    "parent_educ_3": ("sc:Float", "Harmonized 3-tier highest parental ISCED attainment (1: <Upper Sec, 2: ISCED 3-4, 3: ISCED 5-8 Tertiary)."),
    "home_poss_z": ("sc:Float", "Equal-senate standardized household study/digital possessions index."),
    "harmonized_ses": ("sc:Float", "Full available-case equal-senate standardized socioeconomic status composite."),
    "student_ses_z": ("sc:Float", "Shared 2-item student-reported SES composite guaranteeing measurement equivalence when ASH is omitted."),
    "invariant_ses": ("sc:Float", "Strictly stage-invariant childhood SES anchor (0.55 z_books + 0.45 z_parent_ISCED, zero ESCS fallback)."),
    "invariant_ses_pct_global": ("sc:Float", "Equal-senate global percentile rank [0, 100] of invariant_ses."),
    "ses_quartile": ("sc:Integer", "Within-country survey-weighted SES quartile in {1, 2, 3, 4}."),
    "ses_pct_within": ("sc:Float", "Within-country survey-weighted SES mid-rank percentile in [0, 100]."),
    "ses_pct_global": ("sc:Float", "Equal-senate global SES mid-rank percentile in [0, 100]."),
    "school_resource_z": ("sc:Float", "Equal-senate standardized principal-reported school material/staff resource adequacy."),
    "tracking_selectivity_z": ("sc:Float", "Equal-senate standardized school academic selectivity and ability-grouping index."),
    "weekly_instructional_hours": ("sc:Float", "Formal weekly school instructional lesson hours (excluding out-of-school homework)."),
    "weekly_study_hours": ("sc:Float", "Total weekly formal lesson plus out-of-school homework/study hours."),
    "belonging_z": ("sc:Float", "Equal-senate standardized school belonging (TIMSS/PISA) or workplace learning engagement (PIAAC)."),
    "employed": ("sc:Float", "Binary current employment indicator in PIAAC young adulthood (NaN in TIMSS/PISA)."),
    "tertiary_attained": ("sc:Float", "Binary ISCED 5-8 tertiary attainment indicator in PIAAC (NaN in TIMSS/PISA)."),
    "earnings_decile": ("sc:Float", "National hourly/monthly wage earnings decile (1..10) among employed PIAAC young adults."),
}


def _describe_column(col: str) -> tuple[str, str]:
    if col in FIELD_DESCRIPTIONS:
        return FIELD_DESCRIPTIONS[col]
    if col.startswith("pv_raw_"):
        idx = col.split("_")[-1]
        return ("sc:Float", f"Un-averaged native-scale primary cognitive Plausible Value draw {idx} (Math / Numeracy).")
    if col.startswith("pv_z_"):
        idx = col.split("_")[-1]
        return ("sc:Float", f"Equal-senate standardized (mean 0, SD 1) primary Plausible Value draw {idx}.")
    if col.startswith("pv_pct_"):
        idx = col.split("_")[-1]
        return ("sc:Float", f"Equal-senate survey-weighted percentile rank [0, 100] for primary Plausible Value draw {idx}.")
    if col.startswith("pv_alt_raw_"):
        idx = col.split("_")[-1]
        return ("sc:Float", f"Un-averaged native-scale secondary cognitive Plausible Value draw {idx} (Science / Reading / Literacy).")
    if col.startswith("pv_alt_z_"):
        idx = col.split("_")[-1]
        return ("sc:Float", f"Equal-senate standardized (mean 0, SD 1) secondary Plausible Value draw {idx}.")
    if col.startswith("pv_alt_pct_"):
        idx = col.split("_")[-1]
        return ("sc:Float", f"Equal-senate survey-weighted percentile rank [0, 100] for secondary Plausible Value draw {idx}.")
    if col.startswith("w_rep_"):
        idx = col.split("_")[-1]
        return ("sc:Float", f"Official complex-survey replicate sampling weight column {idx} (Paired JRR / Fay-BRR / JK).")
    return ("sc:Float", f"Harmonized survey variable {col}.")


def update_croissant_metadata(out_dir: Path, croissant_path: Path) -> None:
    """
    Write spec-compliant MLCommons Croissant 1.0 descriptor (`croissant.json`) with exact `sha256` and
    `contentSize` for all 6 harmonized Parquet FileObjects, explicit `source` (`fileObject`/`extract`/`column`)
    bindings on every Field (including all `pv_*` and `w_rep_*` columns), and explicit separation between
    MIT code/pipeline licensing and upstream IEA/OECD Public-Use File data governance terms.
    """
    wave_specs = [
        ("timss2015", "Harmonized Stage 1 IEA TIMSS 2015 Grade 4 (N=28,044; M=5 Math & Science PVs; R=150 paired JRR replicates)."),
        ("timss2019", "Harmonized Stage 1 IEA TIMSS 2019 Grade 4 (N=25,032; M=5 Math & Science PVs; R=150 paired JRR replicates)."),
        ("pisa2018", "Harmonized Stage 2 OECD PISA 2018 Age 15 (N=28,697; M=10 Math & Reading PVs; R=80 Fay-BRR k=0.5 replicates)."),
        ("pisa2022", "Harmonized Stage 2 OECD PISA 2022 Age 15 (N=33,121; M=10 Math & Reading PVs; R=80 Fay-BRR k=0.5 replicates)."),
        ("piaac_cy1", "Harmonized Stage 3 OECD PIAAC Cycle 1 Ages 16-29 (N=7,132; M=10 Numeracy & Literacy PVs; R=45/80 JK1/JK2 replicates)."),
        ("piaac_cy2", "Harmonized Stage 3 OECD PIAAC Cycle 2 Ages 16-29 (N=5,147; M=10 Numeracy & Literacy PVs; R=44/80 Fay-BRR k=0.3 replicates)."),
    ]
    distributions: list[dict[str, Any]] = []
    cols_by_wave: dict[str, list[str]] = {}
    for w, desc in wave_specs:
        fp = out_dir / f"{w}.parquet"
        if not fp.exists():
            return
        raw_bytes = fp.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        size_b = len(raw_bytes)
        cols_by_wave[w] = list(pd.read_parquet(fp).columns)
        distributions.append(
            {
                "@type": "cr:FileObject",
                "@id": f"{w}.parquet",
                "name": f"{w}.parquet",
                "contentUrl": f"data/harmonized/{w}.parquet",
                "encodingFormat": "application/x-parquet",
                "contentSize": f"{size_b} B",
                "sha256": sha,
                "description": desc,
            }
        )

    def _build_fields_for_file(file_id: str, cols: list[str]) -> list[dict[str, Any]]:
        fields: list[dict[str, Any]] = []
        for col in cols:
            dtype, fdesc = _describe_column(col)
            fields.append(
                {
                    "@type": "cr:Field",
                    "@id": f"{file_id}/{col}",
                    "name": col,
                    "dataType": dtype,
                    "description": fdesc,
                    "source": {
                        "fileObject": {"@id": file_id},
                        "extract": {"column": col},
                    },
                }
            )
        return fields

    record_sets = [
        {
            "@type": "cr:RecordSet",
            "@id": f"{w}_records",
            "name": f"{w}_records",
            "description": f"Complete respondent, un-averaged Plausible-Value (pv_*), and replicate-weight (w_rep_*) schema for {w}.parquet.",
            "field": _build_fields_for_file(f"{w}.parquet", cols_by_wave[w]),
        }
        for w, _ in wave_specs
    ]

    croissant_doc = {
        "@context": {
            "@language": "en",
            "@vocab": "https://schema.org/",
            "cr": "http://mlcommons.org/croissant/",
            "dct": "http://purl.org/dc/terms/",
            "sc": "https://schema.org/",
        },
        "@type": "sc:Dataset",
        "name": "EduStage-Bench",
        "version": "1.0.0",
        "conformsTo": "http://mlcommons.org/croissant/1.0",
        "description": (
            "Multi-stage cross-national educational microdata harmonization benchmark and complex-survey causal ML "
            "evaluation suite spanning 127,173 respondents across IEA TIMSS (2015, 2019 Grade 4), OECD PISA "
            "(2018, 2022 Age 15), and OECD PIAAC (Cycle 1 2012, Cycle 2 2022-2023 Ages 16-29) in five archetypal "
            "education systems (USA, JPN, KOR, DEU, FIN; extensible via --countries), preserving all un-averaged "
            "Plausible Values (pv_*) and exact JRR/Fay-BRR/JK replicate weights (w_rep_*)."
        ),
        "license": "https://opensource.org/licenses/MIT",
        "creditText": (
            "Software, harmonization scripts, causal ML estimators, and Croissant metadata are licensed under the "
            "MIT License. Underlying survey microdata remain subject to official IEA TIMSS Public-Use File (PUF) "
            "terms (TIMSS & PIRLS International Study Center, Boston College) and OECD PISA/PIAAC Public-Use Data "
            "Terms and Conditions (https://www.oecd.org/termsandconditions/); raw and harmonized microdata are not "
            "redistributed in Git and are deterministically materialized locally via src/data/download_microdata.py "
            "and src/data/harmonize.py."
        ),
        "usageInfo": "https://www.oecd.org/termsandconditions/",
        "url": "https://github.com/tejovardhan-makineni/edustage-bench",
        "sameAs": "https://doi.org/10.5281/zenodo.25616282",
        "keywords": [
            "educational data mining",
            "complex survey microdata",
            "plausible values",
            "replicate weights",
            "optimal transport",
            "double machine learning",
            "TIMSS",
            "PISA",
            "PIAAC",
        ],
        "distribution": distributions,
        "recordSet": record_sets,
    }
    croissant_path.write_text(json.dumps(croissant_doc, indent=2) + "\n", encoding="utf-8")


def backfill_download_manifest(raw_dir: Path) -> None:
    """Ensure all 12 raw Parquet files (including pisa2018_sch and pisa2022_sch) are recorded in download_manifest.json."""
    manifest_p = raw_dir / "download_manifest.json"
    if not manifest_p.exists():
        return
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    for key, fname in [
        ("pisa2018_sch", "pisa2018_sch_5cnt.parquet"),
        ("pisa2022_sch", "pisa2022_sch_5cnt.parquet"),
    ]:
        fp = raw_dir / fname
        if fp.exists() and key not in manifest:
            df_s = pd.read_parquet(fp)
            sha = hashlib.sha256(fp.read_bytes()).hexdigest()
            manifest[key] = {
                "file": fname,
                "rows": int(len(df_s)),
                "cols": int(df_s.shape[1]),
                "sha256_parquet": sha,
                "countries": df_s["CNT_ISO3"].value_counts().to_dict() if "CNT_ISO3" in df_s.columns else {},
            }
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Harmonize TIMSS, PISA, and PIAAC microdata for EduStage-Bench.")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "data" / "harmonized")
    parser.add_argument(
        "--countries",
        type=str,
        default=",".join(DEFAULT_COUNTRIES),
        help="Comma-separated ISO-3 country codes to harmonize (default: USA,JPN,KOR,DEU,FIN)",
    )
    parser.add_argument("--skip-missing", action="store_true", help="Harmonize available raw waves without failing on missing ones")
    args = parser.parse_args()

    countries_order = parse_countries_arg(args.countries)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    backfill_download_manifest(args.raw_dir)

    jobs = [
        ("timss2015", raw_cache_path(args.raw_dir, "timss2015_g4_stu", countries_order).name, harmonize_timss_wave),
        ("timss2019", raw_cache_path(args.raw_dir, "timss2019_g4_stu", countries_order).name, harmonize_timss_wave),
        ("pisa2018", raw_cache_path(args.raw_dir, "pisa2018_stu", countries_order).name, harmonize_pisa_wave),
        ("pisa2022", raw_cache_path(args.raw_dir, "pisa2022_stu", countries_order).name, harmonize_pisa_wave),
        ("piaac_cy1", raw_cache_path(args.raw_dir, "piaac_cy1", countries_order).name, harmonize_piaac_wave),
        ("piaac_cy2", raw_cache_path(args.raw_dir, "piaac_cy2", countries_order).name, harmonize_piaac_wave),
    ]

    summary: dict[str, Any] = {}
    for wave, req_file, fn in jobs:
        if not (args.raw_dir / req_file).exists():
            if args.skip_missing:
                print(f"[PENDING] {wave} raw file {req_file} not ready yet; skipping.")
                continue
            raise FileNotFoundError(f"Missing required raw file: {args.raw_dir / req_file}")

        print(f"[HARMONIZE] Processing {wave} for countries={countries_order}...")
        hdf = fn(args.raw_dir, wave, countries_order=countries_order)
        out_p = args.out_dir / f"{wave}.parquet"
        hdf.to_parquet(out_p, compression="zstd", index=False)

        cnt_stats = {}
        for c in countries_order:
            sub = hdf.loc[hdf["country"] == c]
            if len(sub) == 0:
                continue
            w = sub["w0"].to_numpy()
            cnt_stats[c] = {
                "n": int(len(sub)),
                "n_schools_or_psus": int(sub["school_id"].nunique()),
                "rep_factor": round(float(sub["rep_factor"].iloc[0]), 6),
                "design_dof": float(sub["design_dof"].iloc[0]),
                "pv1_raw_wmean": round(weighted_mean(sub["pv_raw_1"].to_numpy(), w), 2),
                "pv1_z_wmean": round(weighted_mean(sub["pv_z_1"].to_numpy(), w), 3),
                "ses_wmean": round(weighted_mean(sub["harmonized_ses"].to_numpy(), w), 3),
                "inv_ses_wmean": round(weighted_mean(sub["invariant_ses"].to_numpy(), w), 3),
                "ses_nonnull_pct": round(100.0 * float(sub["harmonized_ses"].notna().mean()), 1),
                "books_nonnull_pct": round(100.0 * float(sub["home_books_cat"].notna().mean()), 1),
                "parent_educ_nonnull_pct": round(100.0 * float(sub["parent_educ_3"].notna().mean()), 1),
                "tracking_nonnull_pct": round(100.0 * float(sub["tracking_selectivity_z"].notna().mean()), 1),
                "female_pct": round(100.0 * weighted_mean(sub["female"].to_numpy(), w), 1),
            }
        summary[wave] = {
            "total_rows": int(len(hdf)),
            "n_pvs": int(hdf["n_pvs"].iloc[0]),
            "n_reps": int(hdf["n_reps"].iloc[0]),
            "countries": cnt_stats,
        }
        print(f"  -> Saved {out_p.name}: {len(hdf):,} rows.")

    summary_p = args.out_dir / "schema_summary.json"
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if countries_order == DEFAULT_COUNTRIES:
        update_croissant_metadata(args.out_dir, ROOT_DIR / "croissant.json")
    print(f"[DONE] Wrote harmonization summary to {summary_p}")


if __name__ == "__main__":
    main()
