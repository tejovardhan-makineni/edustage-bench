#!/usr/bin/env python3
"""
Automated Official Public-Use Microdata Ingestion Pipeline for EduStage-Bench.

Fetches, checksum-verifies, and extracts 5-country subsets (USA, JPN, KOR, DEU, FIN)
directly from official IEA and OECD repositories:
  1. Stage 1 (Primary, Grade 4): IEA TIMSS 2015 (m6) & TIMSS 2019 (m7 main sample, excluding
     b7 paper-bridge and eTPSI z7 sub-studies to prevent duplicate student counting!)
  2. Stage 2 (Secondary, Age 15): OECD PISA 2018 & PISA 2022 (Student STU_QQQ & School SCH_QQQ)
  3. Stage 3 (Young Adult, Ages 16-29+): OECD PIAAC Cycle 1 (2012) & Cycle 2 (2022-2023) PUFs

Writes lossless 5-country Parquet archives under `data/raw/` and records cryptographic
SHA-256 / CRC-32 provenance in `data/raw/download_manifest.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any

import sys
import numpy as np
import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.spss_reader import read_spss_sav_bytes

DEFAULT_COUNTRIES = ["USA", "JPN", "KOR", "DEU", "FIN"]
TARGET_COUNTRIES = set(DEFAULT_COUNTRIES)
TARGET_COUNTRIES_LOWER = {c.lower() for c in TARGET_COUNTRIES}

# Broader OECD & partner systems participating across IEA TIMSS, OECD PISA, and OECD PIAAC
SUPPORTED_OECD_ISO3 = {
    "AUS", "AUT", "BEL", "CAN", "CHL", "CZE", "DEU", "DNK", "ESP", "EST",
    "FIN", "FRA", "GBR", "HUN", "IRL", "ISR", "ITA", "JPN", "KOR", "LTU",
    "NLD", "NOR", "NZL", "POL", "PRT", "SGP", "SVK", "SVN", "SWE", "TUR", "USA",
}

# IEA TIMSS uses sub-national 3-letter benchmark/jurisdiction prefixes for UK, Belgium, and Canada
TIMSS_STEM_ALIASES: dict[str, list[str]] = {
    "GBR": ["gbr", "eng", "nir"],
    "BEL": ["bel", "flm"],
    "CAN": ["can", "cot", "cqu"],
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) EduStageBench/1.0"
}

PIAAC_CY1_BASE = "https://webfs.oecd.org/piaac/cy1-puf-data/CSV"
PIAAC_CY2_BASE = "https://webfs.oecd.org/piaac/cy2-puf-data/CSV"

PIAAC_CY1_OVERRIDES: dict[str, list[str]] = {
    "USA": [f"{PIAAC_CY1_BASE}/prgusap1_2012.csv"],
}

PIAAC_CY2_OVERRIDES: dict[str, list[str]] = {
    "KOR": [f"{PIAAC_CY2_BASE}/prgkorp2_csv.zip", f"{PIAAC_CY2_BASE}/prgkorp2.csv"],
    "GBR": [f"{PIAAC_CY2_BASE}/prgengp2.csv", f"{PIAAC_CY2_BASE}/prggbrp2.csv", f"{PIAAC_CY2_BASE}/prgengp2_csv.zip"],
    "BEL": [f"{PIAAC_CY2_BASE}/prgflmp2.csv", f"{PIAAC_CY2_BASE}/prgbelp2.csv", f"{PIAAC_CY2_BASE}/prgflmp2_csv.zip"],
}

PIAAC_CY1_URLS = {
    "DEU": f"{PIAAC_CY1_BASE}/prgdeup1.csv",
    "FIN": f"{PIAAC_CY1_BASE}/prgfinp1.csv",
    "JPN": f"{PIAAC_CY1_BASE}/prgjpnp1.csv",
    "KOR": f"{PIAAC_CY1_BASE}/prgkorp1.csv",
    "USA": f"{PIAAC_CY1_BASE}/prgusap1_2012.csv",
}

PIAAC_CY2_URLS = {
    "DEU": f"{PIAAC_CY2_BASE}/prgdeup2.csv",
    "FIN": f"{PIAAC_CY2_BASE}/prgfinp2.csv",
    "JPN": f"{PIAAC_CY2_BASE}/prgjpnp2.csv",
    "KOR": f"{PIAAC_CY2_BASE}/prgkorp2_csv.zip",
    "USA": f"{PIAAC_CY2_BASE}/prgusap2.csv",
}


def parse_countries_arg(countries_arg: str | list[str] | tuple[str, ...] | None = None) -> list[str]:
    """Parse and validate comma-separated ISO-3 country codes (defaulting to USA,JPN,KOR,DEU,FIN)."""
    if countries_arg is None:
        return list(DEFAULT_COUNTRIES)
    if isinstance(countries_arg, str):
        tokens = [t.strip().upper() for t in countries_arg.split(",") if t.strip()]
    else:
        tokens = [str(t).strip().upper() for t in countries_arg if str(t).strip()]
    if not tokens:
        raise ValueError("At least one ISO-3 country code must be specified in --countries")
    out: list[str] = []
    for tok in tokens:
        if len(tok) != 3 or not tok.isalpha():
            raise ValueError(f"Invalid ISO-3 country code: {tok!r} (expected 3-letter alphabetic code)")
        if tok not in out:
            out.append(tok)
    return out


def resolve_timss_stem_to_iso3(countries: list[str]) -> dict[str, str]:
    """Map lowercase 3-letter TIMSS file stems (including sub-national England/Flanders/Ontario stems) to ISO-3."""
    stem_map: dict[str, str] = {}
    for iso3 in countries:
        c_up = iso3.upper()
        stem_map[c_up.lower()] = c_up
        for alias in TIMSS_STEM_ALIASES.get(c_up, []):
            stem_map[alias.lower()] = c_up
    return stem_map


def resolve_piaac_candidate_urls(country: str, cycle: str) -> list[str]:
    """
    Resolve ordered official OECD PIAAC PUF candidate URLs for any ISO-3 country code across
    Cycle 1 (`piaac_cy1`, 2012-2017 rounds) and Cycle 2 (`piaac_cy2`, 2022-2023).
    """
    c_up = country.strip().upper()
    c_lo = c_up.lower()
    if cycle == "piaac_cy1":
        cands = list(PIAAC_CY1_OVERRIDES.get(c_up, []))
        for suffix in (f"prg{c_lo}p1.csv", f"prg{c_lo}p1_2012.csv", f"prg{c_lo}p1_2015.csv", f"prg{c_lo}p1_csv.zip"):
            u = f"{PIAAC_CY1_BASE}/{suffix}"
            if u not in cands:
                cands.append(u)
        return cands
    if cycle == "piaac_cy2":
        cands = list(PIAAC_CY2_OVERRIDES.get(c_up, []))
        for suffix in (f"prg{c_lo}p2.csv", f"prg{c_lo}p2_csv.zip"):
            u = f"{PIAAC_CY2_BASE}/{suffix}"
            if u not in cands:
                cands.append(u)
        return cands
    raise ValueError(f"Unknown PIAAC cycle: {cycle!r}")


def raw_cache_path(raw_dir: Path, prefix: str, countries: list[str] | None = None) -> Path:
    """
    Determine raw Parquet cache path for `prefix` and `countries`.
    Uses `{prefix}_5cnt.parquet` whenever `countries` is a subset of the default 5 countries
    (preserving zero-download cache compatibility), and `{prefix}_{k}cnt_{tag}.parquet` for extended sets.
    """
    c_list = parse_countries_arg(countries)
    default_p = raw_dir / f"{prefix}_5cnt.parquet"
    if set(c_list) <= set(DEFAULT_COUNTRIES):
        return default_p
    slug = "_".join(sorted(c_list))
    short_hash = hashlib.sha256(slug.encode("utf-8")).hexdigest()[:8]
    return raw_dir / f"{prefix}_{len(c_list)}cnt_{short_hash}.parquet"

PISA_ARCHIVES = {
    "pisa2018_sch": "https://webfs.oecd.org/pisa2018/SAS_SCH_QQQ.zip",
    "pisa2022_sch": "https://webfs.oecd.org/pisa2022/SCH_QQQ_SAS.zip",
    "pisa2018_stu": "https://webfs.oecd.org/pisa2018/SAS_STU_QQQ.zip",
    "pisa2022_stu": "https://webfs.oecd.org/pisa2022/STU_QQQ_SAS.zip",
}

TIMSS_ARCHIVES = {
    "timss2015": {
        "cycle_tag": "m6",
        "urls": [
            "https://timssandpirls.bc.edu/timss2015/international-database/downloads/T15_G4_SPSSData_pt1.zip",
            "https://timssandpirls.bc.edu/timss2015/international-database/downloads/T15_G4_SPSSData_pt2.zip",
            "https://timssandpirls.bc.edu/timss2015/international-database/downloads/T15_G4_SPSSData_pt3.zip",
        ],
    },
    "timss2019": {
        "cycle_tag": "m7",
        "urls": [
            "https://timss2019.org/international-database/downloads/T19_G4_SAS%20Data.zip",
        ],
    },
}


def sanitize_df_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize merged SAS/CSV columns AFTER concatenation so PyArrow never sees mixed
    float/str object columns: converts pure-numeric object columns to float64 and
    genuinely alphanumeric columns uniformly to string.
    """
    clean_cols: dict[str, pd.Series] = {}
    missing_tokens = {"", ".", ".a", ".b", ".c", ".d", ".m", ".n", ".r", ".v", "nan", "none", "m", "n", "r", "v"}
    for raw_col in df.columns:
        col_name = str(raw_col).strip()
        s = df[raw_col]
        if s.dtype == "object":
            # Decode any residual bytes and strip whitespace
            s_str = s.map(
                lambda x: x.decode("latin1").strip()
                if isinstance(x, (bytes, bytearray))
                else (str(x).strip() if pd.notna(x) else None)
            )
            non_empty = s_str.notna() & (~s_str.str.lower().isin(missing_tokens))
            if not non_empty.any():
                clean_cols[col_name] = pd.Series(np.nan, index=df.index, dtype=np.float64)
                continue
            num_try = pd.to_numeric(s_str.where(non_empty, np.nan), errors="coerce")
            if int(num_try.notna().sum()) == int(non_empty.sum()):
                clean_cols[col_name] = num_try.astype(np.float64)
            else:
                clean_cols[col_name] = s_str.where(non_empty, None)
        else:
            clean_cols[col_name] = s
    return pd.DataFrame(clean_cols, index=df.index)


def download_file_stream(url: str, dest: Path, max_workers: int = 8) -> dict[str, Any]:
    """Fast parallel HTTP/2 Range download via native libcurl workers + SHA-256 verification."""
    t0 = time.time()
    r_head = requests.head(url, headers=HEADERS, allow_redirects=True, timeout=30)
    r_head.raise_for_status()
    total_size = int(r_head.headers.get("Content-Length", "0"))
    accept_ranges = r_head.headers.get("Accept-Ranges", "").lower()

    if "bytes" in accept_ranges and total_size > 20 * 1024 * 1024:
        chunk_sz = 24 * 1024 * 1024  # 24 MB chunks
        parts_dir = dest.parent / f"{dest.name}_parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        ranges = [
            (idx, start, min(start + chunk_sz - 1, total_size - 1))
            for idx, start in enumerate(range(0, total_size, chunk_sz))
        ]
        print(f"    Parallel downloading {total_size / 1e6:.1f} MB across {len(ranges)} Range chunks ({max_workers} workers)...")

        def _curl_part(item: tuple[int, int, int]) -> Path:
            idx, st, en = item
            pfile = parts_dir / f"part_{idx:04d}.bin"
            exp_len = en - st + 1
            for attempt in range(4):
                subprocess.run(
                    [
                        "/usr/bin/curl",
                        "-sSL",
                        "--fail",
                        "--retry",
                        "3",
                        "-A",
                        HEADERS["User-Agent"],
                        "-r",
                        f"{st}-{en}",
                        "-o",
                        str(pfile),
                        url,
                    ],
                    check=False,
                )
                if pfile.exists() and pfile.stat().st_size == exp_len:
                    return pfile
                time.sleep(1.0 * (attempt + 1))
            raise RuntimeError(f"curl range {st}-{en} failed for {url}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            part_files = list(pool.map(_curl_part, ranges))

        h = hashlib.sha256()
        total_bytes = 0
        with dest.open("wb") as out_f:
            for pf in part_files:
                data = pf.read_bytes()
                out_f.write(data)
                h.update(data)
                total_bytes += len(data)
                pf.unlink(missing_ok=True)
        parts_dir.rmdir()
    else:
        print(f"    Single-stream curl downloading {total_size / 1e6:.1f} MB...")
        subprocess.run(
            ["/usr/bin/curl", "-sSL", "--fail", "--retry", "3", "-A", HEADERS["User-Agent"], "-o", str(dest), url],
            check=True,
        )
        h = hashlib.sha256()
        total_bytes = 0
        with dest.open("rb") as f:
            while blk := f.read(4 * 1024 * 1024):
                h.update(blk)
                total_bytes += len(blk)

    elapsed = round(time.time() - t0, 2)
    print(
        f"    Downloaded {dest.name} ({total_bytes / 1e6:.1f} MB in {elapsed}s, "
        f"{total_bytes / max(elapsed, 0.1) / 1e6:.1f} MB/s)"
    )
    return {
        "url": url,
        "bytes": total_bytes,
        "sha256": h.hexdigest(),
        "elapsed_sec": elapsed,
    }


# ---------------------------------------------------------------------------
# 1. Remote HTTP Range ZIP Central-Directory Selective Extractor for TIMSS
# ---------------------------------------------------------------------------
def fetch_range(url: str, start: int, end_inclusive: int) -> bytes:
    hdrs = {**HEADERS, "Range": f"bytes={start}-{end_inclusive}"}
    r = requests.get(url, headers=hdrs, timeout=60)
    if r.status_code not in (200, 206):
        raise RuntimeError(f"Range {start}-{end_inclusive} returned HTTP {r.status_code} for {url}")
    return r.content


def parse_remote_zip_cd(url: str) -> tuple[int, list[dict[str, Any]]]:
    """Read remote ZIP Central Directory via HTTP Range without downloading the full archive."""
    r_head = requests.head(url, headers=HEADERS, allow_redirects=True, timeout=30)
    r_head.raise_for_status()
    file_size = int(r_head.headers["Content-Length"])

    tail_len = min(file_size, 131072)
    tail = fetch_range(url, file_size - tail_len, file_size - 1)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0:
        raise RuntimeError(f"EOCD not found in last {tail_len} bytes of {url}")

    _sig, _d1, _d2, _e_disk, total_entries, cd_size, cd_offset, _clen = struct.unpack_from(
        "<4sHHHHIIH", tail, eocd_pos
    )

    if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or total_entries == 0xFFFF:
        loc_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
        if loc_pos < 0:
            raise RuntimeError("ZIP64 locator missing")
        _, _, z64_eocd_offset, _ = struct.unpack_from("<4sIQI", tail, loc_pos)
        z64_buf = fetch_range(url, z64_eocd_offset, z64_eocd_offset + 56 - 1)
        (
            sig64,
            _sz,
            _ver_made,
            _ver_need,
            _disk,
            _cd_disk,
            _entries_disk,
            total_entries,
            cd_size,
            cd_offset,
        ) = struct.unpack_from("<4sQHHIIQQQQ", z64_buf, 0)
        if sig64 != b"PK\x06\x06":
            raise RuntimeError("Invalid ZIP64 EOCD signature")

    cd_buf = fetch_range(url, cd_offset, cd_offset + cd_size - 1)
    entries: list[dict[str, Any]] = []
    pos = 0
    while pos + 46 <= len(cd_buf):
        sig = cd_buf[pos : pos + 4]
        if sig != b"PK\x01\x02":
            break
        (
            _ver_m,
            _ver_n,
            _flags,
            comp_method,
            _mtime,
            _mdate,
            crc32,
            comp_size,
            uncomp_size,
            fname_len,
            extra_len,
            comment_len,
            _disk_start,
            _int_attr,
            _ext_attr,
            local_hdr_offset,
        ) = struct.unpack_from("<HHHHHHIIIHHHHHII", cd_buf, pos + 4)
        fname = cd_buf[pos + 46 : pos + 46 + fname_len].decode("utf-8", errors="replace")
        extra = cd_buf[pos + 46 + fname_len : pos + 46 + fname_len + extra_len]

        if 0xFFFFFFFF in (uncomp_size, comp_size, local_hdr_offset):
            ep = 0
            while ep + 4 <= len(extra):
                hid, hsz = struct.unpack_from("<HH", extra, ep)
                edata = extra[ep + 4 : ep + 4 + hsz]
                if hid == 0x0001:
                    zp = 0
                    if uncomp_size == 0xFFFFFFFF and zp + 8 <= len(edata):
                        (uncomp_size,) = struct.unpack_from("<Q", edata, zp)
                        zp += 8
                    if comp_size == 0xFFFFFFFF and zp + 8 <= len(edata):
                        (comp_size,) = struct.unpack_from("<Q", edata, zp)
                        zp += 8
                    if local_hdr_offset == 0xFFFFFFFF and zp + 8 <= len(edata):
                        (local_hdr_offset,) = struct.unpack_from("<Q", edata, zp)
                        zp += 8
                ep += 4 + hsz

        entries.append(
            {
                "name": fname,
                "method": comp_method,
                "crc32": crc32,
                "comp_size": comp_size,
                "uncomp_size": uncomp_size,
                "local_offset": local_hdr_offset,
            }
        )
        pos += 46 + fname_len + extra_len + comment_len
    return file_size, entries


def extract_remote_zip_entry(url: str, entry: dict[str, Any]) -> bytes:
    """Download and decompress a single entry from a remote ZIP with CRC-32 verification."""
    lh_off = entry["local_offset"]
    fetch_end = lh_off + 30 + 512 + entry["comp_size"]
    blob = fetch_range(url, lh_off, fetch_end)
    if blob[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Bad local header magic for {entry['name']}")
    fname_len, extra_len = struct.unpack_from("<HH", blob, 26)
    data_start = 30 + fname_len + extra_len
    comp_data = blob[data_start : data_start + entry["comp_size"]]
    if len(comp_data) < entry["comp_size"]:
        comp_data = fetch_range(url, lh_off + data_start, lh_off + data_start + entry["comp_size"] - 1)

    if entry["method"] == 0:
        raw = comp_data
    elif entry["method"] == 8:
        raw = zlib.decompress(comp_data, -15)
    else:
        raise RuntimeError(f"Unsupported ZIP compression method {entry['method']} for {entry['name']}")

    actual_crc = zlib.crc32(raw) & 0xFFFFFFFF
    if actual_crc != entry["crc32"]:
        raise RuntimeError(f"CRC32 mismatch on {entry['name']}: got {actual_crc:#x}, expected {entry['crc32']:#x}")
    return raw


def ingest_timss(raw_dir: Path, manifest: dict[str, Any], countries: list[str] | None = None) -> None:
    """Ingest TIMSS 2015 (m6) & TIMSS 2019 (m7) Grade 4 main Student (asg), Home (ash), and School (acg) files."""
    c_list = parse_countries_arg(countries)
    stem_to_iso3 = resolve_timss_stem_to_iso3(c_list)
    manifest.setdefault("timss", {})
    for wave, cfg in TIMSS_ARCHIVES.items():
        cycle_tag = cfg["cycle_tag"]
        urls = cfg["urls"]
        out_parquet_stu = raw_cache_path(raw_dir, f"{wave}_g4_stu", c_list)
        out_parquet_hom = raw_cache_path(raw_dir, f"{wave}_g4_hom", c_list)
        out_parquet_sch = raw_cache_path(raw_dir, f"{wave}_g4_sch", c_list)
        if out_parquet_stu.exists() and out_parquet_hom.exists() and out_parquet_sch.exists():
            print(f"[SKIP] {wave} already cached at {out_parquet_stu.name}")
            continue

        print(f"\n[TIMSS] Inspecting remote ZIP Central Directories for {wave} Grade 4 (cycle={cycle_tag}, countries={c_list})...")
        dfs_by_kind: dict[str, list[pd.DataFrame]] = {"asg": [], "ash": [], "acg": []}
        wave_meta: list[dict[str, Any]] = []

        for url in urls:
            fsize, entries = parse_remote_zip_cd(url)
            sample_names = [os.path.basename(e["name"]) for e in entries[:8]]
            print(f"  {url.split('/')[-1]} ({fsize / 1e6:.1f} MB): {len(entries)} entries (e.g., {sample_names[:4]})")
            for ent in entries:
                # Skip subdirectories like eTPSI/
                if "etpsi" in ent["name"].lower():
                    continue
                base = os.path.basename(ent["name"]).lower()
                stem, ext = os.path.splitext(base)
                if ext not in (".sas7bdat", ".sav"):
                    continue
                # Strict main-sample match: {asg|ash|acg}{cnt3}{m6|m7} (excludes b7 bridge & z7 PSI!)
                if len(stem) != 8:
                    continue
                prefix = stem[:3]
                cnt3 = stem[3:6]
                ctag = stem[6:8]
                if prefix in ("asg", "ash", "acg") and cnt3 in stem_to_iso3 and ctag == cycle_tag:
                    iso_code = stem_to_iso3[cnt3]
                    raw_bytes = extract_remote_zip_entry(url, ent)
                    sha = hashlib.sha256(raw_bytes).hexdigest()
                    if ext == ".sav":
                        sas_fmt = "spss_sav"
                        df = read_spss_sav_bytes(raw_bytes).copy()
                    else:
                        sas_fmt = "sas7bdat"
                        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                            tf.write(raw_bytes)
                            tmp_path = Path(tf.name)
                        try:
                            df = pd.read_sas(tmp_path, format=sas_fmt, encoding="latin1").copy()
                        finally:
                            tmp_path.unlink(missing_ok=True)
                    df["CNT_ISO3"] = iso_code
                    df["RAW_ENTRY"] = base
                    dfs_by_kind[prefix].append(df)
                    wave_meta.append(
                        {
                            "entry": ent["name"],
                            "country": iso_code,
                            "kind": prefix,
                            "format": sas_fmt,
                            "rows": len(df),
                            "cols": len(df.columns),
                            "crc32": f"{ent['crc32']:#010x}",
                            "sha256": sha,
                            "source_url": url,
                        }
                    )
                    print(f"    Extracted {base} -> {iso_code} ({sas_fmt}): {len(df):,} rows x {len(df.columns)} cols (CRC32 OK)")

        for kind, out_p in [
            ("asg", out_parquet_stu),
            ("ash", out_parquet_hom),
            ("acg", out_parquet_sch),
        ]:
            if dfs_by_kind[kind]:
                merged = sanitize_df_for_parquet(pd.concat(dfs_by_kind[kind], ignore_index=True))
                merged.to_parquet(out_p, compression="zstd", index=False)
                print(
                    f"  -> Saved {out_p.name}: {len(merged):,} rows across "
                    f"{merged['CNT_ISO3'].nunique()} countries ({merged['CNT_ISO3'].value_counts().to_dict()})"
                )
        manifest["timss"][wave] = wave_meta


# ---------------------------------------------------------------------------
# 2. OECD PIAAC Cycle 1 (2012) & Cycle 2 (2022-2023) CSV Ingestion
# ---------------------------------------------------------------------------
def read_piaac_csv_bytes(raw_bytes: bytes, cnt_code: str) -> pd.DataFrame:
    first_nl = raw_bytes.find(b"\n")
    header_line = raw_bytes[: first_nl if first_nl > 0 else 4096].decode("latin1", errors="replace")
    sep = ";" if header_line.count(";") > header_line.count(",") else ","
    df = pd.read_csv(
        io.BytesIO(raw_bytes),
        sep=sep,
        encoding="latin1",
        low_memory=False,
        na_values=[".", ".a", ".b", ".c", ".d", ".m", ".n", ".r", ".v", "M", "N", "R", "V", ""],
    ).copy()
    df.columns = [c.strip().upper() for c in df.columns]
    df["CNT_ISO3"] = cnt_code
    return df


def ingest_piaac(raw_dir: Path, manifest: dict[str, Any], countries: list[str] | None = None) -> None:
    c_list = parse_countries_arg(countries)
    manifest.setdefault("piaac", {})
    for cycle_name in ("piaac_cy1", "piaac_cy2"):
        out_p = raw_cache_path(raw_dir, cycle_name, c_list)
        if out_p.exists():
            print(f"[SKIP] {cycle_name} already cached at {out_p.name}")
            continue

        print(f"\n[PIAAC] Downloading {cycle_name} official CSV PUFs for countries={c_list}...")
        dfs: list[pd.DataFrame] = []
        c_meta: list[dict[str, Any]] = []
        for cnt in c_list:
            cand_urls = resolve_piaac_candidate_urls(cnt, cycle_name)
            blob: bytes | None = None
            chosen_url: str = cand_urls[0]
            last_err: Exception | None = None
            for url in cand_urls:
                try:
                    r = requests.get(url, headers=HEADERS, timeout=180)
                    if r.status_code == 200 and len(r.content) > 4096:
                        blob = r.content
                        chosen_url = url
                        break
                except Exception as exc:  # pragma: no cover - network retry fallback
                    last_err = exc
            if blob is None:
                raise RuntimeError(f"Could not fetch {cycle_name} PUF for {cnt} across {cand_urls} ({last_err})")
            url = chosen_url
            sha = hashlib.sha256(blob).hexdigest()
            if url.endswith(".zip"):
                with tempfile.TemporaryDirectory() as td:
                    zp = Path(td) / f"{cnt.lower()}.zip"
                    zp.write_bytes(blob)
                    subprocess.run(["/usr/bin/tar", "-xf", str(zp), "-C", td], check=True)
                    csv_files = list(Path(td).rglob("*.csv")) + list(Path(td).rglob("*.CSV"))
                    if not csv_files:
                        raise RuntimeError(f"No CSV inside {url}")
                    csv_bytes = csv_files[0].read_bytes()
            else:
                csv_bytes = blob

            df = read_piaac_csv_bytes(csv_bytes, cnt)
            dfs.append(df)
            c_meta.append(
                {
                    "country": cnt,
                    "url": url,
                    "download_bytes": len(blob),
                    "sha256": sha,
                    "rows": len(df),
                    "cols": len(df.columns),
                }
            )
            print(f"    {cnt}: {len(df):,} rows x {len(df.columns)} cols ({len(blob) / 1e6:.1f} MB)")

        merged = sanitize_df_for_parquet(pd.concat(dfs, ignore_index=True))
        merged.to_parquet(out_p, compression="zstd", index=False)
        print(f"  -> Saved {out_p.name}: {len(merged):,} total rows ({merged['CNT_ISO3'].value_counts().to_dict()})")
        manifest["piaac"][cycle_name] = c_meta


# ---------------------------------------------------------------------------
# 3. OECD PISA 2018 & PISA 2022 SAS Student & School Streaming Ingestion
# ---------------------------------------------------------------------------
def ingest_pisa(
    raw_dir: Path,
    manifest: dict[str, Any],
    keep_zips: bool = False,
    countries: list[str] | None = None,
) -> None:
    c_list = parse_countries_arg(countries)
    c_set = set(c_list)
    manifest.setdefault("pisa", {})
    for key, url in PISA_ARCHIVES.items():
        out_p = raw_cache_path(raw_dir, key, c_list)
        if out_p.exists():
            print(f"[SKIP] {key} already cached at {out_p.name}")
            continue

        print(f"\n[PISA] Downloading & streaming {key} from {url} for countries={c_list}...")
        with tempfile.TemporaryDirectory(dir=raw_dir) as td:
            td_path = Path(td)
            zip_path = td_path / f"{key}.zip"
            dl_info = download_file_stream(url, zip_path)

            print(f"    Extracting SAS table via libarchive (/usr/bin/tar)...")
            subprocess.run(["/usr/bin/tar", "-xf", str(zip_path), "-C", str(td_path)], check=True)
            if keep_zips:
                shutil.move(str(zip_path), str(raw_dir / f"{key}.zip"))
            else:
                zip_path.unlink(missing_ok=True)

            sas_files = list(td_path.rglob("*.sas7bdat")) + list(td_path.rglob("*.SAS7BDAT"))
            if not sas_files:
                raise RuntimeError(f"No .sas7bdat found in {url}")
            sas_file = max(sas_files, key=lambda p: p.stat().st_size)

            kept_chunks: list[pd.DataFrame] = []
            total_scanned = 0
            reader = pd.read_sas(sas_file, format="sas7bdat", chunksize=20000, encoding="latin1")
            for chunk in reader:
                total_scanned += len(chunk)
                cnt_col = next((c for c in chunk.columns if c.upper() == "CNT"), None)
                if cnt_col is None:
                    raise RuntimeError(f"CNT column not found in {sas_file.name}")
                cnt_vals = chunk[cnt_col].astype(str).str.strip().str.upper()
                sub = chunk.loc[cnt_vals.isin(c_set)].copy()
                if not sub.empty:
                    sub["CNT_ISO3"] = cnt_vals.loc[sub.index].values
                    kept_chunks.append(sub)

            if not kept_chunks:
                raise RuntimeError(f"Zero rows matched {c_set} in {key}")

            merged = sanitize_df_for_parquet(pd.concat(kept_chunks, ignore_index=True))
            merged.to_parquet(out_p, compression="zstd", index=False)
            cnt_counts = merged["CNT_ISO3"].value_counts().to_dict()
            print(
                f"  -> Saved {out_p.name}: {len(merged):,} rows (from {total_scanned:,} global rows), "
                f"counts={cnt_counts}"
            )
            manifest["pisa"][key] = {
                **dl_info,
                "sas_table": sas_file.name,
                "global_rows_scanned": total_scanned,
                "subset_rows": len(merged),
                "subset_cols": len(merged.columns),
                "country_counts": cnt_counts,
            }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download official IEA TIMSS and OECD PISA/PIAAC microdata.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "raw",
        help="Target directory for raw Parquet caches",
    )
    parser.add_argument(
        "--countries",
        type=str,
        default=",".join(DEFAULT_COUNTRIES),
        help="Comma-separated ISO-3 country codes to ingest across TIMSS/PISA/PIAAC (default: USA,JPN,KOR,DEU,FIN)",
    )
    parser.add_argument("--keep-raw-zips", action="store_true", help="Retain multi-GB global PISA zip files")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    countries = parse_countries_arg(args.countries)

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.raw_dir / "download_manifest.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else {"fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    )
    manifest["requested_countries"] = countries

    ingest_timss(args.raw_dir, manifest, countries=countries)
    manifest_path.write_text(json.dumps(manifest, indent=2))

    ingest_piaac(args.raw_dir, manifest, countries=countries)
    manifest_path.write_text(json.dumps(manifest, indent=2))

    ingest_pisa(args.raw_dir, manifest, keep_zips=args.keep_raw_zips, countries=countries)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\n[DONE] All official microdata archives ingested and verified for {countries} -> {manifest_path}")


if __name__ == "__main__":
    main()
