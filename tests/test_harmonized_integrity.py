#!/usr/bin/env python3
"""Data-integrity and survey-rigor unit tests across harmonized EduStage-Bench Parquet files."""

from __future__ import annotations

import hashlib
import json
import os
import unittest
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HARM_DIR = ROOT / "data" / "harmonized"
COUNTRIES = {"USA", "JPN", "KOR", "DEU", "FIN"}


class TestHarmonizedIntegrity(unittest.TestCase):
    @unittest.skipUnless(any(HARM_DIR.glob("*.parquet")), "Harmonized Parquet files not yet built on disk")
    def test_available_harmonized_waves_invariants(self) -> None:
        files = sorted(HARM_DIR.glob("*.parquet"))
        self.assertEqual(len(files), 6, "Expected all 6 harmonized survey waves on disk")

        for pf in files:
            df = pd.read_parquet(pf)
            with self.subTest(wave=pf.name):
                self.assertEqual(set(df["country"].unique()), COUNTRIES)
                self.assertTrue(bool((df["w0"] > 0).all()))
                self.assertAlmostEqual(float(df["senate_w"].sum()), 1.0, places=5)
                for c in COUNTRIES:
                    c_sum = float(df.loc[df["country"] == c, "senate_w"].sum())
                    self.assertAlmostEqual(c_sum, 0.20, places=5)

                diff_12 = float(np.mean(np.abs(df["pv_raw_1"] - df["pv_raw_2"])))
                self.assertGreater(diff_12, 1.0, f"{pf.name} PVs appear collapsed/pre-averaged!")

                sw = df["senate_w"].to_numpy()
                pz1 = df["pv_z_1"].to_numpy()
                w_mu = float(np.sum(sw * pz1))
                w_sd = float(np.sqrt(np.sum(sw * ((pz1 - w_mu) ** 2))))
                self.assertAlmostEqual(w_mu, 0.0, delta=1e-4)
                self.assertAlmostEqual(w_sd, 1.0, delta=1e-3)

                rep_diff = float(np.mean(np.abs(df["w_rep_001"] - df["w0"])))
                self.assertGreater(rep_diff, 1e-3, f"{pf.name} replicate weights are degenerate!")

                books = df["home_books_cat"].dropna()
                self.assertTrue(bool(((books >= 1.0) & (books <= 5.0)).all()))
                if df["weekly_study_hours"].notna().any():
                    hrs = df["weekly_study_hours"].dropna()
                    self.assertTrue(bool(((hrs >= 5.0) & (hrs <= 90.0)).all()))

                # Regression check for PIAAC Cycle 2 Fay factor (VEFAYFAC = 0.3 -> 0.02551 for R=80, 0.046382 for USA R=44)
                if pf.name == "piaac_cy2.parquet":
                    rf_fin = float(df.loc[df["country"] == "FIN", "rep_factor"].iloc[0])
                    rf_usa = float(df.loc[df["country"] == "USA", "rep_factor"].iloc[0])
                    self.assertAlmostEqual(rf_fin, 1.0 / (80.0 * 0.49), places=5)
                    self.assertAlmostEqual(rf_usa, 1.0 / (44.0 * 0.49), places=5)

                # Regression check for PISA 2018 & 2022 non-null tracking_selectivity_z
                if pf.name in ("pisa2018.parquet", "pisa2022.parquet"):
                    trk_cov = float(df["tracking_selectivity_z"].notna().mean())
                    self.assertGreater(trk_cov, 0.85, f"{pf.name} tracking_selectivity_z coverage too low: {trk_cov}")

                # Regression check for shared 2-item student-reported SES column
                self.assertIn("student_ses_z", df.columns)
                self.assertGreater(float(df["student_ses_z"].notna().mean()), 0.90)

    @unittest.skipUnless(any(HARM_DIR.glob("*.parquet")), "Harmonized Parquet files not yet built on disk")
    def test_croissant_metadata_completeness_and_checksums(self) -> None:
        croissant_p = ROOT / "croissant.json"
        self.assertTrue(croissant_p.exists())
        doc = json.loads(croissant_p.read_text(encoding="utf-8"))
        self.assertEqual(doc["conformsTo"], "http://mlcommons.org/croissant/1.0")
        self.assertIn("MIT", doc["creditText"])
        self.assertIn("OECD", doc["creditText"])

        dist_by_id = {d["@id"]: d for d in doc["distribution"]}
        self.assertEqual(len(dist_by_id), 6)
        for fid, d in dist_by_id.items():
            fp = HARM_DIR / fid
            self.assertTrue(fp.exists(), f"Missing Parquet for Croissant FileObject {fid}")
            raw_b = fp.read_bytes()
            self.assertEqual(d["contentSize"], f"{len(raw_b)} B")
            self.assertEqual(d["sha256"], hashlib.sha256(raw_b).hexdigest())

        rs_by_id = {rs["@id"]: rs for rs in doc["recordSet"]}
        self.assertEqual(len(rs_by_id), 6)
        for rs in doc["recordSet"]:
            field_names = set()
            for fld in rs["field"]:
                self.assertIn("source", fld)
                self.assertIn("fileObject", fld["source"])
                self.assertIn("extract", fld["source"])
                self.assertIn("column", fld["source"]["extract"])
                field_names.add(fld["name"])
            self.assertTrue(any(c.startswith("pv_raw_") for c in field_names))
            self.assertTrue(any(c.startswith("w_rep_") for c in field_names))


if __name__ == "__main__":
    unittest.main()
