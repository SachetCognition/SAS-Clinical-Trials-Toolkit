"""Tests for the clinical trials ETL pipeline.

Validates preprocessing, SDTM, and ADaM dataset generation against
known properties of the source data.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from pipeline import preprocessing, sdtm, adam
from pipeline.utils import calc_age, dtc2dt, iso_date, make_sdtm_dy, parse_date

ROOT = str(Path(__file__).resolve().parent.parent)
SDTM_METADATA = os.path.join(ROOT, "SDTM_METADATA.xlsx")
ADAM_METADATA = os.path.join(ROOT, "ADAM_METADATA.xlsx")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def source_data():
    return preprocessing.run_all(ROOT)


@pytest.fixture(scope="module")
def sdtm_data(source_data):
    return sdtm.run_all(source_data, SDTM_METADATA)


@pytest.fixture(scope="module")
def adam_data(sdtm_data):
    return adam.run_all(sdtm_data, ADAM_METADATA)


# ---------------------------------------------------------------------------
# Utility function tests
# ---------------------------------------------------------------------------

class TestUtils:
    def test_parse_date_mmddyyyy(self):
        d = parse_date("04/02/2010")
        assert d is not None
        assert d.year == 2010
        assert d.month == 4
        assert d.day == 2

    def test_parse_date_missing(self):
        assert parse_date(".") is None
        assert parse_date("") is None
        assert parse_date(None) is None

    def test_iso_date(self):
        from datetime import date
        assert iso_date(date(2010, 4, 2)) == "2010-04-02"
        assert iso_date(None) == ""
        assert iso_date("") == ""

    def test_calc_age(self):
        from datetime import date
        assert calc_age(date(1974, 2, 5), date(2010, 4, 2)) == 36
        assert calc_age(date(1946, 11, 2), date(2010, 2, 13)) == 63
        assert calc_age(None, date(2010, 1, 1)) is None

    def test_make_sdtm_dy_positive(self):
        dy = make_sdtm_dy("2010-04-02", "2010-04-05")
        assert dy == 4  # days 2,3,4,5 -> diff=3, +1=4

    def test_make_sdtm_dy_same_day(self):
        dy = make_sdtm_dy("2010-04-02", "2010-04-02")
        assert dy == 1

    def test_make_sdtm_dy_negative(self):
        dy = make_sdtm_dy("2010-04-02", "2010-04-01")
        assert dy == -1

    def test_make_sdtm_dy_missing(self):
        assert make_sdtm_dy("", "2010-04-01") is None
        assert make_sdtm_dy("2010-04-02", "") is None

    def test_dtc2dt_basic(self):
        from datetime import date
        dt, dy = dtc2dt("2010-04-02")
        assert dt == date(2010, 4, 2)
        assert dy is None

    def test_dtc2dt_with_ref(self):
        from datetime import date
        dt, dy = dtc2dt("2010-04-05", date(2010, 4, 2))
        assert dt == date(2010, 4, 5)
        assert dy == 4


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------

class TestPreprocessing:
    def test_demographics_shape(self, source_data):
        df = source_data["demographic"]
        assert len(df) == 60
        assert "subject" in df.columns
        assert "uniqueid" in df.columns

    def test_demographics_uniqueid_format(self, source_data):
        df = source_data["demographic"]
        for uid in df["uniqueid"]:
            assert uid.startswith("UNI")

    def test_demographics_gender_values(self, source_data):
        df = source_data["demographic"]
        valid = {"M", "F", "U"}
        assert set(df["gender"].unique()).issubset(valid)

    def test_demographics_race_values(self, source_data):
        df = source_data["demographic"]
        valid = {"White", "Black", "Other", ""}
        assert set(df["race"].unique()).issubset(valid)

    def test_adverse_events_loaded(self, source_data):
        df = source_data["adverse"]
        assert len(df) > 0
        assert "usubjid" in df.columns
        assert "aestdtc" in df.columns

    def test_adverse_events_severity(self, source_data):
        df = source_data["adverse"]
        valid = {"mild", "moderate", "severe", ""}
        actual = set(df["aesev"].unique())
        assert actual.issubset(valid), f"Unexpected severity values: {actual - valid}"

    def test_dosing_loaded(self, source_data):
        df = source_data["dosing"]
        assert len(df) > 0
        assert "subject" in df.columns

    def test_pain_loaded(self, source_data):
        df = source_data["pain"]
        assert len(df) == 60
        assert "painbase" in df.columns
        assert "pain3mo" in df.columns
        assert "pain6mo" in df.columns

    def test_pain_scores_range(self, source_data):
        df = source_data["pain"]
        for col in ["painbase", "pain3mo", "pain6mo"]:
            valid = df[col].dropna()
            assert valid.min() >= 0
            assert valid.max() <= 3

    def test_labs_loaded(self, source_data):
        df = source_data["labs"]
        assert len(df) > 0
        assert "uniqueid" in df.columns


# ---------------------------------------------------------------------------
# SDTM tests
# ---------------------------------------------------------------------------

class TestSDTM:
    def test_dm_has_required_columns(self, sdtm_data):
        dm = sdtm_data["dm"]
        required = ["studyid", "domain", "usubjid", "subjid", "rfstdtc"]
        for col in required:
            assert col in dm.columns, f"DM missing column: {col}"

    def test_dm_domain_value(self, sdtm_data):
        dm = sdtm_data["dm"]
        assert (dm["domain"] == "DM").all()

    def test_dm_studyid(self, sdtm_data):
        dm = sdtm_data["dm"]
        assert (dm["studyid"] == "XYZ123").all()

    def test_dm_subject_count(self, sdtm_data):
        dm = sdtm_data["dm"]
        assert len(dm) == 60

    def test_dm_unique_subjects(self, sdtm_data):
        dm = sdtm_data["dm"]
        assert dm["usubjid"].nunique() == 60

    def test_suppdm_structure(self, sdtm_data):
        suppdm = sdtm_data["suppdm"]
        if not suppdm.empty:
            assert "qnam" in suppdm.columns
            assert "qval" in suppdm.columns
            valid_qnam = {"RACEOTH", "RANDDTC"}
            assert set(suppdm["qnam"].unique()).issubset(valid_qnam)

    def test_ae_has_required_columns(self, sdtm_data):
        ae = sdtm_data["ae"]
        required = ["studyid", "domain", "usubjid", "aeseq", "aeterm"]
        for col in required:
            assert col in ae.columns, f"AE missing column: {col}"

    def test_ae_domain_value(self, sdtm_data):
        ae = sdtm_data["ae"]
        assert (ae["domain"] == "AE").all()

    def test_ae_sequence_numbers(self, sdtm_data):
        ae = sdtm_data["ae"]
        for _, group in ae.groupby("usubjid"):
            seqs = group["aeseq"].tolist()
            assert seqs == list(range(1, len(seqs) + 1))

    def test_ex_has_required_columns(self, sdtm_data):
        ex = sdtm_data["ex"]
        required = ["studyid", "domain", "usubjid", "exseq"]
        for col in required:
            assert col in ex.columns, f"EX missing column: {col}"

    def test_ex_domain_value(self, sdtm_data):
        ex = sdtm_data["ex"]
        assert (ex["domain"] == "EX").all()

    def test_lb_has_required_columns(self, sdtm_data):
        lb = sdtm_data["lb"]
        required = ["studyid", "domain", "usubjid", "lbseq"]
        for col in required:
            assert col in lb.columns, f"LB missing column: {col}"

    def test_lb_normal_range_indicator(self, sdtm_data):
        lb = sdtm_data["lb"]
        valid = {"LOW", "HIGH", "NORMAL", ""}
        assert set(lb["lbnrind"].unique()).issubset(valid)

    def test_xp_has_required_columns(self, sdtm_data):
        xp = sdtm_data["xp"]
        required = ["studyid", "domain", "usubjid", "xpseq", "xptestcd"]
        for col in required:
            assert col in xp.columns, f"XP missing column: {col}"

    def test_xp_domain_value(self, sdtm_data):
        xp = sdtm_data["xp"]
        assert (xp["domain"] == "XP").all()

    def test_xp_pain_scores(self, sdtm_data):
        xp = sdtm_data["xp"]
        assert (xp["xptestcd"] == "XPPAIN").all()


# ---------------------------------------------------------------------------
# ADaM tests
# ---------------------------------------------------------------------------

class TestADaM:
    def test_adsl_has_required_columns(self, adam_data):
        adsl = adam_data["adsl"]
        required = ["studyid", "usubjid", "arm", "age", "sex", "race"]
        for col in required:
            assert col in adsl.columns, f"ADSL missing column: {col}"

    def test_adsl_subject_count(self, adam_data):
        adsl = adam_data["adsl"]
        assert len(adsl) == 60

    def test_adsl_treatment_groups(self, adam_data):
        adsl = adam_data["adsl"]
        valid = {"Active", "Placebo", ""}
        assert set(adsl["trt01p"].dropna().unique()).issubset(valid)

    def test_adsl_flags(self, adam_data):
        adsl = adam_data["adsl"]
        for flag in ["ittfl", "saffl"]:
            if flag in adsl.columns:
                valid = {"Y", "N", ""}
                assert set(adsl[flag].unique()).issubset(valid)

    def test_adsl_age_groups(self, adam_data):
        adsl = adam_data["adsl"]
        if "agegr1" in adsl.columns:
            valid = {"<55 YEARS", ">=55 YEARS", ""}
            assert set(adsl["agegr1"].dropna().unique()).issubset(valid)

    def test_adsl_responder_flag(self, adam_data):
        adsl = adam_data["adsl"]
        if "respfl" in adsl.columns:
            valid = {"Y", "N"}
            assert set(adsl["respfl"].unique()).issubset(valid)

    def test_adae_has_required_columns(self, adam_data):
        adae = adam_data["adae"]
        required = ["usubjid", "aeterm", "aedecod", "trtemfl"]
        for col in required:
            assert col in adae.columns, f"ADAE missing column: {col}"

    def test_adae_treatment_emergent(self, adam_data):
        adae = adam_data["adae"]
        valid = {"Y", "", None}
        assert set(adae["trtemfl"].unique()).issubset(valid)

    def test_adae_cq01nam(self, adam_data):
        adae = adam_data["adae"]
        if "cq01nam" in adae.columns:
            valid = {"PAIN EVENT", ""}
            assert set(adae["cq01nam"].unique()).issubset(valid)

    def test_adef_has_required_columns(self, adam_data):
        adef = adam_data["adef"]
        required = ["usubjid", "paramcd", "aval"]
        for col in required:
            assert col in adef.columns, f"ADEF missing column: {col}"

    def test_adef_paramcd(self, adam_data):
        adef = adam_data["adef"]
        assert (adef["paramcd"] == "XPPAIN").all()

    def test_adef_has_baseline_and_change(self, adam_data):
        adef = adam_data["adef"]
        assert "base" in adef.columns
        assert "chg" in adef.columns

    def test_adtte_has_required_columns(self, adam_data):
        adtte = adam_data["adtte"]
        required = ["usubjid", "paramcd", "cnsr", "aval"]
        for col in required:
            assert col in adtte.columns, f"ADTTE missing column: {col}"

    def test_adtte_paramcd(self, adam_data):
        adtte = adam_data["adtte"]
        assert (adtte["paramcd"] == "TTPNRELF").all()

    def test_adtte_censoring_values(self, adam_data):
        adtte = adam_data["adtte"]
        valid = {0, 1, 2, 3}
        assert set(adtte["cnsr"].unique()).issubset(valid)

    def test_adtte_event_descriptions(self, adam_data):
        adtte = adam_data["adtte"]
        valid = {
            "PAIN RELIEF",
            "PAIN WORSENING PRIOR TO RELIEF",
            "PAIN ADVERSE EVENT PRIOR TO RELIEF",
            "COMPLETED STUDY PRIOR TO RELIEF",
        }
        assert set(adtte["evntdesc"].unique()).issubset(valid)


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------

class TestIntegration:
    def test_full_pipeline_runs(self, source_data, sdtm_data, adam_data):
        """Verify the full pipeline produces non-empty datasets."""
        assert len(source_data) == 5
        assert len(sdtm_data) == 6
        assert len(adam_data) == 4

        for name, df in source_data.items():
            assert len(df) > 0, f"Source {name} is empty"
        for name, df in sdtm_data.items():
            assert len(df) > 0 or name == "suppdm", f"SDTM {name} is empty"
        for name, df in adam_data.items():
            assert len(df) > 0, f"ADaM {name} is empty"

    def test_subject_traceability(self, source_data, sdtm_data, adam_data):
        """Verify all DM subjects appear in ADSL."""
        dm_subjects = set(sdtm_data["dm"]["usubjid"].unique())
        adsl_subjects = set(adam_data["adsl"]["usubjid"].unique())
        assert dm_subjects == adsl_subjects

    def test_adae_subjects_in_adsl(self, adam_data):
        """Verify all ADAE subjects exist in ADSL."""
        adsl_subjects = set(adam_data["adsl"]["usubjid"].unique())
        adae_subjects = set(adam_data["adae"]["usubjid"].unique())
        assert adae_subjects.issubset(adsl_subjects)

    def test_adef_subjects_in_adsl(self, adam_data):
        """Verify all ADEF subjects exist in ADSL."""
        adsl_subjects = set(adam_data["adsl"]["usubjid"].unique())
        adef_subjects = set(adam_data["adef"]["usubjid"].unique())
        assert adef_subjects.issubset(adsl_subjects)
