"""Shared utility functions mirroring SAS macros: dtc2dt, make_sdtm_dy, cfb."""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Date helpers
# ---------------------------------------------------------------------------

def parse_date(value, fmt: str = "mmddyy") -> Optional[date]:
    """Parse a date string; return None on failure."""
    if pd.isna(value) or str(value).strip() in ("", "."):
        return None
    s = str(value).strip()
    for pattern in ("%m/%d/%Y", "%Y-%m-%d", "%m/%d/%y"):
        try:
            return datetime.strptime(s, pattern).date()
        except ValueError:
            continue
    return None


def iso_date(d) -> str:
    """Convert a date/datetime to ISO-8601 string (YYYY-MM-DD)."""
    if pd.isna(d) or d is None:
        return ""
    if isinstance(d, str):
        return d
    if isinstance(d, datetime):
        d = d.date()
    return d.strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# %dtc2dt equivalent
# ---------------------------------------------------------------------------

def dtc2dt(dtc_value: str, ref_dt=None):
    """Convert a --DTC character date to a numeric date and optional study day.

    Returns (dt, dy) where dy is None when ref_dt is not supplied.
    """
    dt = None
    if isinstance(dtc_value, str) and len(dtc_value.strip()) >= 10 and "--" not in dtc_value:
        try:
            dt = datetime.strptime(dtc_value[:10], "%Y-%m-%d").date()
        except ValueError:
            pass

    dy = None
    if dt is not None and ref_dt is not None and not pd.isna(ref_dt):
        if isinstance(ref_dt, str):
            try:
                ref_dt = datetime.strptime(ref_dt[:10], "%Y-%m-%d").date()
            except ValueError:
                ref_dt = None
        if ref_dt is not None:
            diff = (dt - ref_dt).days
            dy = diff + 1 if diff >= 0 else diff
    return dt, dy


# ---------------------------------------------------------------------------
# %make_sdtm_dy equivalent
# ---------------------------------------------------------------------------

def make_sdtm_dy(refdate: str, dtc_date: str) -> Optional[int]:
    """Calculate SDTM study day (--DY) from two --DTC dates."""
    if (
        not isinstance(refdate, str)
        or not isinstance(dtc_date, str)
        or len(refdate) < 10
        or len(dtc_date) < 10
    ):
        return None
    try:
        ref = datetime.strptime(refdate[:10], "%Y-%m-%d").date()
        dtc = datetime.strptime(dtc_date[:10], "%Y-%m-%d").date()
    except ValueError:
        return None
    diff = (dtc - ref).days
    return diff + 1 if diff >= 0 else diff


# ---------------------------------------------------------------------------
# %cfb (change-from-baseline) equivalent
# ---------------------------------------------------------------------------

def cfb(df: pd.DataFrame, aval_col: str, day_col: str, keep_cols=None) -> pd.DataFrame:
    """Derive ABLFL, BASE, CHG, PCHG for a BDS-formatted dataset.

    Baseline is the last non-missing value on or before study day 1.
    """
    out = df.copy()
    out = out.rename(columns={aval_col: "aval"})
    out = out.sort_values(["usubjid", "visitnum"])

    # identify baseline rows
    baseline_mask = out[day_col].le(1) & out["aval"].notna()
    baseline_rows = out[baseline_mask].groupby("usubjid").last()

    # base values per subject
    base_vals = baseline_rows[["aval"]].rename(columns={"aval": "base"})

    # baseline flag: mark last qualifying row per subject
    bl_idx = out[baseline_mask].groupby("usubjid").tail(1).index
    out["ablfl"] = ""
    out.loc[bl_idx, "ablfl"] = "Y"

    # merge base
    out = out.merge(base_vals, on="usubjid", how="left")

    # derive CHG and PCHG
    out["chg"] = out["aval"] - out["base"]
    out["pchg"] = np.where(out["base"] != 0, out["chg"] / out["base"] * 100, np.nan)

    if keep_cols:
        available = [c for c in keep_cols if c in out.columns]
        out = out[available]

    return out


# ---------------------------------------------------------------------------
# Age calculation
# ---------------------------------------------------------------------------

def calc_age(dob, ref_date) -> Optional[int]:
    """Calculate age in complete years at ref_date."""
    if pd.isna(dob) or pd.isna(ref_date) or dob is None or ref_date is None:
        return None
    if isinstance(dob, str):
        dob = parse_date(dob)
    if isinstance(ref_date, str):
        ref_date = parse_date(ref_date)
    if dob is None or ref_date is None:
        return None
    if isinstance(dob, datetime):
        dob = dob.date()
    if isinstance(ref_date, datetime):
        ref_date = ref_date.date()
    age = ref_date.year - dob.year - ((ref_date.month, ref_date.day) < (dob.month, dob.day))
    return age


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def read_metadata_variables(metadata_path: str, dataset: str) -> pd.DataFrame:
    """Read VARIABLE_METADATA sheet and filter for the given dataset."""
    meta = pd.read_excel(metadata_path, sheet_name="VARIABLE_METADATA")
    meta = meta[meta["domain"] == dataset].sort_values("varnum")
    return meta


def read_metadata_sort_order(metadata_path: str, dataset: str) -> list[str]:
    """Read TOC_METADATA sheet and return the sort keys for a dataset."""
    toc = pd.read_excel(metadata_path, sheet_name="TOC_METADATA")
    row = toc[toc["name"] == dataset]
    if row.empty:
        return []
    keys_str = row.iloc[0]["domainkeys"]
    return [k.strip() for k in keys_str.split(",")]


def get_keepstring(metadata_path: str, dataset: str) -> list[str]:
    """Return ordered list of variable names for a dataset from metadata."""
    meta = read_metadata_variables(metadata_path, dataset)
    return meta["variable"].tolist()
