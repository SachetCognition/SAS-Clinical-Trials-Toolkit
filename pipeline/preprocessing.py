"""Preprocessing module: reads raw data files and produces source datasets.

Mirrors: dm.sas, ae.sas, ds.sas, pn.sas, lab.sas
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .utils import parse_date, iso_date


def _data_path(root: str, filename: str) -> str:
    return os.path.join(root, filename)


# ---------------------------------------------------------------------------
# dm.sas equivalent
# ---------------------------------------------------------------------------

def process_demographics(root: str) -> pd.DataFrame:
    """Read dm.csv and produce the source.demographic dataset."""
    path = _data_path(root, "dm.csv")
    df = pd.read_csv(
        path,
        header=None,
        names=["subject", "trt", "gender", "race", "orace", "dob", "randdt"],
        dtype={"subject": int, "orace": str},
        keep_default_na=False,
    )
    df["orace"] = df["orace"].fillna("")

    gender_map = {1: "M", 2: "F", 3: "U"}
    race_map = {1: "White", 2: "Black", 3: "Other"}
    trt_map = {0: "Placebo", 1: "Active"}

    df["dob"] = df["dob"].apply(parse_date)
    df["randdt"] = df["randdt"].apply(parse_date)
    df["uniqueid"] = "UNI" + df["subject"].apply(lambda x: f"{x:3d}")
    df["gender"] = df["gender"].map(gender_map).fillna("U")
    df["race"] = df["race"].map(race_map).fillna("")
    df["trt1"] = df["trt"].map(trt_map).fillna("")

    return df


# ---------------------------------------------------------------------------
# ae.sas equivalent
# ---------------------------------------------------------------------------

def process_adverse_events(root: str) -> pd.DataFrame:
    """Read ae.xlsx and produce the source.adverse dataset."""
    path = _data_path(root, "ae.xlsx")
    df = pd.read_excel(path, header=None, sheet_name="Sheet1")
    cols = ["subject", "_aerel", "_aesev", "aeaction", "aestart", "aeend",
            "bodysys", "prefterm", "aetext"]
    df.columns = cols[:len(df.columns)]

    aerel_map = {1: "not", 2: "possibly", 3: "probably"}
    aesev_map = {1: "mild", 2: "moderate", 3: "severe"}
    aeacn_map = {1: "drug stopped", 2: "dose reduced", 3: "dose increased",
                 4: "no dose change", 5: "unknown"}

    df["uniqueid"] = "UNI" + df["subject"].apply(lambda x: f"{int(x):3d}")
    df["usubjid"] = df["uniqueid"].str.strip()
    df["aeterm"] = df["aetext"].astype(str).str.strip()
    df["aedecod"] = df["prefterm"].astype(str).str.strip()
    df["aebodsys"] = df["bodysys"].astype(str).str.strip()
    df["aesev"] = df["_aesev"].map(aesev_map).fillna("")
    df["aeacn"] = df["aeaction"].map(aeacn_map).fillna("")
    df["aerel"] = df["_aerel"].map(aerel_map).fillna("")
    df["aestdtc"] = df["aestart"].apply(lambda x: iso_date(x) if not pd.isna(x) else "")
    df["aeendtc"] = df["aeend"].apply(lambda x: iso_date(x) if not pd.isna(x) else "")
    df["aeser"] = "N"

    return df


# ---------------------------------------------------------------------------
# ds.sas equivalent
# ---------------------------------------------------------------------------

_EXCEL_EPOCH = datetime(1899, 12, 30)


def _convert_ds_date(val):
    """Convert dosing date: handle 'M/D/YYYY' strings or Excel serial numbers."""
    if pd.isna(val) or str(val).strip() in ("", "."):
        return None
    s = str(val).strip()
    if "/" in s:
        parts = s.split("/")
        parts = [p if p.strip() else "1" for p in parts]
        try:
            return datetime.strptime("/".join(parts), "%m/%d/%Y").date()
        except ValueError:
            return None
    else:
        try:
            serial = int(float(s))
            return (_EXCEL_EPOCH + timedelta(days=serial)).date()
        except (ValueError, OverflowError):
            return None


def process_dosing(root: str) -> pd.DataFrame:
    """Read ds.xlsx and produce the source.dosing dataset."""
    path = _data_path(root, "ds.xlsx")
    df = pd.read_excel(path, sheet_name="Sheet1")
    col_names = list(df.columns)

    rename_map = {}
    expected = ["subject", "startdt", "enddt", "dailydose"]
    for i, name in enumerate(expected):
        if i < len(col_names):
            rename_map[col_names[i]] = name
    df = df.rename(columns=rename_map)

    df["startdt"] = df["startdt"].apply(_convert_ds_date)
    df["enddt"] = df["enddt"].apply(_convert_ds_date)
    df["uniqueid"] = "UNI" + df["subject"].apply(lambda x: f"{int(x):3d}")

    return df


# ---------------------------------------------------------------------------
# pn.sas equivalent
# ---------------------------------------------------------------------------

def process_pain(root: str) -> pd.DataFrame:
    """Read pn.dat and produce the source.pain dataset."""
    path = _data_path(root, "pn.dat")
    records = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            rec = {
                "subject": int(parts[0]),
                "randomizedt": parse_date(parts[1]),
                "month3dt": parse_date(parts[2]),
                "month6dt": parse_date(parts[3]),
                "painbase": int(parts[4]) if parts[4] != "." else None,
                "pain3mo": int(parts[5]) if parts[5] != "." else None,
                "pain6mo": int(parts[6]) if parts[6] != "." else None,
            }
            rec["uniqueid"] = "UNI" + f"{rec['subject']:3d}"
            records.append(rec)
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# lab.sas equivalent
# ---------------------------------------------------------------------------

def process_labs(root: str) -> pd.DataFrame:
    """Read lab.xls and produce the source.labs dataset."""
    path = _data_path(root, "lab.xls")
    df = pd.read_excel(path, header=None, sheet_name="Sheet1")
    cols = ["subject", "month", "labcat", "labtest", "colunits",
            "nresult", "lownorm", "highnorm", "labdate"]
    df.columns = cols[:len(df.columns)]
    df["lownorm"] = df["lownorm"].fillna(0)
    df["uniqueid"] = "UNI" + df["subject"].apply(lambda x: f"{int(x):3d}")
    return df


# ---------------------------------------------------------------------------
# Run all preprocessing
# ---------------------------------------------------------------------------

def run_all(root: str) -> dict[str, pd.DataFrame]:
    """Run all preprocessing steps and return source datasets."""
    return {
        "demographic": process_demographics(root),
        "adverse": process_adverse_events(root),
        "dosing": process_dosing(root),
        "pain": process_pain(root),
        "labs": process_labs(root),
    }
