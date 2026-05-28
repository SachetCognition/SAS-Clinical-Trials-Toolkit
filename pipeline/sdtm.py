"""SDTM domain creation module.

Mirrors: sdtm_dm.sas, sdtm_ae.sas, sdtm_ex.sas, sdtm_lb.sas, sdtm_xp.sas
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import (
    calc_age,
    get_keepstring,
    iso_date,
    make_sdtm_dy,
    read_metadata_sort_order,
)

STUDYID = "XYZ123"


# ---------------------------------------------------------------------------
# sdtm_dm.sas equivalent
# ---------------------------------------------------------------------------

def create_dm(
    demographic: pd.DataFrame,
    dosing: pd.DataFrame,
    sdtm_metadata: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create SDTM DM and SUPPDM datasets."""
    # get first and last dose dates per subject
    dos = dosing[["subject", "startdt", "enddt"]].copy()
    # convert to pandas Timestamps for proper min/max aggregation
    dos["startdt"] = pd.to_datetime(dos["startdt"], errors="coerce")
    dos["enddt"] = pd.to_datetime(dos["enddt"], errors="coerce")
    dos = dos.sort_values(["subject", "startdt"])

    # compute first and last dose per subject across both date columns
    def _agg_doses(g):
        all_dates = pd.concat([g["startdt"].dropna(), g["enddt"].dropna()])
        return pd.Series({
            "firstdose": all_dates.min() if len(all_dates) > 0 else pd.NaT,
            "lastdose": all_dates.max() if len(all_dates) > 0 else pd.NaT,
        })

    dose_agg = dos.groupby("subject").apply(_agg_doses).reset_index()
    # convert back to python date objects
    dose_agg["firstdose"] = dose_agg["firstdose"].apply(
        lambda x: x.date() if pd.notna(x) else None
    )
    dose_agg["lastdose"] = dose_agg["lastdose"].apply(
        lambda x: x.date() if pd.notna(x) else None
    )

    demog = demographic.sort_values("subject").copy()
    merged = demog.merge(dose_agg, on="subject", how="left")

    dm = pd.DataFrame(index=merged.index)
    dm["studyid"] = STUDYID
    dm["domain"] = "DM"
    dm["usubjid"] = merged["uniqueid"].str.strip().values
    dm["subjid"] = merged["subject"].apply(lambda x: f"{x:3d}").values
    dm["rfstdtc"] = merged["firstdose"].apply(iso_date).values
    dm["rfendtc"] = merged["lastdose"].apply(iso_date).values
    dm["siteid"] = dm["subjid"].str[0] + "00"
    dm["brthdtc"] = merged["dob"].apply(iso_date).values
    dm["age"] = merged.apply(
        lambda r: calc_age(r["dob"], r["firstdose"]), axis=1
    ).values
    dm["ageu"] = dm["age"].apply(lambda x: "YEARS" if pd.notna(x) else "")
    dm["country"] = "USA"
    dm["sex"] = merged["gender"].values
    dm["race"] = merged["race"].values
    dm["arm"] = merged["trt1"].values
    dm["armcd"] = merged["trt"].apply(lambda x: f"{x:3d}" if pd.notna(x) else "").values

    # carry forward for SUPPDM derivation
    dm["orace"] = merged["orace"].values
    dm["randdt"] = merged["randdt"].values
    dm["subject"] = merged["subject"].values

    # SUPPDM: other race + randomization date
    supp_rows = []
    for _, row in dm.iterrows():
        if str(row.get("orace", "")).strip():
            supp_rows.append({
                "studyid": STUDYID,
                "rdomain": "DM",
                "usubjid": row["usubjid"],
                "qnam": "RACEOTH",
                "qlabel": "Race, Other",
                "qval": str(row["orace"]).strip(),
                "qorig": "CRF",
                "idvar": "",
                "idvarval": "",
            })
        if pd.notna(row.get("randdt")):
            supp_rows.append({
                "studyid": STUDYID,
                "rdomain": "DM",
                "usubjid": row["usubjid"],
                "qnam": "RANDDTC",
                "qlabel": "Randomization Date",
                "qval": iso_date(row["randdt"]),
                "qorig": "CRF",
                "idvar": "",
                "idvarval": "",
            })
    suppdm = pd.DataFrame(supp_rows)

    # keep only SDTM standard columns
    dm_keep = [
        "studyid", "domain", "usubjid", "subjid", "rfstdtc", "rfendtc",
        "siteid", "brthdtc", "age", "ageu", "sex", "race", "arm", "armcd",
        "country",
    ]
    try:
        meta_keep = get_keepstring(sdtm_metadata, "DM")
        dm_keep = [c for c in meta_keep if c.lower() in [x.lower() for x in dm.columns]]
        if not dm_keep:
            raise ValueError("empty keepstring")
    except Exception:
        pass

    dm_cols_lower = {c.lower(): c for c in dm.columns}
    dm_keep_actual = [dm_cols_lower.get(k.lower(), k) for k in dm_keep if k.lower() in dm_cols_lower]
    dm_out = dm[dm_keep_actual].copy()

    # sort
    try:
        sort_keys = read_metadata_sort_order(sdtm_metadata, "DM")
        sort_lower = {c.lower(): c for c in dm_out.columns}
        sort_actual = [sort_lower[k.lower()] for k in sort_keys if k.lower() in sort_lower]
        if sort_actual:
            dm_out = dm_out.sort_values(sort_actual)
    except Exception:
        dm_out = dm_out.sort_values("usubjid")

    return dm_out, suppdm


# ---------------------------------------------------------------------------
# sdtm_ae.sas equivalent
# ---------------------------------------------------------------------------

def create_ae(
    adverse: pd.DataFrame,
    dm: pd.DataFrame,
    sdtm_metadata: str,
) -> pd.DataFrame:
    """Create SDTM AE dataset."""
    ae = adverse.copy()
    ae["studyid"] = STUDYID
    ae["domain"] = "AE"
    ae["usubjid"] = ae["uniqueid"].str.strip()

    ae = ae.sort_values("usubjid")

    # merge rfstdtc from DM
    dm_ref = dm[["usubjid", "rfstdtc"]].copy()
    ae = ae.merge(dm_ref, on="usubjid", how="left")

    # study days
    ae["aestdy"] = ae.apply(
        lambda r: make_sdtm_dy(r.get("rfstdtc", ""), r.get("aestdtc", "")), axis=1
    )
    ae["aeendy"] = ae.apply(
        lambda r: make_sdtm_dy(r.get("rfstdtc", ""), r.get("aeendtc", "")), axis=1
    )

    # sequence number
    ae = ae.sort_values(["studyid", "usubjid", "aedecod", "aestdtc", "aeendtc"])
    ae["aeseq"] = ae.groupby("usubjid").cumcount() + 1

    keep_cols = [
        "studyid", "domain", "usubjid", "aeseq", "aeterm", "aedecod",
        "aebodsys", "aesev", "aeser", "aeacn", "aerel", "aestdtc",
        "aeendtc", "aestdy", "aeendy",
    ]
    out = ae[[c for c in keep_cols if c in ae.columns]].copy()

    try:
        sort_keys = read_metadata_sort_order(sdtm_metadata, "AE")
        sort_lower = {c.lower(): c for c in out.columns}
        sort_actual = [sort_lower[k.lower()] for k in sort_keys if k.lower() in sort_lower]
        if sort_actual:
            out = out.sort_values(sort_actual)
    except Exception:
        out = out.sort_values(["usubjid", "aeseq"])

    return out


# ---------------------------------------------------------------------------
# sdtm_ex.sas equivalent
# ---------------------------------------------------------------------------

def create_ex(
    dosing: pd.DataFrame,
    dm: pd.DataFrame,
    sdtm_metadata: str,
) -> pd.DataFrame:
    """Create SDTM EX dataset."""
    ex = dosing.copy()
    ex["studyid"] = STUDYID
    ex["domain"] = "EX"
    ex["usubjid"] = ex["uniqueid"].str.strip()
    ex["exdose"] = ex.get("dailydose", 0)
    ex["exdostot"] = ex["exdose"]
    ex["exdosu"] = "mg"
    ex["exdosfrm"] = "TABLET, COATED"
    ex["exstdtc"] = ex["startdt"].apply(iso_date)
    ex["exendtc"] = ex["enddt"].apply(iso_date)

    ex = ex.sort_values("usubjid")

    dm_ref = dm[["usubjid", "rfstdtc", "arm"]].copy()
    ex = ex.merge(dm_ref, on="usubjid", how="left")

    ex["exstdy"] = ex.apply(
        lambda r: make_sdtm_dy(r.get("rfstdtc", ""), r.get("exstdtc", "")), axis=1
    )
    ex["exendy"] = ex.apply(
        lambda r: make_sdtm_dy(r.get("rfstdtc", ""), r.get("exendtc", "")), axis=1
    )
    ex["extrt"] = ex["arm"]

    ex = ex.sort_values(["studyid", "usubjid", "extrt", "exstdtc"])
    ex["exseq"] = ex.groupby("usubjid").cumcount() + 1

    keep_cols = [
        "studyid", "domain", "usubjid", "exseq", "extrt", "exdose",
        "exdosu", "exdosfrm", "exdostot", "exstdtc", "exendtc",
        "exstdy", "exendy",
    ]
    out = ex[[c for c in keep_cols if c in ex.columns]].copy()

    try:
        sort_keys = read_metadata_sort_order(sdtm_metadata, "EX")
        sort_lower = {c.lower(): c for c in out.columns}
        sort_actual = [sort_lower[k.lower()] for k in sort_keys if k.lower() in sort_lower]
        if sort_actual:
            out = out.sort_values(sort_actual)
    except Exception:
        out = out.sort_values(["usubjid", "exseq"])

    return out


# ---------------------------------------------------------------------------
# sdtm_lb.sas equivalent
# ---------------------------------------------------------------------------

def create_lb(
    labs: pd.DataFrame,
    dm: pd.DataFrame,
    sdtm_metadata: str,
) -> pd.DataFrame:
    """Create SDTM LB dataset."""
    visit_map = {0: "baseline", 1: "3 months", 2: "6 months"}

    lb = labs.copy()
    lb["studyid"] = STUDYID
    lb["domain"] = "LB"
    lb["usubjid"] = lb["uniqueid"].str.strip()
    lb["lborres"] = lb["nresult"].apply(lambda x: str(x).strip() if pd.notna(x) else "")
    lb["lborresu"] = lb["colunits"].astype(str).str.strip()
    lb["lbornrlo"] = lb["lownorm"].apply(lambda x: str(x).strip() if pd.notna(x) else "")
    lb["lbornrhi"] = lb["highnorm"].apply(lambda x: str(x).strip() if pd.notna(x) else "")
    lb["lbcat"] = lb["labcat"]
    lb["lbtest"] = lb["labtest"]
    lb["lbtestcd"] = lb["labtest"]
    lb["lbstresc"] = lb["lborres"]
    lb["lbstresn"] = lb["nresult"]
    lb["lbstresu"] = lb["lborresu"]
    lb["lbstnrlo"] = lb["lownorm"]
    lb["lbstnrhi"] = lb["highnorm"]

    # normal range indicator
    def _nrind(row):
        lo, hi, val = row["lbstnrlo"], row["lbstnrhi"], row["lbstresn"]
        if pd.notna(lo) and pd.notna(val) and round(val, 7) < round(lo, 7):
            return "LOW"
        if pd.notna(hi) and pd.notna(val) and round(val, 7) > round(hi, 7):
            return "HIGH"
        if pd.notna(hi) and pd.notna(val):
            return "NORMAL"
        return ""

    lb["lbnrind"] = lb.apply(_nrind, axis=1)
    lb["visitnum"] = lb["month"]
    lb["visit"] = lb["month"].map(visit_map).fillna("")
    lb["lbblfl"] = lb["visit"].apply(lambda v: "Y" if v == "baseline" else "")
    lb["lbdtc"] = lb["labdate"].apply(iso_date)

    lb = lb.sort_values("usubjid")

    dm_ref = dm[["usubjid", "rfstdtc"]].copy()
    lb = lb.merge(dm_ref, on="usubjid", how="left")

    lb["lbdy"] = lb.apply(
        lambda r: make_sdtm_dy(r.get("rfstdtc", ""), r.get("lbdtc", "")), axis=1
    )

    lb = lb.sort_values(["studyid", "usubjid", "lbtestcd", "visitnum"])
    lb["lbseq"] = lb.groupby("usubjid").cumcount() + 1

    keep_cols = [
        "studyid", "domain", "usubjid", "lbseq", "lbtestcd", "lbtest",
        "lbcat", "lborres", "lborresu", "lbornrlo", "lbornrhi",
        "lbstresc", "lbstresn", "lbstresu", "lbstnrlo", "lbstnrhi",
        "lbnrind", "lbblfl", "visitnum", "visit", "lbdtc", "lbdy",
    ]
    out = lb[[c for c in keep_cols if c in lb.columns]].copy()

    try:
        sort_keys = read_metadata_sort_order(sdtm_metadata, "LB")
        sort_lower = {c.lower(): c for c in out.columns}
        sort_actual = [sort_lower[k.lower()] for k in sort_keys if k.lower() in sort_lower]
        if sort_actual:
            out = out.sort_values(sort_actual)
    except Exception:
        out = out.sort_values(["usubjid", "lbseq"])

    return out


# ---------------------------------------------------------------------------
# sdtm_xp.sas equivalent
# ---------------------------------------------------------------------------

def create_xp(
    pain: pd.DataFrame,
    dm: pd.DataFrame,
    sdtm_metadata: str,
) -> pd.DataFrame:
    """Create SDTM XP (pain score) dataset."""
    pain_map = {0: "None", 1: "Mild", 2: "Moderate", 3: "Severe"}
    visit_map = {0: "Baseline visit", 1: "Month 3 visit", 2: "Month 6 visit"}

    rows = []
    for _, rec in pain.iterrows():
        dates = [rec["randomizedt"], rec["month3dt"], rec["month6dt"]]
        scores = [rec["painbase"], rec["pain3mo"], rec["pain6mo"]]
        for i in range(3):
            if pd.notna(scores[i]):
                rows.append({
                    "studyid": STUDYID,
                    "domain": "XP",
                    "usubjid": str(rec["uniqueid"]).strip(),
                    "xptest": "Pain Score",
                    "xptestcd": "XPPAIN",
                    "visitnum": i,
                    "visit": visit_map[i],
                    "xporres": pain_map.get(int(scores[i]), str(int(scores[i]))),
                    "xpstresc": pain_map.get(int(scores[i]), str(int(scores[i]))),
                    "xpstresn": int(scores[i]),
                    "xpdtc": iso_date(dates[i]),
                })
    xp = pd.DataFrame(rows)
    xp = xp.sort_values("usubjid")

    dm_ref = dm[["usubjid", "rfstdtc"]].copy()
    xp = xp.merge(dm_ref, on="usubjid", how="left")

    xp["xpdy"] = xp.apply(
        lambda r: make_sdtm_dy(r.get("rfstdtc", ""), r.get("xpdtc", "")), axis=1
    )

    xp = xp.sort_values(["studyid", "usubjid", "xptestcd", "visitnum"])
    xp["xpseq"] = xp.groupby("usubjid").cumcount() + 1

    keep_cols = [
        "studyid", "domain", "usubjid", "xpseq", "xptestcd", "xptest",
        "xporres", "xpstresc", "xpstresn", "visitnum", "visit", "xpdtc", "xpdy",
    ]
    out = xp[[c for c in keep_cols if c in xp.columns]].copy()

    try:
        sort_keys = read_metadata_sort_order(sdtm_metadata, "XP")
        sort_lower = {c.lower(): c for c in out.columns}
        sort_actual = [sort_lower[k.lower()] for k in sort_keys if k.lower() in sort_lower]
        if sort_actual:
            out = out.sort_values(sort_actual)
    except Exception:
        out = out.sort_values(["usubjid", "xpseq"])

    return out


# ---------------------------------------------------------------------------
# Run all SDTM
# ---------------------------------------------------------------------------

def run_all(
    source: dict[str, pd.DataFrame],
    sdtm_metadata: str,
) -> dict[str, pd.DataFrame]:
    """Create all SDTM datasets from source data."""
    dm, suppdm = create_dm(source["demographic"], source["dosing"], sdtm_metadata)
    ae = create_ae(source["adverse"], dm, sdtm_metadata)
    ex = create_ex(source["dosing"], dm, sdtm_metadata)
    lb = create_lb(source["labs"], dm, sdtm_metadata)
    xp = create_xp(source["pain"], dm, sdtm_metadata)

    return {
        "dm": dm,
        "suppdm": suppdm,
        "ae": ae,
        "ex": ex,
        "lb": lb,
        "xp": xp,
    }
