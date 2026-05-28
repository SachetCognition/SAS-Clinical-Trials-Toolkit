"""ADaM dataset creation module.

Mirrors: adam_adsl.sas, adam_adae.sas, adam_adef.sas, adam_adtte.sas
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import cfb, dtc2dt, iso_date


# ---------------------------------------------------------------------------
# Format maps (from setup.sas)
# ---------------------------------------------------------------------------

_TRT01PN = {"Analgezia HCL 30 mg": 1, "Placebo": 0}
_AGEGR1N = lambda age: 1 if (pd.notna(age) and age < 55) else (2 if pd.notna(age) else None)
_AGEGR1 = {1: "<55 YEARS", 2: ">=55 YEARS"}
_AERELN = {"NOT RELATED": 0, "POSSIBLY RELATED": 1, "PROBABLY RELATED": 2}
_AESEVN = {"MILD": 1, "MODERATE": 2, "SEVERE": 3}
_RELGR1N = {0: "NOT RELATED", 1: "RELATED"}
_EVNTDESC = {
    0: "PAIN RELIEF",
    1: "PAIN WORSENING PRIOR TO RELIEF",
    2: "PAIN ADVERSE EVENT PRIOR TO RELIEF",
    3: "COMPLETED STUDY PRIOR TO RELIEF",
}


def _popfl(val) -> str:
    """Equivalent of SAS popfl format: 0-high='Y', other='N'."""
    if pd.notna(val):
        return "Y"
    return "N"


def _0n1y(val) -> str:
    """Equivalent of SAS _0n1y format: 0='N', 1='Y'."""
    if val == 0:
        return "N"
    if val == 1:
        return "Y"
    return "N"


# ---------------------------------------------------------------------------
# adam_adsl.sas equivalent
# ---------------------------------------------------------------------------

def create_adsl(
    dm: pd.DataFrame,
    suppdm: pd.DataFrame,
    xp: pd.DataFrame,
    adam_metadata: str,
) -> pd.DataFrame:
    """Create ADaM ADSL dataset."""
    adsl = dm.copy()

    # merge supplemental qualifiers from SUPPDM
    if not suppdm.empty:
        randdtc = suppdm[suppdm["qnam"] == "RANDDTC"][["usubjid", "qval"]].copy()
        randdtc.columns = ["usubjid", "RANDDTC"]
        adsl = adsl.merge(randdtc, on="usubjid", how="left")

        raceoth = suppdm[suppdm["qnam"] == "RACEOTH"][["usubjid", "qval"]].copy()
        raceoth.columns = ["usubjid", "RACEOTH"]
        adsl = adsl.merge(raceoth, on="usubjid", how="left")
    else:
        adsl["RANDDTC"] = ""
        adsl["RACEOTH"] = ""

    # cfb on XP for responder flag
    xp_for_cfb = xp[["usubjid", "visitnum", "xpstresn", "xpdy"]].copy()
    responders = cfb(
        xp_for_cfb, aval_col="xpstresn", day_col="xpdy",
        keep_cols=["usubjid", "visitnum", "chg"],
    )
    resp_v2 = responders[responders["visitnum"] == 2][["usubjid", "chg"]].copy()
    resp_v2 = resp_v2.drop_duplicates(subset="usubjid")

    adsl = adsl.merge(resp_v2, on="usubjid", how="left")

    # dtc2dt conversions
    adsl["trtsdt"] = adsl["rfstdtc"].apply(lambda x: dtc2dt(x)[0] if isinstance(x, str) else None)
    adsl["brthdt"] = adsl["brthdtc"].apply(lambda x: dtc2dt(x)[0] if isinstance(x, str) else None)
    adsl["randdt"] = adsl["RANDDTC"].apply(lambda x: dtc2dt(x)[0] if isinstance(x, str) else None)
    adsl["trtedt"] = adsl["rfendtc"].apply(lambda x: dtc2dt(x)[0] if isinstance(x, str) else None)

    # flags
    adsl["ittfl"] = adsl["randdt"].apply(_popfl)
    adsl["saffl"] = adsl["trtsdt"].apply(_popfl)

    # treatment
    adsl["trt01p"] = adsl["arm"]
    adsl["trt01a"] = adsl["trt01p"]
    adsl["trt01pn"] = adsl["trt01p"].map(_TRT01PN)
    adsl["trt01an"] = adsl["trt01pn"]

    # age group
    adsl["agegr1n"] = adsl["age"].apply(_AGEGR1N)
    adsl["agegr1"] = adsl["agegr1n"].map(_AGEGR1).fillna("")

    # responder flag
    adsl["respfl"] = adsl["chg"].apply(
        lambda x: "Y" if pd.notna(x) and x <= -2 else "N"
    )

    keep_cols = [
        "studyid", "usubjid", "subjid", "siteid", "brthdtc", "age", "ageu",
        "sex", "race", "arm", "armcd", "country", "rfstdtc", "rfendtc",
        "trtsdt", "trtedt", "brthdt", "randdt", "ittfl", "saffl",
        "trt01p", "trt01a", "trt01pn", "trt01an", "agegr1n", "agegr1",
        "respfl",
    ]
    out = adsl[[c for c in keep_cols if c in adsl.columns]].copy()
    out = out.sort_values("usubjid")
    return out


# ---------------------------------------------------------------------------
# adam_adae.sas equivalent
# ---------------------------------------------------------------------------

def create_adae(
    ae: pd.DataFrame,
    adsl: pd.DataFrame,
    adam_metadata: str,
) -> pd.DataFrame:
    """Create ADaM ADAE dataset."""
    adsl_cols = [
        "usubjid", "siteid", "country", "age", "agegr1", "agegr1n",
        "sex", "race", "trtsdt", "trt01a", "trt01an", "saffl",
    ]
    adsl_sub = adsl[[c for c in adsl_cols if c in adsl.columns]].copy()

    adae = ae.merge(adsl_sub, on="usubjid", how="inner")

    # dtc2dt for AE dates
    for row_idx in adae.index:
        trtsdt = adae.loc[row_idx, "trtsdt"] if "trtsdt" in adae.columns else None
        aestdtc = adae.loc[row_idx, "aestdtc"] if "aestdtc" in adae.columns else ""
        aeendtc = adae.loc[row_idx, "aeendtc"] if "aeendtc" in adae.columns else ""

        ast_dt, ast_dy = dtc2dt(str(aestdtc), trtsdt)
        aen_dt, aen_dy = dtc2dt(str(aeendtc), trtsdt)
        adae.loc[row_idx, "astdt"] = ast_dt
        adae.loc[row_idx, "astdy"] = ast_dy
        adae.loc[row_idx, "aendt"] = aen_dt
        adae.loc[row_idx, "aendy"] = aen_dy

    # CQ01NAM - pain event flag
    adae["cq01nam"] = adae["aedecod"].apply(
        lambda x: "PAIN EVENT" if (pd.notna(x) and ("PAIN" in str(x).upper() or str(x).upper() == "HEADACHE")) else ""
    )

    # severity and relatedness numeric
    adae["aereln"] = adae["aerel"].str.upper().map(_AERELN)
    adae["aesevn"] = adae["aesev"].str.upper().map(_AESEVN)
    adae["relgr1n"] = adae["aereln"]
    adae["relgr1"] = adae["relgr1n"].map(_RELGR1N).fillna("")

    # treatment emergent flag
    adae["trtemfl"] = adae.apply(
        lambda r: "Y" if pd.notna(r.get("astdt")) and pd.notna(r.get("trtsdt")) and r["astdt"] >= r["trtsdt"] else "",
        axis=1,
    )

    # rename
    adae = adae.rename(columns={"trt01a": "trta", "trt01an": "trtan"})

    keep_cols = [
        "studyid", "usubjid", "siteid", "country", "age", "agegr1",
        "agegr1n", "sex", "race", "trta", "trtan", "saffl",
        "aeseq", "aeterm", "aedecod", "aebodsys", "aesev", "aesevn",
        "aeser", "aeacn", "aerel", "aereln", "relgr1", "relgr1n",
        "aestdtc", "aeendtc", "astdt", "astdy", "aendt", "aendy",
        "trtemfl", "cq01nam",
    ]
    out = adae[[c for c in keep_cols if c in adae.columns]].copy()
    out = out.sort_values(["usubjid", "aeseq"])
    return out


# ---------------------------------------------------------------------------
# adam_adef.sas equivalent
# ---------------------------------------------------------------------------

def create_adef(
    xp: pd.DataFrame,
    adsl: pd.DataFrame,
    adam_metadata: str,
) -> pd.DataFrame:
    """Create ADaM ADEF (efficacy BDS) dataset."""
    xp_data = xp[["usubjid", "visitnum", "xpstresn", "xpdy", "xptest",
                   "xptestcd", "visit", "xporres", "xpdtc", "xpseq"]].copy()
    adef = cfb(xp_data, aval_col="xpstresn", day_col="xpdy")

    adsl_cols = [
        "usubjid", "siteid", "country", "age", "agegr1", "agegr1n",
        "sex", "race", "randdt", "trt01p", "trt01pn", "ittfl",
    ]
    adsl_sub = adsl[[c for c in adsl_cols if c in adsl.columns]].copy()

    adef = adef.merge(adsl_sub, on="usubjid", how="inner")

    # dtc2dt for xpdtc
    for idx in adef.index:
        randdt = adef.loc[idx, "randdt"] if "randdt" in adef.columns else None
        xpdtc = adef.loc[idx, "xpdtc"] if "xpdtc" in adef.columns else ""
        adt, ady = dtc2dt(str(xpdtc), randdt)
        adef.loc[idx, "adt"] = adt
        adef.loc[idx, "ady"] = ady

    avisitn_map = {1: 3, 2: 6}
    adef["avisitn"] = adef["visitnum"].map(avisitn_map)

    adef["crit1"] = "Pain improvement from baseline of at least 2 points"
    adef["respfl"] = adef["chg"].apply(
        lambda x: "Y" if pd.notna(x) and x <= -2 else "N"
    )
    adef["crit1fl"] = adef["respfl"].apply(lambda x: "Y" if x == "Y" else "N")

    # rename
    adef = adef.rename(columns={
        "trt01p": "trtp", "trt01pn": "trtpn",
        "xptest": "param", "xptestcd": "paramcd",
        "visit": "avisit", "xporres": "avalc",
    })

    keep_cols = [
        "studyid", "usubjid", "siteid", "country", "age", "agegr1",
        "agegr1n", "sex", "race", "trtp", "trtpn", "ittfl", "randdt",
        "paramcd", "param", "avisit", "avisitn", "aval", "avalc",
        "base", "chg", "pchg", "ablfl", "adt", "ady",
        "crit1", "crit1fl", "respfl", "xpseq",
    ]
    out = adef[[c for c in keep_cols if c in adef.columns]].copy()
    out = out.sort_values(["usubjid", "paramcd", "avisitn"])
    return out


# ---------------------------------------------------------------------------
# adam_adtte.sas equivalent
# ---------------------------------------------------------------------------

def create_adtte(
    adsl: pd.DataFrame,
    adae: pd.DataFrame,
    adef: pd.DataFrame,
    ex: pd.DataFrame,
    adam_metadata: str,
) -> pd.DataFrame:
    """Create ADaM ADTTE (time-to-event) dataset."""
    # ADSL base
    adsl_cols = [
        "studyid", "usubjid", "siteid", "country", "age", "agegr1",
        "agegr1n", "sex", "race", "randdt", "trt01p", "trt01pn",
        "ittfl", "trtedt",
    ]
    adtte = adsl[[c for c in adsl_cols if c in adsl.columns]].copy()
    adtte = adtte.sort_values("usubjid")

    # ADEF: first pain change record
    adef_sub = adef[
        (adef["paramcd"] == "XPPAIN") & (adef["avisit"].notna()) &
        (adef["chg"].notna()) & (adef["chg"] != 0)
    ][["usubjid", "chg", "adt", "xpseq"]].copy()
    if "visitnum" in adef.columns:
        adef_sub2 = adef[
            (adef["paramcd"] == "XPPAIN") & (adef["visitnum"] > 0) &
            (adef["chg"].notna()) & (adef["chg"] != 0)
        ][["usubjid", "chg", "adt", "xpseq"]].copy()
        if not adef_sub2.empty:
            adef_sub = adef_sub2
    adef_sub = adef_sub.sort_values(["usubjid", "adt"])
    adef_first = adef_sub.groupby("usubjid").first().reset_index()

    # ADAE: first pain event
    adae_sub = adae[
        (adae["cq01nam"].str.strip() != "") & (adae["trtemfl"] == "Y")
    ][["usubjid", "astdt", "aeseq"]].copy()
    if "cq01nam" in adae.columns:
        adae_sub = adae[
            (adae["cq01nam"].str.strip() != "") & (adae["trtemfl"] == "Y")
        ][["usubjid", "astdt", "aeseq"]].copy()
    adae_sub = adae_sub.sort_values(["usubjid", "astdt"])
    adae_first = adae_sub.groupby("usubjid").first().reset_index()

    # EX: last sequence number
    ex_sub = ex[["usubjid", "exseq"]].copy()
    ex_sub = ex_sub.sort_values(["usubjid", "exseq"])
    ex_last = ex_sub.groupby("usubjid").last().reset_index()

    # merge
    adtte = adtte.merge(adef_first, on="usubjid", how="left", suffixes=("", "_adef"))
    adtte = adtte.merge(adae_first, on="usubjid", how="left", suffixes=("", "_adae"))
    adtte = adtte.merge(ex_last, on="usubjid", how="left", suffixes=("", "_ex"))

    adtte["param"] = "TIME TO FIRST PAIN RELIEF"
    adtte["paramcd"] = "TTPNRELF"
    adtte = adtte.rename(columns={"randdt": "startdt", "trt01p": "trtp", "trt01pn": "trtpn"})

    # determine event vs censoring
    results = []
    for _, row in adtte.iterrows():
        chg = row.get("chg")
        adt_adef = row.get("adt")
        astdt = row.get("astdt")
        has_adae = pd.notna(astdt)
        trtedt = row.get("trtedt")
        xpseq = row.get("xpseq")
        aeseq_val = row.get("aeseq")

        if pd.notna(chg) and chg < 0 and (not has_adae or (pd.notna(adt_adef) and (pd.isna(astdt) or adt_adef < astdt))):
            cnsr = 0
            adt = adt_adef
            srcdom = "ADEF"
            srcvar = "XPDY"
            srcseq = xpseq
        elif pd.notna(chg) and chg > 0 and (not has_adae or (pd.notna(adt_adef) and (pd.isna(astdt) or adt_adef < astdt))):
            cnsr = 1
            adt = adt_adef
            srcdom = "XP"
            srcvar = "XPDY"
            srcseq = xpseq
        elif has_adae and pd.notna(adt_adef) and astdt < adt_adef:
            cnsr = 2
            adt = astdt
            srcdom = "ADAE"
            srcvar = "ASTDY"
            srcseq = aeseq_val
        else:
            cnsr = 3
            adt = trtedt
            srcdom = "ADSL"
            srcvar = "TRTEDT"
            srcseq = None

        evntdesc = _EVNTDESC.get(cnsr, "")
        startdt = row.get("startdt")
        aval = None
        if pd.notna(adt) and pd.notna(startdt):
            aval = (adt - startdt).days + 1 if hasattr(adt, "day") and hasattr(startdt, "day") else None

        results.append({
            "cnsr": cnsr,
            "adt": adt,
            "evntdesc": evntdesc,
            "srcdom": srcdom,
            "srcvar": srcvar,
            "srcseq": srcseq,
            "aval": aval,
        })

    result_df = pd.DataFrame(results, index=adtte.index)
    for col in result_df.columns:
        adtte[col] = result_df[col]

    keep_cols = [
        "studyid", "usubjid", "siteid", "country", "age", "agegr1",
        "agegr1n", "sex", "race", "trtp", "trtpn", "ittfl",
        "param", "paramcd", "startdt", "adt", "aval", "cnsr",
        "evntdesc", "srcdom", "srcvar", "srcseq", "trtedt",
    ]
    out = adtte[[c for c in keep_cols if c in adtte.columns]].copy()
    out = out.sort_values("usubjid")
    return out


# ---------------------------------------------------------------------------
# Run all ADaM
# ---------------------------------------------------------------------------

def run_all(
    sdtm: dict[str, pd.DataFrame],
    adam_metadata: str,
) -> dict[str, pd.DataFrame]:
    """Create all ADaM datasets from SDTM data."""
    adsl = create_adsl(sdtm["dm"], sdtm["suppdm"], sdtm["xp"], adam_metadata)
    adae = create_adae(sdtm["ae"], adsl, adam_metadata)
    adef = create_adef(sdtm["xp"], adsl, adam_metadata)
    adtte = create_adtte(adsl, adae, adef, sdtm["ex"], adam_metadata)

    return {
        "adsl": adsl,
        "adae": adae,
        "adef": adef,
        "adtte": adtte,
    }
