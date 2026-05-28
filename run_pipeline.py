#!/usr/bin/env python3
"""Run the full clinical trials ETL pipeline.

Reads raw source data, generates SDTM domains, then ADaM analysis datasets.
Outputs are saved as CSV files to data/source, data/sdtm, and data/adam.

Usage:
    python run_pipeline.py [--root DIR]

Options:
    --root DIR    Root directory containing raw data files (default: repo root)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from pipeline import preprocessing, sdtm, adam


def main(root: str | None = None) -> int:
    if root is None:
        root = str(Path(__file__).resolve().parent)

    sdtm_metadata = os.path.join(root, "SDTM_METADATA.xlsx")
    adam_metadata = os.path.join(root, "ADAM_METADATA.xlsx")

    for f in [sdtm_metadata, adam_metadata]:
        if not os.path.exists(f):
            print(f"ERROR: metadata file not found: {f}", file=sys.stderr)
            return 1

    out_source = os.path.join(root, "data", "source")
    out_sdtm = os.path.join(root, "data", "sdtm")
    out_adam = os.path.join(root, "data", "adam")
    for d in [out_source, out_sdtm, out_adam]:
        os.makedirs(d, exist_ok=True)

    # ---- Phase 1: Preprocessing ----
    print("=" * 60)
    print("Phase 1: Preprocessing raw data")
    print("=" * 60)
    source = preprocessing.run_all(root)
    for name, df in source.items():
        path = os.path.join(out_source, f"{name}.csv")
        df.to_csv(path, index=False)
        print(f"  {name}: {len(df)} rows -> {path}")

    # ---- Phase 2: SDTM ----
    print()
    print("=" * 60)
    print("Phase 2: Creating SDTM domains")
    print("=" * 60)
    sdtm_datasets = sdtm.run_all(source, sdtm_metadata)
    for name, df in sdtm_datasets.items():
        path = os.path.join(out_sdtm, f"{name}.csv")
        df.to_csv(path, index=False)
        print(f"  {name}: {len(df)} rows -> {path}")

    # ---- Phase 3: ADaM ----
    print()
    print("=" * 60)
    print("Phase 3: Creating ADaM datasets")
    print("=" * 60)
    adam_datasets = adam.run_all(sdtm_datasets, adam_metadata)
    for name, df in adam_datasets.items():
        path = os.path.join(out_adam, f"{name}.csv")
        df.to_csv(path, index=False)
        print(f"  {name}: {len(df)} rows -> {path}")

    # ---- Summary ----
    print()
    print("=" * 60)
    print("Pipeline complete!")
    print("=" * 60)
    total = sum(len(df) for df in source.values()) + \
            sum(len(df) for df in sdtm_datasets.values()) + \
            sum(len(df) for df in adam_datasets.values())
    print(f"  Source datasets: {len(source)}")
    print(f"  SDTM domains:   {len(sdtm_datasets)}")
    print(f"  ADaM datasets:  {len(adam_datasets)}")
    print(f"  Total rows:     {total}")

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run clinical trials ETL pipeline")
    parser.add_argument("--root", default=None, help="Root directory with raw data")
    args = parser.parse_args()
    sys.exit(main(args.root))
