"""Depth-definition audit: derived melanoma S3 tables vs implied frequency denominators,
plus original Data S3 XLSB sheet/header inventory (read-only). 2026-12-11.
Warning audited: productive_frequency sums reported 122-158 rather than 100.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("IMMUNE2TUMOR_DATA_ROOT", "data_root"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("method_version_experiments/output")
OUT.mkdir(parents=True, exist_ok=True)

rows = []
for fp in sorted((ROOT / "data/derived/melanoma_s3_patients").glob("P*.csv")):
    d = pd.read_csv(fp, low_memory=False)
    for tp, x in d.groupby("timepoint_raw", sort=False):
        pos = x[x.productive_count > 0]
        implied = (pos.productive_count / pos.productive_frequency * 100).replace(
            [np.inf, -np.inf], np.nan)
        rows.append(dict(
            pid=str(x.patient_id.iloc[0]), timepoint=str(tp), rows=len(x),
            unique_clonotypes=int(x.clonotype_id_native.nunique()),
            duplicate_rows=int(len(x) - x.clonotype_id_native.nunique()),
            n_detected=len(pos), count_sum=float(x.productive_count.sum()),
            frequency_sum=float(x.productive_frequency.sum()),
            frequency_sum_detected=float(pos.productive_frequency.sum()),
            implied_denom_median=float(implied.median()),
            implied_denom_q025=float(implied.quantile(.025)),
            implied_denom_q975=float(implied.quantile(.975)),
            implied_denom_min=float(implied.min()), implied_denom_max=float(implied.max()),
            ratio_countsum_to_implied_median=float(x.productive_count.sum() / implied.median()),
            categories=";".join(f"{k}:{v}" for k, v in x.tcr_category.value_counts(dropna=False).items()),
            n_count_pos_freq0=int(((x.productive_count > 0) & (x.productive_frequency == 0)).sum()),
            n_count0_freq_pos=int(((x.productive_count == 0) & (x.productive_frequency > 0)).sum()),
            source_sheet=str(x.source_sheet.iloc[0])))
    print(fp.name, "done", flush=True)
A = pd.DataFrame(rows)
A.to_csv(OUT / "depth_audit_derived.csv", index=False)
pd.set_option("display.width", 250)
print(A.drop(columns=["categories"]).round(3).to_string(index=False))
print("\nCATEGORIES\n", A[["pid", "timepoint", "categories"]].to_string(index=False))

# Original XLSB: sheet names + first rows of one ex-vivo sheet (headers), if a reader exists
xlsb = ROOT / "data/raw/melanoma2025/Blass & Keskin Data S3.xlsb"
print("\nXLSB", xlsb, xlsb.stat().st_size)
try:
    from pyxlsb import open_workbook
    with open_workbook(str(xlsb)) as wb:
        print("SHEETS", wb.sheets)
        pd.DataFrame([dict(sheet=s) for s in wb.sheets]).to_csv(
            OUT / "depth_audit_xlsb_sheets.csv", index=False)
        for sname in wb.sheets:
            if "P103" in sname or sname == wb.sheets[0]:
                with wb.get_sheet(sname) as sh:
                    got = []
                    for i, row in enumerate(sh.rows()):
                        got.append([c.v for c in row])
                        if i >= 6: break
                print("\nSHEET", sname)
                for r in got: print(r)
except Exception as ex:
    print("XLSB READER UNAVAILABLE/FAILED:", type(ex).__name__, ex)
print("DONE")
