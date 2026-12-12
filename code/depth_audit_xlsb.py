"""Full original Data S3 XLSB depth audit (ex-vivo sheets, streaming, read-only).
Per sample: rows, UMI sum, % sum (all / detected), missing-UMI rows and their % values,
unique clonotype ids. Compares against depth_audit_derived.csv.
"""
import os, sys
from pathlib import Path
from collections import Counter
import pandas as pd
from pyxlsb import open_workbook

ROOT = Path(os.environ.get("IMMUNE2TUMOR_DATA_ROOT", "data_root"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("method_version_experiments/output")
xlsb = ROOT / "data/raw/melanoma2025/Blass & Keskin Data S3.xlsb"
rows = []
with open_workbook(str(xlsb)) as wb:
    for sname in wb.sheets:
        if "ex vivo" not in sname: continue
        with wb.get_sheet(sname) as sh:
            it = sh.rows()
            hdr1 = [c.v for c in next(it)]; hdr2 = [c.v for c in next(it)]
            samples = []   # (label, umi_col, pct_col)
            for i, v in enumerate(hdr1):
                if v and i + 1 < len(hdr2) and str(hdr2[i]).startswith("UMI"):
                    samples.append((str(v), i, i + 1))
            print(sname, hdr1, hdr2, samples, flush=True)
            agg = {s[0]: dict(n=0, umi=0.0, pct_all=0.0, pct_det=0.0, det=0, missing=0,
                              missing_pct=Counter(), zero=0) for s in samples}
            ids = set(); nrows = 0; dup = 0
            for row in it:
                vals = [c.v for c in row]
                if not vals or vals[0] is None: continue
                nrows += 1
                if vals[0] in ids: dup += 1
                ids.add(vals[0])
                for lab, ci, pi in samples:
                    a = agg[lab]; a["n"] += 1
                    u = vals[ci] if ci < len(vals) else None
                    p = vals[pi] if pi < len(vals) else None
                    if p is not None: a["pct_all"] += float(p)
                    if u is None or isinstance(u, str):
                        a["missing"] += 1; a["missing_pct"][p] += 1
                    elif float(u) == 0:
                        a["zero"] += 1; a["missing_pct"][p] += 1
                    else:
                        a["det"] += 1; a["umi"] += float(u)
                        if p is not None: a["pct_det"] += float(p)
            pid = sname.split(". ")[1].split(" ")[0]
            for lab, a in agg.items():
                rows.append(dict(pid=pid, sheet=sname, timepoint=lab, sheet_rows=nrows,
                                 unique_ids=len(ids), duplicate_id_rows=dup,
                                 n_detected=a["det"], umi_sum=a["umi"],
                                 pct_sum_all=a["pct_all"], pct_sum_detected=a["pct_det"],
                                 n_missing_umi=a["missing"], n_zero_umi=a["zero"],
                                 missing_pct_values=";".join(f"{k}:{v}" for k, v in
                                                             a["missing_pct"].most_common(5))))
            print(sname, "rows", nrows, "unique", len(ids), "dup", dup, flush=True)
A = pd.DataFrame(rows); A.to_csv(OUT / "depth_audit_xlsb.csv", index=False)
print(A.round(4).to_string(index=False))
D = pd.read_csv(OUT / "depth_audit_derived.csv")
M = A.merge(D, on=["pid", "timepoint"], suffixes=("_xlsb", "_derived"))
M["umi_minus_derived_countsum"] = M.umi_sum - M.count_sum
M["detected_diff"] = M.n_detected_xlsb - M.n_detected_derived
M.to_csv(OUT / "depth_audit_comparison.csv", index=False)
print("\nCOMPARISON diffs\n", M[["pid", "timepoint", "umi_sum", "count_sum",
      "umi_minus_derived_countsum", "detected_diff", "pct_sum_all", "pct_sum_detected",
      "n_missing_umi", "missing_pct_values"]].round(4).to_string(index=False))
print("DONE")
