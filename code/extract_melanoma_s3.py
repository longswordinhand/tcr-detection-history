"""Extract per-patient long tables from Blass & Keskin Data S3 (.xlsb).

Source (download it yourself; not redistributed here):
Zenodo record 15650948, DOI 10.5281/zenodo.15650948, file
"Blass & Keskin Data S3.xlsb".

Usage:
  IMMUNE2TUMOR_DATA_ROOT=data_root python code/extract_melanoma_s3.py

Expected input:
  $IMMUNE2TUMOR_DATA_ROOT/data/raw/melanoma2025/Blass & Keskin Data S3.xlsb
Output (one CSV per ex-vivo sheet, long format):
  $IMMUNE2TUMOR_DATA_ROOT/data/derived/melanoma_s3_patients/P*.csv

Sheet layout (audited 2026-12-11): row 1 = sample labels
(Pre-treatment / Post-nivolumab / Post-vaccine / Week*), row 2 =
TCR-beta id, then ("UMI per clonotype", "%") pairs, last column
TCR-beta category. Undetected clonotypes have a missing UMI value and
a 0.0001 (%) filler in the source; both are preserved as-is here
(missing count stays missing). NOTE: this extractor was written from
the audited sheet structure for the public repository; run against the
source XLSB on 2026-12-11, its output matched
results/depth_audit_comparison.csv exactly (36/36 samples, per-sample
UMI sums and detected counts differing by 0).
"""
import os
from pathlib import Path
import pandas as pd
from pyxlsb import open_workbook

ROOT = Path(os.environ.get("IMMUNE2TUMOR_DATA_ROOT", "data_root"))
XLSB = ROOT / "data/raw/melanoma2025/Blass & Keskin Data S3.xlsb"
OUT = ROOT / "data/derived/melanoma_s3_patients"
OUT.mkdir(parents=True, exist_ok=True)

with open_workbook(str(XLSB)) as wb:
    for sname in wb.sheets:
        if "ex vivo" not in sname:
            continue
        pid = sname.split(". ")[1].split(" ")[0]
        with wb.get_sheet(sname) as sh:
            it = sh.rows()
            hdr1 = [c.v for c in next(it)]
            hdr2 = [c.v for c in next(it)]
            samples = [(str(v), i, i + 1) for i, v in enumerate(hdr1)
                       if v and i + 1 < len(hdr2) and str(hdr2[i]).startswith("UMI")]
            cat_col = len(hdr2) - 1
            rows = []
            for row in it:
                vals = [c.v for c in row]
                if not vals or vals[0] is None:
                    continue
                for lab, ci, pi in samples:
                    u = vals[ci] if ci < len(vals) else None
                    rows.append(dict(
                        patient_id=pid, timepoint_raw=lab,
                        clonotype_id_native=vals[0],
                        productive_count=(None if u is None or isinstance(u, str)
                                          else float(u)),
                        productive_frequency=(vals[pi] if pi < len(vals) else None),
                        tcr_category=(vals[cat_col] if cat_col < len(vals) else None),
                        source_sheet=sname))
        pd.DataFrame(rows).to_csv(OUT / f"{pid}.csv", index=False)
        print(pid, sname, len(rows), flush=True)
print("DONE", OUT)
