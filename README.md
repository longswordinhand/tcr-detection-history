# Pre-vaccine detection history in post-vaccine TCR tracking

Analysis code and derived summary tables for:

> A single baseline and a fold-change activation gate discard pre-vaccine
> detection history in post-vaccine T-cell receptor tracking.
> Yanhui Guo, University of Illinois Springfield.

This is a secondary analysis of publicly released data. **No source data are
redistributed here** — no per-clonotype tables, no TCR sequences, no patient
records. `results/` contains only aggregate derived tables (per-patient
scores, AUROC decompositions, calibration bins, downsampling and
sampling-null replicates, depth audits, model coefficients). Patient labels
(P101, P103, ...; GT-20 patients 2/8/9) are the source publications' own
published identifiers.

## Source data (download from the original repositories)

1. **Melanoma (main analysis).** Blass, Keskin et al., *Cell* 2025
   (doi:10.1016/j.cell.2025.06.019). Supporting data: Zenodo record 15650948,
   doi:10.5281/zenodo.15650948 — only `Blass & Keskin Data S3.xlsb`
   (bulk TCR-beta clonotypes) is used. Controlled-access dbGaP raw sequencing
   (phs003919) was **not** used.
2. **GT-20 glioblastoma (supplementary descriptive check only).**
   Garfinkle et al., *Nature Cancer* 2026 (doi:10.1038/s43018-026-01163-w).
   Processed TCR sequencing: NCBI GEO accession **GSE327062**
   (per-sample `*.tsv.gz` files; expected file names are listed in
   `results/gt20_sample_inventory.csv`).

## Layout expected by the scripts

Set `IMMUNE2TUMOR_DATA_ROOT` (default `data_root`) to a directory containing:

```
$IMMUNE2TUMOR_DATA_ROOT/
  data/raw/melanoma2025/Blass & Keskin Data S3.xlsb
  data/raw/gt20_gbm2026/processed/*.tsv.gz
  data/derived/melanoma_s3_patients/   # created by the extractor
```

## Reproduction order

```bash
pip install -r requirements.txt
export IMMUNE2TUMOR_DATA_ROOT=data_root
python code/extract_melanoma_s3.py
python code/depth_audit.py results_reproduced
python code/depth_audit_xlsb.py results_reproduced
python code/experiments_melanoma.py results_reproduced
python code/experiments_spec_addendum.py results_reproduced
python code/experiments_gt20.py results_reproduced
python code/make_robustness_table.py   # reads/writes results/
python code/make_figures.py            # reads results/, writes figures/
```

Verification checkpoints: per-sample UMI sums and detected counts in
`results/depth_audit_comparison.csv` must match exactly (differences 0);
headline leave-one-patient-out AUROC 0.6831 (post-vaccine abundance) to
0.7475 (detection history), 8/8 patients, in
`results/scores_activated_by_patient.csv` and
`results/uncertainty_patient_level.csv`.

Note: `extract_melanoma_s3.py` was written from the audited Data S3 sheet
structure for this repository; the original analysis used an equivalent
project extraction. It was run against the source XLSB on 2026-12-11 and
passed the depth-audit checkpoint exactly (36/36 samples, UMI sums and
detected counts differing by 0).

## Environment

Python 3.12.10, pandas 2.3.3, NumPy 2.4.6, scikit-learn 1.9.0, SciPy 1.17.1
(see `results/environment.json`); seed 20261211. Figure generation also uses
matplotlib; XLSB reading uses pyxlsb.

## License

Code: MIT (`LICENSE`). Derived aggregate tables in `results/`: CC BY 4.0
(`LICENSE-DATA.md`). Source data remain under their providers' terms and are
not included.

## Ethics

Reviewed by the University of Illinois Springfield Institutional Review Board
and determined to be non-human subjects research (IRB #27-06). No new
recruitment, intervention, or re-identification attempt.
