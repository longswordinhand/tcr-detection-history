"""GT-20 descriptive check for the Immune2Tumor method version, 2026-12-11.

Read-only local sources; writes CSVs to argv[1].
Question: can GT-20 check the dual pre-vaccine detection-history claim at all?
Sample inventory first, then the only checks the design supports:
  - single pre-vaccine blood sample (C1D1) detection vs post-vaccine tumor/biopsy
    tissue detection, risk set = post-vaccine-blood-detected clonotypes
    (descriptive per patient + exploratory leave-one-out logistic trained on the
     other TWO patients only; blood-vs-tumor order not established, see
     reanalysis/source_evidence_notes.md);
  - P9 only: a second post-vaccine blood sample (Pembro C2D1) exists, so one
    patient has a late peripheral endpoint (descriptive, n=1).
Key = V;J;CDR3aa, resolved V and J required (as clean reanalysis).
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("IMMUNE2TUMOR_DATA_ROOT", "data_root"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("method_version_experiments/output")
OUT.mkdir(parents=True, exist_ok=True)
BASE = ROOT / "data/raw/gt20_gbm2026/processed"

def save(df, name):
    df.to_csv(OUT / name, index=False); print(f"[saved] {name} rows={len(df)}", flush=True); return df

def auc(y, x):
    y = np.asarray(y).astype(int)
    return float(roc_auc_score(y, x)) if 0 < y.sum() < len(y) else float("nan")

def rd(fn):
    d = pd.read_csv(BASE / fn, sep="\t", compression="gzip", low_memory=False,
                    usecols=["aminoAcid", "frequencyCount (%)", "count (templates/reads)",
                             "vGeneName", "jGeneName"])
    raw = len(d)
    d = d[d.aminoAcid.notna() & d.vGeneName.notna() & d.jGeneName.notna()].copy()
    d["key"] = (d.vGeneName.astype(str) + ";" + d.jGeneName.astype(str) + ";"
                + d.aminoAcid.astype(str))
    agg = d.groupby("key", as_index=False).agg(
        freq=("frequencyCount (%)", "sum"), count=("count (templates/reads)", "sum"))
    return agg, raw

inv = []
for fp in sorted(BASE.glob("*.tsv.gz")):
    a, raw = rd(fp.name)
    inv.append(dict(file=fp.name, raw_rows=raw, n_unique_vj_cdr3=len(a),
                    total_count=float(a["count"].sum()), max_count=float(a["count"].max()),
                    n_count1=int((a["count"] == 1).sum())))
    print(inv[-1], flush=True)
save(pd.DataFrame(inv), "gt20_sample_inventory.csv")

PAIRS = {2: ("GSM9647450_Patient_2_C1D1_PBMC.tsv.gz", "GSM9647451_Patient_2_PD2_PBMC.tsv.gz",
             "GSM9647452_Patient_2_post_GNOS_PV01_tumor.tsv.gz", "C1D1", "PD2"),
         8: ("GSM9647457_Patient_8_C1D1_PBMC.tsv.gz", "GSM9647458_Patient_8_C5D1_PBMC.tsv.gz",
             "GSM9647459_Patient_8_post_GNOS_PV01_tumor.tsv.gz", "C1D1", "C5D1"),
         9: ("GSM9647462_Patient_9_C1D1_PBMC.tsv.gz", "GSM9647463_Patient_9_Pembro_C1D1_PBMC.tsv.gz",
             "GSM9647465_Patient_9_post_GNOS_PV01_tumor.tsv.gz", "C1D1", "Pembro_C1D1")}

frames = {}
for pid, (f0, f1, ft, l0, l1) in PAIRS.items():
    a, _ = rd(f0); b, _ = rd(f1); t, _ = rd(ft)
    m = (a.rename(columns=dict(freq="pre_freq", count="pre_count"))
         .merge(b.rename(columns=dict(freq="post_freq", count="post_count")),
                on="key", how="outer").fillna(0))
    m["pid"] = pid; m["y"] = m.key.isin(set(t.key)).astype(int)
    m["z"] = (m.pre_count > 0).astype(float); m["a"] = np.log1p(m.post_count)
    m["fc05"] = np.log2((m.post_count + .5) / (m.pre_count + .5))
    m["pre_sample"], m["post_sample"] = l0, l1
    frames[pid] = m

rows, strata = [], []
for pid, m in frames.items():
    for rname, g in [("post_blood_detected", m[m.post_count > 0]),
                     ("both_blood_detected", m[(m.post_count > 0) & (m.pre_count > 0)]),
                     ("activated_fc_gt1", m[(m.post_count > 0) & (m.fc05 > 1)])]:
        g = g.copy()
        rows.append(dict(pid=pid, riskset=rname, pre_sample=m.pre_sample.iloc[0],
                         post_sample=m.post_sample.iloc[0], n=len(g), events=int(g.y.sum()),
                         event_rate=float(g.y.mean()), frac_pre_detected=float(g.z.mean()),
                         frac_post1=float((g.post_count == 1).mean()),
                         tumor_rate_pre0=float(g[g.z == 0].y.mean()) if (g.z == 0).any() else np.nan,
                         tumor_rate_pre1=float(g[g.z == 1].y.mean()) if (g.z == 1).any() else np.nan,
                         n_pre0=int((g.z == 0).sum()), n_pre1=int((g.z == 1).sum()),
                         auc_post=auc(g.y, g.post_count), auc_fc05=auc(g.y, g.fc05),
                         auc_pre_count=auc(g.y, g.pre_count), auc_z_only=auc(g.y, g.z)))
        g["post_bin"] = np.select([g.post_count == 1, g.post_count == 2, g.post_count == 3,
                                   g.post_count <= 10],
                                  ["1", "2", "3", "4-10"], "11+")
        for (pb, z), x in g.groupby(["post_bin", "z"]):
            strata.append(dict(pid=pid, riskset=rname, post_bin=pb, pre_detected=int(z),
                               n=len(x), events=int(x.y.sum()), event_rate=float(x.y.mean())))
# exploratory leave-one-out (train = other 2 patients) on post-blood-detected risk set
allg = pd.concat([m[m.post_count > 0] for m in frames.values()], ignore_index=True)
for n in ["loo_a", "loo_a_z"]: allg[n] = np.nan
for pid in PAIRS:
    tr, te = allg[allg.pid != pid], allg[allg.pid == pid]
    for n, cols in [("loo_a", ["a"]), ("loo_a_z", ["a", "z"])]:
        mod = LogisticRegression(C=1.0, max_iter=300).fit(tr[cols], tr.y)
        allg.loc[te.index, n] = mod.predict_proba(te[cols])[:, 1]
        print("GT20 LOO", pid, n, "coef", mod.coef_[0], "intercept", mod.intercept_[0])
for pid, x in allg.groupby("pid"):
    rows.append(dict(pid=pid, riskset="post_blood_detected_LOO_train2", n=len(x),
                     events=int(x.y.sum()), auc_post=auc(x.y, x.loo_a),
                     auc_fc05=np.nan, auc_pre_count=np.nan, auc_z_only=auc(x.y, x.loo_a_z),
                     event_rate=float(x.y.mean()), frac_pre_detected=float(x.z.mean())))
    # column reuse documented: auc_post = LOO log-post model, auc_z_only = LOO log-post+z
save(pd.DataFrame(rows), "gt20_weak_check.csv")
save(pd.DataFrame(strata), "gt20_strata.csv")

# P9 single-patient late peripheral endpoint: index Pembro C1D1, late Pembro C2D1
late, _ = rd("GSM9647464_Patient_9_Pembro_C2D1_PBMC.tsv.gz")
m = frames[9].copy(); m["y_late"] = m.key.isin(set(late.key)).astype(int)
prows = []
for rname, g in [("post_blood_detected", m[m.post_count > 0]),
                 ("activated_fc_gt1", m[(m.post_count > 0) & (m.fc05 > 1)])]:
    prows.append(dict(pid=9, riskset=rname, index_sample="Pembro_C1D1", late_sample="Pembro_C2D1",
                      pre_sample="C1D1", n=len(g), events=int(g.y_late.sum()),
                      event_rate=float(g.y_late.mean()), frac_pre_detected=float(g.z.mean()),
                      rate_pre0=float(g[g.z == 0].y_late.mean()), rate_pre1=float(g[g.z == 1].y_late.mean()),
                      n_pre0=int((g.z == 0).sum()), n_pre1=int((g.z == 1).sum()),
                      auc_post=auc(g.y_late, g.post_count), auc_fc05=auc(g.y_late, g.fc05),
                      auc_z_only=auc(g.y_late, g.z)))
    gg = g.copy()
    gg["post_bin"] = np.select([gg.post_count == 1, gg.post_count == 2, gg.post_count == 3,
                                gg.post_count <= 10], ["1", "2", "3", "4-10"], "11+")
    for (pb, z), x in gg.groupby(["post_bin", "z"]):
        prows.append(dict(pid=9, riskset=f"{rname}|post_bin={pb}|pre={int(z)}", n=len(x),
                          events=int(x.y_late.sum()), event_rate=float(x.y_late.mean())))
save(pd.DataFrame(prows), "gt20_p9_late_peripheral_n1.csv")
print("DONE", OUT)
