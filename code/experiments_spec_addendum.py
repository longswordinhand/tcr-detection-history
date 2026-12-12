"""Pavlova-spec addendum + unique-clonotype calibration, 2026-12-11.

Per method-version/pavlova-spec.md sections 3-4:
  - additive s + A versions (saturated S = s x A is in experiments_melanoma.py; in the
    activated set the structurally empty cells are empty in the held-out patient too,
    so no cell ever needed extrapolation - verified there by an explicit check);
  - prospective Pavlova without log N_late (late diversity unknown at panel decision time);
  - first-late-sample-only endpoint (strictly isomorphic to the original two-sample
    design; only P103 changes, Week48 only instead of Week48-or-Week72).
Calibration sensitivity using late unique-clonotype counts instead of UMI sums.
LOPO throughout; late quantities in calibration / Pavlova probability only, never in
the logistic ranking scores. Read-only sources; CSVs to argv[1].
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("IMMUNE2TUMOR_DATA_ROOT", "data_root"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("method_version_experiments/output")
OUT.mkdir(parents=True, exist_ok=True)
KS = [100, 500, 1000, 5000]

def save(df, name):
    df.to_csv(OUT / name, index=False); print(f"[saved] {name} rows={len(df)}", flush=True); return df
def auc(y, x):
    y = np.asarray(y).astype(int)
    return float(roc_auc_score(y, x)) if 0 < y.sum() < len(y) else float("nan")
def topk(y, s, K):
    y = np.asarray(y, float); s = np.asarray(s, float); w = np.zeros(len(s))
    if K >= len(s): return float(y.sum())
    thr = np.sort(s)[::-1][K - 1]; ab, tie = s > thr, s == thr
    w[ab] = 1; w[tie] = (K - ab.sum()) / tie.sum(); return float(w @ y)
def brier(y, p): return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))

frames, meta = [], {}
for fp in sorted((ROOT / "data/derived/melanoma_s3_patients").glob("P*.csv")):
    d = pd.read_csv(fp, usecols=["patient_id", "timepoint_raw", "clonotype_id_native",
                                 "productive_count"], low_memory=False)
    pid = str(d.patient_id.iloc[0])
    piv = d.pivot_table(index="clonotype_id_native", columns="timepoint_raw",
                        values="productive_count", aggfunc="max").fillna(0)
    late = sorted([c for c in piv.columns if str(c).startswith("Week")])
    if not late: continue
    df = pd.DataFrame(dict(pid=pid, pre=piv["Post-nivolumab"].values,
                           pretreat=piv["Pre-treatment"].values, post=piv["Post-vaccine"].values,
                           y=(piv[late].max(axis=1).values > 0).astype(int),
                           y1=(piv[late[0]].values > 0).astype(int)))
    for i in range(2): df[f"late_{i}"] = piv[late[i]].values if i < len(late) else np.nan
    meta[pid] = dict(late=late, nlate=len(late),
                     n_unique_index=int((piv["Post-vaccine"] > 0).sum()),
                     n_unique_late_union=int((piv[late].max(axis=1) > 0).sum()),
                     n_unique_late_first=int((piv[late[0]] > 0).sum()),
                     n_unique_late_each=[int((piv[c] > 0).sum()) for c in late],
                     depth_late_each=[float(piv[c].sum()) for c in late])
    frames.append(df); print(pid, meta[pid], flush=True)
PIDS = sorted(meta)
d = pd.concat(frames, ignore_index=True); d = d[d.post > 0].copy().reset_index(drop=True)
d["fc05"] = np.log2((d.post + .5) / (d.pre + .5)); d["act"] = (d.fc05 > 1).astype(int)
d["z"] = (d.pre > 0).astype(float); d["z2"] = (d.pretreat > 0).astype(float)
d["h"] = d.z + d.z2; d["a"] = np.log1p(d.post)
d["pattern"] = np.select([(d.z == 0) & (d.z2 == 0), (d.z == 0) & (d.z2 == 1),
                          (d.z == 1) & (d.z2 == 0)],
                         ["neither", "pretreat_only", "postnivo_only"], "both")
d["size"] = np.select([d.post == 1, d.post == 2, d.post == 3], ["s1", "s2", "s3"], "s4plus")
assert int(d.act.sum()) == 1241544

def pavlova(g, name, ycol="y", nlate_key="n_unique_late_union", use_nlate=True,
            mode="saturated", acol=None):
    """Group-level OLS logP ~ S (+logN_index [+logN_late]), LOPO. Returns logP series."""
    out = pd.Series(np.nan, index=g.index); notes = []
    g = g.copy()
    g["_A"] = "all" if acol is None else g[acol].astype(str)
    g["_grp"] = g["size"] + "|" + g["_A"]
    for pid in PIDS:
        tr, te = g[g.pid != pid], g[g.pid == pid]
        rows = []
        for (p, grp), x in tr.groupby(["pid", "_grp"]):
            P = float(x[ycol].mean())
            if P <= 0:
                notes.append(dict(model=name, held_out=pid, train_pid=p, group=grp,
                                  note="P=0 dropped", N=len(x))); continue
            rows.append(dict(pid=p, group=grp, size=x["size"].iloc[0], A=x["_A"].iloc[0],
                             logP=np.log(P), lnNpre=np.log(meta[p]["n_unique_index"]),
                             lnNpost=np.log(meta[p][nlate_key])))
        R = pd.DataFrame(rows)
        cpre, cpost = R.lnNpre.mean(), R.lnNpost.mean()
        if mode == "saturated":
            levels = [("group", sorted(R.group.unique()))]
        else:   # additive: size dummies + A dummies minus one A level (identifiability)
            levels = [("size", sorted(R["size"].unique())),
                      ("A", sorted(R.A.unique())[1:])]
        def design(df, is_rows=True):
            cols = []
            for col, levs in levels:
                src = df[col] if col in df else df["_grp" if col == "group" else "_A"]
                cols += [(src == l).astype(float).values for l in levs]
            return cols
        cols = design(R) + [(R.lnNpre - cpre).values]
        if use_nlate: cols.append((R.lnNpost - cpost).values)
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, R.logP.values, rcond=None)
        te2 = te.rename(columns={"_grp": "group", "_A": "A"})
        tcols = design(te2) + [np.full(len(te), np.log(meta[pid]["n_unique_index"]) - cpre)]
        if use_nlate:
            tcols.append(np.full(len(te), np.log(meta[pid][nlate_key]) - cpost))
        out.loc[te.index] = np.column_stack(tcols) @ beta
    return out, notes

def lopo_logit(g, cols, ycol="y"):
    out = pd.Series(np.nan, index=g.index)
    for pid in PIDS:
        tr, te = g[g.pid != pid], g[g.pid == pid]
        m = LogisticRegression(C=1.0, max_iter=300).fit(tr[cols].astype(float), tr[ycol])
        out.loc[te.index] = m.predict_proba(te[cols].astype(float))[:, 1]
    return out

def table(g, scores, ycol, tag, prob=()):
    rows = []
    for pid, x in g.groupby("pid"):
        for s in scores:
            r = dict(analysis=tag, pid=pid, score=s, n=len(x), events=int(x[ycol].sum()),
                     auc=auc(x[ycol], x[s]),
                     auc_postge3=auc(x[x.post >= 3][ycol], x[x.post >= 3][s]))
            for K in KS: r[f"hits{K}"] = topk(x[ycol].values, x[s].values, K)
            if s in prob: r["brier_clipped"] = brier(x[ycol], np.clip(np.exp(x[s]), 0, 1)) \
                if s.endswith("_logp") else brier(x[ycol], x[s])
            rows.append(r)
    return pd.DataFrame(rows)

all_notes, tables = [], []
for tag, g0 in [("activated", d[d.act == 1]), ("all_post", d)]:
    g = g0.copy().reset_index(drop=True)
    specs = [
        ("pav_add_size_h_logp", dict(mode="additive", acol="h")),
        ("pav_add_size_pattern_logp", dict(mode="additive", acol="pattern")),
        ("pav_size_prospective_logp", dict(use_nlate=False)),
        ("pav_history_pattern_prospective_logp", dict(use_nlate=False, acol="pattern")),
        ("pav_single_prospective_logp", dict(use_nlate=False, acol="z")),
    ]
    for n, kw in specs:
        g[n], nt = pavlova(g, n, **kw); all_notes += nt; print(tag, n, flush=True)
    tables.append(table(g, [s for s, _ in specs], "y", tag,
                        prob=[s for s, _ in specs]))
    # first-late-sample endpoint, strict two-sample isomorphism
    g["H_count_y1"] = lopo_logit(g, ["a", "h"], "y1")
    g["H_indicators_y1"] = lopo_logit(g, ["a", "z", "z2"], "y1")
    g["M1_single_y1"] = lopo_logit(g, ["a", "z"], "y1")
    for n, kw in [("pav_size_y1_logp", {}),
                  ("pav_single_y1_logp", dict(acol="z")),
                  ("pav_history_pattern_y1_logp", dict(acol="pattern")),
                  ("pav_history_count_y1_logp", dict(acol="h"))]:
        g[n], nt = pavlova(g, n, ycol="y1", nlate_key="n_unique_late_first", **kw)
        all_notes += nt; print(tag, n, flush=True)
    sc = ["post", "fc05", "M1_single_y1", "H_count_y1", "H_indicators_y1",
          "pav_size_y1_logp", "pav_single_y1_logp", "pav_history_pattern_y1_logp",
          "pav_history_count_y1_logp"]
    tables.append(table(g, sc, "y1", tag + "_first_late_only",
                        prob=[s for s in sc if s not in ("post", "fc05")]))
    if tag == "activated":
        act = g
T = save(pd.concat(tables, ignore_index=True), "pavlova_spec_addendum_by_patient.csv")
save(pd.DataFrame(all_notes, columns=["model", "held_out", "train_pid", "group", "note", "N"]),
     "pavlova_spec_addendum_notes.csv")
print(T.groupby(["analysis", "score"]).mean(numeric_only=True).round(4).to_string())

# Calibration with unique-clonotype counts instead of UMI sums (activated)
g = act.copy()
g["logNlate_union"] = g.pid.map(lambda p: np.log(meta[p]["n_unique_late_union"]))
g["nlate"] = g.pid.map(lambda p: float(meta[p]["nlate"]))
for n, cols in [("cal_logNlate_union", ["a", "z", "z2", "logNlate_union"]),
                ("cal_logNlate_nlate", ["a", "z", "z2", "logNlate_union", "nlate"])]:
    g[n] = np.nan
    for pid in PIDS:
        tr, te = g[g.pid != pid], g[g.pid == pid]
        ctr = {c: np.mean([g[g.pid == p][c].iloc[0] for p in PIDS if p != pid])
               for c in cols if c not in ("a", "z", "z2")}
        X = lambda x: np.column_stack([x[c].values - ctr.get(c, 0.0) for c in cols])
        m = LogisticRegression(C=1.0, max_iter=300).fit(X(tr), tr.y)
        g.loc[te.index, n] = m.predict_proba(X(te))[:, 1]
        print(n, pid, dict(zip(cols, np.round(m.coef_[0], 4))), flush=True)
# per-sample with log unique detected in that sample
PS = []
for pid, x in g.groupby("pid"):
    for i, lab in enumerate(meta[pid]["late"]):
        PS.append(pd.DataFrame(dict(idx=x.index.values, pid=pid, sample=lab,
                                    logN=np.log(meta[pid]["n_unique_late_each"][i]),
                                    a=x.a.values, z=x.z.values, z2=x.z2.values,
                                    ys=(x[f"late_{i}"].values > 0).astype(int))))
PS = pd.concat(PS, ignore_index=True); PS["p"] = np.nan
for pid in PIDS:
    tr, te = PS[PS.pid != pid], PS[PS.pid == pid]
    c = float(np.mean([tr[tr.pid == p].logN.iloc[0] for p in tr.pid.unique()]))
    X = lambda x: np.c_[x.a, x.z, x.z2, x.logN - c]
    m = LogisticRegression(C=1.0, max_iter=300).fit(X(tr), tr.ys)
    PS.loc[te.index, "p"] = m.predict_proba(X(te))[:, 1]
    print("ps_unique", pid, np.round(m.coef_[0], 4), flush=True)
g["ps_unique"] = PS.groupby("idx").p.apply(lambda p: 1 - np.prod(1 - p.values)).reindex(g.index).values
BINS = [0, .02, .05, .10, .20, .30, .50, .70, .90, 1.0000001]
rows = []
for pid, x in g.groupby("pid"):
    for s in ["cal_logNlate_union", "cal_logNlate_nlate", "ps_unique"]:
        p, y = np.clip(x[s].values.astype(float), 0, 1), x.y.values.astype(float)
        bi = np.digitize(p, BINS) - 1
        ece = sum((bi == b).mean() * abs(p[bi == b].mean() - y[bi == b].mean())
                  for b in range(len(BINS) - 1) if (bi == b).any())
        rows.append(dict(pid=pid, score=s, n=len(x), obs_rate=float(y.mean()),
                         pred_mean=float(p.mean()), cal_in_the_large=float(p.mean() - y.mean()),
                         brier=brier(y, p), ece_fixed_bins=float(ece)))
save(pd.DataFrame(rows), "calibration_unique_counts.csv")
print(pd.DataFrame(rows).round(5).to_string(index=False))
print("DONE")
