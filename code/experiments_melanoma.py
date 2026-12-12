"""Immune2Tumor method-version supplementary experiments (melanoma), 2026-12-11.

Read-only source: data/derived/melanoma_s3_patients/P*.csv (originals untouched).
Writes only CSVs to this script's output directory (argv[1]).
Definitions (identical to reanalysis_2026-12-11 / verdict4):
  ref = Post-nivolumab; activated = Post-vaccine>0 and log2((post+.5)/(ref+.5))>1
  outcome y = detected (>0) in >=1 late Week* peripheral sample
  z = detected in Post-nivolumab, z2 = detected in Pre-treatment, h = z+z2
All fitted models are leave-one-patient-out (LOPO): parameters from the other 7 patients only.
Late (monitoring) depth / number of late timepoints enter CALIBRATION only, never the
ranking scores (in the Pavlova model log N_late is a patient-level constant, so within-
patient ranking is identical with or without it; it is retained for the probability).
Top-K = expected hits under uniform random tie-breaking.
Seed 20261211.
"""
import os, sys, json, itertools, platform
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import brentq
from scipy.stats import rankdata, binomtest, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import sklearn, scipy

ROOT = Path(os.environ.get("IMMUNE2TUMOR_DATA_ROOT", "data_root"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("method_version_experiments/output")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261211
rng = np.random.default_rng(SEED)
KS = [20, 50, 100, 500, 1000, 5000]

def save(df, name):
    df.to_csv(OUT / name, index=False); print(f"[saved] {name} rows={len(df)}", flush=True); return df

def auc(y, x):
    y = np.asarray(y).astype(int); x = np.asarray(x, dtype=float)
    if y.sum() == 0 or y.sum() == len(y): return float("nan")
    return float(roc_auc_score(y, x))

def auc_ranks(y, ranks):
    y = np.asarray(y).astype(int); n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def topk_weights(s, K):
    """w_i such that w.y = expected hits in top K under uniform random tie-breaking."""
    s = np.asarray(s, dtype=float); w = np.zeros(len(s))
    if K >= len(s): return np.ones(len(s))
    thr = np.sort(s)[::-1][K - 1]
    above, tie = s > thr, s == thr
    w[above] = 1.0; w[tie] = (K - above.sum()) / tie.sum()
    return w

def topk(y, s, K): return float(topk_weights(s, K) @ np.asarray(y, dtype=float))

def brier(y, p): return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))

# ---------------------------------------------------------------- load
frames, meta, sample_rows = [], {}, []
for fp in sorted((ROOT / "data/derived/melanoma_s3_patients").glob("P*.csv")):
    d = pd.read_csv(fp, usecols=["patient_id", "timepoint_raw", "clonotype_id_native",
                                 "productive_count"], low_memory=False)
    pid = str(d.patient_id.iloc[0])
    piv = d.pivot_table(index="clonotype_id_native", columns="timepoint_raw",
                        values="productive_count", aggfunc="max").fillna(0)
    late = sorted([c for c in piv.columns if str(c).startswith("Week")])
    for tp in piv.columns:
        sample_rows.append(dict(pid=pid, timepoint=str(tp),
                                depth_productive_counts=float(piv[tp].sum()),
                                n_unique_detected=int((piv[tp] > 0).sum()),
                                max_count=float(piv[tp].max()),
                                is_late=str(tp).startswith("Week")))
    if not late or "Post-vaccine" not in piv.columns:
        print("EXCLUDE (no late Week sample):", pid, list(piv.columns)); continue
    assert "Post-nivolumab" in piv.columns and "Pre-treatment" in piv.columns, pid
    df = pd.DataFrame(dict(pid=pid, pre=piv["Post-nivolumab"].values,
                           pretreat=piv["Pre-treatment"].values,
                           post=piv["Post-vaccine"].values,
                           y=(piv[late].max(axis=1).values > 0).astype(int),
                           late_total_count=piv[late].sum(axis=1).values))
    for i in range(2):
        df[f"late_{i}"] = piv[late[i]].values if i < len(late) else np.nan
    meta[pid] = dict(
        late_labels=late, nlate=len(late),
        late_weeks=[int(str(c).replace("Week", "")) for c in late],
        late_depths=[float(piv[c].sum()) for c in late],
        depth_late_total=float(piv[late].sum().sum()),
        depth_late_mean=float(piv[late].sum().mean()),
        n_unique_index=int((piv["Post-vaccine"] > 0).sum()),
        n_unique_late_union=int((piv[late].max(axis=1) > 0).sum()),
        depth_index=float(piv["Post-vaccine"].sum()),
        depth_pretreat=float(piv["Pre-treatment"].sum()),
        depth_postnivo=float(piv["Post-nivolumab"].sum()),
        n_unique_pretreat=int((piv["Pre-treatment"] > 0).sum()),
        n_unique_postnivo=int((piv["Post-nivolumab"] > 0).sum()))
    frames.append(df)
    print(pid, "late", late, meta[pid], flush=True)

save(pd.DataFrame(sample_rows), "patient_samples.csv")
save(pd.DataFrame([dict(pid=k, **{kk: (";".join(map(str, vv)) if isinstance(vv, list) else vv)
                                  for kk, vv in v.items()}) for k, v in meta.items()]),
     "patient_meta.csv")
PIDS = sorted(meta)
d = pd.concat(frames, ignore_index=True); d = d[d.post > 0].copy().reset_index(drop=True)
d["fc05"] = np.log2((d.post + .5) / (d.pre + .5))
d["act"] = (d.fc05 > 1).astype(int)
d["z"] = (d.pre > 0).astype(float); d["z2"] = (d.pretreat > 0).astype(float)
d["h"] = d.z + d.z2; d["a"] = np.log1p(d.post)
d["pattern"] = np.select([(d.z == 0) & (d.z2 == 0), (d.z == 0) & (d.z2 == 1),
                          (d.z == 1) & (d.z2 == 0)],
                         ["neither", "pretreat_only", "postnivo_only"], "both")
print("ALL post>0", len(d), "ACTIVATED", int(d.act.sum()))
assert int(d.act.sum()) == 1241544, int(d.act.sum())
assert len(d) == 1398193, len(d)

# ---------------------------------------------------------------- models
LOGIT = {
    "M0_post":        lambda x: np.c_[x.a],
    "M1_single":      lambda x: np.c_[x.a, x.z],
    "H_count":        lambda x: np.c_[x.a, x.h],
    "H_indicators":   lambda x: np.c_[x.a, x.z, x.z2],
    "H_abundance":    lambda x: np.c_[x.a, x.z, x.z2, np.log1p(x.pre), np.log1p(x.pretreat)],
}
coef_rows = []

def fit_lopo_logit(g, models, tag):
    for n in models: g[n] = np.nan
    for pid in PIDS:
        tr, te = g[g.pid != pid], g[g.pid == pid]
        for n, fn in models.items():
            m = LogisticRegression(C=1.0, max_iter=300).fit(fn(tr), tr.y)
            g.loc[te.index, n] = m.predict_proba(fn(te))[:, 1]
            coef_rows.append(dict(riskset=tag, model=n, held_out=pid,
                                  intercept=float(m.intercept_[0]),
                                  coef=";".join(f"{c:.6f}" for c in m.coef_[0]),
                                  n_train=len(tr)))
        print(tag, "logit LOPO", pid, "done", flush=True)
    return g

# ---- Pavlova et al. 2024 (Front Immunol 15:1321603, Methods 2.1) ----
# Size group s in the index ("pre") sample: singleton 1 / doubleton 2 / tripleton 3 / large 4+.
# Recapture P = n/N per group S (S may cross s with other features); OLS (R lm, unweighted):
#   log P ~ S + log N_pre + log N_post (+ G; no condition factor here)
# N_pre/N_post = number of unique clonotypes in index / late sample.
# Adaptations (documented in report): index=Post-vaccine, "post"=any late Week sample
# (N_late = union of unique late clonotypes); group probability assigned to each clonotype
# (original is group-level inference, not a per-clonotype predictor); P=0 group-rows, if any,
# dropped from OLS (log undefined; original states no correction); predicted P clipped to
# [0,1] for Brier only. Variants: size only / size x single-baseline detection /
# size x dual-baseline pattern (4) / size x detection count (0/1/2).
def size_group(post):
    return np.select([post == 1, post == 2, post == 3], ["s1", "s2", "s3"], "s4plus")

PAV = {
    "pav_size":            lambda x: size_group(x.post.values),
    "pav_single":          lambda x: np.char.add(np.char.add(size_group(x.post.values), "|z"),
                                                 x.z.astype(int).astype(str).values),
    "pav_history_pattern": lambda x: np.char.add(np.char.add(size_group(x.post.values), "|"),
                                                 x.pattern.values.astype(str)),
    "pav_history_count":   lambda x: np.char.add(np.char.add(size_group(x.post.values), "|h"),
                                                 x.h.astype(int).astype(str).values),
}
pav_group_rows, pav_coef_rows, pav_notes = [], [], []

def fit_lopo_pavlova(g, tag):
    for n in PAV: g[n] = np.nan; g[n + "_logp"] = np.nan
    for n, gfn in PAV.items():
        g["_grp"] = gfn(g)
        # observed group table (all patients, for the record)
        for (pid, grp), x in g.groupby(["pid", "_grp"]):
            pav_group_rows.append(dict(riskset=tag, model=n, pid=pid, group=grp, N=len(x),
                                       n_recaptured=int(x.y.sum()), P=float(x.y.mean()),
                                       n_unique_index=meta[pid]["n_unique_index"],
                                       n_unique_late_union=meta[pid]["n_unique_late_union"]))
        for pid in PIDS:
            tr, te = g[g.pid != pid], g[g.pid == pid]
            rows = []
            for (p, grp), x in tr.groupby(["pid", "_grp"]):
                P = float(x.y.mean())
                if P <= 0:
                    pav_notes.append(dict(riskset=tag, model=n, held_out=pid, train_pid=p,
                                          group=grp, note="P=0 group-row dropped from OLS", N=len(x)))
                    continue
                rows.append(dict(pid=p, group=grp, logP=np.log(P), N=len(x),
                                 lnNpre=np.log(meta[p]["n_unique_index"]),
                                 lnNpost=np.log(meta[p]["n_unique_late_union"])))
            R = pd.DataFrame(rows); groups = sorted(R.group.unique())
            cpre, cpost = R.lnNpre.mean(), R.lnNpost.mean()   # centering only; fit unchanged
            X = np.column_stack([(R.group == gg).astype(float).values for gg in groups] +
                                [(R.lnNpre - cpre).values, (R.lnNpost - cpost).values])
            beta, res, rank, sv = np.linalg.lstsq(X, R.logP.values, rcond=None)
            pav_coef_rows.append(dict(riskset=tag, model=n, held_out=pid, n_group_rows=len(R),
                                      n_groups=len(groups), rank=int(rank),
                                      coef_logN_index=float(beta[-2]), coef_logN_late=float(beta[-1]),
                                      groups=";".join(groups),
                                      group_logP_at_mean_N=";".join(f"{b:.6f}" for b in beta[:-2]),
                                      resid_sd=float(np.std(R.logP.values - X @ beta, ddof=0))))
            lut = dict(zip(groups, beta[:-2]))
            unseen = sorted(set(te._grp) - set(groups))
            if unseen:
                pav_notes.append(dict(riskset=tag, model=n, held_out=pid, train_pid="",
                                      group=";".join(unseen), note="test group unseen in training",
                                      N=int(te._grp.isin(unseen).sum())))
                raise RuntimeError(f"unseen Pavlova group {tag} {n} {pid} {unseen}")
            logp = (te._grp.map(lut).values
                    + beta[-2] * (np.log(meta[pid]["n_unique_index"]) - cpre)
                    + beta[-1] * (np.log(meta[pid]["n_unique_late_union"]) - cpost))
            g.loc[te.index, n + "_logp"] = logp
            g.loc[te.index, n] = np.clip(np.exp(logp), 0, 1)
        print(tag, "pavlova", n, "done", flush=True)
    return g.drop(columns=["_grp"])

def add_post_tiebreak(g, base_cols):
    """Sensitivity only (NOT faithful Pavlova): within equal group score, rank by post count."""
    for c in base_cols:
        g[c + "_posttie"] = np.nan
        for pid, x in g.groupby("pid"):
            pairs = pd.DataFrame(dict(s=np.round(x[c + "_logp"].values, 12), post=x.post.values))
            uniq = pairs.drop_duplicates().sort_values(["s", "post"]).reset_index(drop=True)
            uniq["rank_score"] = np.arange(len(uniq), dtype=float)
            g.loc[x.index, c + "_posttie"] = pairs.merge(uniq, on=["s", "post"], how="left").rank_score.values
    return g

def score_table(g, scores, prob_scores, tag):
    rows = []
    for pid, x in g.groupby("pid"):
        for s in scores:
            col = s + "_logp" if s in PAV else s     # ranking on unclipped log P
            r = dict(riskset=tag, pid=pid, score=s, n=len(x), events=int(x.y.sum()),
                     auc=auc(x.y, x[col]),
                     auc_postge3=auc(x[x.post >= 3].y, x[x.post >= 3][col]),
                     n_postge3=int((x.post >= 3).sum()),
                     auc_postge2=auc(x[x.post >= 2].y, x[x.post >= 2][col]))
            for K in KS: r[f"hits{K}"] = topk(x.y.values, x[col].values, K)
            if s in prob_scores:
                r["brier"] = brier(x.y, x[s]); r["pred_mean"] = float(x[s].mean())
                r["obs_rate"] = float(x.y.mean())
                r["n_pred_gt1_unclipped"] = int((np.exp(x[s + "_logp"]) > 1).sum()) if s in PAV else 0
            rows.append(r)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- activated
g = d[d.act == 1].copy().reset_index(drop=True)
g = fit_lopo_logit(g, LOGIT, "activated")
g = fit_lopo_pavlova(g, "activated")
g = add_post_tiebreak(g, ["pav_size", "pav_single", "pav_history_pattern"])
SCORES = ["post", "fc05", "M1_single", "H_count", "H_indicators", "H_abundance",
          "pav_size", "pav_single", "pav_history_pattern", "pav_history_count",
          "pav_size_posttie", "pav_single_posttie", "pav_history_pattern_posttie"]
PROBS = ["M0_post", "M1_single", "H_count", "H_indicators", "H_abundance"] + list(PAV)
A = save(score_table(g, SCORES + ["M0_post"], PROBS, "activated"),
         "scores_activated_by_patient.csv")
print("\nACTIVATED MEANS\n", A.groupby("score").mean(numeric_only=True)
      .reindex(SCORES + ["M0_post"]).round(4).to_string(), flush=True)

# detection gradient
rows = []
for tag, gg in [("activated", g), ("all_post", d)]:
    for pid, x in list(gg.groupby("pid")) + [("POOLED", gg)]:
        for pat, xx in x.groupby("pattern"):
            rows.append(dict(riskset=tag, pid=pid, pattern=pat, n=len(xx),
                             frac=len(xx) / len(x), events=int(xx.y.sum()),
                             redetection_rate=float(xx.y.mean()),
                             median_post=float(xx.post.median()), mean_post=float(xx.post.mean())))
        for hh, xx in x.groupby("h"):
            rows.append(dict(riskset=tag, pid=pid, pattern=f"h={int(hh)}", n=len(xx),
                             frac=len(xx) / len(x), events=int(xx.y.sum()),
                             redetection_rate=float(xx.y.mean()),
                             median_post=float(xx.post.median()), mean_post=float(xx.post.mean())))
save(pd.DataFrame(rows), "detection_gradient.csv")

# ---------------------------------------------------------------- calibration
# Direct patient-covariate logistic (calibration only). NOTE identification: P103 is the
# ONLY patient with 2 late samples, so when P103 is held out nlate is constant in training.
for c, fn in [("logDlate_total", lambda p: np.log(meta[p]["depth_late_total"])),
              ("logDlate_mean",  lambda p: np.log(meta[p]["depth_late_mean"])),
              ("nlate",          lambda p: float(meta[p]["nlate"]))]:
    g[c] = g.pid.map(lambda p: fn(p))
CAL = {
    "cal_logtotal":      ["a", "z", "z2", "logDlate_total"],
    "cal_nlate":         ["a", "z", "z2", "nlate"],
    "cal_logmean_nlate": ["a", "z", "z2", "logDlate_mean", "nlate"],
}
for n in CAL: g[n] = np.nan
for pid in PIDS:
    tr, te = g[g.pid != pid], g[g.pid == pid]
    for n, cols in CAL.items():
        ctr = {c: np.mean([g[g.pid == p][c].iloc[0] for p in PIDS if p != pid])
               for c in cols if c not in ("a", "z", "z2")}
        def X(x, cols=cols, ctr=ctr):
            return np.column_stack([x[c].values - ctr.get(c, 0.0) for c in cols])
        m = LogisticRegression(C=1.0, max_iter=300).fit(X(tr), tr.y)
        g.loc[te.index, n] = m.predict_proba(X(te))[:, 1]
        coef_rows.append(dict(riskset="activated_calibration", model=n, held_out=pid,
                              intercept=float(m.intercept_[0]),
                              coef=";".join(f"{c}={v:.6f}" for c, v in zip(cols, m.coef_[0])),
                              n_train=len(tr)))
    print("calibration direct", pid, flush=True)

# Per-late-sample model: outcome = detection in ONE late sample (P103 contributes 2 sample
# rows per clonotype when in training); predicted any-of-n = 1-prod(1-p_s), i.e. conditional
# independence given features (positive residual correlation makes this an overestimate).
def per_sample_frame(gg):
    out = []
    for pid, x in gg.groupby("pid"):
        for i, (lab, wk, dep) in enumerate(zip(meta[pid]["late_labels"], meta[pid]["late_weeks"],
                                               meta[pid]["late_depths"])):
            out.append(pd.DataFrame(dict(idx=x.index.values, pid=pid, sample=lab, week=wk,
                                         logdepth=np.log(dep), a=x.a.values, z=x.z.values,
                                         z2=x.z2.values, ys=(x[f"late_{i}"].values > 0).astype(int))))
    return pd.concat(out, ignore_index=True)

PS = per_sample_frame(g)
PSMODELS = {"ps_nodepth": ["a", "z", "z2"],
            "ps_depth": ["a", "z", "z2", "logdepth"],
            "ps_depth_week": ["a", "z", "z2", "logdepth", "week"]}
for n in PSMODELS: g[n] = np.nan; PS[n + "_p"] = np.nan
for pid in PIDS:
    tr, te = PS[PS.pid != pid], PS[PS.pid == pid]
    for n, cols in PSMODELS.items():
        ctr = {c: float(np.mean([tr[tr.pid == p][c].iloc[0] for p in tr.pid.unique()]))
               for c in cols if c in ("logdepth", "week")}
        def X(x, cols=cols, ctr=ctr):
            return np.column_stack([x[c].values.astype(float) - ctr.get(c, 0.0) for c in cols])
        m = LogisticRegression(C=1.0, max_iter=300).fit(X(tr), tr.ys)
        PS.loc[te.index, n + "_p"] = m.predict_proba(X(te))[:, 1]
        coef_rows.append(dict(riskset="activated_per_sample", model=n, held_out=pid,
                              intercept=float(m.intercept_[0]),
                              coef=";".join(f"{c}={v:.6f}" for c, v in zip(cols, m.coef_[0])),
                              n_train=len(tr)))
    print("per-sample", pid, flush=True)
for n in PSMODELS:
    comb = PS.groupby("idx")[n + "_p"].apply(lambda p: 1 - np.prod(1 - p.values))
    g[n] = comb.reindex(g.index).values
save(PS.groupby(["pid", "sample"]).agg(
    week=("week", "first"), logdepth=("logdepth", "first"), n=("ys", "size"),
    obs_rate=("ys", "mean"),
    **{f"{n}_pred": (n + "_p", "mean") for n in PSMODELS}).reset_index(),
    "calibration_per_sample.csv")

CALSCORES = ["M0_post", "M1_single", "H_count", "H_indicators", "cal_logtotal", "cal_nlate",
             "cal_logmean_nlate", "ps_nodepth", "ps_depth", "ps_depth_week",
             "pav_size", "pav_single", "pav_history_pattern"]
BINS = [0, .02, .05, .10, .20, .30, .50, .70, .90, 1.0000001]
crows, brows = [], []
for pid, x in g.groupby("pid"):
    for s in CALSCORES:
        p, y = np.clip(x[s].values.astype(float), 0, 1), x.y.values.astype(float)
        bi = np.digitize(p, BINS) - 1; ece = 0.0
        for b in range(len(BINS) - 1):
            m = bi == b
            if m.sum():
                ece += m.mean() * abs(p[m].mean() - y[m].mean())
                brows.append(dict(pid=pid, score=s, bin_lo=BINS[b], bin_hi=min(BINS[b+1], 1),
                                  n=int(m.sum()), pred_mean=float(p[m].mean()),
                                  obs_rate=float(y[m].mean())))
        crows.append(dict(pid=pid, score=s, n=len(x), nlate=meta[pid]["nlate"],
                          late_labels=";".join(meta[pid]["late_labels"]),
                          depth_late_total=meta[pid]["depth_late_total"],
                          obs_rate=float(y.mean()), pred_mean=float(p.mean()),
                          cal_in_the_large=float(p.mean() - y.mean()),
                          brier=brier(y, p), ece_fixed_bins=float(ece),
                          brier_null_rate_train=float(np.nan)))
C = pd.DataFrame(crows)
# null Brier: constant = training patients' pooled event rate
for pid in PIDS:
    rate = float(g[g.pid != pid].y.mean())
    C.loc[C.pid == pid, "brier_null_rate_train"] = brier(g[g.pid == pid].y,
                                                         np.full((g.pid == pid).sum(), rate))
    C.loc[C.pid == pid, "train_event_rate"] = rate
save(C, "calibration_by_patient.csv"); save(pd.DataFrame(brows), "calibration_bins.csv")
print("\nCALIBRATION MEANS\n", C.groupby("score")[["brier", "ece_fixed_bins", "cal_in_the_large"]]
      .mean().reindex(CALSCORES).round(5).to_string())
print("\nCAL P103\n", C[C.pid == "P103"].round(5).to_string(index=False), flush=True)

# ---------------------------------------------------------------- all post>0
e = d.copy().reset_index(drop=True)
e = fit_lopo_logit(e, {k: LOGIT[k] for k in ["M1_single", "H_count", "H_indicators", "H_abundance"]},
                   "all_post")
e = fit_lopo_pavlova(e, "all_post")
ES = ["post", "fc05", "M1_single", "H_count", "H_indicators", "H_abundance"] + list(PAV)
E = save(score_table(e, ES, [s for s in ES if s not in ("post", "fc05")], "all_post"),
         "scores_all_post_by_patient.csv")
print("\nALL post>0 MEANS\n", E.groupby("score").mean(numeric_only=True).reindex(ES).round(4).to_string(),
      flush=True)

# ---------------------------------------------------------------- robustness
# pseudocount curve
rows = []
for c in [0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50, 200, 1000]:
    for pid, x in g.groupby("pid"):
        rows.append(dict(c=c, pid=pid, fc_auc=auc(x.y, np.log2((x.post + c) / (x.pre + c))),
                         post_auc=auc(x.y, x.post)))
save(pd.DataFrame(rows), "pseudocount_curve.csv")

# AUROC decomposition by single-baseline stratum z (i=positive stratum, j=negative)
rows = []
g["fc01"] = np.log2((g.post + .1) / (g.pre + .1)); g["fc1"] = np.log2((g.post + 1) / (g.pre + 1))
g["fc5"] = np.log2((g.post + 5) / (g.pre + 5)); g["fc20"] = np.log2((g.post + 20) / (g.pre + 20))
for pid, x in g.groupby("pid"):
    for s in ["post", "fc01", "fc05", "fc1", "fc5", "fc20", "M1_single", "H_indicators"]:
        n1, n0 = int(x.y.sum()), int((x.y == 0).sum()); tot, comp = 0.0, {}
        for i in [0, 1]:
            for j in [0, 1]:
                P = x[(x.y == 1) & (x.z == i)][s].values; N = x[(x.y == 0) & (x.z == j)][s].values
                aij = auc(np.r_[np.ones(len(P)), np.zeros(len(N))], np.r_[P, N])
                w = len(P) * len(N) / (n1 * n0); comp[f"A{i}{j}"] = aij; comp[f"w{i}{j}"] = w
                tot += w * aij
        rows.append(dict(pid=pid, score=s, auc=auc(x.y, x[s]), decomp_sum=tot, **comp))
save(pd.DataFrame(rows), "auroc_decomposition.csv")

# Downsampling late outcome: thinning every late read w.p. frac => any-detection is
# Bernoulli(1-(1-frac)^total_late_count). Scores fixed (LOPO, full-depth training).
DS = ["post", "fc05", "M1_single", "H_count", "H_indicators", "pav_history_pattern"]
rows = []
for pid, x in g.groupby("pid"):
    ranks = {s: rankdata(x[s + "_logp"] if s in PAV else x[s]) for s in DS}
    W = {(s, K): topk_weights((x[s + "_logp"] if s in PAV else x[s]).values, K)
         for s in DS for K in (500, 1000)}
    for frac in [0.75, 0.5, 0.25]:
        p = 1 - (1 - frac) ** x.late_total_count.values.astype(float)
        for rep in range(100):
            y = (rng.random(len(x)) < p).astype(int)
            for s in DS:
                rows.append(dict(pid=pid, frac=frac, rep=rep, score=s, events=int(y.sum()),
                                 auc=auc_ranks(y, ranks[s]),
                                 hits500=float(W[(s, 500)] @ y), hits1000=float(W[(s, 1000)] @ y)))
    print("downsample", pid, flush=True)
DSR = save(pd.DataFrame(rows), "downsampling_all_reps.csv")
save(DSR.groupby(["pid", "frac", "score"]).agg(
    reps=("rep", "size"), events_mean=("events", "mean"), auc_mean=("auc", "mean"),
    auc_q025=("auc", lambda s: s.quantile(.025)), auc_q975=("auc", lambda s: s.quantile(.975)),
    hits500_mean=("hits500", "mean"), hits1000_mean=("hits1000", "mean")).reset_index(),
    "downsampling_summary.csv")

# Sampling null: y ~ Bernoulli(1-exp(-lam*post)), lam calibrated per patient to observed
# event count (original reanalysis definition). History score is FIXED; under this null the
# outcome depends on post count only, so the null distribution of (history - post) shows
# what the score construction alone would produce.
rows, reps_rows = [], []
for pid, x in g.groupby("pid"):
    y, post = x.y.values, x.post.values.astype(float)
    lam = brentq(lambda L: (1 - np.exp(-L * post)).sum() - y.sum(), 1e-12, 1e4)
    p = 1 - np.exp(-lam * post)
    ranks = {s: rankdata(x[s]) for s in ["post", "M1_single", "H_count", "H_indicators"]}
    null = {s: [] for s in ranks}
    for rep in range(200):
        yn = (rng.random(len(x)) < p).astype(int)
        r = dict(pid=pid, rep=rep, null_events=int(yn.sum()))
        for s in ranks:
            null[s].append(auc_ranks(yn, ranks[s])); r[f"null_auc_{s}"] = null[s][-1]
        reps_rows.append(r)
    row = dict(pid=pid, n=len(x), events=int(y.sum()), lambda_calibrated=lam, reps=200)
    for s in ranks:
        row[f"obs_auc_{s}"] = auc(y, x[s]); row[f"null_auc_{s}_mean"] = float(np.mean(null[s]))
        row[f"null_auc_{s}_q025"] = float(np.quantile(null[s], .025))
        row[f"null_auc_{s}_q975"] = float(np.quantile(null[s], .975))
    dl = np.array(null["H_indicators"]) - np.array(null["post"])
    row.update(obs_delta_H_minus_post=row["obs_auc_H_indicators"] - row["obs_auc_post"],
               null_delta_mean=float(dl.mean()), null_delta_q025=float(np.quantile(dl, .025)),
               null_delta_q975=float(np.quantile(dl, .975)),
               null_delta_max=float(dl.max()))
    rows.append(row); print("sampling null", pid, flush=True)
save(pd.DataFrame(rows), "sampling_null.csv")
save(pd.DataFrame(reps_rows), "sampling_null_all_reps.csv")

# ---------------------------------------------------------------- patient-level uncertainty
def uncertainty(deltas, label, metric):
    v = np.asarray(deltas, dtype=float); n = len(v)
    boot = np.array([rng.choice(v, n, replace=True).mean() for _ in range(20000)])
    se = v.std(ddof=1) / np.sqrt(n); tcrit = stats.t.ppf(.975, n - 1)
    signs = np.array(list(itertools.product([-1, 1], repeat=n)), dtype=float)
    perm = (signs * np.abs(v)).mean(axis=1)
    return dict(contrast=label, metric=metric, n_patients=n, mean_delta=float(v.mean()),
                sd_delta=float(v.std(ddof=1)), min_delta=float(v.min()), max_delta=float(v.max()),
                n_positive=int((v > 0).sum()),
                boot_ci_lo=float(np.quantile(boot, .025)), boot_ci_hi=float(np.quantile(boot, .975)),
                t_ci_lo=float(v.mean() - tcrit * se), t_ci_hi=float(v.mean() + tcrit * se),
                sign_p_two_sided=float(binomtest(int((v > 0).sum()), n, .5).pvalue),
                sign_p_one_sided=float(binomtest(int((v > 0).sum()), n, .5, alternative="greater").pvalue)
                if (v > 0).sum() >= n / 2 else
                float(binomtest(int((v > 0).sum()), n, .5, alternative="less").pvalue),
                signflip_p_two_sided=float((np.abs(perm) >= abs(v.mean()) - 1e-15).mean()),
                wilcoxon_p_two_sided=float(wilcoxon(v).pvalue) if np.any(v != 0) else np.nan,
                deltas_by_patient=";".join(f"{p}:{x:.6f}" for p, x in zip(PIDS, v)))

urows = []
CONTRASTS = [("H_count", "post"), ("H_indicators", "post"), ("H_indicators", "M1_single"),
             ("M1_single", "post"), ("H_indicators", "pav_history_pattern"),
             ("H_indicators", "pav_single"), ("pav_history_pattern", "pav_single"),
             ("pav_history_pattern", "pav_size"), ("pav_single", "pav_size"),
             ("H_indicators", "pav_history_pattern_posttie"), ("post", "fc05")]
for T, tag, contrasts in [(A, "activated", CONTRASTS),
                          (E, "all_post", [c for c in CONTRASTS if "posttie" not in c[1]])]:
    P = T.set_index(["pid", "score"])
    for hi, lo in contrasts:
        for metric in ["auc", "auc_postge3", "hits100", "hits500", "hits1000", "hits5000", "brier"]:
            try:
                vals = [P.loc[(p, hi), metric] - P.loc[(p, lo), metric] for p in PIDS]
            except KeyError:
                continue
            if np.any(pd.isna(vals)): continue
            urows.append(dict(riskset=tag, **uncertainty(vals, f"{hi} - {lo}", metric)))
# calibration contrasts (Brier / |cal-in-the-large|)
CP = C.set_index(["pid", "score"])
for hi, lo in [("ps_depth", "H_indicators"), ("ps_nodepth", "H_indicators"),
               ("cal_logtotal", "H_indicators"), ("cal_logmean_nlate", "H_indicators"),
               ("H_indicators", "M0_post")]:
    for metric in ["brier", "ece_fixed_bins"]:
        vals = [CP.loc[(p, hi), metric] - CP.loc[(p, lo), metric] for p in PIDS]
        urows.append(dict(riskset="activated_calibration",
                          **uncertainty(vals, f"{hi} - {lo}", metric)))
    vals = [abs(CP.loc[(p, hi), "cal_in_the_large"]) - abs(CP.loc[(p, lo), "cal_in_the_large"])
            for p in PIDS]
    urows.append(dict(riskset="activated_calibration",
                      **uncertainty(vals, f"{hi} - {lo}", "abs_cal_in_the_large")))
U = save(pd.DataFrame(urows), "uncertainty_patient_level.csv")

save(pd.DataFrame(coef_rows), "logistic_lopo_coefficients.csv")
save(pd.DataFrame(pav_group_rows), "pavlova_observed_groups.csv")
save(pd.DataFrame(pav_coef_rows), "pavlova_lopo_coefficients.csv")
save(pd.DataFrame(pav_notes, columns=["riskset", "model", "held_out", "train_pid", "group",
                                      "note", "N"]), "pavlova_notes.csv")
save(pd.DataFrame([dict(riskset=t, n=len(x), events=int(x.y.sum()),
                        n_patients=x.pid.nunique(),
                        frac_z=float(x.z.mean()), frac_z2=float(x.z2.mean()),
                        frac_post1=float((x.post == 1).mean()))
                   for t, x in [("activated", g), ("all_post", e)]]), "riskset_summary.csv")
(OUT / "environment.json").write_text(json.dumps(dict(
    python=sys.version, platform=platform.platform(), pandas=pd.__version__,
    numpy=np.__version__, scikit_learn=sklearn.__version__, scipy=scipy.__version__,
    seed=SEED), indent=2))
print("\nUNCERTAINTY (activated, auc/hits1000)\n",
      U[(U.riskset == "activated") & U.metric.isin(["auc", "hits1000", "brier"])]
      [["contrast", "metric", "mean_delta", "boot_ci_lo", "boot_ci_hi", "t_ci_lo", "t_ci_hi",
        "n_positive", "sign_p_two_sided"]].round(5).to_string(index=False))
print("DONE", OUT)
