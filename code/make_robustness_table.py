"""Consolidate manuscript-ready robustness rows from the experiment CSVs (no new fitting)."""
import pathlib, pandas as pd, numpy as np
E=pathlib.Path(__file__).resolve().parents[1]/'results'
A=pd.read_csv(E/'scores_activated_by_patient.csv'); L=pd.read_csv(E/'scores_all_post_by_patient.csv')
S=pd.read_csv(E/'pavlova_spec_addendum_by_patient.csv'); D=pd.read_csv(E/'downsampling_summary.csv')
U=pd.read_csv(E/'uncertainty_patient_level.csv'); N=pd.read_csv(E/'sampling_null.csv')
rows=[]
def add(analysis,score,df,auc='auc'):
 x=df[df.score==score]
 if len(x)==0: return
 rows.append(dict(analysis=analysis,score=score,n_patients=len(x),auc_mean=x[auc].mean(),
  auc_min=x[auc].min(),auc_max=x[auc].max(),
  hits500=x.hits500.mean() if 'hits500' in x else np.nan,
  hits1000=x.hits1000.mean() if 'hits1000' in x else np.nan,
  brier=x.brier.mean() if 'brier' in x and x.brier.notna().any() else (x.brier_clipped.mean() if 'brier_clipped' in x else np.nan)))
for s in ['post','fc05','M1_single','H_count','H_indicators','H_abundance','pav_size','pav_single','pav_history_pattern','pav_history_count','pav_history_pattern_posttie']:
 add('activated',s,A); add('activated_postge3',s,A,'auc_postge3'); add('activated_postge2',s,A,'auc_postge2')
for s in ['post','fc05','M1_single','H_count','H_indicators','H_abundance','pav_size','pav_single','pav_history_pattern']:
 add('all_post',s,L)
for an in S.analysis.unique():
 for s in S[S.analysis==an].score.unique(): add(an,s,S[S.analysis==an])
for (f,s),x in D.groupby(['frac','score']):
 rows.append(dict(analysis=f'downsample_late_{f}',score=s,n_patients=len(x),auc_mean=x.auc_mean.mean(),
  auc_min=x.auc_mean.min(),auc_max=x.auc_mean.max(),hits500=x.hits500_mean.mean(),hits1000=x.hits1000_mean.mean(),brier=np.nan))
R=pd.DataFrame(rows)
R.loc[R.analysis.str.contains('postge'),['hits500','hits1000','brier']]=np.nan
R.to_csv(E/'robustness_table.csv',index=False)
print(R.round(4).to_string(index=False))
print("\nKEY UNCERTAINTY")
k=U[U.metric.isin(['auc','hits1000','auc_postge3','brier','hits500'])]
print(k[['riskset','contrast','metric','mean_delta','boot_ci_lo','boot_ci_hi','t_ci_lo','t_ci_hi','n_positive','sign_p_two_sided','signflip_p_two_sided']].round(5).to_string(index=False))
