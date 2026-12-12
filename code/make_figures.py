import pandas as pd, pathlib, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=pathlib.Path(__file__).resolve().parents[1]; E=R/'results'; F=R/'figures'; F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,'font.family':'DejaVu Sans'})
C={'post':'#4C78A8','fc':'#B0B0B0','M1':'#F58518','H':'#54A24B','pav':'#B279A2'}
def save(fig,n):
 fig.tight_layout()
 for x,d in [('pdf',None),('png',300),('tiff',600)]:
  kw={'pil_kwargs':{'compression':'tiff_lzw'}} if x=='tiff' else {}
  fig.savefig(F/f'{n}.{x}',dpi=d,bbox_inches='tight',**kw)
 plt.close(fig)
sc=pd.read_csv(E/'scores_activated_by_patient.csv'); pids=sorted(sc.pid.unique())
def vals(score,col='auc'):
 d=sc[sc.score==score].set_index('pid'); return np.array([d.loc[p,col] for p in pids],float)
# Fig1
g=pd.read_csv(E/'detection_gradient.csv'); g=g[(g.riskset=='activated')]
order=['neither','pretreat_only','postnivo_only','both']; labels=['Neither','Pre-treatment\nonly','Post-nivolumab\nonly','Both']
fig,ax=plt.subplots(1,2,figsize=(7.2,3.2),gridspec_kw={'width_ratios':[1.1,1]})
for p in pids:
 d=g[g.pid==p].set_index('pattern'); ax[0].plot(range(4),[100*d.loc[o,'redetection_rate'] for o in order],'-o',color='#999999',lw=.8,ms=3,alpha=.7)
pooled=[]
for o in order:
 d=g[g.pattern==o]; pooled.append(100*d.events.sum()/d.n.sum())
ax[0].plot(range(4),pooled,'-o',color=C['H'],lw=2.2,ms=6,label='Pooled')
for i,v in enumerate(pooled): ax[0].annotate(f'{v:.1f}%',(i,v),textcoords='offset points',xytext=(0,7),ha='center',fontsize=8)
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(labels,fontsize=7.5); ax[0].set_ylabel('Later redetection (%)'); ax[0].set_ylim(0,102); ax[0].set_title('A. Pre-vaccine detection history'); ax[0].legend(frameon=False)
x=np.arange(len(pids))
for s,lab,c,m in [('post','Post-vaccine count',C['post'],'o'),('M1_single','Single baseline',C['M1'],'s'),('H_count','Detection history',C['H'],'^'),('pav_history_pattern','Pavlova + history',C['pav'],'D')]:
 ax[1].plot(x,vals(s),'-'+m,color=c,label=lab,ms=4,lw=1.2)
ax[1].set_xticks(x); ax[1].set_xticklabels(pids,rotation=45,ha='right',fontsize=7.5); ax[1].set_ylabel('Leave-one-patient-out AUROC'); ax[1].set_ylim(.63,.80); ax[1].set_title('B. Activated clonotypes, by patient'); ax[1].legend(frameon=False,loc='lower right')
for a in ax: a.grid(axis='y',alpha=.25); a.spines[['top','right']].set_visible(False)
save(fig,'Figure_1')
# Fig2
pc=pd.read_csv(E/'pseudocount_curve.csv'); dec=pd.read_csv(E/'auroc_decomposition.csv')
fig,ax=plt.subplots(1,2,figsize=(7.2,3.2))
m=pc.groupby('c').mean(numeric_only=True)
ax[0].plot(m.index,m.fc_auc,'-o',color=C['fc'],label='Fold-change'); ax[0].axhline(m.post_auc.iloc[0],color=C['post'],lw=2,label='Post-vaccine count')
ax[0].set_xscale('log'); ax[0].set_xlabel('Pseudocount c'); ax[0].set_ylabel('Mean AUROC'); ax[0].set_title('A. Pseudocount sensitivity'); ax[0].legend(frameon=False); ax[0].set_ylim(.53,.70)
scores=['post','fc05','M1_single','H_indicators']; labs=['Post count','Fold-change\n(c=0.5)','Single\nbaseline','Detection\nhistory*']
a00=[dec[dec.score==s].A00.mean() for s in scores]
ax[1].bar(range(4),a00,color=[C['post'],'#B0B0B0',C['M1'],C['H']])
for i,v in enumerate(a00): ax[1].text(i,v+.008,f'{v:.3f}',ha='center',fontsize=8)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(labs,fontsize=7.5); ax[1].set_ylim(.55,.76); ax[1].set_ylabel('Mean A00 (within zero-reference stratum)'); ax[1].set_title('B. Information inside the dominant stratum')
for a in ax: a.grid(axis='y',alpha=.25); a.spines[['top','right']].set_visible(False)
save(fig,'Figure_2')
# Fig3
fig,ax=plt.subplots(1,2,figsize=(7.2,3.2))
Ks=[100,500,1000,5000]
for s,lab,c,mk in [('post','Post count',C['post'],'o'),('M1_single','Single baseline',C['M1'],'s'),('H_count','Detection history',C['H'],'^')]:
 y=[vals(s,f'hits{k}').mean()/k*100 for k in Ks]; ax[0].plot(Ks,y,'-'+mk,color=c,label=lab)
ax[0].set_xscale('log'); ax[0].set_xticks(Ks); ax[0].set_xticklabels(Ks); ax[0].set_xlabel('Panel size K'); ax[0].set_ylabel('Expected redetected in panel (%)'); ax[0].set_title('A. Panel yield (tie-expected)'); ax[0].legend(frameon=False)
cal=pd.read_csv(E/'calibration_by_patient.csv'); d=cal[cal.score=='ps_nodepth'].set_index('pid')
ax[1].plot([0,.23],[0,.23],'--',color='#888888')
ax[1].scatter([d.loc[p,'pred_mean'] for p in pids],[d.loc[p,'obs_rate'] for p in pids],color=C['H'],s=42,zorder=3)
offs={'P108':(-26,4),'P105':(4,-3),'P110':(5,-8),'P111':(5,4)}
for p in pids: ax[1].annotate(p,(d.loc[p,'pred_mean'],d.loc[p,'obs_rate']),textcoords='offset points',xytext=offs.get(p,(4,3)),fontsize=7)
ax[1].set_xlim(.03,.22); ax[1].set_ylim(.02,.23); ax[1].set_xlabel('Mean predicted probability'); ax[1].set_ylabel('Observed redetection rate'); ax[1].set_title('B. Per-sample structural calibration')
for a in ax: a.grid(alpha=.25); a.spines[['top','right']].set_visible(False)
save(fig,'Figure_3')
# S1 downsampling + null
ds=pd.read_csv(E/'downsampling_summary.csv'); sn=pd.read_csv(E/'sampling_null.csv')
fig,ax=plt.subplots(1,2,figsize=(7.2,3.2))
for s,lab,c in [('post','Post count',C['post']),('M1_single','Single baseline',C['M1']),('H_indicators','Detection history (indicators)',C['H'])]:
 y=[ds[(ds.score==s)&(ds.frac==f)].hits500_mean.mean() for f in [.25,.5,.75]]; ax[0].plot([25,50,75],y,'-o',color=c,label=lab)
ax[0].set_xlabel('Later depth retained (%)'); ax[0].set_ylabel('Mean expected top-500 hits'); ax[0].set_title('A. Later-sample downsampling'); ax[0].legend(frameon=False)
x=np.arange(len(pids)); sn=sn.set_index('pid')
ax[1].bar(x-.2,[sn.loc[p,'obs_delta_H_minus_post'] for p in pids],.4,color=C['H'],label='Observed')
ax[1].bar(x+.2,[sn.loc[p,'null_delta_mean'] for p in pids],.4,color='#999999',label='Sampling-null mean')
ax[1].axhline(0,color='black',lw=.8); ax[1].set_xticks(x); ax[1].set_xticklabels(pids,rotation=45,ha='right',fontsize=7.5); ax[1].set_ylabel('History minus post AUROC'); ax[1].set_title('B. Calibrated sampling null'); ax[1].legend(frameon=False)
for a in ax: a.grid(axis='y',alpha=.25); a.spines[['top','right']].set_visible(False)
save(fig,'Figure_S1')
print('figures done',pooled,a00)
