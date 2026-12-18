"""Mean ± std over repeats per tracker and sequence, plus a summary chart."""
import json, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O=sys.argv[1]
T=['byte3d','fg_nodepth','fg_depth','fg_dyn','fg_edge','fg_dyn_edge']
L={'byte3d':'byte3d\n+shift+history','fg_nodepth':'FG','fg_depth':'FG\n+depth','fg_dyn':'FG\n+dynamics','fg_edge':'FG\n+edge','fg_dyn_edge':'FG+dynamics\n+edge'}
keys=['switches','temporary_swaps','transfers','new_id_after_gap','mean_consistent_run','matches_in_runs_ge_30','IDF1']
S={}
for seq in ('mpt_5p_2','mpt_5p_5'):
    m=json.load(open(f'{O}/metrics2_{seq}.json')); S[seq]={}
    print(f'\n{seq}'+(' (held out)' if seq=='mpt_5p_2' else ' (fitting)'))
    print('%-12s'%'tracker'+''.join('%15s'%k[:14] for k in keys))
    for t in T:
        rs=[m[f'trk_eval_{seq}_{t}_r{r}'] for r in (1,2,3)]
        S[seq][t]={k:np.array([r[k] for r in rs],float) for k in keys}
        print('%-12s'%t+''.join('%15s'%f'{S[seq][t][k].mean():.2f} ± {S[seq][t][k].std():.2f}' for k in keys))
fig,axes=plt.subplots(1,2,figsize=(13,4.2))
cols={'mpt_5p_2':'#2a6fdb','mpt_5p_5':'#e08a1e'}
x=np.arange(len(T)); w=0.38
for ax,(k,title) in zip(axes,[('switches','Id switches (lower is better)'),('mean_consistent_run','Mean consistent run [images] (higher is better)')]):
    for i,seq in enumerate(('mpt_5p_2','mpt_5p_5')):
        v=[S[seq][t][k] for t in T]
        ax.bar(x+(i-0.5)*w,[a.mean() for a in v],w-0.04,yerr=[a.std() for a in v],color=cols[seq],capsize=3,
               label=seq+(' (held out)' if seq=='mpt_5p_2' else ' (fitting)'))
    ax.set_xticks(x); ax.set_xticklabels([L[t] for t in T],fontsize=8); ax.set_title(title,fontsize=10)
    ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',color='#e5e5e5'); ax.set_axisbelow(True)
axes[0].legend(frameon=False,fontsize=8)
fig.text(0.5,0.005,'Mean ± std over 3 runs. No depth except "FG +depth". Scoring: claude_scratch/tracker_eval.py (helmet ground truth, ambiguous matches not judged).',ha='center',fontsize=7.5,color='#555')
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(f'{O}/compare_trackers.png',dpi=120)
