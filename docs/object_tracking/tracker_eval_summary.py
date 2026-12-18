import json, sys, numpy as np
O=sys.argv[1]
keys=['switches','temporary_swaps','transfers','new_id_after_gap','switches_per_100_matches','mean_consistent_run','matches_in_runs_ge_30','ambiguous_fraction','matched_fraction','IDF1']
for seq in ('mpt_5p_2','mpt_5p_5'):
    m=json.load(open(f'{O}/metrics_{seq}.json'))
    print('\n',seq)
    print('%-11s'%'tracker'+''.join('%13s'%k[:12] for k in keys))
    for t in ('byte3d','fg_nodepth','fg_depth'):
        rs=[m[f'trk_eval_{seq}_{t}_r{r}'] for r in (1,2,3)]
        row='%-11s'%t
        for k in keys:
            v=np.array([r[k] for r in rs],float)
            row+='%13s'%(f'{v.mean():.2f}±{v.std():.2f}' if v.mean()<10 else f'{v.mean():.1f}±{v.std():.1f}')
        print(row)
