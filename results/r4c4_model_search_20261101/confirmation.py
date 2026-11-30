"""Secondary attribution controls; newly generated confirmation problems after freezing."""
import search as s
from search import np,pd,json,time,OUT,C,itertools
ADDED=['stagnation_greedy','hybrid_restart_unconditional','hybrid_restart_shuffled','hybrid_restart_surrogate','hybrid_restart_ar']
BASE=['restart','sa','amplitude','hybrid_restart','amplitude_restart','physical_switch','synthetic_selected']

def adapted(ii,method):
    out=ii.copy()
    if method=='hybrid_restart_surrogate':out['active']=ii['synthetic_selected']
    elif method=='hybrid_restart_ar':out['active']=ii['synthetic_ar']
    elif method=='hybrid_restart_shuffled':
        rng=np.random.default_rng(291333);ranks=rng.random(ii['active']['event'].shape)
        out['gate_event']=np.take_along_axis(ii['active']['event'],np.argsort(ranks,axis=1),axis=1)
        assert np.array_equal(out['gate_event'].sum(1),ii['active']['event'].sum(1))
    return out

def main():
    config=dict(status='Secondary attribution controls after main results; physical data are reused.',
        added=ADDED,controls='Remove event gate, shuffle only restart gate preserving counts, replace complete source by fitted hybrid or Gaussian AR, and greedy stagnation restart.',
        confirmation_sizes={20:24,24:12},instances_per_family={20:8,24:4},software_starts=48,
        seed_base=3150100,source_pairs=[[3209,3214],[3219,3214]],steps=2048,
        selection='Validation traces + original training problems; frozen before generating confirmation problems.')
    (OUT/'confirmation_config.json').write_text(json.dumps(config,indent=2))
    train=s.problems('train',C['train_instances_per_family']);train_inputs=[s.inputs(train,24,runs,813093) for runs in [(3208,3201),(3218,3213)]]
    choices=json.loads((OUT/'frozen_solver.json').read_text())['parameters'];rows=[]
    for method in ADDED:
        grid=[dict(period=p) for p in [32,64,128]] if method=='stagnation_greedy' else [dict(gain=g,period=p) for g,p in itertools.product(C['gains'],C['restart_periods'])]
        prepared=[adapted(ii,method) for ii in train_inputs];candidates=[]
        for pars in grid:
            d=pd.concat([s.solve(ii,method,pars) for ii in prepared]);row=dict(method=method,parameters=json.dumps(pars,sort_keys=True),gap=d.gap.mean(),success=d.success.mean())
            rows.append(row);candidates.append(row)
        best=min(candidates,key=lambda x:(x['gap'],-x['success']));choices[method]=json.loads(best['parameters']);print('CONTROL TUNED',best,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'control_search.csv',index=False)
    rank=pd.concat([pd.read_csv(OUT/'solver_validation_ranking.csv'),pd.DataFrame(rows).sort_values(['gap','success'],ascending=[True,False]).groupby('method').head(1)]).sort_values('gap')
    rank.to_csv(OUT/'expanded_validation_ranking.csv',index=False)
    frozen=dict(parameters=choices,selected_overall=rank.iloc[0].method,config=config)
    (OUT/'confirmation_frozen.json').write_text(json.dumps(frozen,indent=2))
    del train_inputs
    all_results=[];timings=[];problem_rows=[]
    for n,count in [(20,8),(24,4)]:
        problems=[];pack={};t=time.perf_counter()
        for fi,fam in enumerate(C['families']):
            for k in range(count):
                seed=config['seed_base']+n*10000+fi*1000+k
                J,h,opt,scale=s.old.problem(fam,seed,n);pid=f'confirmation_{n}_{fam}_{k:02d}'
                problems.append(dict(id=pid,family=fam,seed=seed,J=J,h=h,opt=opt,scale=scale));pack[pid+'_J']=J;pack[pid+'_h']=h
                problem_rows.append(dict(id=pid,spins=n,family=fam,seed=seed,opt=opt))
        np.savez_compressed(OUT/f'confirmation_{n}_problems.npz',**pack)
        print('EXACT PROBLEMS',n,len(problems),'seconds',time.perf_counter()-t,flush=True)
        for runs in config['source_pairs']:
            ii=s.inputs(problems,48,runs,813095)
            for method in BASE+ADDED:
                pp=adapted(ii,method);d=s.solve(pp,method,choices[method]);d['spins']=n;all_results.append(d)
                print('CONFIRM',n,runs[0],method,round(d.success.mean(),4),flush=True)
            if n==20 and runs[0]==3219:
                small=s.one_input(ii)
                for method in ADDED:
                    pp=adapted(small,method);elapsed=[]
                    for rep in range(7):
                        t=time.perf_counter();s.solve(pp,method,choices[method]);elapsed.append(time.perf_counter()-t)
                    timings.append(dict(method=method,median_s=np.median(elapsed),repeats=7))
    d=pd.concat(all_results,ignore_index=True);d.to_csv(OUT/'confirmation_trials.csv.gz',index=False)
    s.summary(d).to_csv(OUT/'confirmation_summary.csv',index=False)
    pd.concat([s.summary(g).assign(spins=n) for n,g in d.groupby('spins')]).to_csv(OUT/'confirmation_by_size.csv',index=False)
    pd.concat([s.summary(g).assign(active_run=n) for n,g in d.groupby('active_run')]).to_csv(OUT/'confirmation_by_trace.csv',index=False)
    pd.DataFrame(timings).to_csv(OUT/'control_runtime.csv',index=False);pd.DataFrame(problem_rows).to_csv(OUT/'confirmation_problems.csv',index=False)
    comparisons=[];rng=np.random.default_rng(4359)
    for target in ['hybrid_restart',frozen['selected_overall']]:
        for metric in ['success','gap']:
            tab=d.groupby(['problem','method'])[metric].mean().unstack()
            for ref in tab.columns:
                v=(tab[target]-tab[ref]).to_numpy();bs=v[rng.integers(0,len(v),(3000,len(v)))].mean(1);lo,hi=np.quantile(bs,[.025,.975])
                comparisons.append(dict(target=target,reference=ref,metric=metric,difference=v.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(comparisons).to_csv(OUT/'confirmation_intervals.csv',index=False)
    print('SELECTED',frozen['selected_overall'],flush=True);print(s.summary(d).sort_values('gap').round(5).to_string(index=False),flush=True)

if __name__=='__main__':main()
