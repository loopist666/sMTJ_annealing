import search as s
import confirmation as cf
from search import np,pd,json,OUT,C,time

def main():
    # A matched attribution check changes only the restart gate, not gain/period.
    frozen=json.loads((OUT/'confirmation_frozen.json').read_text())['parameters'];pars=frozen['hybrid_restart_unconditional']
    ptable=pd.read_csv(OUT/'confirmation_problems.csv');results=[]
    for n in [20,24]:
        z=np.load(OUT/f'confirmation_{n}_problems.npz');probs=[]
        for row in ptable[ptable.spins==n].itertuples():
            probs.append(dict(id=row.id,family=row.family,J=z[row.id+'_J'],h=z[row.id+'_h'],opt=row.opt,scale=1))
        for runs in [(3209,3214),(3219,3214)]:
            ii=s.inputs(probs,48,runs,813095)
            for method in ['hybrid_restart','hybrid_restart_unconditional','hybrid_restart_shuffled']:
                r=s.solve(cf.adapted(ii,method),method,pars);r['spins']=n;results.append(r)
    d=pd.concat(results,ignore_index=True);d.to_csv(OUT/'matched_gate_trials.csv.gz',index=False)
    s.summary(d).to_csv(OUT/'matched_gate_summary.csv',index=False)
    rng=np.random.default_rng(57144);ci=[]
    table=d.groupby(['problem','method']).success.mean().unstack()
    for a,b in [('hybrid_restart_unconditional','hybrid_restart'),('hybrid_restart','hybrid_restart_shuffled')]:
        delta=(table[a]-table[b]).to_numpy();bs=delta[rng.integers(0,len(delta),(3000,len(delta)))].mean(1)
        lo,hi=np.quantile(bs,[.025,.975]);ci.append(dict(target=a,reference=b,difference=delta.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(ci).to_csv(OUT/'matched_gate_intervals.csv',index=False)
    # Threshold and dead-time sensitivity: counts remain observation-dependent.
    rate=[];sig=s.F['quiet_increment_robust_sigma_uA']
    for mode in ['active','quiet']:
        for split in ['train','validation','test']:
            for run in C[split][mode]:
                dx=s.m.increment(s.m.series(run))
                for factor in [4,6,10,20]:
                    hit=abs(dx)>factor*sig;idx=np.flatnonzero(hit&~np.r_[False,hit[:-1]])
                    for refractory in [0,2,4]:
                        accepted=[];last=-100
                        for k in idx:
                            if k-last>=refractory:accepted.append(k);last=k
                        rate.append(dict(mode=mode,split=split,run=run,threshold_sigma=factor,threshold_uA=factor*sig,
                            dead_time_samples=refractory,events=len(accepted),rate_Hz=len(accepted)/(len(dx)*s.DT)))
    pd.DataFrame(rate).to_csv(OUT/'event_sensitivity.csv',index=False)
    # Earlier R4C4 records at the same -1 V bias, outside prepared-mode fitting domain.
    w=pd.read_csv(s.PREV/'window_states.csv');trainmeans={}
    for mode in ['active','quiet']:trainmeans[mode]=w[w.run.isin(C['train'][mode])].groupby('run').mean_abs_mA.mean().mean()
    boundary=(trainmeans['active']+trainmeans['quiet'])/2;used=set(sum([C[z][mode] for z in ['train','validation','test'] for mode in ['active','quiet']],[]))
    rows=[]
    for run,g in w[(w.voltage==-1)&(~w.run.isin(used))&(w.run!=3202)].groupby('run'):
        initial=g.sort_values('t_s').iloc[0].mean_abs_mA;mode='quiet' if initial>boundary else 'active'
        x=s.m.series(int(run));tt=s.m.TR[f't{int(run)}'];x=x[tt>=20]
        for name in ['gaussian_ar','jump_iid','hybrid_3']:
            rows.append(dict(run=run,inferred_mode=mode,initial_mean_mA=initial,boundary_mA=boundary,model=name,
                **s.m.score(s.FM[mode][name],x)))
    pd.DataFrame(rows).to_csv(OUT/'earlier_r4c4_stress.csv',index=False)
    # Normalized probability laws and valid output models; no theorem that bins are physical states.
    for mode,models in s.FM.items():
        for name,m in models.items():
            if 'transition' in m:
                assert np.allclose(m['transition'].sum(1),1)
                assert np.allclose(m['exit'].sum(1),1)
                assert (m['norm']>0).all() and (m['hazard']>0).all() and (m['hazard']<1).all()
            for mm in ([m['mix']] if 'mix' in m else m.get('mixes',[])):
                assert abs(sum(mm['weight'])-1)<1e-10 and (mm['sd']>0).all()
    (OUT/'diagnostic_verification.json').write_text(json.dumps(dict(matched_gate_parameters=pars,
        normalized_probabilities=True,earlier_R4C4_mode_rule='Mode inferred from observed first 10 s current, scoring starts after that window; this is an out-of-protocol stress test.',
        earlier_runs=len(set(r['run'] for r in rows)),event_counts_not_physical_flip_rates=True),indent=2))
    print(s.summary(d).round(5).to_string(index=False),flush=True);print(pd.DataFrame(ci).round(5).to_string(index=False),flush=True)
    print(pd.DataFrame(rows).groupby('model')[['nll','rmse_uA']].mean().round(4),flush=True)

if __name__=='__main__':main()
