"""Secondary study: genuine topology/field changes at fixed typical local energy scale."""
import benchmark as b
from benchmark import OUT,C,np,pd,json,time
CONFIG={'scope':'Secondary design after primary scale results, frozen before new structural graphs. Previously inspected physical records reused.',
 'densities':[.15,.5,1.], 'field_ratios':[0.,.3,1.,3.], 'energy_scale':.1,
 'train_per_context':6,'test_per_context':12,'train_seed':7110100,'test_seed':8110100,
 'n':20,'steps':512,'global_gain':1.,'train_starts':32,'test_starts':64,
 'definition':'Sparse Gaussian signed couplings; h_i = ratio * sqrt(sum_j J_ij^2) * Normal(0,1). Normalize J,h together by median RMS local field; multiply by fixed 0.1.'}

def make(split):
    probs=[];rows=[];pack={};n=CONFIG['n']
    for a,density in enumerate(CONFIG['densities']):
        for c,field in enumerate(CONFIG['field_ratios']):
            family=f'p{density}_h{field}'
            for k in range(CONFIG[split+'_per_context']):
                seed=CONFIG[split+'_seed']+a*10000+c*1000+k;rng=np.random.default_rng(seed)
                x=rng.normal(size=(n,n))*(rng.random((n,n))<density);J=np.triu(x,1)+np.triu(x,1).T
                h=field*np.sqrt((J*J).sum(1))*rng.normal(size=n);scale=np.median(np.sqrt((J*J).sum(1)+h*h))
                J*=CONFIG['energy_scale']/scale;h*=CONFIG['energy_scale']/scale;opt=b.exact_energy(J,h)
                pid=f'{split}_{family}_{k:02d}';q=dict(id=pid,base=pid,family=family,lam=CONFIG['energy_scale'],J=J,h=h,opt=opt);probs.append(q)
                rows.append(dict(problem=pid,family=family,density=density,field_ratio=field,seed=seed,optimum=opt));pack[pid+'_J']=J;pack[pid+'_h']=h
    pd.DataFrame(rows).to_csv(OUT/f'structure_{split}_problems.csv',index=False);np.savez_compressed(OUT/f'structure_{split}_problems.npz',**pack)
    return probs

def main():
    (OUT/'structure_config.json').write_text(json.dumps(CONFIG,indent=2));started=time.perf_counter()
    pp=make('train');ii=b.inputs(pp,CONFIG['train_starts'],'validation',936201);vals=[]
    for mode in C['primary_modes']:vals.append(b.scored(ii,mode,CONFIG['global_gain']))
    val=pd.concat(vals);val.to_csv(OUT/'structure_validation_trials.csv.gz',index=False)
    fixed=b.choices(val,[]);selector=b.choices(val,['family'])
    # Fit family-conditioned gain on a single fixed negative-bias physical source.
    gg=[]
    for g in C['software_gain_grid']:gg.append(b.scored(ii,'cycle_negative',CONFIG['global_gain']*g,'gain_'+str(g)))
    gs=pd.concat(gg);gainselector=b.choices(gs,['family']);gainfixed=b.choices(gs,[])
    sa=[]
    for t in [.1,.3,1.,3.]:
        for e in [.001,.01,.1]:
            d=b.solve(ii,ii['lam'][:,None]*t*e**np.linspace(0,1,C['steps'])[None,:]*ii['exp'],'sa')
            sa.append(dict(start=t,endratio=e,gap=d.gap.mean(),success=d.success.mean()))
    frozen=dict(fixed=fixed,selector=selector,gainfixed=gainfixed,gainselector=gainselector,sa=min(sa,key=lambda x:(x['gap'],-x['success'])),
        stage='Frozen before test structural graphs are generated.')
    (OUT/'structure_frozen.json').write_text(json.dumps(frozen,indent=2));print('FROZEN',json.dumps(frozen),flush=True)
    del ii,vals,gg,gs
    pp=make('test');ii=b.inputs(pp,CONFIG['test_starts'],'test',936202);rows=[]
    for mode in C['primary_modes']:
        d=b.scored(ii,mode,CONFIG['global_gain']);rows.append(d);print('STRUCTURE',mode,d.success.mean(),flush=True)
    measured=pd.concat(rows);measured.to_csv(OUT/'structure_physical_test.csv.gz',index=False)
    out=[b.policy(measured,fixed,'best_fixed',[]),b.policy(measured,selector,'select_by_structure',['family'])]
    for method in sorted(set(r['method'] for r in gainselector)|{gainfixed}):
        rows.append(b.scored(ii,'cycle_negative',CONFIG['global_gain']*float(method[5:]),method))
    gains=pd.concat(rows[4:]);out+=[b.policy(gains,gainselector,'gain_select_by_structure',['family']),b.policy(gains,gainfixed,'gain_fixed',[])]
    out.append(b.solve(ii,np.zeros_like(ii['exp']),'greedy'));out.append(b.solve(ii,np.zeros_like(ii['exp']),'stagnation_restart',64))
    s=frozen['sa'];th=ii['lam'][:,None]*s['start']*s['endratio']**np.linspace(0,1,C['steps'])[None,:]*ii['exp'];out.append(b.solve(ii,th,'sa'))
    out.append(b.policy(measured,b.choices(measured,['family']),'test_oracle_not_deployable',['family']))
    out=pd.concat(out);out.to_csv(OUT/'structure_policy_trials.csv.gz',index=False)
    b.summarize(out).to_csv(OUT/'structure_summary.csv',index=False)
    b.summarize(out,['method','family']).to_csv(OUT/'structure_by_context.csv',index=False)
    b.summarize(measured,['method','family']).to_csv(OUT/'structure_response_surface.csv',index=False)
    rng=np.random.default_rng(69131);interval=[]
    for other in ['best_fixed','gain_select_by_structure','sa','stagnation_restart']:
        for metric in ['success','gap']:
            t=out[out.method.isin(['select_by_structure',other])].groupby(['problem','method'])[metric].mean().unstack();dd=(t['select_by_structure']-t[other]).to_numpy()
            boot=dd[rng.integers(0,len(dd),(4000,len(dd)))].mean(1);lo,hi=np.quantile(boot,[.025,.975]);interval.append(dict(reference=other,metric=metric,difference=dd.mean(),ci_low=lo,ci_high=hi,graphs=len(dd)))
    pd.DataFrame(interval).to_csv(OUT/'structure_intervals.csv',index=False)
    print(b.summarize(out).sort_values('gap').round(5).to_string(index=False),flush=True);print('elapsed',time.perf_counter()-started,flush=True)

if __name__=='__main__':main()
