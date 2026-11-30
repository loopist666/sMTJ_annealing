"""Frozen context-dependent physical configuration selection, equal proposal budgets."""
import prepare as p
from prepare import OUT,ROOT,C,np,pd,json
import time,hashlib,itertools
BANK=json.loads((OUT/'source_bank.json').read_text());Z=np.load(OUT/'source_traces.npz')

def energies(J,h,s):return -.5*np.einsum('bij,bi,bj->b',J,s,s)-np.sum(h*s,axis=1)

def exact_energy(J,h):
    n=len(h);a=np.zeros(1<<n)
    for i in range(n):
        a[1<<i]=-h[i]
        for j in range(i):a[(1<<i)|(1<<j)]=-J[i,j]
    for b in range(n):
        k=1<<b;v=a.reshape(-1,2*k);left=v[:,:k].copy();v[:,:k]=left+v[:,k:];v[:,k:]=left-v[:,k:]
    index=int(a.argmin());s=1-2*((index>>np.arange(n))&1)
    assert abs(a[index]-(-.5*s@J@s-h@s))<1e-8
    return float(a[index])

def problems(split):
    probs=[];pack={};rows=[];n=C['spins']
    for f,fam in enumerate(C['families']):
        for k in range(C[split+'_per_family']):
            seed=C[split+'_problem_seed']+f*1000+k;rng=np.random.default_rng(seed)
            if fam=='weighted_maxcut':a=-rng.uniform(.25,2,(n,n))*(rng.random((n,n))<.5);h=np.zeros(n)
            else:a=rng.normal(size=(n,n))*(rng.random((n,n))<(1 if fam=='dense_glass' else .2));h=rng.normal(0,.2,n)
            J=np.triu(a,1)+np.triu(a,1).T;scale=float(np.median(np.sqrt((J*J).sum(1)+h*h)));J/=scale;h/=scale
            opt=exact_energy(J,h);bid=f'{split}_{fam}_{k:02d}';pack[bid+'_J']=J;pack[bid+'_h']=h
            for lam in C['energy_scales']:
                pid=bid+'_lambda'+str(lam);probs.append(dict(id=pid,base=bid,family=fam,lam=lam,J=J*lam,h=h*lam,opt=opt*lam))
                rows.append(dict(id=pid,base=bid,family=fam,energy_scale=lam,seed=seed,optimum=opt*lam,base_field_normalization=scale))
    np.savez_compressed(OUT/(split+'_problems.npz'),**pack);pd.DataFrame(rows).to_csv(OUT/(split+'_problems.csv'),index=False)
    return probs

def source(mode,split,size,key,window=(10,140)):
    keys=BANK['bank'][mode][split];rng=np.random.default_rng(key);which=np.arange(size)%len(keys);rng.shuffle(which)
    rr=np.empty((size,C['steps']));used=np.empty(size,object);offsets=np.empty(size,int)
    for j,name in enumerate(keys):
        x=Z[name+'_r'][(Z[name+'_t']>window[0])&(Z[name+'_t']<=window[1])];ix=np.flatnonzero(which==j)
        off=rng.integers(0,len(x)-C['steps']+1,len(ix));rr[ix]=x[off[:,None]+np.arange(C['steps'])];used[ix]=name;offsets[ix]=off
    return rr,used,offsets

def inputs(probs,starts,split,key):
    rng=np.random.default_rng(key);n=C['spins'];bs=len(probs)*starts
    ii={v:np.repeat(np.array([q[v] for q in probs]),starts,axis=0) for v in ['J','h','opt','lam','id','base','family']}
    ii.update(seed=np.tile(np.arange(starts),len(probs)),s0=rng.choice([-1.,1.],(bs,n)),sites=rng.integers(0,n,(C['steps'],bs)),exp=rng.exponential(size=(bs,C['steps'])),noise={})
    for j,mode in enumerate(C['primary_modes']):ii['noise'][mode]=source(mode,split,bs,key+400+j)
    return ii

def solve(ii,theta,method,restart=0):
    J,h=ii['J'],ii['h'];s=ii['s0'].copy();B=len(s);ix=np.arange(B);field=np.einsum('bij,bj->bi',J,s)+h
    E=energies(J,h,s);best=E.copy();beststate=s.copy();last=np.zeros(B,int);nrestart=np.zeros(B,int);first=np.full(B,-1,int)
    first[abs(best-ii['opt'])<1e-9]=0;rng=np.random.default_rng(133272)
    for t in range(C['steps']):
        mask=(t-last>=restart) if restart else np.zeros(B,bool)
        if mask.any():
            s[mask]=rng.choice([-1.,1.],(mask.sum(),s.shape[1]));field[mask]=np.einsum('bij,bj->bi',J[mask],s[mask])+h[mask]
            E[mask]=energies(J[mask],h[mask],s[mask]);last[mask]=t;nrestart+=mask
            better=E<best-1e-11;best[better]=E[better];beststate[better]=s[better]
        site=ii['sites'][t];old=s[ix,site].copy();dE=2*old*field[ix,site];take=dE<=theta[:,t]
        delta=-2*old*take;s[ix,site]+=delta;field+=J[ix,:,site]*delta[:,None];E+=dE*take
        better=E<best-1e-11;best[better]=E[better];beststate[better]=s[better];last[better]=t
        hit=(first<0)&(abs(best-ii['opt'])<1e-8*ii['lam']);first[hit]=t+1
    assert np.max(abs(E-energies(J,h,s)))<1e-7
    assert np.max(abs(best-energies(J,h,beststate)))<1e-7
    assert np.min(best-ii['opt'])>-1e-7
    return pd.DataFrame(dict(method=method,problem=ii['id'],base=ii['base'],family=ii['family'],energy_scale=ii['lam'],seed=ii['seed'],
        best_energy=best,optimum=ii['opt'],gap=np.maximum(0,(best-ii['opt'])/abs(ii['opt'])),success=first>=0,first_hit=first,
        final_success=abs(E-ii['opt'])<1e-8*ii['lam'],restarts=nrestart))

def scored(ii,mode,g,method=None):
    th=2*g*abs(ii['noise'][mode][0])/BANK['reference_sigma_uA'];d=solve(ii,th,method or mode)
    d['source_record']=ii['noise'][mode][1];d['source_offset']=ii['noise'][mode][2];d['gain']=g
    return d

def summarize(d,by=['method']):
    return d.groupby(by).agg(trials=('success','size'),success=('success','mean'),gap=('gap','mean'),final_success=('final_success','mean')).reset_index()

def choices(d,contexts):
    score=summarize(d,contexts+['method']).sort_values(['gap','success'],ascending=[True,False])
    if not contexts:return str(score.iloc[0].method)
    return score.groupby(contexts).head(1)[contexts+['method']].to_dict('records')

def policy(d,rules,name,contexts):
    if isinstance(rules,str):chosen=d[d.method==rules].copy()
    else:
        rule=pd.DataFrame(rules);chosen=d.merge(rule,on=contexts+['method'],how='inner')
    chosen['source_config']=chosen.method;chosen['method']=name;return chosen

def main():
    started=time.perf_counter();digest=hashlib.sha256((OUT/'config.json').read_bytes()).hexdigest()
    probs=problems('train');ii=inputs(probs,C['train_starts'],'validation',834120);search=[];cache={}
    for g in C['shared_gain_grid']:
        allm=[]
        for mode in C['primary_modes']:
            d=scored(ii,mode,g);row=summarize(d).iloc[0].to_dict();row['gain']=g;search.append(row);allm.append(d)
        cache[g]=pd.concat(allm);print('GAIN',g,round(min(x['gap'] for x in search if x['gain']==g),5),flush=True)
    # Give best-fixed and conditional configurations the exact same global interface gain.
    winner=min(search,key=lambda r:(r['gap'],-r['success']));gain=winner['gain'];val=cache[gain]
    frozen=dict(global_gain=gain,best_fixed=choices(val,[]),scale_selector=choices(val,['energy_scale']),
        context_selector=choices(val,['family','energy_scale']),family_selector=choices(val,['family']),
        prepared_fixed=choices(val[val.method.str.startswith('prepared')],[]),prepared_scale_selector=choices(val[val.method.str.startswith('prepared')],['energy_scale']),
        cycle_fixed=choices(val[val.method.str.startswith('cycle')],[]),cycle_scale_selector=choices(val[val.method.str.startswith('cycle')],['energy_scale']),
        config_sha256=digest,selection='Validation sources and training instances only; test instances generated after this file is written.')
    pd.DataFrame(search).to_csv(OUT/'gain_search.csv',index=False);val.to_csv(OUT/'validation_trials.csv.gz',index=False)
    # Adjustable electronics on one fixed physical source is a necessary comparator.
    gains=[];gain_candidates=[]
    for mult in C['software_gain_grid']:
        name='gain_'+str(mult);d=scored(ii,'cycle_negative',gain*mult,name);gain_candidates.append(d)
        row=summarize(d).iloc[0].to_dict();row['gain_multiplier']=mult;gains.append(row)
    gd=pd.concat(gain_candidates);frozen['gain_fixed']=choices(gd,[]);frozen['gain_scale_selector']=choices(gd,['energy_scale']);frozen['gain_context_selector']=choices(gd,['family','energy_scale'])
    pd.DataFrame(gains).to_csv(OUT/'software_gain_search.csv',index=False)
    # Well-scaled software annealer and a restart control; their cost contains no new device read.
    sa=[]
    for start in [.1,.3,1.,3.]:
        for endratio in [.001,.01,.1]:
            th=ii['lam'][:,None]*start*endratio**np.linspace(0,1,C['steps'])[None,:]*ii['exp']
            d=solve(ii,th,'sa');sa.append(dict(start=start,endratio=endratio,gap=d.gap.mean(),success=d.success.mean()))
    frozen['sa']=min(sa,key=lambda x:(x['gap'],-x['success']));pd.DataFrame(sa).to_csv(OUT/'sa_search.csv',index=False)
    (OUT/'frozen_policy.json').write_text(json.dumps(frozen,indent=2))
    print('FROZEN',json.dumps(frozen),flush=True);del ii,cache,gain_candidates,gd
    probs=problems('test');ii=inputs(probs,C['test_starts'],'test',834121);test=[]
    for mode in C['primary_modes']:
        d=scored(ii,mode,gain);test.append(d);print('TEST',mode,round(d.success.mean(),4),round(d.gap.mean(),5),flush=True)
    physical=pd.concat(test);physical.to_csv(OUT/'physical_test_trials.csv.gz',index=False)
    # Only evaluate software gain candidates selected by training, plus the globally fixed comparator.
    needed=set(r['method'] for r in frozen['gain_scale_selector']+frozen['gain_context_selector'])|{frozen['gain_fixed']};gs=[]
    for name in sorted(needed):gs.append(scored(ii,'cycle_negative',gain*float(name[5:]),name))
    gs=pd.concat(gs);gs.to_csv(OUT/'software_gain_test_trials.csv.gz',index=False)
    outputs=[]
    for rule,name,ctx in [('best_fixed','best_fixed',[]),('scale_selector','select_by_scale',['energy_scale']),('context_selector','select_by_context',['family','energy_scale']),
                         ('family_selector','select_by_family',['family']),('prepared_fixed','prepared_fixed',[]),('prepared_scale_selector','prepared_select_by_scale',['energy_scale']),
                         ('cycle_fixed','cycle_fixed',[]),('cycle_scale_selector','cycle_select_by_scale',['energy_scale'])]:
        outputs.append(policy(physical,frozen[rule],name,ctx))
    for rule,name,ctx in [('gain_fixed','gain_fixed',[]),('gain_scale_selector','gain_select_by_scale',['energy_scale']),('gain_context_selector','gain_select_by_context',['family','energy_scale'])]:outputs.append(policy(gs,frozen[rule],name,ctx))
    outputs.append(solve(ii,np.zeros_like(ii['exp']),'greedy'));outputs.append(solve(ii,np.zeros_like(ii['exp']),'stagnation_restart',64))
    par=frozen['sa'];th=ii['lam'][:,None]*par['start']*par['endratio']**np.linspace(0,1,C['steps'])[None,:]*ii['exp'];outputs.append(solve(ii,th,'sa'))
    # Report an optimistic hindsight ceiling, explicitly excluded from policy validation.
    oracle=choices(physical,['family','energy_scale']);outputs.append(policy(physical,oracle,'test_oracle_not_deployable',['family','energy_scale']))
    allout=pd.concat(outputs,ignore_index=True);allout.to_csv(OUT/'policy_test_trials.csv.gz',index=False)
    for name,by in [('policy_summary',['method']),('policy_by_scale',['method','energy_scale']),('policy_by_family',['method','family']),('policy_by_context',['method','family','energy_scale'])]:summarize(allout,by).to_csv(OUT/(name+'.csv'),index=False)
    summarize(physical,['method','family','energy_scale']).to_csv(OUT/'physical_response_surface.csv',index=False)
    summarize(val,['method','family','energy_scale']).to_csv(OUT/'validation_response_surface.csv',index=False)
    interval=[];rng=np.random.default_rng(59117)
    for a,b in [('select_by_scale','best_fixed'),('select_by_context','best_fixed'),('select_by_context','select_by_scale'),('select_by_family','best_fixed'),
                ('prepared_select_by_scale','prepared_fixed'),('cycle_select_by_scale','cycle_fixed'),('select_by_context','gain_select_by_context'),('select_by_context','sa'),('select_by_context','stagnation_restart')]:
        for metric in ['success','gap']:
            # All scaled copies of the same graph stay in one bootstrap cluster.
            t=allout[allout.method.isin([a,b])].groupby(['base','method'])[metric].mean().unstack();delta=(t[a]-t[b]).to_numpy()
            boot=delta[rng.integers(0,len(delta),(C['bootstrap_repetitions'],len(delta)))].mean(1);lo,hi=np.quantile(boot,[.025,.975])
            interval.append(dict(target=a,reference=b,metric=metric,difference=delta.mean(),ci_low=lo,ci_high=hi,independent_graph_clusters=len(delta)))
    pd.DataFrame(interval).to_csv(OUT/'paired_intervals.csv',index=False)
    assert hashlib.sha256((OUT/'config.json').read_bytes()).hexdigest()==digest
    (OUT/'verification.json').write_text(json.dumps(dict(config_unchanged=True,energy_updates_verified=True,best_spins_verified=True,test_generated_after_policy_freeze=True,
        n_test_base_graphs=C['test_per_family']*len(C['families']),n_scaled_test_problems=len(probs),steps=C['steps'],elapsed_s=time.perf_counter()-started),indent=2))
    print(summarize(allout).sort_values('gap').round(5).to_string(index=False),flush=True)

if __name__=='__main__':main()
