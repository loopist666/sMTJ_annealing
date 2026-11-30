"""Paired source-to-Ising mappings, fresh problems, frozen validation selection."""
import models as m
from models import OUT,ROOT,PREV,C,DT,np,pd,json,time,plt
import sys,itertools,hashlib
sys.path.insert(0,str(PREV));import benchmark as old
F=json.loads((OUT/'feature_calibration.json').read_text())
FM=m.load_models();SELECTED=json.loads((OUT/'selected_source_model.json').read_text())['model']
METHODS=['greedy','restart','sa','amplitude','jump_amplitude','event_only','event_rate','multistate',
 'hybrid','hybrid_adaptive','hybrid_restart','amplitude_restart','software_cooling','physical_switch','synthetic_selected','synthetic_ar']
LABELS={'greedy':'Greedy','restart':'Restarted greedy','sa':'Simulated annealing','amplitude':'Residual amplitude',
 'jump_amplitude':'Jump amplitude','event_only':'Event pulses','event_rate':'Event rate envelope','multistate':'Quantized multi-state',
 'hybrid':'Amplitude + jump + rate','hybrid_adaptive':'Hybrid + adaptive gain','hybrid_restart':'Hybrid + event/stagnation restart',
 'amplitude_restart':'Amplitude + stagnation restart','software_cooling':'Amplitude + software cooling',
 'physical_switch':'Measured active -> quiet','synthetic_selected':'Selected source surrogate','synthetic_ar':'Gaussian AR surrogate'}

def features(x):
    single=x.ndim==1
    if single:x=x[None,:]
    dx=np.zeros_like(x);dx[:,1:]=x[:,1:]-np.exp(-DT/2)*x[:,:-1]
    hit=abs(dx)>F['event_threshold_uA'];event=hit&~np.c_[np.zeros(len(x),bool),hit[:,:-1]]
    ff={'amp':abs(x)/F['active_residual_sigma_uA'],'jump':abs(dx)/F['active_increment_rms_uA'],'event':event.astype(float)}
    for tau in C['rate_taus_s']+[2.0]:
        alpha=-np.expm1(-DT/tau);v=np.zeros(len(x));a=np.zeros(len(x));rate=np.empty_like(x);activity=np.empty_like(x)
        for k in range(x.shape[1]):
            v+=alpha*(event[:,k]-v);a+=alpha*(ff['amp'][:,k]-a);rate[:,k]=v;activity[:,k]=a
        ff[f'rate{tau}']=rate/max(1e-9,F['active_event_start_probability'])
        if tau==2:ff['activity']=activity
    for k in C['state_counts']:
        states=np.searchsorted(F['state_amplitude_cuts'][str(k)],abs(x));ff[f'state{k}']=np.array(F['state_amplitudes'][str(k)])[states]
    return {k:v[0] if single else v for k,v in ff.items()}

def problems(split,count):
    out=[];pack={}
    for fi,family in enumerate(C['families']):
        for k in range(count):
            seed=C['train_problem_seed' if split=='train' else 'test_problem_seed']+fi*1000+k
            J,h,opt,scale=old.problem(family,seed,C['spins']);pid=f'{split}_{family}_{k:02d}'
            out.append(dict(id=pid,family=family,seed=seed,J=J,h=h,opt=opt,scale=scale));pack[pid+'_J']=J;pack[pid+'_h']=h
    np.savez_compressed(OUT/f'{split}_problems.npz',**pack)
    pd.DataFrame([{k:v for k,v in p.items() if k not in ['J','h']} for p in out]).to_csv(OUT/f'{split}_problems.csv',index=False)
    return out

def inputs(probs,seeds,runs,key):
    B=len(probs)*seeds;n=len(probs[0]['h']);steps=C['steps'];rng=np.random.default_rng(key)
    out={'J':np.repeat(np.array([p['J'] for p in probs]),seeds,axis=0),
        'h':np.repeat(np.array([p['h'] for p in probs]),seeds,axis=0),'opt':np.repeat([p['opt'] for p in probs],seeds),
        's0':rng.choice([-1.,1.],(B,n)),'sites':rng.integers(0,n,(steps,B)),
        'pid':np.repeat([p['id'] for p in probs],seeds),'family':np.repeat([p['family'] for p in probs],seeds),
        'seed':np.tile(np.arange(seeds),len(probs)),'active_run':runs[0],'quiet_run':runs[1],
        'exp':rng.exponential(size=(B,steps))}
    rng=np.random.default_rng(key+901)
    for mode,run in zip(['active','quiet'],runs):
        x=m.series(run);ff=features(x);offset=rng.integers(0,len(x)-steps+1,B);indices=offset[:,None]+np.arange(steps)
        out[mode]={k:v[indices] for k,v in ff.items()};out[mode+'_offset']=offset
    for name,model in [('selected',SELECTED),('ar','gaussian_ar')]:
        x=m.generate(FM['active'][model],rng,B,steps+128)
        out['synthetic_'+name]={k:v[:,128:] for k,v in features(x).items()}
    return out

def threshold(method,p,ii,steps):
    g=p.get('gain',1);a=ii['active'];amp=a['amp'][:,:steps];jump=a['jump'][:,:steps]
    if method in ['greedy','restart','stagnation_greedy']:return np.zeros_like(amp)
    if method=='sa':
        temp=p['start']*(p['end']/p['start'])**(np.linspace(0,1,steps)**p['power'])
        return ii['exp'][:,:steps]*temp
    if method in ['amplitude','amplitude_restart']:v=amp
    elif method=='jump_amplitude':v=jump
    elif method=='event_only':v=a['event'][:,:steps]
    elif method=='event_rate':v=a[f'rate{p["tau"]}'][:,:steps]
    elif method=='multistate':v=a[f'state{p["states"]}'][:,:steps]
    elif method in ['hybrid','hybrid_adaptive','hybrid_restart','hybrid_restart_unconditional','hybrid_restart_shuffled','hybrid_restart_surrogate','hybrid_restart_ar']:
        w=p.get('weight',.5);v=(1-w)*amp+w*jump*(.5+.5*np.clip(a['rate1'][:,:steps],0,2))
        if method=='hybrid_adaptive':v*=np.clip(.625/np.maximum(a['activity'][:,:steps],.02),.25,4)
    elif method=='software_cooling':v=amp*.04**(np.linspace(0,1,steps)**p['power'])
    elif method=='physical_switch':
        cut=round(p['fraction']*steps);v=np.c_[amp[:,:cut],ii['quiet']['amp'][:,cut:steps]]
    elif method in ['synthetic_selected','synthetic_ar']:v=ii[method]['amp'][:,:steps]
    else:raise ValueError(method)
    return 2*g*v

def solve(ii,method,pars,steps=None,keep_states=False):
    steps=steps or C['steps'];th=threshold(method,pars,ii,steps);J=ii['J'];h=ii['h'];s=ii['s0'].copy()
    field=np.einsum('bij,bj->bi',J,s)+h;E=old.energies(J,h,s);best=E.copy();beststate=s.copy()
    B=len(s);idx=np.arange(B);last=np.zeros(B,int);restarts=np.zeros(B,int);ups=np.zeros(B,int);accepts=np.zeros(B,int)
    rng=np.random.default_rng(3183791);first=np.full(B,-1,int);first[best-ii['opt']<1e-8]=0
    for k in range(steps):
        mask=np.zeros(B,bool)
        if method=='restart' and k>0 and k%pars['period']==0:mask[:]=True
        elif method in ['hybrid_restart','amplitude_restart','stagnation_greedy','hybrid_restart_unconditional','hybrid_restart_shuffled','hybrid_restart_surrogate','hybrid_restart_ar']:
            mask=(k-last>=pars['period'])
            if method in ['hybrid_restart','hybrid_restart_shuffled','hybrid_restart_surrogate','hybrid_restart_ar']:mask&=ii.get('gate_event',ii['active']['event'])[:,k]>0
        if mask.any():
            s[mask]=rng.choice([-1.,1.],(mask.sum(),s.shape[1]));field[mask]=np.einsum('bij,bj->bi',J[mask],s[mask])+h[mask]
            E[mask]=old.energies(J[mask],h[mask],s[mask]);restarts+=mask;last[mask]=k
            better=E<best-1e-9;best[better]=E[better];beststate[better]=s[better]
        sites=ii['sites'][k];prev=s[idx,sites].copy();de=2*prev*field[idx,sites]
        take=de<=th[:,k];delta=-2*prev*take;s[idx,sites]+=delta;field+=J[idx,:,sites]*delta[:,None];E+=de*take
        better=E<best-1e-9;best[better]=E[better];beststate[better]=s[better];last[better]=k
        accepts+=take;ups+=take&(de>0);found=(first<0)&(best-ii['opt']<1e-8);first[found]=k+1
    assert np.max(abs(old.energies(J,h,s)-E))<1e-8
    assert np.max(abs(old.energies(J,h,beststate)-best))<1e-8
    assert np.min(best-ii['opt'])>-1e-8
    result=pd.DataFrame(dict(method=method,problem=ii['pid'],family=ii['family'],seed=ii['seed'],
        active_run=ii['active_run'],quiet_run=ii['quiet_run'],steps=steps,best_energy=best,final_energy=E,optimum=ii['opt'],
        gap=np.maximum(0,best-ii['opt'])/np.maximum(1,abs(ii['opt'])),success=best-ii['opt']<1e-8,
        final_success=E-ii['opt']<1e-8,first_hit_step=first,restarts=restarts,uphill_accepts=ups,accepted=accepts))
    return (result,beststate) if keep_states else result

def grid(method):
    G=C['gains']
    if method=='greedy':return [{}]
    if method=='restart':return [dict(period=k) for k in C['restart_periods']]
    if method=='sa':return [dict(start=s,end=e,power=p) for s,e,p in itertools.product([.5,1,2,4,8],[.003,.03,.1],[.5,1,2])]
    options={'event_rate':('tau',C['rate_taus_s']),'multistate':('states',C['state_counts']),
        'hybrid':('weight',C['hybrid_weights']),'hybrid_adaptive':('weight',C['hybrid_weights']),
        'hybrid_restart':('period',C['restart_periods']),'amplitude_restart':('period',C['restart_periods']),
        'software_cooling':('power',[.5,1,2]),'physical_switch':('fraction',C['switch_fractions'])}
    if method in options:
        k,values=options[method];return [dict(gain=g,**{k:v}) for g,v in itertools.product(G,values)]
    return [dict(gain=g) for g in G]

def summary(d):
    return d.groupby('method').agg(trials=('success','size'),success=('success','mean'),final_success=('final_success','mean'),gap=('gap','mean'),
        mean_restarts=('restarts','mean'),mean_uphill=('uphill_accepts','mean')).reset_index()

def one_input(ii,index=0):
    out={}
    for k,v in ii.items():
        if isinstance(v,dict):out[k]={a:b[index:index+1] for a,b in v.items()}
        elif isinstance(v,np.ndarray):out[k]=v[:,index:index+1] if k=='sites' else v[index:index+1]
        else:out[k]=v
    return out

def main():
    start=time.perf_counter();old.verification()
    prehash=hashlib.sha256((OUT/'config.json').read_bytes()).hexdigest()
    train=problems('train',C['train_instances_per_family']);inputs_train=[inputs(train,C['train_software_starts'],runs,813093) for runs in [(3208,3201),(3218,3213)]]
    choices={};search=[];ranks=[]
    for method in METHODS:
        candidates=[]
        for pars in grid(method):
            dd=pd.concat([solve(ii,method,pars) for ii in inputs_train],ignore_index=True)
            row=dict(method=method,parameters=json.dumps(pars,sort_keys=True),gap=float(dd.gap.mean()),success=float(dd.success.mean()))
            candidates.append(row);search.append(row)
        best=min(candidates,key=lambda x:(x['gap'],-x['success']));choices[method]=json.loads(best['parameters']);ranks.append(best)
        print('TUNED',best,flush=True)
    pd.DataFrame(search).to_csv(OUT/'solver_search.csv',index=False);pd.DataFrame(ranks).sort_values('gap').to_csv(OUT/'solver_validation_ranking.csv',index=False)
    winner=min(ranks,key=lambda x:(x['gap'],-x['success']))['method']
    live=[r for r in ranks if r['method'] not in ['greedy','restart','sa','synthetic_selected','synthetic_ar']]
    livewinner=min(live,key=lambda x:(x['gap'],-x['success']))['method']
    frozen=dict(parameters=choices,selected_overall=winner,selected_measured_source=livewinner,selected_source_model=SELECTED,
        config_sha256=prehash,selection='Validation traces + newly generated training problems only; frozen before generating new test problems.')
    (OUT/'frozen_solver.json').write_text(json.dumps(frozen,indent=2));del inputs_train
    test=problems('test',C['test_instances_per_family']);results=[];runtime=[]
    for runs in [(3209,3214),(3219,3214)]:
        ii=inputs(test,C['test_software_starts'],runs,813094)
        for method in METHODS:
            dd=solve(ii,method,choices[method]);results.append(dd)
            print('TEST',runs,method,round(dd.success.mean(),4),round(dd.gap.mean(),5),flush=True)
        if runs[0]==3219:
            single=one_input(ii);solve(single,'amplitude',choices['amplitude'])
            for method in METHODS:
                elapsed=[]
                for rep in range(7):
                    t=time.perf_counter();solve(single,method,choices[method]);elapsed.append(time.perf_counter()-t)
                runtime.append(dict(method=method,median_s=np.median(elapsed),min_s=min(elapsed),max_s=max(elapsed),repeats=7,
                    scope='One 20-spin Python solve including mapping and validation checks, already available source arrays. Excludes source acquisition and model generation.'))
            d2,s=solve(single,livewinner,choices[livewinner],keep_states=True);np.savez_compressed(OUT/'example_solution.npz',J=single['J'][0],h=single['h'][0],spins=s[0]);d2.to_csv(OUT/'example_solution.csv',index=False)
    d=pd.concat(results,ignore_index=True);d.to_csv(OUT/'solver_trials.csv.gz',index=False);summary(d).to_csv(OUT/'solver_summary.csv',index=False)
    pd.concat([summary(g).assign(active_run=a) for a,g in d.groupby('active_run')]).to_csv(OUT/'solver_by_trace.csv',index=False)
    pd.concat([summary(g).assign(family=f) for f,g in d.groupby('family')]).to_csv(OUT/'solver_by_family.csv',index=False)
    pd.DataFrame(runtime).to_csv(OUT/'software_runtime.csv',index=False)
    rng=np.random.default_rng(311390);ci=[]
    for target in [winner,livewinner]:
        for metric in ['success','gap']:
            tab=d.groupby(['problem','method'])[metric].mean().unstack()
            for ref in METHODS:
                delta=(tab[target]-tab[ref]).to_numpy();bs=delta[rng.integers(0,len(delta),(3000,len(delta)))].mean(1);lo,hi=np.quantile(bs,[.025,.975])
                ci.append(dict(target=target,reference=ref,metric=metric,difference=delta.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(ci).to_csv(OUT/'solver_paired_intervals.csv',index=False)
    (OUT/'solver_verification.json').write_text(json.dumps(dict(energy_updates_and_best_spins_checked=True,exact_optima_used_only_for_scoring=True,
        fresh_problem_seeds_disjoint_from_previous_benchmark=True,config_hash_unchanged=prehash==hashlib.sha256((OUT/'config.json').read_bytes()).hexdigest(),
        selected_overall=winner,selected_measured=livewinner,elapsed_s=time.perf_counter()-start),indent=2))
    print('DONE',frozen,flush=True);print(summary(d).sort_values('gap').round(5).to_string(index=False),flush=True)

if __name__=='__main__':main()
