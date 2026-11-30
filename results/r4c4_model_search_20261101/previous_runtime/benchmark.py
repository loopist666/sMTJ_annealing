"""Offline, paired, held-trace Ising experiments. No hardware speed/energy claim."""
from pathlib import Path
import os,sys,json,itertools,time,hashlib
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
os.environ['MPLCONFIGDIR']=str(OUT/'.mplconfig')
sys.path.append(str(ROOT/'work/r4c4_deps'))
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
C=json.loads((OUT/'config.json').read_text())
N=json.loads((OUT/'noise_model.json').read_text())
T=np.load(OUT/'traces.npz')
METHODS=['greedy','active_fixed','quiet_fixed','active_to_quiet','quiet_to_active',
 'active_scaled_step','active_software_cooling','shuffled_switch','gaussian_switch','ar1_model_switch','sa']
SWITCH={'active_to_quiet','quiet_to_active','active_scaled_step','shuffled_switch','gaussian_switch','ar1_model_switch'}
LABELS={'greedy':'Greedy','active_fixed':'Measured active','quiet_fixed':'Measured quiet',
 'active_to_quiet':'Measured active -> quiet','quiet_to_active':'Measured quiet -> active',
 'active_scaled_step':'Active + software step','active_software_cooling':'Active + software cooling',
 'shuffled_switch':'Shuffled active -> quiet','gaussian_switch':'Gaussian mode schedule',
 'ar1_model_switch':'AR(1) mode schedule','sa':'Simulated annealing'}

def energies(J,h,s): return -.5*np.einsum('bi,bij,bj->b',s,J,s)-np.sum(h*s,axis=1)

def exact_energy(J,h):
    n=len(h);a=np.zeros(1<<n)
    for i in range(n):
        a[1<<i]=-h[i]
        for j in range(i):a[(1<<i)|(1<<j)]=-J[i,j]
    for b in range(n):
        half=1<<b;v=a.reshape(-1,2*half);left=v[:,:half].copy()
        v[:,:half]=left+v[:,half:];v[:,half:]=left-v[:,half:]
    idx=int(np.argmin(a));s=1-2*((idx>>np.arange(n))&1)
    assert abs(a[idx]-(-.5*s@J@s-h@s))<1e-9
    return float(a[idx])

def problem(family,seed,n):
    rng=np.random.default_rng(seed)
    if family=='weighted_maxcut':
        w=rng.uniform(.25,2,(n,n))*(rng.random((n,n))<.5)
        J=-(np.triu(w,1)+np.triu(w,1).T);h=np.zeros(n)
    else:
        p=1 if family=='dense_glass' else .2
        a=rng.normal(size=(n,n))*(rng.random((n,n))<p)
        J=np.triu(a,1)+np.triu(a,1).T;h=rng.normal(0,.2,n)
    scale=float(np.median(np.sqrt(np.sum(J*J,axis=1)+h*h)))
    J/=scale;h/=scale
    return J,h,exact_energy(J,h),scale

def make_problems(split,count):
    problems=[];pack={}
    for fi,fam in enumerate(C['families']):
        for k in range(count):
            seed=(187000 if split=='tune' else 839000)+fi*1000+k
            J,h,opt,scale=problem(fam,seed,C['n_spins'])
            pid=f'{split}_{fam}_{k:02d}'
            problems.append(dict(id=pid,family=fam,seed=seed,J=J,h=h,opt=opt,scale=scale))
            pack[pid+'_J']=J;pack[pid+'_h']=h
    np.savez_compressed(OUT/f'{split}_problems.npz',**pack)
    pd.DataFrame([{k:v for k,v in p.items() if k not in ['J','h']} for p in problems]).to_csv(OUT/f'{split}_problems.csv',index=False)
    return problems

def synth_ar(mode,rng,batch,steps):
    p=N[mode];phi=p['phi'];innov=T[f'innovation_{mode}'];burn=512
    noise=innov[rng.integers(0,len(innov),(batch,steps+burn))]
    x=np.zeros(batch);out=np.empty((batch,steps))
    for k in range(steps+burn):
        x=phi*x+noise[:,k]
        if k>=burn:out[:,k-burn]=x+p['mean_residual_uA']
    return out

def make_inputs(problems,seeds,steps,trace_runs,key):
    batch=len(problems)*seeds;n=len(problems[0]['h']);rng=np.random.default_rng(key)
    inp={'J':np.repeat(np.array([p['J'] for p in problems]),seeds,axis=0),
         'h':np.repeat(np.array([p['h'] for p in problems]),seeds,axis=0),
         'opt':np.repeat([p['opt'] for p in problems],seeds),
         's0':rng.choice(np.array([-1.,1.]),size=(batch,n)),
         'sites':rng.integers(0,n,(steps,batch)),
         'pid':np.repeat([p['id'] for p in problems],seeds),
         'family':np.repeat([p['family'] for p in problems],seeds),
         'seed':np.tile(np.arange(seeds),len(problems))}
    for mode in ['active','quiet']:
        x=T[f'r{trace_runs[mode]}'];assert len(x)>=steps
        offsets=rng.integers(0,len(x)-steps+1,batch)
        inp[mode]=x[offsets[:,None]+np.arange(steps)[None,:]]
        inp[mode+'_offset']=offsets
        p=N[mode]
        inp['gaussian_'+mode]=rng.normal(p['mean_residual_uA'],p['sigma_uA'],(batch,steps))
        inp['ar_'+mode]=synth_ar(mode,rng,batch,steps)
    inp['exp']=rng.exponential(size=(batch,steps))
    # Independent random ranks, reused across configurations; each phase shuffled separately.
    inp['shuffle_rank']=rng.random((batch,steps))
    return inp

def threshold(method,pars,inp,steps):
    batch=len(inp['s0']);gain=pars.get('gain',1);q=N['quiet_to_active_sigma']
    if method in ['greedy','restart_greedy']:return np.zeros((batch,steps))
    if method=='sa_standard':
        temp=pars['start']*(pars['end']/pars['start'])**(np.linspace(0,1,steps)**pars['power'])
        return inp['exp'][:,:steps]*temp[None,:]
    if method in SWITCH:
        cut=int(round(pars['fraction']*steps));assert 0<cut<steps
        if method=='active_scaled_step':
            raw=inp['active'][:,:steps].copy();raw[:,cut:]*=q
        else:
            prefix='gaussian_' if method=='gaussian_switch' else 'ar_' if method=='ar1_model_switch' else ''
            aa,bb=('quiet','active') if method=='quiet_to_active' else ('active','quiet')
            raw=np.concatenate([inp[prefix+aa][:,:cut],inp[prefix+bb][:,cut:steps]],axis=1)
            if method=='shuffled_switch':
                for a,b in [(0,cut),(cut,steps)]:
                    order=np.argsort(inp['shuffle_rank'][:,a:b],axis=1)
                    raw[:,a:b]=np.take_along_axis(raw[:,a:b],order,axis=1)
        return 2*gain*np.abs(raw)/N['normalization_sigma_uA']
    if method=='active_fixed':raw=inp['active'][:,:steps]
    elif method=='quiet_fixed':raw=inp['quiet'][:,:steps]
    elif method in ['active_software_cooling','sa']:
        scale=q**(np.linspace(0,1,steps)**pars['power'])
        if method=='sa':return 2*gain*inp['exp'][:,:steps]*scale[None,:]
        raw=inp['active'][:,:steps]*scale[None,:]
    else:raise ValueError(method)
    return 2*gain*np.abs(raw)/N['normalization_sigma_uA']

def solve(inp,method,pars,steps,checkpoints,return_states=False):
    th=threshold(method,pars,inp,steps);J,h=inp['J'],inp['h'];s=inp['s0'].copy()
    field=np.einsum('bij,bj->bi',J,s)+h;E=energies(J,h,s);best=E.copy();beststate=s.copy()
    batch=len(s);idx=np.arange(batch);out=[];tol=1e-8
    restart_rng=np.random.default_rng(583192)
    for k in range(steps):
        if method=='restart_greedy' and k>0 and k%pars['period']==0:
            s=restart_rng.choice(np.array([-1.,1.]),size=s.shape)
            field=np.einsum('bij,bj->bi',J,s)+h;E=energies(J,h,s)
            improve=E<best-tol;best[improve]=E[improve];beststate[improve]=s[improve]
        site=inp['sites'][k];old=s[idx,site].copy();de=2*old*field[idx,site]
        accept=(de<=th[:,k]);delta=-2*old*accept
        s[idx,site]+=delta;field+=J[idx,:,site]*delta[:,None];E+=de*accept
        improve=E<best-tol;best[improve]=E[improve];beststate[improve]=s[improve]
        if k+1 in checkpoints:
            assert np.min(best-inp['opt'])>-1e-7
            out.append(pd.DataFrame({'method':method,'problem':inp['pid'],'family':inp['family'],
               'seed':inp['seed'],'steps':k+1,'best_energy':best.copy(),'final_energy':E.copy(),
               'optimum':inp['opt'],'best_gap':np.maximum(0,best-inp['opt'])/np.maximum(1,abs(inp['opt'])),
               'final_gap':np.maximum(0,E-inp['opt'])/np.maximum(1,abs(inp['opt'])),
               'best_success':(best-inp['opt']<=tol),'final_success':(E-inp['opt']<=tol)}))
    assert np.max(abs(energies(J,h,s)-E))<1e-8
    assert np.max(abs(energies(J,h,beststate)-best))<1e-8
    result=pd.concat(out,ignore_index=True)
    return (result,beststate,s) if return_states else result

def grid(m):
    if m=='greedy':return [{}]
    if m in SWITCH:return [dict(gain=g,fraction=f) for g,f in itertools.product(C['gains'],C['switch_fractions'])]
    if m in ['active_software_cooling','sa']:
        return [dict(gain=g,power=p) for g,p in itertools.product(C['gains'],C['cooling_powers'])]
    return [dict(gain=g) for g in C['gains']]

def summarize(df):
    return df.groupby(['method','steps']).agg(trials=('best_success','size'),
        best_success=('best_success','mean'),final_success=('final_success','mean'),
        mean_best_gap=('best_gap','mean'),mean_final_gap=('final_gap','mean')).reset_index()

def paired_bootstrap(d,step):
    rows=[];rng=np.random.default_rng(380019)
    for other in METHODS:
        if other=='active_to_quiet':continue
        for metric in ['best_success','best_gap','final_success']:
            p=d[d.steps==step].groupby(['problem','method'])[metric].mean().unstack()
            v=(p['active_to_quiet']-p[other]).to_numpy()
            bs=v[rng.integers(0,len(v),(C['bootstrap_repetitions'],len(v)))].mean(axis=1)
            lo,hi=np.quantile(bs,[.025,.975])
            rows.append(dict(reference=other,metric=metric,steps=step,
                difference=float(v.mean()),ci_low=float(lo),ci_high=float(hi),
                cluster='problem instance; conditional on reused physical records'))
    return rows

def verification():
    J,h,opt,_=problem('dense_glass',289,8)
    spins=1-2*((np.arange(256)[:,None]>>np.arange(8))&1)
    brute=np.min(-.5*np.einsum('bi,ij,bj->b',spins,J,spins)-spins@h)
    assert abs(opt-brute)<1e-10
    s=spins[47].astype(float);field=J@s+h;before=-.5*s@J@s-h@s
    for j in range(8):
        ss=s.copy();ss[j]*=-1
        assert abs((-.5*ss@J@ss-h@ss-before)-2*s[j]*field[j])<1e-10
    assert not set(C['noise_calibration_runs'].values())&set(C['solver_tuning_runs'].values())
    assert not set(C['primary_test_runs'].values())&(set(C['noise_calibration_runs'].values())|set(C['solver_tuning_runs'].values()))
    return {'exact_solver_matches_brute_n8':True,'flip_energy_matches_direct':True,'trace_splits_disjoint':True,
        'all_completed_solver_runs_check_final_and_best_energy_against_direct':True,
        'trace_windows_never_wrap':True,'original_source_hashes_unchanged':None}

def figures(d,summary):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    ss=summary[summary.steps==C['test_steps']].set_index('method').loc[METHODS]
    fig,axs=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    ypos=np.arange(len(METHODS));colors=['#cd513b' if m=='active_to_quiet' else '#578cb5' if m=='sa' else '#8c9b9f' for m in METHODS]
    axs[0].barh(ypos,ss.best_success*100,color=colors);axs[0].set(yticks=ypos,yticklabels=[LABELS[m] for m in METHODS],xlabel='Exact optimum reached (%)',xlim=(0,103))
    for k,v in enumerate(ss.best_success*100):axs[0].text(min(v+1,96),k,f'{v:.1f}',va='center',fontsize=9)
    axs[0].invert_yaxis()
    axs[1].barh(ypos,ss.mean_best_gap*100,color=colors);axs[1].set(yticks=ypos,yticklabels=[],xlabel='Mean best-energy gap (% of |optimum|)');axs[1].invert_yaxis()
    fig.suptitle('Held-out traces and problems: 24 instances x 64 paired starts, 2048 proposals\nBest energy retained; offline replay, one physical trace per mode')
    fig.savefig(OUT/'03_solver_comparison.png');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(15,4.4),layout='constrained')
    keep=['greedy','active_fixed','active_to_quiet','active_scaled_step','active_software_cooling','sa']
    for ax,fam in zip(axs,C['families']):
        for m in keep:
            x=d[(d.family==fam)&(d.method==m)].groupby('steps').best_success.mean()
            ax.plot(x.index,100*x,marker='o',label=LABELS[m])
        ax.set(title=fam.replace('_',' '),xlabel='Spin proposals',ylabel='Optimum reached (%)',ylim=(-2,102))
    axs[-1].legend(loc='lower right',fontsize=7)
    fig.suptitle('Progress during a 2048-proposal run; schedules end at 2048, not at intermediate checkpoints')
    fig.savefig(OUT/'04_budget_and_family.png');plt.close(fig)

def main():
    start=time.time();checks=verification()
    tune=make_problems('tune',C['tune_instances_per_family'])
    inp=make_inputs(tune,C['tune_seeds'],C['tune_steps'],C['solver_tuning_runs'],523901)
    selected={};search=[]
    for m in METHODS:
        candidates=[]
        for pars in grid(m):
            d=solve(inp,m,pars,C['tune_steps'],[C['tune_steps']])
            row=dict(method=m,parameters=json.dumps(pars,sort_keys=True),mean_gap=float(d.best_gap.mean()),success=float(d.best_success.mean()))
            search.append(row);candidates.append(row)
        chosen=min(candidates,key=lambda x:(x['mean_gap'],-x['success']))
        selected[m]=json.loads(chosen['parameters']);print('TUNED',chosen,flush=True)
    pd.DataFrame(search).to_csv(OUT/'tuning_search.csv',index=False)
    del inp
    # Persist selected settings before creating/evaluating the test problems.
    frozen={'selected':selected,'criterion':'mean best normalized energy gap; ties prefer best success',
        'tuning_problem_count':len(tune),'tuning_traces':C['solver_tuning_runs'],
        'frozen_before_test':True,'config_sha256':hashlib.sha256((OUT/'config.json').read_bytes()).hexdigest()}
    (OUT/'frozen_parameters.json').write_text(json.dumps(frozen,indent=2))
    test=make_problems('test',C['test_instances_per_family'])
    inp=make_inputs(test,C['test_seeds'],C['test_steps'],C['primary_test_runs'],735921)
    results=[]
    for m in METHODS:
        d=solve(inp,m,selected[m],C['test_steps'],C['primary_checkpoints']);results.append(d)
        print('TEST',m,summarize(d).round(5).to_dict('records'),flush=True)
    d=pd.concat(results,ignore_index=True);d.to_csv(OUT/'primary_trials.csv.gz',index=False)
    summary=summarize(d);summary.to_csv(OUT/'primary_summary.csv',index=False)
    pd.concat([summarize(g).assign(family=f) for f,g in d.groupby('family')]).to_csv(OUT/'primary_by_family.csv',index=False)
    ci=[]
    for s in C['primary_checkpoints']:ci+=paired_bootstrap(d,s)
    pd.DataFrame(ci).to_csv(OUT/'paired_comparisons.csv',index=False)
    # Optimistic equal-acquisition-time scenario: one extra 18 s prep and 10 s warm-up.
    extra=28.;reduced=C['test_steps']-int(np.ceil(extra/N['read_dt_s']))
    wt=solve(inp,'active_to_quiet',selected['active_to_quiet'],reduced,[reduced])
    wt.to_csv(OUT/'equal_time_switch_trials.csv.gz',index=False)
    wt_summary=summarize(wt).to_dict('records')[0]
    wt_summary.update(extra_prep_and_warmup_s=extra,reduced_steps=reduced,
        assumed_total_s=28+C['test_steps']*N['read_dt_s'],
        assumption='Optimistic offline scenario: additional switch takes exactly 18 s preparation plus 10 s settling. No measured online switching transient; no software execution time or instrumentation overhead counted.')
    (OUT/'equal_time_scenario.json').write_text(json.dumps(wt_summary,indent=2))
    del inp
    # Amplitude transfer: frozen parameters, all 5 active x 3 quiet -/+2 V pairs.
    transfer=[];pair_summaries=[]
    for a,q in itertools.product(C['transfer_test_runs']['active'],C['transfer_test_runs']['quiet']):
        ii=make_inputs(test,C['transfer_seeds'],C['transfer_steps'],dict(active=a,quiet=q),735922)
        dd=[]
        for m in ['active_fixed','active_to_quiet','active_scaled_step','sa']:
            rr=solve(ii,m,selected[m],C['transfer_steps'],[C['transfer_steps']]);rr['active_run']=a;rr['quiet_run']=q;dd.append(rr)
        dd=pd.concat(dd,ignore_index=True);transfer.append(dd)
        pair_summaries.append(summarize(dd).assign(active_run=a,quiet_run=q))
        print('TRANSFER',a,q,flush=True)
    tr=pd.concat(transfer,ignore_index=True);tr.to_csv(OUT/'transfer_trials.csv.gz',index=False)
    ts=pd.concat(pair_summaries,ignore_index=True);ts.to_csv(OUT/'transfer_by_pair.csv',index=False)
    # Summaries are descriptive over reused traces; trial counts must not be called physical replicates.
    summarize(tr).to_csv(OUT/'transfer_summary.csv',index=False)
    figures(d,summary)
    fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained')
    for i,m in enumerate(['active_fixed','active_to_quiet','active_scaled_step','sa']):
        y=ts[ts.method==m].best_success.to_numpy()*100
        ax.scatter(np.full(len(y),i)+np.linspace(-.15,.15,len(y)),y,s=22,alpha=.65)
        ax.plot([i-.2,i+.2],[y.mean(),y.mean()],color='black')
    ax.set(xticks=range(4),xticklabels=[LABELS[m] for m in ['active_fixed','active_to_quiet','active_scaled_step','sa']],ylabel='Exact optimum reached (%)',title='Transfer to +/-2 V preparation: all 15 trace pairs, 1024 proposals')
    ax.tick_params(axis='x',rotation=12);fig.savefig(OUT/'05_amplitude_transfer.png');plt.close(fig)
    manifest=json.loads((OUT/'input_manifest.json').read_text())
    checks['original_source_hashes_unchanged']=all(hashlib.sha256(Path(v['path']).read_bytes()).hexdigest()==v['sha256'] for v in manifest)
    assert checks['original_source_hashes_unchanged']
    checks.update(elapsed_s=time.time()-start,primary_trials_per_method=C['test_seeds']*len(test),
        primary_exact_problems=len(test),tuning_exact_problems=len(tune),all_main_steps=C['test_steps'],
        primary_software_starts_reuse_two_physical_records=True)
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2))
    print('DONE',json.dumps(checks),flush=True)

if __name__=='__main__':main()
