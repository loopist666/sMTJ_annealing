"""Conditional probabilistic source models; no inference of physical magnetic state count."""
from pathlib import Path
import os,sys,json,time
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];PREV=OUT.parent/'msee_model_ising_20261031'
if (OUT/'previous_runtime').exists():PREV=OUT/'previous_runtime'

os.environ['MPLCONFIGDIR']=str(OUT/'.mplconfig')
import numpy as np
import pandas as pd
from scipy.special import logsumexp,ndtr,ndtri
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
C=json.loads((OUT/'config.json').read_text());TR=np.load(PREV/'traces.npz')
DT=float(json.loads((PREV/'noise_model.json').read_text())['read_dt_s'])

def series(run):return TR[f'r{run}'].copy()
def increment(x):
    # From causal EMA identity: delta I_t = r_t - exp(-dt/tau) r_(t-1).
    return x[1:]-np.exp(-DT/2)*x[:-1]
def ema_abs(arr,tau=1):
    out=np.empty(len(arr));v=0.;a=-np.expm1(-DT/tau)
    for i,x in enumerate(arr):out[i]=v;v+=a*(abs(x)-v)
    return out
def lognorm(x,mu,sd):return -.5*((x-mu)/sd)**2-np.log(sd)-.5*np.log(2*np.pi)
def fit_ar(seqs):
    a=np.concatenate([x[:-1] for x in seqs]);y=np.concatenate([x[1:] for x in seqs]);A=np.c_[np.ones(len(a)),a]
    co=np.linalg.lstsq(A,y,rcond=None)[0];co[1]=np.clip(co[1],-.995,.995)
    co[0]=np.mean(y-co[1]*a);return co
def mixture_fit(e):
    # Three Gaussian innovation components: small fluctuations and signed large excursions.
    sd=max(float(np.std(e)),.1);floor=max(.15,.02*sd)
    mu=np.quantile(e,[.02,.5,.98]);sig=np.array([sd,max(sd*.15,floor),sd]);w=np.array([.1,.8,.1])
    previous=-np.inf
    for _ in range(80):
        logp=lognorm(e[:,None],mu,sig)+np.log(w)
        z=logsumexp(logp,axis=1);p=np.exp(logp-z[:,None]);count=p.sum(0)+.01
        w=count/count.sum();mu=(p*e[:,None]).sum(0)/count
        sig=np.sqrt(np.maximum((p*(e[:,None]-mu)**2).sum(0)/count,floor**2))
        if abs(z.mean()-previous)<1e-7:break
        previous=z.mean()
    order=np.argsort(mu);return dict(weight=w[order],mean=mu[order],sd=sig[order])
def mix_log(e,m):return logsumexp(lognorm(e[:,None],m['mean'],m['sd'])+np.log(m['weight']),axis=1)
def mix_sample(m,rng,n):
    k=rng.choice(3,size=n,p=m['weight']);return rng.normal(m['mean'][k],m['sd'][k])
def quantile_states(x,k):return np.unique(np.quantile(x,np.arange(1,k)/k))
def age_bin(a):return np.minimum(np.floor(np.log2(np.maximum(1,a))).astype(int),8)

def fit(name,seqs):
    co=fit_ar(seqs);es=[x[1:]-co[0]-co[1]*x[:-1] for x in seqs]
    e=np.concatenate(es);m=dict(name=name,co=co,sd=max(float(e.std()),.15))
    if name=='gaussian_ar':return m
    if name=='jump_iid':m['mix']=mixture_fit(e);return m
    if name in ['jump_rate','hybrid_3']:
        feats=[ema_abs(v) for v in es];feature=np.concatenate(feats);cuts=quantile_states(feature,3)
        state=np.searchsorted(cuts,feature);m.update(cuts=cuts,base_co=co.copy(),mixes=[],coeffs=[])
        a=np.concatenate([x[:-1] for x in seqs]);y=np.concatenate([x[1:] for x in seqs])
        global_mix=mixture_fit(e);post=np.exp(lognorm(e[:,None],global_mix['mean'],global_mix['sd'])+np.log(global_mix['weight'])-mix_log(e,global_mix)[:,None])
        for k in range(len(cuts)+1):
            use=state==k
            if name=='jump_rate':
                mm={q:v.copy() for q,v in global_mix.items()};weights=post[use].sum(0)+1.;mm['weight']=weights/weights.sum();cc=co.copy()
            else:
                cc=np.linalg.lstsq(np.c_[np.ones(use.sum()),a[use]],y[use],rcond=None)[0]
                cc[1]=np.clip(cc[1],-.995,.995);cc[0]=np.mean(y[use]-cc[1]*a[use]);mm=mixture_fit(y[use]-cc[0]-cc[1]*a[use])
            m['mixes'].append(mm);m['coeffs'].append(cc)
        m['coeffs']=np.array(m['coeffs']);return m
    k=int(name.split('_')[1]);allx=np.concatenate(seqs);cuts=quantile_states(allx,k);k=len(cuts)+1
    m.update(cuts=cuts,K=k,transition=np.ones((k,k))*.5,mu=np.zeros(k),sd_state=np.zeros(k),hazard=np.full((k,9),.5),exit=np.ones((k,k))*.5)
    states=[np.searchsorted(cuts,x) for x in seqs]
    count_h=np.ones((k,9));exit_h=np.ones((k,9))*.5
    for z in states:
        np.add.at(m['transition'],(z[:-1],z[1:]),1)
        age=1
        for i in range(len(z)-1):
            s=z[i];ab=age_bin(age);count_h[s,ab]+=1
            if z[i+1]!=s:exit_h[s,ab]+=1;m['exit'][s,z[i+1]]+=1;age=1
            else:age+=1
    m['transition']/=m['transition'].sum(1)[:,None]
    np.fill_diagonal(m['exit'],0);m['exit']/=m['exit'].sum(1)[:,None]
    m['hazard']=np.clip(exit_h/count_h,.0001,.9999)
    zz=np.concatenate(states)
    for i in range(k):m['mu'][i]=np.mean(allx[zz==i]);m['sd_state'][i]=max(np.std(allx[zz==i]),.15)
    m['lower']=np.r_[-np.inf,cuts];m['upper']=np.r_[cuts,np.inf]
    m['cdf_lo']=ndtr((m['lower']-m['mu'])/m['sd_state']);m['cdf_hi']=ndtr((m['upper']-m['mu'])/m['sd_state'])
    m['norm']=np.maximum(1e-15,m['cdf_hi']-m['cdf_lo']);return m

def score(m,x):
    name=m['name'];a=x[:-1];y=x[1:];co=m['co'];pred=co[0]+co[1]*a;e=y-pred
    if name=='gaussian_ar':ll=lognorm(e,0,m['sd'])
    elif name=='jump_iid':ll=mix_log(e,m['mix']);pred+=np.dot(m['mix']['weight'],m['mix']['mean'])
    elif name in ['jump_rate','hybrid_3']:
        state=np.searchsorted(m['cuts'],ema_abs(e));ll=np.empty(len(y))
        for k,mm in enumerate(m['mixes']):
            use=state==k;cc=m['coeffs'][k];ee=y[use]-cc[0]-cc[1]*a[use]
            ll[use]=mix_log(ee,mm);pred[use]=cc[0]+cc[1]*a[use]+np.dot(mm['weight'],mm['mean'])
    else:
        state=np.searchsorted(m['cuts'],x);pa=state[:-1];ny=state[1:]
        prob=m['transition'][pa].copy()
        if name.startswith('semi'):
            age=1
            for i in range(len(y)):
                h=m['hazard'][pa[i],age_bin(age)];prob[i]=h*m['exit'][pa[i]];prob[i,pa[i]]=1-h
                age=age+1 if ny[i]==pa[i] else 1
        ll=np.log(prob[np.arange(len(y)),ny])+lognorm(y,m['mu'][ny],m['sd_state'][ny])-np.log(m['norm'][ny])
        aa=(m['lower']-m['mu'])/m['sd_state'];bb=(m['upper']-m['mu'])/m['sd_state']
        means=m['mu']+m['sd_state']*(np.exp(-aa*aa/2)-np.exp(-bb*bb/2))/np.sqrt(2*np.pi)/m['norm']
        pred=prob@means
    assert np.isfinite(ll).all()
    # Discard 2 s only for causal activity-state initialization; same scored portion for every model.
    warm=int(np.ceil(2/DT));return dict(nll=float(-ll[warm:].mean()),rmse_uA=float(np.sqrt(np.mean((y[warm:]-pred[warm:])**2))))

def generate(m,rng,batch,steps,burn=512):
    name=m['name'];x=np.full(batch,m['co'][0]/(1-m['co'][1]));out=np.empty((batch,steps));activity=np.zeros(batch)
    state=np.searchsorted(m.get('cuts',[]),x);age=np.ones(batch,dtype=int);decay=-np.expm1(-DT)
    for t in range(steps+burn):
        if name=='gaussian_ar':nx=m['co'][0]+m['co'][1]*x+rng.normal(0,m['sd'],batch)
        elif name=='jump_iid':nx=m['co'][0]+m['co'][1]*x+mix_sample(m['mix'],rng,batch)
        elif name in ['jump_rate','hybrid_3']:
            st=np.searchsorted(m['cuts'],activity);nx=np.empty(batch)
            for k,mm in enumerate(m['mixes']):
                use=st==k;cc=m['coeffs'][k];nx[use]=cc[0]+cc[1]*x[use]+mix_sample(mm,rng,use.sum())
            activity+=decay*(abs(nx-m['base_co'][0]-m['base_co'][1]*x)-activity)
        else:
            prob=m['transition'][state].copy()
            if name.startswith('semi'):
                h=m['hazard'][state,age_bin(age)];prob=h[:,None]*m['exit'][state];prob[np.arange(batch),state]=1-h
            nz=np.sum(rng.random(batch)[:,None]>np.cumsum(prob,axis=1),axis=1);nz=np.minimum(nz,m['K']-1)
            age=np.where(nz==state,age+1,1);state=nz
            u=m['cdf_lo'][state]+rng.random(batch)*m['norm'][state]
            nx=m['mu'][state]+m['sd_state'][state]*ndtri(np.clip(u,1e-12,1-1e-12))
        x=nx
        if t>=burn:out[:,t-burn]=x
    assert np.isfinite(out).all();return out

def metrics(x,threshold):
    dx=increment(x);raw=abs(dx)>threshold;starts=raw&~np.r_[False,raw[:-1]]
    ids=np.flatnonzero(starts);gaps=np.diff(ids)*DT
    return dict(sigma_uA=float(x.std()),lag1=float(np.corrcoef(x[:-1],x[1:])[0,1]),
        lag10=float(np.corrcoef(x[:-10],x[10:])[0,1]),excess_kurtosis=float(stats.kurtosis(x)),
        event_rate_Hz=float(starts.sum()/(len(dx)*DT)),jump_median_uA=float(np.median(abs(dx[raw]))) if raw.any() else np.nan,
        event_gap_median_s=float(np.median(gaps)) if len(gaps) else np.nan,events=int(starts.sum()))

def encode(o):
    if isinstance(o,np.ndarray):return o.tolist()
    if isinstance(o,np.generic):return o.item()
    raise TypeError(type(o))

def portable(o):
    # Infinite truncation boundaries are strings so saved parameters are strict JSON.
    if isinstance(o,np.ndarray):return portable(o.tolist())
    if isinstance(o,np.generic):return portable(o.item())
    if isinstance(o,dict):return {k:portable(v) for k,v in o.items()}
    if isinstance(o,list):return [portable(v) for v in o]
    if isinstance(o,float) and not np.isfinite(o):return str(o)
    return o

def main():
    started=time.perf_counter();quiet_dx=np.concatenate([increment(series(r)) for r in C['train']['quiet']])
    sigma_q=1.4826*np.median(abs(quiet_dx-np.median(quiet_dx)));th=6*sigma_q
    active_r=np.concatenate([series(r) for r in C['train']['active']]);active_dx=np.concatenate([increment(series(r)) for r in C['train']['active']])
    feature={'event_threshold_uA':float(th),'quiet_increment_robust_sigma_uA':float(sigma_q),
        'active_residual_sigma_uA':float(active_r.std()),'active_increment_rms_uA':float(np.sqrt(np.mean(active_dx**2))),
        'active_increment_abs_p90_uA':float(np.quantile(abs(active_dx),.9)),
        'active_event_occupancy':float(np.mean(abs(active_dx)>th)),
        'dt_s':DT,'state_amplitude_cuts':{},'state_amplitudes':{}}
    all_events=[]
    for run in C['train']['active']:
        hit=abs(increment(series(run)))>th;all_events.append(hit&~np.r_[False,hit[:-1]])
    feature['active_event_start_probability']=float(np.concatenate(all_events).mean())
    for k in C['state_counts']:
        cuts=quantile_states(abs(active_r),k);z=np.searchsorted(cuts,abs(active_r))
        feature['state_amplitude_cuts'][str(k)]=cuts;feature['state_amplitudes'][str(k)]=np.array([abs(active_r[z==i]).mean()/active_r.std() for i in range(k)])
    (OUT/'feature_calibration.json').write_text(json.dumps(feature,default=encode,indent=2))
    fitted={};scores=[];real=[];rng=np.random.default_rng(591333);sim=[];timings=[]
    for mode in ['active','quiet']:
        seqs=[series(r) for r in C['train'][mode]];fitted[mode]={}
        for split in ['train','validation','test']:
            for run in C[split][mode]:real.append(dict(mode=mode,split=split,run=run,**metrics(series(run),th)))
        for name in C['models']:
            t=time.perf_counter();model=fit(name,seqs);elapsed=time.perf_counter()-t;fitted[mode][name]=model
            for split in ['validation','test']:
                for run in C[split][mode]:scores.append(dict(mode=mode,model=name,split=split,run=run,**score(model,series(run))))
            xx=generate(model,rng,C['source_generation_replicates'],len(seqs[0]))
            for rep,x in enumerate(xx):sim.append(dict(mode=mode,model=name,replicate=rep,**metrics(x,th)))
            t=time.perf_counter();generate(model,np.random.default_rng(131),1,2048);generation=time.perf_counter()-t
            timings.append(dict(mode=mode,model=name,fit_s=elapsed,generation_2048_s=generation))
            print('MODEL',mode,name,'fit_s',round(elapsed,3),flush=True)
    d=pd.DataFrame(scores);d.to_csv(OUT/'model_record_scores.csv',index=False)
    summary=d.groupby(['split','mode','model'])[['nll','rmse_uA']].mean().reset_index();summary.to_csv(OUT/'model_mode_scores.csv',index=False)
    macro=summary.groupby(['split','model'])[['nll','rmse_uA']].mean().reset_index();macro.to_csv(OUT/'model_macro_scores.csv',index=False)
    chosen=macro[macro.split=='validation'].sort_values('nll').iloc[0].model
    selected=dict(model=chosen,selection_rule=C['model_selection'],selected_before_solver_and_test_comparison=True,
        note='All per-model test scores are disclosed but do not change this selection. Raw records were inspected previously.')
    (OUT/'selected_source_model.json').write_text(json.dumps(selected,indent=2))
    (OUT/'fitted_models.json').write_text(json.dumps(portable(fitted),allow_nan=False,indent=2))
    # NPZ object files are not needed: models JSON can be decoded via load_models.
    pd.DataFrame(real).to_csv(OUT/'event_record_metrics.csv',index=False)
    pd.DataFrame(sim).to_csv(OUT/'generative_diagnostics.csv',index=False)
    pd.DataFrame(timings).to_csv(OUT/'model_costs.csv',index=False)
    print('SELECTED',selected,flush=True);print(macro.round(4).to_string(index=False),flush=True)
    (OUT/'model_verification.json').write_text(json.dumps({'all_predictive_scores_finite':True,'all_generated_samples_finite':True,
        'splits_disjoint':all(not (set(C[a][m])&set(C[z][m])) for a,z in [('train','validation'),('train','test'),('validation','test')] for m in ['active','quiet']),
        'elapsed_s':time.perf_counter()-started},indent=2))

def load_models():
    obj=json.loads((OUT/'fitted_models.json').read_text())
    for mode,models in obj.items():
        for name,m in models.items():
            for key,v in list(m.items()):
                if isinstance(v,list) and key!='mixes':m[key]=np.asarray(v,dtype=float)
            for mm in ([m['mix']] if 'mix' in m else m.get('mixes',[])):
                for key,v in mm.items():mm[key]=np.asarray(v)
    return obj

if __name__=='__main__':main()
