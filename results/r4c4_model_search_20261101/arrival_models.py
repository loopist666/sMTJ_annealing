"""Observable event-arrival models; interval scores do not share sample-NLL units."""
import models as m
from models import np,pd,json,OUT,C,DT,stats
from scipy.optimize import minimize

def gaps(run,threshold):
    d=m.increment(m.series(run));hit=abs(d)>threshold
    ids=np.flatnonzero(hit&~np.r_[False,hit[:-1]])
    return np.diff(ids),ids,len(d)

def gamma_logmass(k,shape,scale):
    # Event starts cannot be adjacent because consecutive above-threshold samples are merged.
    mass=stats.gamma.cdf(k+.5,shape,scale=scale)-stats.gamma.cdf(k-.5,shape,scale=scale)
    normalizer=stats.gamma.sf(1.5,shape,scale=scale)
    return np.log(np.maximum(mass/max(normalizer,1e-15),1e-15))

def main():
    f=json.loads((OUT/'feature_calibration.json').read_text());th=f['event_threshold_uA']
    intervals=[gaps(r,th)[0] for r in C['train']['active']];x=np.concatenate(intervals)
    assert min(x)>=2
    p=1/(x.mean()-1)
    start=np.log([max(.1,x.mean()**2/x.var()),max(.1,x.var()/x.mean())])
    opt=minimize(lambda z:-gamma_logmass(x,*np.exp(z)).mean(),start,bounds=[(-4,8),(-5,8)],method='L-BFGS-B')
    assert opt.success
    shape,scale=np.exp(opt.x);rows=[];counts=[]
    for split in ['train','validation','test']:
        for mode in ['active','quiet']:
            for run in C[split][mode]:
                k,ids,n=gaps(run,th)
                t=ids*DT;binned=np.histogram(t,bins=np.arange(0,n*DT+1,1))[0]
                counts.append(dict(mode=mode,split=split,run=run,event_rate_Hz=len(ids)/(n*DT),events=len(ids),
                    count_Fano_1s=float(binned.var()/binned.mean()) if binned.mean()>0 else np.nan,
                    complete_intervals=len(k)))
                if mode!='active' or len(k)==0:continue
                rows.append(dict(split=split,run=run,model='shifted_geometric',nll_per_interval=float(-np.mean(np.log(p)+(k-2)*np.log1p(-p)))))
                rows.append(dict(split=split,run=run,model='discrete_truncated_gamma',nll_per_interval=float(-gamma_logmass(k,shape,scale).mean())))
    pd.DataFrame(rows).to_csv(OUT/'arrival_model_scores.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'arrival_count_statistics.csv',index=False)
    result=dict(observable_event_threshold_uA=th,active_training_rate_Hz=float(np.mean([gaps(r,th)[1].size/(gaps(r,th)[2]*DT) for r in C['train']['active']])),
        shifted_geometric_success_probability=p,gamma_shape=shape,gamma_scale_in_samples=scale,gamma_scale_s=scale*DT,
        fitting='Uses complete intervals within each record, not crossing gaps; initial/final censored waits excluded. Counts and rates reported separately. Interval NLL is not comparable with sample NLL.',
        quiet='Only one above-threshold event in all quiet training records; insufficient complete intervals for a quiet waiting-time law.')
    (OUT/'arrival_model_parameters.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2));print(pd.DataFrame(rows).groupby(['split','model']).nll_per_interval.mean().round(4))

if __name__=='__main__':main()
