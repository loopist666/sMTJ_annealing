"""Transparent cost scenarios; programmed-voltage proxies are not measured device energy."""
import models as m
from models import np,pd,json,OUT,PREV,ROOT,C,DT,stats,time
from pathlib import Path
import hashlib,openpyxl
SOFTWARE={'greedy','restart','sa','stagnation_greedy','synthetic_selected','synthetic_ar','hybrid_restart_surrogate','hybrid_restart_ar'}

def unique_software(d):
    cols=['method','problem','seed','steps']
    if 'spins' in d:cols+=['spins']
    soft=d[d.method.isin(SOFTWARE)];assert soft.groupby(cols).best_energy.nunique().max()<=1
    return pd.concat([d[~d.method.isin(SOFTWARE)],soft.drop_duplicates(cols)],ignore_index=True)

def repetitions(p):
    if p<=0:return np.inf
    if p>=1:return 1.
    return float(np.ceil(np.log(.01)/np.log1p(-p)))

def main():
    import search as s
    import confirmation as cf
    # Duplicate pure-software controls across trace pairs are reused results, not new starts.
    primary=pd.read_csv(OUT/'solver_trials.csv.gz');unique=unique_software(primary)
    s.summary(unique).to_csv(OUT/'solver_summary_unique.csv',index=False)
    conf=pd.read_csv(OUT/'confirmation_trials.csv.gz');clean=unique_software(conf)
    s.summary(clean).to_csv(OUT/'confirmation_summary_unique.csv',index=False)
    pd.concat([s.summary(g).assign(spins=n) for n,g in clean.groupby('spins')]).to_csv(OUT/'confirmation_by_size_unique.csv',index=False)
    metadata=OUT/'source_record_metrics.csv'
    if not metadata.exists():metadata=OUT.parent/'msee_1029_analysis/record_metrics.csv'
    meta=pd.read_csv(metadata).set_index('run')
    arrays={};manifest=json.loads((PREV/'input_manifest.json').read_text())
    for inp in manifest:
        path=Path(inp['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==inp['sha256']
        if 'MSEE' not in str(path):continue
        wb=openpyxl.load_workbook(path,read_only=True,data_only=True)
        for sh in wb:
            if sh.title.startswith('Run'):arrays[int(sh.title[3:])]=np.asarray(list(sh.values)[1:],float)
        wb.close()
    # Exact recorded I increments agree with reconstruction from EMA on overlapping points.
    check=[]
    for run in [3209,3214,3219]:
        x=arrays[run];sel=(x[:,0]>=10)&(x[:,0]<140);raw=np.diff(x[sel,1])*1e6
        est=m.increment(m.series(run));err=np.max(abs(raw-est))
        check.append(dict(run=run,max_increment_reconstruction_error_uA=err))
    pd.DataFrame(check).to_csv(OUT/'increment_verification.csv',index=False)
    # Small timing-jitter reconstruction error is retained, not forced to zero.
    assert max(x['max_increment_reconstruction_error_uA'] for x in check)<.1
    prepA=3215;prepQ=3210;runA=3219;runQ=3214
    prep_tA=float(meta.loc[prepA,'last_sample_s']-meta.loc[prepA,'first_sample_s']);prep_tQ=float(meta.loc[prepQ,'last_sample_s']-meta.loc[prepQ,'first_sample_s'])
    prep_eA=float(meta.loc[prepA,'programmed_voltage_energy_J']);prep_eQ=float(meta.loc[prepQ,'programmed_voltage_energy_J'])
    powerA=float(meta.loc[runA,'common_mean_abs_mA'])/1000;powerQ=float(meta.loc[runQ,'common_mean_abs_mA'])/1000
    steps=C['steps'];settle=C['costs']['settling_s'];read_t=steps*DT
    fraction=json.loads((OUT/'frozen_solver.json').read_text())['parameters']['physical_switch']['fraction']
    singleT=prep_tA+settle+read_t;singleE=prep_eA+powerA*(settle+read_t)
    switchT=prep_tA+prep_tQ+2*settle+read_t
    switchE=prep_eA+prep_eQ+powerA*(settle+read_t*fraction)+powerQ*(settle+read_t*(1-fraction))
    protocol=[]
    for prep,run in [(prepA,runA),(prepQ,runQ)]:
        xx=arrays[run];keep=(xx[:,0]>=10)&(xx[:,0]<140);times=xx[keep,0]
        offset=(len(times)-steps)//2;stop=times[offset+steps-1]
        t0=pd.Timestamp(meta.loc[prep,'timestamp']);t1=pd.Timestamp(meta.loc[run,'timestamp'])+pd.Timedelta(seconds=stop)
        observedE=0.;observedT=0.;included=[]
        for rr in sorted(arrays):
            ts=pd.Timestamp(meta.loc[rr,'timestamp'])
            if ts<t0 or ts>t1:continue
            a=arrays[rr];a=a[a[:,0]<=(t1-ts).total_seconds()]
            if len(a)>1:
                observedE+=np.trapezoid(abs(a[:,1]*a[:,2]),a[:,0]);observedT+=a[-1,0]-a[0,0];included.append(rr)
        protocol.append(dict(prep_run=prep,source_run=run,assumed_replay_offset=offset,
            source_stop_t_s=float(stop),elapsed_clock_s=float((t1-t0).total_seconds()),
            observed_sampling_s=observedT,unobserved_time_s=float((t1-t0).total_seconds()-observedT),
            sampled_set_voltage_energy_J=float(observedE),runs=json.dumps(included),
            scope='Cost of acquiring the actual later source record from its preparation, including prior reads. Unobserved intervals have unknown energy, not zero energy.'))
    pd.DataFrame(protocol).to_csv(OUT/'actual_protocol_cost.csv',index=False)
    train_runs=C['train']['active']+C['train']['quiet'];prep_runs=[3197,3203,3210,3215]
    calibration=dict(training_long_records=train_runs,preparation_records=prep_runs,
        training_sampled_seconds=float((meta.loc[train_runs,'last_sample_s']-meta.loc[train_runs,'first_sample_s']).sum()),
        preparation_sampled_seconds=float((meta.loc[prep_runs,'last_sample_s']-meta.loc[prep_runs,'first_sample_s']).sum()),
        training_set_voltage_integral_J=float(meta.loc[train_runs,'programmed_voltage_energy_J'].sum()),
        preparation_set_voltage_integral_J=float(meta.loc[prep_runs,'programmed_voltage_energy_J'].sum()),
        note='Bookkeeping of sampled intervals used in calibration, not a minimal calibration protocol. Two preparations were compliance-limited; actual device energy unavailable. Excludes unrecorded intervals and intervening measurements.')
    (OUT/'one_time_calibration_cost.json').write_text(json.dumps(calibration,indent=2))
    frozen=json.loads((OUT/'confirmation_frozen.json').read_text())['parameters']
    pfile=np.load(OUT/'confirmation_20_problems.npz');pr=pd.read_csv(OUT/'confirmation_problems.csv');pr=pr[pr.spins==20].iloc[0]
    prob=dict(id=pr.id,family=pr.family,J=pfile[pr.id+'_J'],h=pfile[pr.id+'_h'],opt=pr.opt,scale=1)
    ii=s.inputs([prob],1,(3219,3214),917543);reps=[]
    # End-to-end compute-only timings include source generation and causal feature extraction when needed.
    for method in clean.method.unique():
        values=[]
        for rep in range(7):
            t=time.perf_counter();work=ii.copy()
            if method in {'synthetic_selected','synthetic_ar','hybrid_restart_surrogate','hybrid_restart_ar'}:
                ar=method in {'synthetic_ar','hybrid_restart_ar'};name='gaussian_ar' if ar else s.SELECTED
                source=m.generate(s.FM['active'][name],np.random.default_rng(3290+rep),1,steps+128)
                ff={k:v[:,128:] for k,v in s.features(source).items()}
                if method.startswith('hybrid_restart'):work['active']=ff
                else:work[method]=ff
            elif method not in SOFTWARE:
                raw=m.series(3219);offset=int(ii['active_offset'][0]);ff=s.features(raw)
                work['active']={k:v[offset:offset+steps][None,:] for k,v in ff.items()}
                if method=='physical_switch':
                    q=m.series(3214);off=int(ii['quiet_offset'][0]);work['quiet']={k:v[off:off+steps][None,:] for k,v in s.features(q).items()}
            if method=='hybrid_restart_shuffled':work=cf.adapted(work,method)
            # Surrogate already placed in active; avoid adapting it back to the cached array.
            s.solve(work,method,frozen[method]);values.append(time.perf_counter()-t)
        reps.append(dict(method=method,compute_median_s=float(np.median(values)),compute_min_s=min(values),compute_max_s=max(values),
            includes_generation=method in {'synthetic_selected','synthetic_ar','hybrid_restart_surrogate','hybrid_restart_ar'},
            includes_features=method not in {'restart','sa','stagnation_greedy'},repeats=7,spins=20))
    runtime=pd.DataFrame(reps);runtime.to_csv(OUT/'end_to_end_software_runtime.csv',index=False)
    costs=[]
    for row in reps:
        method=row['method'];software=method in SOFTWARE
        t=0. if software else switchT if method=='physical_switch' else singleT
        e=0. if software else switchE if method=='physical_switch' else singleE
        costs.append(dict(method=method,source_kind='software' if software else 'recorded_device_signal',
            optimistic_acquisition_s=t,optimistic_set_voltage_device_J=e,compute_s=row['compute_median_s'],
            serial_total_s=t+row['compute_median_s'],note='Independent physical cycles assumed only for scenario; preparation, settling, controller and device power are not fully measured.'))
    cost=pd.DataFrame(costs).set_index('method');cost.to_csv(OUT/'per_run_cost_scenarios.csv')
    # Use one physical source pair and 20-spin problems; pure software duplicates removed.
    data=conf[(conf.spins==20)&(conf.active_run==3219)]
    tt=[]
    for (problem,method),g in data.groupby(['problem','method']):
        wins=int(g.success.sum());n=len(g);p=wins/n;repeat=repetitions(p)
        plow=float(stats.beta.ppf(.05,wins+.5,n-wins+.5));rcon=repetitions(plow)
        row=cost.loc[method];T=row.serial_total_s;E=row.optimistic_set_voltage_device_J
        tt.append(dict(problem=problem,method=method,trials=n,wins=wins,p=p,repetitions99=repeat,
            repetitions99_posterior_lower_p=rcon,tts99_s=repeat*T,device_proxy_ets99_J=repeat*E,
            tts99_conservative_s=rcon*T,unresolved_no_hit=wins==0))
    tt=pd.DataFrame(tt);tt.to_csv(OUT/'per_problem_tts_ets.csv',index=False)
    ts=tt.groupby('method').agg(problems=('problem','size'),median_success=('p','median'),median_repetitions99=('repetitions99','median'),
        median_tts99_s=('tts99_s','median'),median_device_proxy_ets99_J=('device_proxy_ets99_J','median'),
        median_conservative_tts99_s=('tts99_conservative_s','median'),zero_hit_problems=('unresolved_no_hit','sum')).reset_index()
    ts.to_csv(OUT/'tts_ets_summary.csv',index=False)
    sensitivity=[]
    for method in ['hybrid_restart_unconditional','hybrid_restart_ar','restart','physical_switch']:
        r=cost.loc[method]
        for pctrl in C['costs']['controller_power_scenarios_W']:
            sensitivity.append(dict(method=method,controller_power_W=pctrl,total_proxy_J=r.optimistic_set_voltage_device_J+pctrl*r.serial_total_s,
                scope='Assumed average total compute/control power across runtime; instrument idle power and actual device voltage unavailable.'))
    pd.DataFrame(sensitivity).to_csv(OUT/'controller_energy_sensitivity.csv',index=False)
    amort=[]
    for jobs in C['costs']['preparation_amortization_scenarios']:
        amort.append(dict(jobs_per_preparation=jobs,seconds_per_job=(prep_tA+settle)/jobs+read_t,
            device_proxy_J_per_job=(prep_eA+powerA*settle)/jobs+powerA*read_t,
            operating_span_s=jobs*read_t,note='Speculative reuse of a prepared mode. Stationarity/retention over the whole span and independent success trials are not established.'))
    pd.DataFrame(amort).to_csv(OUT/'preparation_amortization.csv',index=False)
    assumptions=dict(dt_s=DT,read_samples=steps,read_time_s=read_t,prep_active_s=prep_tA,prep_quiet_s=prep_tQ,
        prep_active_set_voltage_J=prep_eA,prep_quiet_set_voltage_J=prep_eQ,power_active_W=powerA,power_quiet_W=powerQ,
        settling_s=settle,voltage_is_programmed=True,actual_device_voltage_available=False,system_power_measured=False,
        calibration_cost_amortized_excluded_for_software_surrogates=True,
        warning='Optimistic per-run scenarios are not measured live hardware solves. Actual-source acquisition costs are separately tabulated; gaps have unknown energy.')
    (OUT/'cost_assumptions.json').write_text(json.dumps(assumptions,indent=2))
    print(cost.round(6).to_string(),flush=True);print(ts.round(4).to_string(index=False),flush=True);print(pd.DataFrame(protocol).round(4).to_string(index=False),flush=True)

if __name__=='__main__':main()
