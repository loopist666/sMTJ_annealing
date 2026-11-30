import benchmark as b
from benchmark import OUT,C,BANK,Z,np,pd,json

def main():
    inv=pd.read_csv(OUT/'record_inventory.csv').set_index('key');w=pd.read_csv(OUT/'source_window_metrics.csv');early=w[w.window=='early'].set_index('key')
    cycles=[]
    for k in range(1,7):
        suffix='' if k==1 else str(k);neg='160R4C5-1V'+suffix;pos='160R4C51V'+suffix
        cycles.append(dict(cycle=k,negative_sigma_4Hz_uA=early.loc[neg,'sigma_uA'],positive_sigma_4Hz_uA=early.loc[pos,'sigma_uA'],
            ratio_4Hz=early.loc[neg,'sigma_uA']/early.loc[pos,'sigma_uA'],
            native_negative_sigma_uA=inv.loc[neg,'native_sigma_uA'],native_positive_sigma_uA=inv.loc[pos,'native_sigma_uA']))
    pd.DataFrame(cycles).to_csv(OUT/'cycle_polarity_pairs.csv',index=False)
    mode=[]
    for name in C['primary_modes']:
        for key in BANK['bank'][name]['test']:
            power=early.loc[key,'read_power_set_W'];prep='Run3210' if name=='prepared_quiet' else 'Run3215' if name=='prepared_active' else None
            mode.append(dict(mode=name,record=key,read_time_s=C['steps']*C['dt_s'],read_power_set_mW=1000*power,read_only_set_J=power*C['steps']*C['dt_s'],
                preparation_record=prep,preparation_set_J=inv.loc[prep,'recorded_set_voltage_J'] if prep else np.nan,
                preparation_s=inv.loc[prep,'duration_s'] if prep else np.nan,
                scope='128 s read-only proxy from test-window mean current; cycle history/preparation cost unknown, not zero. V is programmed.'))
    md=pd.DataFrame(mode);md.to_csv(OUT/'mode_costs.csv',index=False)
    d=pd.read_csv(OUT/'policy_test_trials.csv.gz');ee=[]
    # Exact common-bin reading integral for each replayed sample window.
    for (key,off),g in d[d.source_record.notna()].groupby(['source_record','source_offset']):
        off=int(off);tt=Z[key+'_t'];current=Z[key+'_i'][(tt>10)&(tt<=140)][off:off+C['steps']]
        energy=float(np.sum(abs(current))*1e-6*abs(inv.loc[key,'voltage'])*C['dt_s'])
        ee.append(dict(source_record=key,source_offset=off,read_only_set_J=energy))
    e=pd.DataFrame(ee);dd=d.merge(e,on=['source_record','source_offset'],how='left')
    avg=dd.groupby('method').agg(success=('success','mean'),mean_read_only_set_J=('read_only_set_J','mean')).reset_index()
    avg.to_csv(OUT/'policy_read_energy.csv',index=False)
    # Conditional TTS estimates exclude preparation and controller; no independent hardware repeat claim.
    tt=[]
    for (method,problem),g in dd.groupby(['method','problem']):
        if method in ['sa','stagnation_restart','greedy'] or method.startswith('test_oracle'):continue
        success=g.success.mean();R=np.inf if success==0 else 1 if success==1 else np.ceil(np.log(.01)/np.log1p(-success))
        tt.append(dict(method=method,problem=problem,success=success,repeats99=R,read_only_tts99_s=R*128,
            read_only_ets99_set_J=R*g.read_only_set_J.mean(),zero_hits=success==0))
    tt=pd.DataFrame(tt);tt.to_csv(OUT/'conditional_read_tts.csv',index=False)
    tt.groupby('method').agg(median_read_only_tts99_s=('read_only_tts99_s','median'),median_read_only_ets99_set_J=('read_only_ets99_set_J','median'),
        zero_hit_problems=('zero_hits','sum'),problems=('problem','size')).to_csv(OUT/'conditional_read_tts_summary.csv')
    summary=dict(canonical_device='R4C4_R4C5_same_device',identity_basis='Explicit user correction in this chat',
        cycle_pairs=6,negative_more_active_pairs=int(sum(x['ratio_4Hz']>1 for x in cycles)),cycle_ratio_min=min(x['ratio_4Hz'] for x in cycles),cycle_ratio_max=max(x['ratio_4Hz'] for x in cycles),
        common_dt_s=.25,source_processing='Completed-bin means followed by causal 2 s EMA residual; 10-140 s for primary.',
        voltage_sweep_native_sigma_ratio=float(inv.loc['160R4C5-1.5VA1V','native_sigma_uA']/inv.loc['160R4C50.01VA1V','native_sigma_uA']),
        prepared_test_sigma_ratio=float(early.loc['Run3219','sigma_uA']/early.loc['Run3214','sigma_uA']),
        compliance_limited_IT_records=int(((inv.kind=='IT')&(inv.compliance_fraction>0)).sum()),
        observed_IT_records=int((inv.kind=='IT').sum()),observed_IV_records=int((inv.kind=='IV').sum()),
        no_live_hardware_solves=True,actual_device_voltage_available=False)
    (OUT/'evidence_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
    print(md[['mode','record','read_only_set_J','preparation_set_J']].round(4).to_string(index=False),flush=True)

if __name__=='__main__':main()
