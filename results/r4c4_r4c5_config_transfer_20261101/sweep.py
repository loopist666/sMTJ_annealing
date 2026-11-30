"""Single-record voltage sweep: temporal transfer check, not independent programming validation."""
import benchmark as b
from benchmark import OUT,C,BANK,Z,np,pd,json,time

def read_problems(split):
    table=pd.read_csv(OUT/(split+'_problems.csv'));pack=np.load(OUT/(split+'_problems.npz'));ans=[]
    for r in table.itertuples():ans.append(dict(id=r.id,base=r.base,family=r.family,lam=r.energy_scale,J=pack[r.base+'_J']*r.energy_scale,h=pack[r.base+'_h']*r.energy_scale,opt=r.optimum))
    return ans

def sweep_noise(size,split,seed):
    rng=np.random.default_rng(seed);out={};lo,hi=C['sweep_windows_s'][split]
    for voltage in C['sweep_voltages']:
        key=f'160R4C5{voltage:g}VA1V';t=Z[key+'_t'];x=Z[key+'_r'][(t>lo)&(t<=hi)]
        offset=rng.integers(0,len(x)-C['steps']+1,size);out['bias_'+str(voltage)]=(x[offset[:,None]+np.arange(C['steps'])],np.repeat(key,size),offset)
    return out

def main():
    gain=json.loads((OUT/'frozen_policy.json').read_text())['global_gain']
    # Fixed interface gain inherited from primary experiment, no new sweep gain selection.
    pp=read_problems('train');ii=b.inputs(pp,C['train_starts'],'validation',834120);ii['noise']=sweep_noise(len(ii['s0']),'validation',44203)
    val=pd.concat([b.scored(ii,mode,gain) for mode in ii['noise']]);fixed=b.choices(val,[]);selector=b.choices(val,['energy_scale']);context=b.choices(val,['family','energy_scale'])
    frozen=dict(global_gain=gain,fixed=fixed,scale_selector=selector,context_selector=context,
        scope='Secondary single-record voltage study; temporal validation 170-300 s and test 380-510 s. Existing primary optimization test instances reused. No independent voltage-setting repetitions.')
    (OUT/'sweep_frozen.json').write_text(json.dumps(frozen,indent=2));print('FROZEN',json.dumps(frozen),flush=True)
    b.summarize(val,['method','energy_scale']).to_csv(OUT/'sweep_validation_surface.csv',index=False)
    pp=read_problems('test');ii=b.inputs(pp,C['test_starts'],'test',834121);ii['noise']=sweep_noise(len(ii['s0']),'test',44204)
    test=[]
    for mode in ii['noise']:
        d=b.scored(ii,mode,gain);test.append(d);print('SWEEP',mode,d.success.mean(),flush=True)
    test=pd.concat(test);test.to_csv(OUT/'sweep_test_trials.csv.gz',index=False)
    out=pd.concat([b.policy(test,fixed,'best_fixed',[]),b.policy(test,selector,'select_by_scale',['energy_scale']),b.policy(test,context,'select_by_context',['family','energy_scale']),
        b.policy(test,b.choices(test,['family','energy_scale']),'test_oracle_not_deployable',['family','energy_scale'])])
    out.to_csv(OUT/'sweep_policy_trials.csv.gz',index=False);b.summarize(out).to_csv(OUT/'sweep_summary.csv',index=False)
    b.summarize(test,['method','energy_scale']).to_csv(OUT/'sweep_test_surface.csv',index=False)
    rng=np.random.default_rng(87124);cis=[]
    for target in ['select_by_scale','select_by_context']:
        for metric in ['success','gap']:
            q=out[out.method.isin([target,'best_fixed'])].groupby(['base','method'])[metric].mean().unstack();dd=(q[target]-q.best_fixed).to_numpy()
            boot=dd[rng.integers(0,len(dd),(4000,len(dd)))].mean(1);lo,hi=np.quantile(boot,[.025,.975]);cis.append(dict(target=target,metric=metric,difference=dd.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(cis).to_csv(OUT/'sweep_intervals.csv',index=False);print(b.summarize(out).round(5).to_string(index=False),flush=True)

if __name__=='__main__':main()
