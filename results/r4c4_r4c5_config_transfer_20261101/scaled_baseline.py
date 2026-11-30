"""Control for trivial global energy rescaling: one device mode, analytic electronic gain proportional to lambda."""
import benchmark as b
from sweep import read_problems
from benchmark import OUT,C,BANK,np,pd,json

def main():
    ii=b.inputs(read_problems('train'),C['train_starts'],'validation',834120);search=[]
    for mode in C['primary_modes']:
        for gain in [.125,.25,.5,1,2,4,8,16,32]:
            theta=2*gain*ii['lam'][:,None]*abs(ii['noise'][mode][0])/BANK['reference_sigma_uA']
            d=b.solve(ii,theta,'analytic_gain');search.append(dict(mode=mode,gain=gain,success=d.success.mean(),gap=d.gap.mean()))
    chosen=min(search,key=lambda x:(x['gap'],-x['success']));pd.DataFrame(search).to_csv(OUT/'analytic_gain_search.csv',index=False)
    (OUT/'analytic_gain_frozen.json').write_text(json.dumps(dict(**chosen,scope='Secondary control; selection uses original training instances and validation sources only. Same primary test instances reused. theta proportional to known energy_scale; physical mode stays fixed.'),indent=2))
    ii=b.inputs(read_problems('test'),C['test_starts'],'test',834121)
    theta=2*chosen['gain']*ii['lam'][:,None]*abs(ii['noise'][chosen['mode']][0])/BANK['reference_sigma_uA']
    d=b.solve(ii,theta,'fixed_mode_analytic_gain');d['source_record']=ii['noise'][chosen['mode']][1]
    d.to_csv(OUT/'analytic_gain_trials.csv.gz',index=False);b.summarize(d).to_csv(OUT/'analytic_gain_summary.csv',index=False)
    b.summarize(d,['method','energy_scale']).to_csv(OUT/'analytic_gain_by_scale.csv',index=False)
    base=pd.read_csv(OUT/'policy_test_trials.csv.gz');out=pd.concat([base[base.method=='select_by_scale'],d])
    rng=np.random.default_rng(871203);rows=[]
    for metric in ['success','gap']:
        tab=out.groupby(['base','method'])[metric].mean().unstack();dd=(tab.select_by_scale-tab.fixed_mode_analytic_gain).to_numpy()
        boot=dd[rng.integers(0,len(dd),(4000,len(dd)))].mean(1);lo,hi=np.quantile(boot,[.025,.975]);rows.append(dict(metric=metric,difference=dd.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(rows).to_csv(OUT/'analytic_gain_intervals.csv',index=False)
    print(chosen,flush=True);print(b.summarize(d).round(5).to_string(index=False),flush=True)

if __name__=='__main__':main()
