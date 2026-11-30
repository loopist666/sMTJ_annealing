import benchmark as b
from benchmark import OUT,np,pd

def main():
    d=pd.read_csv(OUT/'physical_test_trials.csv.gz');d=d[d.method.isin(['prepared_quiet','prepared_active'])]
    t=d.groupby(['base','energy_scale','method']).success.mean().unstack();dd=(t.prepared_quiet-t.prepared_active).unstack('energy_scale')
    rows=[];rng=np.random.default_rng(44281)
    for lam in dd.columns:
        for kind in ['quiet_minus_active','interaction_vs_scale_0.01']:
            v=dd[lam].to_numpy() if kind=='quiet_minus_active' else (dd[lam]-dd[.01]).to_numpy()
            boots=v[rng.integers(0,len(v),(4000,len(v)))].mean(1);lo,hi=np.quantile(boots,[.025,.975])
            rows.append(dict(energy_scale=lam,contrast=kind,difference=v.mean(),ci_low=lo,ci_high=hi,graph_clusters=len(v),inference='Conditional on reused physical records; exploratory unadjusted intervals.'))
    pd.DataFrame(rows).to_csv(OUT/'prepared_mode_interactions.csv',index=False)
    print(pd.DataFrame(rows).round(5).to_string(index=False))

if __name__=='__main__':main()
