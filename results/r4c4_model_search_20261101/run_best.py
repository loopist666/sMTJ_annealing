"""Reproduce the recommended software or measured-source hybrid prototype."""
import argparse
import search as s
from search import np,pd,json,OUT,C,time

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',choices=['ar','measured','hybrid_model','fast_software'],default='ar')
    ap.add_argument('--seed',type=int,default=5911);ap.add_argument('--spins',type=int,default=20)
    ap.add_argument('--steps',type=int,default=2048);ap.add_argument('--problem',help='NPZ with J,h; E=-sJs/2-hs; 2 to 24 spins')
    ap.add_argument('--output',default=str(OUT/'demo'))
    a=ap.parse_args();path=s.m.Path(a.output);path.mkdir(parents=True,exist_ok=True)
    if a.problem:
        p=np.load(a.problem);J=p['J'].astype(float);h=p['h'].astype(float);n=len(h)
        assert J.shape==(n,n) and 2<=n<=24 and np.allclose(J,J.T) and np.allclose(np.diag(J),0)
        scale=float(np.median(np.sqrt(np.sum(J*J,axis=1)+h*h)));assert scale>0;J/=scale;h/=scale;opt=s.old.exact_energy(J,h)
    else:
        n=a.spins;assert 2<=n<=24;J,h,opt,scale=s.old.problem('dense_glass',a.seed+300,n)
    assert a.steps>0;method={'ar':'hybrid_restart_ar','measured':'hybrid_restart_unconditional','hybrid_model':'hybrid_restart_surrogate','fast_software':'stagnation_greedy'}[a.source]
    pars=json.loads((OUT/'confirmation_frozen.json').read_text())['parameters'][method]
    rng=np.random.default_rng(a.seed);ii=dict(J=J[None],h=h[None],opt=np.array([opt]),s0=rng.choice([-1.,1.],(1,n)),
        sites=rng.integers(0,n,(a.steps,1)),pid=np.array(['demo']),family=np.array(['user' if a.problem else 'dense_glass']),seed=np.array([a.seed]),
        active_run=3219 if a.source=='measured' else -1,quiet_run=-1,exp=rng.exponential(size=(1,a.steps)))
    t=time.perf_counter()
    if a.source=='measured':
        x=s.m.series(3219);assert a.steps<=len(x);ii['active']={k:v[:a.steps][None,:] for k,v in s.features(x).items()}
    elif a.source=='fast_software':ii['active']={k:np.zeros((1,a.steps)) for k in ['amp','jump','event']}
    else:
        model='gaussian_ar' if a.source=='ar' else s.SELECTED
        x=s.m.generate(s.FM['active'][model],rng,1,a.steps+128);ii['active']={k:v[:,128:] for k,v in s.features(x).items()}
    d,spins=s.solve(ii,method,pars,steps=a.steps,keep_states=True);elapsed=time.perf_counter()-t
    r=d.iloc[0].to_dict();r.update(source=a.source,parameters=pars,compute_elapsed_s=elapsed,energy_scale_to_input=scale,
        best_spins=spins[0].astype(int).tolist(),scope='Software execution. Measured mode replays existing data; no live instrument control. Exact optimum only scores the answer.')
    (path/'result.json').write_text(json.dumps(r,indent=2));np.savez_compressed(path/'solution.npz',J=J,h=h,spins=spins[0],energy_scale=scale)
    print(json.dumps(r,indent=2))

if __name__=='__main__':main()
