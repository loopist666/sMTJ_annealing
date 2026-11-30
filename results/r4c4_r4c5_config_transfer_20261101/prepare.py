from pathlib import Path
import os,sys,json,hashlib
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]

os.environ['MPLCONFIGDIR']=str(OUT/'.mplconfig')
import numpy as np
import pandas as pd
import openpyxl
from scipy import stats,signal
C=json.loads((OUT/'config.json').read_text())

def settings(sh,names):
    out={n:{} for n in names};active=None
    for row in sh.values:
        v=[str(x).strip() for x in row if x is not None]
        if len(v)==1 and v[0] in out:active=v[0]
        elif active and 1<len(v)<=8:out[active][v[0]]=v[-1]
    return out

def residual(t,x):
    b=x[0];r=np.zeros_like(x)
    for k in range(1,len(x)):
        r[k]=x[k]-b;b+=-np.expm1(-(t[k]-t[k-1])/C['ema_tau_s'])*r[k]
    return r

def common_series(t,x):
    # Causal completed-bin means. No interpolation across records/gaps, no upsampling.
    n=int(np.floor(t[-1]/C['dt_s']));binid=np.floor(t/C['dt_s']).astype(int)
    sums=np.bincount(binid,weights=x,minlength=n+1)[:n];count=np.bincount(binid,minlength=n+1)[:n]
    assert (count>0).all();tm=(np.arange(n)+1)*C['dt_s'];y=sums/count
    return tm,y,residual(tm,y)

def metrics(x,dt):
    sd=x.std();return dict(sigma_uA=float(sd),lag1=float(np.corrcoef(x[:-1],x[1:])[0,1]),
        p90_abs_uA=float(np.quantile(abs(x),.9)),p99_abs_uA=float(np.quantile(abs(x),.99)),
        excess_kurtosis=float(stats.kurtosis(x)),mean_residual_uA=float(x.mean()))

def main():
    files=sorted((ROOT/'data/raw/r4c5').glob('*/*.xlsx'))
    files.append(Path('data/raw/msee_1029/+1.5to-1v&-1.5to-1v/Custom Test_2#1.xlsx'))
    meta=[];windows=[];pack={};manifest=[];records={};native=[]
    for path in files:
        wb=openpyxl.load_workbook(path,read_only=True,data_only=True);st=settings(wb['Settings'],wb.sheetnames)
        manifest.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for sh in wb:
            it=iter(sh.values);head=next(it,())
            if 'AI' not in head or 'AV' not in head:continue
            names=[n for n in ['Time','AI','AV'] if n in head];inds=[head.index(n) for n in names]
            a=np.array([[row[k] for k in inds] for row in it if any(v is not None for v in row)],float)
            assert np.isfinite(a).all();a={k:a[:,n] for n,k in enumerate(names)}
            key=sh.title;assert key not in records;records[key]=a
            x=a['AI'];v=a['AV'];s=st.get(key,{});is_it='Time' in a
            record=dict(key=key,source=str(path),group=path.parent.name,original_label='R4C5' if 'r4c5' in str(path) else 'R4C4',canonical_device=C['device_identity'],
                kind='IT' if is_it else 'IV',timestamp=s.get('Last Executed'),voltage=float(np.median(v)),voltage_min=float(v.min()),voltage_max=float(v.max()),
                n=len(x),mean_mA=float(x.mean()*1e3),compliance_fraction=float(np.mean(abs(x)>=.99*.105)),voltage_measurement=s.get('Measure Voltage','unknown'))
            if is_it:
                t=a['Time']-a['Time'][0];assert (np.diff(t)>0).all();dt=float(np.median(np.diff(t)))
                rr=residual(t,x)*1e6;tt,yy,zz=common_series(t,x*1e6)
                record.update(native_dt_s=dt,duration_s=float(t[-1]),recorded_set_voltage_J=float(np.trapezoid(abs(v*x),t)),native_sigma_uA=float(rr[t>=10].std()))
                pack[key+'_t']=tt;pack[key+'_r']=zz;pack[key+'_i']=yy
                for lo,hi,label in [(10,140,'early'),(170,300,'middle'),(380,510,'late')]:
                    use=(tt>lo)&(tt<=hi)
                    if tt[-1]<hi:continue
                    windows.append(dict(key=key,window=label,start_s=lo,stop_s=hi,voltage=record['voltage'],n=int(use.sum()),mean_abs_mA=float(abs(yy[use]).mean()/1e3),
                        read_power_set_W=float(abs(record['voltage'])*abs(yy[use]).mean()/1e6),**metrics(zz[use],C['dt_s'])))
            meta.append(record)
        wb.close()
    pd.DataFrame(meta).sort_values('timestamp').to_csv(OUT/'record_inventory.csv',index=False)
    ww=pd.DataFrame(windows);ww.to_csv(OUT/'source_window_metrics.csv',index=False);np.savez_compressed(OUT/'source_traces.npz',**pack)
    bank={mode:{} for mode in C['primary_modes']}
    for split in ['train','validation','test']:
        for mode,sign in [('cycle_positive',''),('cycle_negative','-')]:
            bank[mode][split]=[f'160R4C5{sign}1V'+('' if n==1 else str(n)) for n in C['splits']['cycle_'+split]]
        for mode in ['prepared_active','prepared_quiet']:bank[mode][split]=['Run'+str(n) for n in C['splits'][mode][split]]
    for mode,splits in bank.items():
        for split,keys in splits.items():
            for key in keys:
                x=pack[key+'_r'][(pack[key+'_t']>10)&(pack[key+'_t']<=140)]
                assert len(x)>=C['steps']
    calibrate={}
    for mode in bank:
        xx=[pack[k+'_r'][(pack[k+'_t']>10)&(pack[k+'_t']<=140)] for k in bank[mode]['train']]
        prev=np.concatenate([x[:-1] for x in xx]);after=np.concatenate([x[1:] for x in xx]);co=np.linalg.lstsq(np.c_[np.ones(len(prev)),prev],after,rcond=None)[0]
        calibrate[mode]=dict(sigma_uA=float(np.concatenate(xx).std()),mean_uA=float(np.concatenate(xx).mean()),ar_b_uA=float(co[0]),ar_phi=float(np.clip(co[1],-.995,.995)),ar_innovation_sigma_uA=float(np.std(after-co[0]-co[1]*prev)))
    ref=calibrate['cycle_negative']['sigma_uA']
    (OUT/'source_bank.json').write_text(json.dumps(dict(bank=bank,calibration=calibrate,reference_sigma_uA=ref),indent=2))
    (OUT/'input_manifest.json').write_text(json.dumps(manifest,indent=2))
    # In the legacy cycle, a positive record is followed by the next negative record.
    # List sequence, do not invent unrecorded preparation voltage or time from sheet suffix A1V.
    cyc=pd.DataFrame(meta);cyc=cyc[cyc.group=='IT 1-1V CYCLE'].sort_values('timestamp');cyc.to_csv(OUT/'cycle_chronology.csv',index=False)
    print('records',len(meta),'IT',sum(r['kind']=='IT' for r in meta),'canonical device count',1,flush=True)
    print(pd.DataFrame(calibrate).T.round(4).to_string(),flush=True)
    print(ww[ww.key.str.contains('A1V')][['key','window','voltage','sigma_uA','read_power_set_W']].round(4).to_string(index=False),flush=True)

if __name__=='__main__':main()
