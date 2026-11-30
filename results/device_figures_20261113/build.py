"""Read-only extraction, scientific figures, and exploratory stochastic arithmetic replay."""
from pathlib import Path
import os, sys, json, hashlib, csv, shutil
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

os.environ['MPLCONFIGDIR'] = str(OUT/'.mplconfig')
import numpy as np
import pandas as pd
import openpyxl
from scipy import signal, stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_path=Path('/System/Library/Fonts/Supplemental/Arial Unicode.ttf')
if font_path.exists():font_manager.fontManager.addfont(str(font_path))
available_fonts={font.name for font in font_manager.fontManager.ttflist}
chosen_font=next((name for name in ['Arial Unicode MS','Noto Sans CJK SC','DejaVu Sans'] if name in available_fonts),'DejaVu Sans')
plt.rcParams.update({'font.family':chosen_font, 'font.size':11,
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.unicode_minus':False,
    'axes.titlepad':11, 'svg.fonttype':'path', 'savefig.facecolor':'white'})
LOOK = ROOT/'results/device_lookup_20261112'
HARD = ROOT/'results/programmability_hardware_20261110'
ISING = ROOT/'results/r4c4_r4c5_config_transfer_20261101'
rows = json.loads((LOOK/'records.json').read_text())
meta = {r['id']:r for r in rows}
sources = json.loads((LOOK/'sources.json').read_text())
COL = {'quiet':'#277da8', 'active':'#dd7139', 'pos2':'#48a099', 'neg2':'#a85a98'}
GROUP = {'quiet':['Run3212','Run3213','Run3214'], 'active':['Run3217','Run3218','Run3219'],
    'pos2':['Run3199','Run3200','Run3201'], 'neg2':['Run3205','Run3206','Run3207','Run3208','Run3209']}
LABEL = {'quiet':'+1.5 V 预处理', 'active':'−1.5 V 预处理',
    'pos2':'+2 V 预处理（限流）', 'neg2':'−2 V 预处理（限流）'}
P = np.array([.1,.25,.5,.75,.9])

def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

# Lock this exploratory arithmetic design before any new replay scores are computed.
protocol = dict(date='2026-11-13',status='既有数据的回顾性功能回放；不是新硬件实验或全盲确认',
    raw_window_s=[10,140],baseline='causal 2 s EMA pre-update residual',
    probability_window_s=[20,140],probability_grid=P.tolist(),
    gains_ohm={'quiet':10000,'active':1000},adc_bits=16,adc_range_V=[-2.5,2.5],
    calibration_records=['Run3212','Run3217'],validation_records=['Run3213','Run3218'],
    evaluation_records=['Run3214','Run3219'],
    probability_method='Existing validation-selected past_512; update every 8 samples; no future data',
    multiplication='Pair evaluation records at equal sample index after window selection; truncate to common length; no shifts, shuffling, or tuning',
    same_stream_control='Use Run3214 for both operands',software_control='200 independent uniform PRNG pairs, seed 20261113, same N',
    caveats=['Two source branches were recorded sequentially on ONE device, not simultaneous independent ports',
             'All probability pairs reuse the same traces; not 25 independent hardware replications',
             'Neither physical entropy nor optimal hardware performance is inferred'])
dump('protocol.json',protocol)

def residual(t,x,tau=2.):
    b=x[0]; r=np.zeros(len(x))
    for i in range(1,len(x)):
        r[i]=x[i]-b
        b+=-np.expm1(-(t[i]-t[i-1])/tau)*r[i]
    return r

def acf(x,nlag):
    y=np.asarray(x,float)-np.mean(x)
    z=signal.correlate(y,y,method='fft',mode='full')[len(y)-1:]
    return z[:nlag+1]/z[0]

def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=190,bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)

def newfig(title,sub,nrows=2,ncols=2,size=(13,8.4)):
    fig,ax=plt.subplots(nrows,ncols,figsize=size,layout='constrained')
    fig.suptitle(title+'\n'+sub,fontsize=15)
    return fig,np.asarray(ax)

def event_rate(r,t,h):
    state=0;count=0
    for z in r:
        nxt=1 if z>=h else (-1 if z<=-h else state)
        if state and nxt!=state:count+=1
        state=nxt
    return count/(t[-1]-t[0])

raw={}
for s in sources:
    path=Path(s['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==s['sha256']
    w=openpyxl.load_workbook(path,read_only=True,data_only=True)
    for sh in w:
        it=iter(sh.values);header=next(it,())
        if 'AI' not in header or 'AV' not in header:continue
        names=[x for x in ['Time','AI','AV'] if x in header];ix=[header.index(x) for x in names]
        a=np.array([[v[j] for j in ix] for v in it if v[ix[0]] is not None],float)
        d=dict(zip(names,a.T));assert np.isfinite(a).all()
        if 'Time' in d:
            d['t']=d['Time']-d['Time'][0];assert (np.diff(d['t'])>0).all()
            d['r']=residual(d['t'],d['AI'])*1e6
        raw[sh.title]=d
    w.close()
assert len(raw)==104

metrics=[]
for k,d in raw.items():
    if 't' not in d or d['t'][-1]<140:continue
    t=d['t'];u=(t>=10)&(t<=140);r=d['r'][u];x=d['AI'][u]
    sigma=r.std();assert np.isclose(sigma,meta[k]['common_sigma_uA'],rtol=1e-9)
    delta=np.diff(x);z=(delta-delta.mean())/delta.std()
    a=acf(r,min(280,len(r)-1));dt=np.median(np.diff(t))
    rec=dict(id=k,group=meta[k]['group'],device=meta[k]['device'],read_V=meta[k]['read_V'],
        fs_Hz=1/dt,mean_abs_mA=abs(x).mean()*1000,sigma_uA=sigma,
        residual_lag1=float(a[1]),increment_excess_kurtosis=float(stats.kurtosis(delta)),
        increment_tail_gt3=float(np.mean(abs(z)>3)))
    for h in [5,20,100,500]:rec[f'event_h{h}_per_s']=event_rate(r,t[u],h)
    metrics.append(rec)
pd.DataFrame(metrics).to_csv(OUT/'record_metrics.csv',index=False)

# 1. All repeats for the clean same-read comparison, plus all signed prep groups.
fig,ax=newfig('图 1  预处理历史改变同一器件的读出行为',
    '共同 −1 V 读出；涨落采用 2 s 因果去基线、10–140 s；每种符号条件仅一次明确预处理')
for mode in ['quiet','active']:
    for j,k in enumerate(GROUP[mode]):
        d=raw[k];u=(d['t']>=10)&(d['t']<=140)
        ax[0,0].plot(d['t'][u],abs(d['AI'][u])*1000,c=COL[mode],alpha=[1,.55,.3][j],lw=.8,
            label=LABEL[mode] if j==0 else None)
ax[0,0].set(title='A  全部三次长读的原始电流',xlabel='每条记录内时间（s）',ylabel='|I|（mA）');ax[0,0].legend(fontsize=9)
for mode,k in [('quiet','Run3212'),('active','Run3217')]:
    d=raw[k];u=(d['t']>=10)&(d['t']<=140)
    ax[0,1].plot(d['t'][u],d['r'][u],lw=.8,c=COL[mode],label=f'{LABEL[mode]} / {k}')
ax[0,1].set(title='B  各分支第一条长读，保持同一纵轴',xlabel='记录内时间（s）',ylabel='因果电流残差（µA）');ax[0,1].legend(fontsize=9)
for mode in GROUP:
    rr=[meta[k] for k in GROUP[mode]]
    ax[1,0].scatter([r['common_mean_mA'] for r in rr],[r['common_sigma_uA'] for r in rr],c=COL[mode],s=50,label=LABEL[mode])
ax[1,0].set(title='C  平均电流不能单独描述涨落强度',xlabel='平均 |I|（mA）',ylabel='残差标准差 σ（µA）',yscale='log');ax[1,0].legend(fontsize=9)
for j,mode in enumerate(GROUP):
    s=np.array([meta[k]['common_sigma_uA'] for k in GROUP[mode]])
    ax[1,1].scatter(j+np.linspace(-.12,.12,len(s)),s,c=COL[mode],s=40)
    ax[1,1].plot([j-.22,j+.22],[np.median(s)]*2,color=COL[mode],lw=3)
    ax[1,1].text(j,max(s)*1.35,f'中位数 {np.median(s):.2f}',ha='center',fontsize=9)
ax[1,1].set(title='D  圆点为读出记录，横线为中位数',xticks=range(4),xticklabels=['+1.5 V','−1.5 V','+2 V*','−2 V*'],xlabel='预处理设定电压（* 表示限流）',ylabel='残差标准差 σ（µA）',yscale='log',ylim=(3,800))
save(fig,'01_preparation_behavior')

# 2. Shape, autocorrelation and threshold-dependent event rate, no physical flip labels.
fig,ax=newfig('图 2  器件输出具有分布形状和时间结构',
    '±1.5 V 预处理后 −1 V 读出；每条记录独立标准化；统计为描述性，不将采样点视为独立实验')
shape=[]
for mode in ['quiet','active']:
    zz=[];inc=[];aa=[];ee=[]
    for k in GROUP[mode]:
        d=raw[k];u=(d['t']>=10)&(d['t']<=140);r=d['r'][u]
        zz.append((r-r.mean())/r.std());dx=np.diff(d['AI'][u]);inc.append((dx-dx.mean())/dx.std())
        aa.append(acf(r,140));ee.append([event_rate(r,d['t'][u],h) for h in [5,20,100,500]])
    z=np.concatenate(zz);dx=np.concatenate(inc);hist,edges=np.histogram(z,bins=np.linspace(-6,6,81),density=False)
    dens=hist/len(z)/np.diff(edges);ax[0,0].plot((edges[1:]+edges[:-1])/2,dens,c=COL[mode],label=LABEL[mode])
    thresh=np.linspace(.25,8,150);tail=np.array([np.mean(abs(dx)>v) for v in thresh]);ok=tail>0
    ax[0,1].semilogy(thresh[ok],tail[ok],c=COL[mode],label=LABEL[mode])
    aa=np.array(aa);lag=np.arange(141)*np.median(np.diff(raw[GROUP[mode][0]]['t']))
    ax[1,0].plot(lag,np.median(aa,axis=0),c=COL[mode],label=LABEL[mode])
    ax[1,0].fill_between(lag,aa.min(axis=0),aa.max(axis=0),color=COL[mode],alpha=.12)
    for e in ee:ax[1,1].plot([5,20,100,500],e,'o-',c=COL[mode],alpha=.4,ms=4)
    ax[1,1].plot([5,20,100,500],np.median(ee,axis=0),'o-',c=COL[mode],lw=2,label=LABEL[mode])
    shape.append(dict(mode=mode,normalized_increment_tail_gt3=float(np.mean(abs(dx)>3)),
        per_record_lag1=[float(a[1]) for a in aa]))
x=np.linspace(-6,6,250);ax[0,0].plot(x,stats.norm.pdf(x),'k--',lw=1,label='标准正态参考')
ax[0,0].set(title='A  标准化后仍需比较分布形状',xlabel='残差 z = (r − 平均值) / σ',ylabel='概率密度');ax[0,0].legend(fontsize=9)
ax[0,1].semilogy(thresh,2*stats.norm.sf(thresh),'k--',lw=1,label='标准正态参考')
ax[0,1].set(title='B  相邻样本增量的尾部概率',xlabel='中心化、标准化增量的绝对值阈值',ylabel='超过阈值的比例',ylim=(1e-5,1));ax[0,1].legend(fontsize=9)
ax[1,0].axhline(0,color='#999',lw=.7);ax[1,0].set(title='C  残差自相关：线为中位，带为记录范围',xlabel='时间滞后（s）',ylabel='自相关系数');ax[1,0].legend(fontsize=9)
ax[1,1].set(title='D  双阈值事件率依赖判决阈值',xlabel='Schmitt 阈值 ±h（µA）',ylabel='观测双向事件率（次/s）',xscale='log');ax[1,1].legend(fontsize=9)
save(fig,'02_distribution_dynamics');dump('shape_summary.json',shape)

# 3. Other historical characteristics, preserving their different sampling conditions.
fig,ax=newfig('图 3  历史数据揭示读出、时间演化与恢复特性',
    'R4C4 / R4C5 为同一器件；不同批次单独解释，不把非平稳记录合并拟合',2,3,(17,9))
for sign,keys,c in [(1,['Run3194','Run3195'],COL['quiet']),(-1,['Run3189','Run3190'],COL['active'])]:
    for j,k in enumerate(keys):
        d=raw[k];u=(d['t']>=10)&(d['t']<=140)
        ax[0,0].plot(d['t'][u],abs(d['AI'][u])*1e3,c=c,alpha=1-.5*j,lw=.8,label=f'连续 {sign:+g} V 历史' if j==0 else None)
ax[0,0].set(title='A  连续 ±1 V 历史后，−1.5 V 读出',xlabel='记录内时间（s）',ylabel='|I|（mA）');ax[0,0].legend(fontsize=9)
for mode in GROUP:
    rr=[meta[k] for k in GROUP[mode]]
    ax[0,1].plot([r['clock_age_at_read_start_s'] for r in rr],[r['common_sigma_uA'] for r in rr],'o-',c=COL[mode],label=LABEL[mode])
ax[0,1].set(title='B  后续读出活动度并非常数',xlabel='预处理结束后的近似记录开始时间（s）',ylabel='残差 σ（µA）',yscale='log');ax[0,1].legend(fontsize=8)
rr=sorted([r for r in rows if r['group']=='0.01~2V IT'],key=lambda r:r['read_V'])
for label,field,marker in [('10–140 s','common_sigma_uA','o'),('380–510 s','old_late_sigma_uA','s')]:
    ax[0,2].plot([r['read_V'] for r in rr],[r[field] for r in rr],marker+'--',label=label)
ax[0,2].set(title='C  旧偏压系列：幅度与年龄共同作用',xlabel='记录的设定读出电压（V）',ylabel='残差 σ（µA）',yscale='log');ax[0,2].legend(fontsize=9)
for k in [r['id'] for r in rows if r['kind']=='IV']:
    d=raw[k];ax[1,0].plot(d['AV'],d['AI']*1000,lw=.7,alpha=.4,color='#536f9a')
ax[1,0].set(title='D  24 条历史 I–V 扫描的响应范围',xlabel='设定扫描电压（V）',ylabel='I（mA）')
ax[1,0].text(.04,.94,'各线按采集顺序连接\n扫描曲线不等于随机状态的驻留分布',transform=ax[1,0].transAxes,va='top',fontsize=9)
for k,c,l in [('Run3170',COL['quiet'],'等待前 Run3170'),('Run3172',COL['active'],'0 V 钳位 844 s 后 Run3172')]:
    d=raw[k];u=(d['t']>=10)&(d['t']<=140);ax[1,1].plot(d['t'][u],d['r'][u],c=c,lw=.8,label=l)
ax[1,1].set(title='E  一次等待后的活动恢复实例',xlabel='各记录内时间（s）',ylabel='残差（µA）');ax[1,1].legend(fontsize=8)
d=raw['Run3184'];ax[1,2].plot(d['t'],d['AI']*1000,color='#5c8a6c',lw=1)
ax[1,2].axvspan(90,100,color='#ecc164',alpha=.25)
ax[1,2].set(title='F  +1 V 读出下的延迟变化实例',xlabel='Run3184 记录内时间（s）',ylabel='I（mA）')
ax[1,2].text(.04,.07,'一次实例；未证明可重复的定时开关',transform=ax[1,2].transAxes,fontsize=9)
save(fig,'03_historical_characteristics')

# 4. Reproduce the previously frozen causal probability interface, exactly.
def quantize(r,Z):
    lsb=5/2**16
    return np.clip(np.rint(r*1e-6*Z/lsb),-32768,32767)*lsb/Z

bits={};probrows=[];threshdata={}
for mode in ['quiet','active']:
    Z=protocol['gains_ohm'][mode];cal=raw[GROUP[mode][0]];u=(cal['t']>=20)&(cal['t']<=140)
    fixed=np.quantile(quantize(cal['r'],Z)[u],1-P)
    k=GROUP[mode][-1];d=raw[k];y=quantize(d['r'],Z);inds=np.flatnonzero((d['t']>=20)&(d['t']<=140))
    qs=np.empty((len(inds),len(P)))
    for n,j in enumerate(inds):
        anchor=j-j%8;assert anchor>=512 and anchor<=j
        qs[n]=np.quantile(y[anchor-512:anchor],1-P)
    for method,q in [('frozen',fixed),('past_512',qs)]:
        b=y[inds,None]>q;bits[(mode,method)]=b
        for j,p in enumerate(P):
            probrows.append(dict(mode=mode,key=k,method=method,p_target=p,p_observed=b[:,j].mean(),
                abs_error=abs(b[:,j].mean()-p),lag1=float(np.corrcoef(b[:-1,j],b[1:,j])[0,1]) if b[:,j].std()>0 else None,count=len(b)))
    threshdata[mode]=(d['t'][inds],y[inds]*Z,qs*Z)
pr=pd.DataFrame(probrows);pr.to_csv(OUT/'probability_replay.csv',index=False)
prev=pd.read_csv(HARD/'probability_replay.csv');prev=prev[prev.split=='test']
for r in probrows:
    old=prev[(prev['mode']==r['mode'])&(prev.method==r['method'])&(prev.p_target==r['p_target'])]
    assert len(old)==1 and abs(old.iloc[0].p_observed-r['p_observed'])<1e-12
fig,ax=newfig('图 4  实测波形可以生成可设定概率的比特',
    '保留原校准 / 验证 / 留出划分；此处评估 Run3214 与 Run3219；16 bit 理想 ADC 回放，无新增硬件')
for i,mode in enumerate(['quiet','active']):
    for method,ls,label in [('frozen','--','固定阈值'),('past_512','-','仅用过去 512 点更新阈值')]:
        q=pr[(pr['mode']==mode)&(pr.method==method)]
        ax[0,i].plot(q.p_target,q.p_observed,'o'+ls,c=COL[mode],label=f'{label}\nMAE = {100*q.abs_error.mean():.2f} 个百分点')
    ax[0,i].plot([0,1],[0,1],'k:',lw=1);ax[0,i].set(title=('A  安静分支' if i==0 else 'B  活跃分支'),xlabel='目标概率 p',ylabel='输出比特为 1 的频率',xlim=(0,1),ylim=(0,1));ax[0,i].legend(fontsize=9)
t,y,q=threshdata['active'];u=(t>=40)&(t<=50)
ax[1,0].plot(t[u],y[u],c=COL['active'],lw=1,label='电流残差经增益后的电压')
ax[1,0].plot(t[u],q[u,2],c='#26384c',lw=1,label='p = 0.5 的过去数据阈值')
ax[1,0].set(title='C  比较器：电压大于阈值时输出 1',xlabel='Run3219 时间（s）',ylabel='交流支路电压（V）');ax[1,0].legend(fontsize=9)
for mode in ['quiet','active']:
    b=bits[(mode,'past_512')][:,2];a=acf(b,140);dt=np.median(np.diff(raw[GROUP[mode][-1]]['t']))
    ax[1,1].plot(np.arange(141)*dt,a,c=COL[mode],label=f'{LABEL[mode]}，lag1 = {a[1]:.2f}')
ax[1,1].axhline(0,c='#aaa',lw=.7);ax[1,1].set(title='D  概率准确不等于时间独立',xlabel='比特时间滞后（s）',ylabel='p = 0.5 比特自相关');ax[1,1].legend(fontsize=9)
save(fig,'04_probability_bits')

# 5. New deterministic replay of AND arithmetic and a necessary correlation control.
A=bits[('quiet','past_512')];B=bits[('active','past_512')];N=min(len(A),len(B));A=A[:N];B=B[:N]
prod=P[:,None]*P[None,:];cross=(A.astype(int).T@B.astype(int))/N
same=(A.astype(int).T@A.astype(int))/N
cov=cross-A.mean(axis=0)[:,None]*B.mean(axis=0)[None,:]
ar=[]
for i,p in enumerate(P):
    for j,q in enumerate(P):
        ar.append(dict(p=p,q=q,target=p*q,observed=cross[i,j],error=cross[i,j]-p*q,
            marginal_A=A[:,i].mean(),marginal_B=B[:,j].mean(),cross_covariance=cov[i,j],
            same_stream_observed=same[i,j],n_pairs=N))
pd.DataFrame(ar).to_csv(OUT/'multiplication_results.csv',index=False)
rng=np.random.default_rng(20261113);software=[]
for _ in range(200):
    a=rng.random(N)[:,None]<P;b=rng.random(N)[:,None]<P
    z=a.astype(int).T@b.astype(int)/N
    software.append(float(np.mean(abs(z-prod))))
summary=dict(probability_MAE_pp={m:float(pr[pr.method==m].abs_error.mean()*100) for m in ['frozen','past_512']},
    multiplication_n=N,multiplication_MAE_pp=float(np.mean(abs(cross-prod))*100),
    multiplication_max_error_pp=float(np.max(abs(cross-prod))*100),
    cross_covariance_MAE_pp=float(np.mean(abs(cov))*100),
    same_stream_MAE_pp=float(np.mean(abs(same-prod))*100),
    software_200_repeat_MAE_pp=dict(median=float(np.median(software)*100),p025=float(np.quantile(software,.025)*100),p975=float(np.quantile(software,.975)*100)),
    example_p025_q075=dict(target=.1875,observed=float(cross[1,3]),same_stream=float(same[1,3])),
    shape=shape,all_lookup_sigma_reproduced=True,previous_probability_results_reproduced=True)
dump('summary.json',summary)
fig,ax=newfig('图 5  实测电流生成比特流：随机乘法的可行性与误差',
    f'25 个预设概率组合；每组合 {N} 对比特；两分支为同一器件分时记录，不是同时采集的独立端口')
ax[0,0].scatter(prod.ravel(),cross.ravel(),s=42,c='#277da8',label='两条留出记录配对')
ax[0,0].scatter(prod.ravel(),same.ravel(),s=25,c='#b65656',marker='x',label='同一条波形驱动两输入')
ax[0,0].plot([0,1],[0,1],'k:',lw=1);ax[0,0].set(title='A  乘法目标与实际输出频率',xlabel='目标 p × q',ylabel='AND 输出为 1 的频率');ax[0,0].legend(fontsize=9)
lim=max(1,np.max(abs(cross-prod))*100);im=ax[0,1].imshow((cross-prod)*100,cmap='RdBu_r',vmin=-lim,vmax=lim)
for i in range(5):
    for j in range(5):ax[0,1].text(j,i,f'{100*(cross[i,j]-prod[i,j]):+.1f}',ha='center',va='center',fontsize=10)
ax[0,1].set(title='B  两记录配对的有符号误差',xticks=range(5),yticks=range(5),xticklabels=P,yticklabels=P,xlabel='活跃分支目标 q',ylabel='安静分支目标 p');fig.colorbar(im,ax=ax[0,1],label='百分点',shrink=.8)
for y,c,l in [(A[:,1]&B[:,3],COL['quiet'],'两记录配对'),(A[:,1]&A[:,3],'#b65656','同波形双输入')]:
    cum=np.cumsum(y)/np.arange(1,N+1);ax[1,0].plot(np.arange(1,N+1),cum,c=c,label=l)
ax[1,0].axhline(.1875,c='k',ls=':',label='0.25 × 0.75 = 0.1875')
ax[1,0].set(title='C  预设示例的累计估计',xlabel='使用的配对样本数',ylabel='累计 AND 为 1 的比例',xlim=(1,N));ax[1,0].legend(fontsize=9)
vals=[summary['multiplication_MAE_pp'],summary['same_stream_MAE_pp'],100*np.median(software)]
ax[1,1].bar(range(3),vals,color=[COL['quiet'],'#b65656','#84939f'])
for j,v in enumerate(vals):ax[1,1].text(j,v+.3,f'{v:.2f}',ha='center')
ax[1,1].set(title='D  25 组合平均绝对误差',xticks=range(3),xticklabels=['两记录配对','同波形双输入','软件独立均匀源\n200 次中位数'],ylabel='MAE（百分点）',ylim=(0,max(vals)*1.23))
save(fig,'05_stochastic_multiplication')

# 6. Existing frozen Ising results, no parameter re-selection from tests.
pol=pd.read_csv(ISING/'policy_summary.csv').set_index('method')
physical=pd.read_csv(ISING/'physical_response_surface.csv')
gain=pd.read_csv(ISING/'analytic_gain_summary.csv').iloc[0]
print('physical columns',list(physical.columns))
fig,ax=newfig('图 6  可配置扰动用于 Ising 搜索的已有留出证据',
    '20 自旋、512 次提议、48 个基础测试图；物理配置比较固定增益；既有轨迹回放')
for mode,c,label in [('prepared_quiet',COL['quiet'],'安静：+1.5 V 预处理'),('prepared_active',COL['active'],'活跃：−1.5 V 预处理')]:
    g=physical[physical['method']==mode].groupby('energy_scale',as_index=False).success.mean().sort_values('energy_scale')
    ax[0,0].plot(g.energy_scale,g.success*100,'o-',c=c,label=label)
ax[0,0].set(title='A  同 −1 V 读出，最优分支随尺度反转',xlabel='问题编码能量尺度 λ（不改变最优解）',ylabel='最优解命中率（%）',xscale='log');ax[0,0].legend(fontsize=9)
names=['prepared_fixed','prepared_select_by_scale'];v=pol.loc[names,'success'].to_numpy()*100
ax[0,1].bar(range(2),v,color=[COL['quiet'],COL['active']]);ax[0,1].set(title='B  只允许切换两种预处理状态',xticks=[0,1],xticklabels=['固定预处理分支','按 λ 选择预处理分支'],ylabel='最优解命中率（%）',ylim=(0,42))
for j,x in enumerate(v):ax[0,1].text(j,x+.6,f'{x:.2f}%',ha='center')
ax[0,1].text(.5,37,'提升 8.32 个百分点\n给定轨迹的按图配对 95% 区间 [7.20, 9.46]',ha='center',fontsize=9)
names=['best_fixed','select_by_scale','sa','stagnation_restart'];v=[pol.loc[n,'success']*100 for n in names];v.insert(2,gain.success*100)
ax[1,0].barh(range(5),v,color=['#84939f',COL['active'],'#719b76','#98ac83','#526f59']);ax[1,0].invert_yaxis()
ax[1,0].set(title='C  保留较强对照，区分可用与优势',yticks=range(5),yticklabels=['固定源','四模式按尺度选择','固定源 + 软件增益','软件模拟退火','软件停滞重启'],xlabel='最优解命中率（%）',xlim=(0,47))
for j,x in enumerate(v):ax[1,0].text(x+.5,j,f'{x:.2f}%',va='center',fontsize=9)
st=pd.read_csv(ISING/'structure_summary.csv');print('structure columns',list(st.columns))
ax[1,1].axis('off')
txt='已经建立\n• 相同读出下的历史分组差异\n• 因果阈值标定后的概率比特\n• AND 随机算术的软件回放\n• 特定能量尺度下的配置收益\n\n未来研究\n• 跨日期独立写入与状态重现\n• 本征动力学、物理态与熵源建模\n• 实时闭环、多器件并行与系统能效'
ax[1,1].text(.02,.98,txt,va='top',fontsize=12,linespacing=1.55)
save(fig,'06_ising_evidence')

# Export the measured points behind the figures and the existing benchmark tables.
trace_ids=set(sum(GROUP.values(),[]))|{'Run3189','Run3190','Run3194','Run3195','Run3170','Run3172','Run3184'}
trace_ids.update(r['id'] for r in rows if r['group']=='0.01~2V IT' or r['kind']=='IV')
np.savez_compressed(OUT/'plotted_traces.npz',**{k+'::'+c:raw[k][c] for k in sorted(trace_ids) for c in raw[k]})
for fname in ['physical_response_surface.csv','policy_summary.csv','paired_intervals.csv','analytic_gain_summary.csv','structure_summary.csv']:
    shutil.copy2(ISING/fname,OUT/fname)

used=[]
for p in [LOOK/'records.json',HARD/'comparator_calibration.json',HARD/'probability_replay.csv',
          ISING/'policy_summary.csv',ISING/'physical_response_surface.csv',ISING/'paired_intervals.csv',
          ISING/'analytic_gain_summary.csv',ISING/'structure_summary.csv']:
    used.append(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
dump('sources.json',dict(raw_workbooks=sources,previous_results=used,
    literature=[dict(title='Exploiting Correlation in Stochastic Circuit Design',url='https://homes.cs.washington.edu/~armin/ICCD_2013.pdf'),
                dict(title='Stochastic p-Bits for Invertible Logic',url='https://doi.org/10.1103/PhysRevX.7.031014')]))
for s in sources:assert hashlib.sha256(Path(s['path']).read_bytes()).hexdigest()==s['sha256']
dump('verification.json',dict(raw_workbooks_unchanged=True,raw_records=104,
    common_sigma_matches_lookup=True,probability_matches_prior_frozen_replay=True,
    arithmetic_grid_size=25,arithmetic_pairing='no shifts or shuffling',
    covariance_identity_verified=bool(np.allclose(cross-prod,cov+A.mean(0)[:,None]*B.mean(0)[None,:]-prod)),
    hardware_connected=False))
print(json.dumps(summary,ensure_ascii=False,indent=2))
