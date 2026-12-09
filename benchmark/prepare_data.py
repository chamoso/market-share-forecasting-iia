"""Create immutable numpy panels; all features predate their target."""
import sys,json,hashlib,urllib.request,zipfile,io
from pathlib import Path
import numpy as np
import pandas as pd
import rdata
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from pilot_open_data import panel

def save(name,X,y,groups,times,origins,folds,description):
    assert np.isfinite(X).all() and np.isfinite(y).all()
    assert (y>=0).all() and np.allclose(y.sum(1),1)
    assert (origins<times).all()
    file=ROOT/'data'/f'{name}.npz'
    np.savez_compressed(file,X=X.astype('float32'),y=y.astype('float32'),groups=groups.astype(str),times=times,origins=origins)
    info=dict(name=name,n=len(y),attributes=X.shape[1],competitors=X.shape[2],groups=len(set(groups)),
              times=[int(times.min()),int(times.max())],zeros=float((y==0).mean()),folds=folds,
              description=description,sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    (ROOT/'data'/f'{name}.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(info),flush=True)

def orange():
    X,y,g,t,_,_=panel()
    folds=[dict(train_end=c-15,val_end=c,test_end=c+20) for c in [100,120,140]]
    save('orange',X,y,g,t,t-1,folds,'83 stores; 11 selected products; lag1; brand identity; observed-movement share; same source family as tuna.')

def tuna():
    commit=json.loads((ROOT.parent/'data/provenance.json').read_text())['commit']
    url=f'https://raw.githubusercontent.com/cran/bayesm/{commit}/data/tuna.rda'
    f=ROOT/'data/tuna.rda'
    if not f.exists():f.write_bytes(urllib.request.urlopen(url).read())
    raw=f.read_bytes();(ROOT/'data/tuna_source.json').write_text(json.dumps(dict(url=url,sha256=hashlib.sha256(raw).hexdigest(),retrieved='2026-09-16'),indent=2))
    d=rdata.read_rda(f)['tuna'].sort_values('WEEK');print(d.columns.tolist())
    y=d[[f'MOVE{i}' for i in range(1,8)]].to_numpy(float);y/=y.sum(1,keepdims=True)
    price=d[[f'LPRICE{i}' for i in range(1,8)]].to_numpy(float)
    display=d[[f'NSALE{i}' for i in range(1,8)]].to_numpy(float)
    wholesale=d[[f'LWHPRIC{i}' for i in range(1,8)]].to_numpy(float)
    t=d.WEEK.to_numpy(int);good=np.flatnonzero(np.diff(t)==1)+1
    X=np.concatenate([y[:,None],price[:,None],display[:,None],wholesale[:,None],np.broadcast_to(np.eye(7),(len(y),7,7))],axis=1)
    targets=t[good];u=np.unique(targets)
    # Three nonoverlapping final fifth/approximate sixth blocks, fixed without target inspection.
    cuts=[int(u[int(len(u)*q)]) for q in [.55,.70,.85]]
    ends=cuts[1:]+[int(u[-1])]
    folds=[dict(train_end=c-30,val_end=c,test_end=e) for c,e in zip(cuts,ends)]
    save('tuna',X[good-1],y[good],np.zeros(len(good),int),targets,t[good-1],folds,
         'One chain-level time series; 7 selected tuna UPCs; lag1 prices/display/wholesale/share. Same Dominicks source family as orange, not independent market evidence.')

def aviation():
    frames=[]
    cols=['PASSENGERS','UNIQUE_CARRIER','ORIGIN_AIRPORT_ID','DEST_AIRPORT_ID','DISTANCE','YEAR','MONTH','CLASS']
    for year in range(2018,2026):
        p=ROOT/'data'/f'bts_market_{year}.zip'
        expected=json.loads(p.with_suffix('.json').read_text())['sha256']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
        with zipfile.ZipFile(p) as z:
            name=max((v for v in z.infolist() if v.filename.lower().endswith('.csv')),key=lambda v:v.file_size).filename
            d=pd.read_csv(io.BytesIO(z.read(name)),usecols=cols)
        assert set(d.YEAR)=={year}
        d=d[(d.CLASS=='F')&(d.PASSENGERS>=0)].copy() # scheduled passenger/cargo service
        frames.append(d)
    d=pd.concat(frames,ignore_index=True)
    base=d[d.YEAR==2018]
    carriers=base.groupby('UNIQUE_CARRIER').PASSENGERS.sum().nlargest(6).index.tolist()
    d['alternative']=d.UNIQUE_CARRIER.where(d.UNIQUE_CARRIER.isin(carriers),'OTHER')
    d['route']=d.ORIGIN_AIRPORT_ID.astype(str)+'-'+d.DEST_AIRPORT_ID.astype(str)
    d['time']=(d.YEAR-2018)*12+d.MONTH
    # Route selection uses only 2018, before all validation/test periods.
    base=d[(d.YEAR==2018)&(d.PASSENGERS>0)]
    eligible=base.groupby('route').alternative.nunique();eligible=eligible[eligible>=2].index
    routes=base[base.route.isin(eligible)].groupby('route').PASSENGERS.sum().nlargest(150).index.tolist()
    d=d[d.route.isin(routes)]
    count=d.groupby(['route','time','alternative']).PASSENGERS.sum().unstack('alternative',fill_value=0).reindex(columns=carriers+['OTHER'],fill_value=0)
    distance=d.groupby('route').DISTANCE.median().to_dict()
    # Distance is geographic; use 2018 only to avoid any future-derived summary.
    distance=base.groupby('route').DISTANCE.median().to_dict()
    values={}
    for (route,t),row in count.iterrows():
        a=row.to_numpy(float)
        if a.sum()>0:values[(route,int(t))]=(a/a.sum(),a.sum())
    X,Y,G,T,O=[],[],[],[],[]
    for (route,t),(y,total) in sorted(values.items()):
        if (route,t-6) not in values:continue
        old,volume=values[(route,t-6)];b=len(old)
        f=np.vstack([old,np.full(b,np.log1p(volume)),np.full(b,distance[route]),
                     np.full(b,np.sin(2*np.pi*t/12)),np.full(b,np.cos(2*np.pi*t/12)),np.eye(b)])
        X.append(f);Y.append(y);G.append(route);T.append(t);O.append(t-6)
    save('aviation',np.array(X),np.array(Y),np.array(G),np.array(T),np.array(O),
         [dict(train_end=v-6,val_end=v,test_end=v+12) for v in [60,72,84]],
         dict(source='BTS T100 domestic on-flight markets, class F, 2018-2025',carriers=carriers+['OTHER'],
              routes='150 by 2018 traffic, >=2 alternatives in 2018',lag_months=6,
              task='Passenger share among fixed carrier categories incl OTHER; not complete itinerary O&D or entry prediction',
              caveats='Missing carrier-route-month treated as zero reported traffic; no public historical vintages; lag6 mitigates release delay but this remains retrospective forecasting; OTHER is heterogeneous.'))
if __name__=='__main__':
    for name in sys.argv[1:] or ['orange','tuna','aviation']:globals()[name]()
