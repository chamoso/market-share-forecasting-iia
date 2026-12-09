"""Extend frozen v1 route/carrier universe; targets 2026 remain a separate test."""
from pathlib import Path
import hashlib,json,zipfile,io
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'benchmark/data'

def main():
    old=np.load(SOURCE/'aviation.npz')
    meta=json.loads((SOURCE/'aviation.json').read_text())
    carriers=meta['description']['carriers']; routes=set(old['groups'])
    frames=[]; hashes={}
    for year in [2025,2026]:
        f=SOURCE/f'bts_market_{year}.zip'; h=hashlib.sha256(f.read_bytes()).hexdigest()
        assert h==json.loads(f.with_suffix('.json').read_text())['sha256']; hashes[str(year)]=h
        with zipfile.ZipFile(f) as z:
            name=max((v for v in z.infolist() if v.filename.lower().endswith('.csv')),key=lambda v:v.file_size).filename
            d=pd.read_csv(io.BytesIO(z.read(name)),usecols=['YEAR','MONTH','CLASS','PASSENGERS','UNIQUE_CARRIER','ORIGIN_AIRPORT_ID','DEST_AIRPORT_ID'])
        assert set(d.YEAR)=={year}
        d=d[(d.CLASS=='F')&(d.PASSENGERS>=0)&((d.YEAR==2025)|(d.MONTH<=6))].copy()
        d['route']=d.ORIGIN_AIRPORT_ID.astype(str)+'-'+d.DEST_AIRPORT_ID.astype(str)
        d=d[d.route.isin(routes)]
        d['alternative']=d.UNIQUE_CARRIER.where(d.UNIQUE_CARRIER.isin(carriers[:-1]),'OTHER')
        d['time']=(d.YEAR-2018)*12+d.MONTH
        frames.append(d)
    d=pd.concat(frames)
    count=d.groupby(['route','time','alternative']).PASSENGERS.sum().unstack('alternative',fill_value=0).reindex(columns=carriers,fill_value=0)
    values={key:row.to_numpy(float) for key,row in count.iterrows() if row.sum()>0}
    distances={g:float(old['X'][np.flatnonzero(old['groups']==g)[0],2,0]) for g in routes}
    X=[];Y=[];G=[];T=[];O=[]
    for (g,t),y in sorted(values.items()):
        if t<=96 or t>102 or (g,t-6) not in values: continue
        previous=values[(g,t-6)]; b=len(y)
        X.append(np.vstack([previous/previous.sum(),np.full(b,np.log1p(previous.sum())),np.full(b,distances[g]),np.full(b,np.sin(2*np.pi*t/12)),np.full(b,np.cos(2*np.pi*t/12)),np.eye(b)]))
        Y.append(y/y.sum());G.append(g);T.append(t);O.append(t-6)
    assert X and np.array_equal(np.unique(T),np.arange(97,max(T)+1))
    new=dict(X=np.array(X,dtype='float32'),y=np.array(Y,dtype='float32'),groups=np.array(G),times=np.array(T),origins=np.array(O))
    for key in new:new[key]=np.concatenate([old[key],new[key]])
    assert (new['origins']<new['times']).all()
    np.testing.assert_allclose(new['y'].sum(1),1,atol=2e-7)
    dest=ROOT/'data/aviation2026.npz';np.savez_compressed(dest,**new)
    info=dict(name='aviation2026',folds=[dict(train_end=84,val_end=96,test_end=int(max(T)))],n_test=len(T),test_months=sorted(set(map(int,T))),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),parent_sha256=meta['sha256'],source_hashes=hashes,description='Frozen 2018 route/carrier universe; lag6; 2026 temporal holdout, revised vintage.')
    (ROOT/'data/aviation2026.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2))
if __name__=='__main__':main()
