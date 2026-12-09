"""Reproducible historical-data pilot; fixed parameters, not a final benchmark."""
import hashlib, json, platform, sys, time, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import rdata
import sklearn, scipy
from scipy.special import softmax
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from share_models import ShareRegressor, losses

ROOT = Path(__file__).resolve().parent

def panel():
    meta=json.loads((ROOT/'data/provenance.json').read_text())
    path=ROOT/'data/orangeJuice.rda'
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(meta['url']).read())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256']
    df=rdata.read_rda(path)['orangeJuice']['yx']
    assert not df.duplicated(['store','week','brand']).any()
    groups={}
    for (store,week),g in df.groupby(['store','week']):
        g=g.sort_values('brand')
        if list(g.brand)!=list(range(1,12)):
            continue
        # Target is share of the recorded movement measure, per documentation.
        y=softmax(g.logmove.to_numpy(dtype=float))
        ownprice=np.array([g.iloc[j][f'price{j+1}'] for j in range(11)])
        features=np.vstack([y,ownprice,g.deal.to_numpy(dtype=float),
                            g.feat.to_numpy(dtype=float),np.eye(11)])
        groups[(int(store),int(week))]=(features,y)
    X,Y,S,W=[],[],[],[]
    for (s,w),(f,y) in sorted(groups.items()):
        if (s,w-1) in groups:
            X.append(groups[(s,w-1)][0]);Y.append(y);S.append(s);W.append(w)
    return np.array(X),np.array(Y),np.array(S),np.array(W),len(df),len(groups)

def main():
    X,y,stores,weeks,raw,complete=panel()
    records=[]; per_market={}
    for cutoff in [100,120,140]:
        train=weeks<=cutoff; test=(weeks>cutoff)&(weeks<=cutoff+20)
        models={
            'uniform':None,'persistence':None,'clr_ridge':None,
            'individual_ridge':ShareRegressor(make_pipeline(StandardScaler(),Ridge(alpha=10)), 'individual'),
            'pooled_ridge':ShareRegressor(make_pipeline(StandardScaler(),Ridge(alpha=10)), 'pooled'),
            'full_ridge':ShareRegressor(make_pipeline(StandardScaler(),Ridge(alpha=10)), 'full'),
            'individual_boosting':ShareRegressor(HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,l2_regularization=1,random_state=0),'individual'),
            'pooled_boosting':ShareRegressor(HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,l2_regularization=1,random_state=0),'pooled'),
            'full_boosting':ShareRegressor(HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,l2_regularization=1,random_state=0),'full'),
            'full_mc8_boosting':ShareRegressor(HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,l2_regularization=1,random_state=0),'full',symmetry='mc',n_permutations=8),
        }
        for name,model in models.items():
            start=time.perf_counter(); fit_seconds=0
            if name=='uniform':pred=np.full_like(y[test],1/11)
            elif name=='persistence':pred=X[test,0,:]
            elif name=='clr_ridge':
                # All targets are strictly positive here. No zero replacement.
                z=np.log(y[train]);z-=z.mean(1,keepdims=True)
                m=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(X[train].reshape(train.sum(),-1),z)
                fit_seconds=time.perf_counter()-start;start=time.perf_counter()
                pred=softmax(m.predict(X[test].reshape(test.sum(),-1)),axis=1)
            else:
                model.fit(X[train],y[train]);fit_seconds=time.perf_counter()-start;start=time.perf_counter()
                pred=model.predict(X[test])
            predict_seconds=time.perf_counter()-start
            values=losses(y[test],pred)
            row=dict(cutoff=cutoff,model=name,n_train=int(train.sum()),n_test=int(test.sum()),
                     fit_seconds=fit_seconds,predict_seconds=predict_seconds,
                     **{k:float(v.mean()) for k,v in values.items()})
            records.append(row)
            per_market[(cutoff,name)]=(stores[test],values['tv'])
            print(json.dumps(row),flush=True)
    # Paired bootstrap over whole stores, preserving repeated weeks/origins.
    comparisons={};rng=np.random.default_rng(712)
    for name in ['pooled_boosting','full_boosting','full_mc8_boosting']:
        ss=[];dd=[]
        for c in [100,120,140]:
            s,v=per_market[(c,name)];_,base=per_market[(c,'persistence')]
            ss.extend(s);dd.extend(v-base)
        ss,dd=np.array(ss),np.array(dd);ids=np.unique(ss)
        sums=np.array([dd[ss==s].sum() for s in ids]);counts=np.array([(ss==s).sum() for s in ids])
        ix=rng.integers(len(ids),size=(2000,len(ids)))
        boot=sums[ix].sum(1)/counts[ix].sum(1)
        comparisons[name]={'mean_tv_difference_vs_persistence':float(dd.mean()),
                           'store_bootstrap_95pct':np.quantile(boot,[.025,.975]).tolist()}
    output=dict(status='exploratory pilot; no tuning; not evidence of universal superiority',
                raw_rows=raw,complete_store_weeks=complete,forecast_pairs=len(y),stores=len(set(stores)),
                features='previous-calendar-week share, own price, deal, feat, brand one-hot; no contemporaneous predictors',
                target='within-store-week share of exp(logmove) across the 11 recorded products',
                evaluation='rolling one-step forecasts; actual t-1 available at each origin; three expanding training windows',
                versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,rdata=rdata.__version__,platform=platform.platform()),
                results=records,paired_comparisons=comparisons)
    (ROOT/'pilot_results.json').write_text(json.dumps(output,indent=2))
if __name__=='__main__':main()
