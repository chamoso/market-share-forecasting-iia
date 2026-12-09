"""One Slurm task per dataset/fold/family; seeds and tuning stay inside task."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,hashlib,json,sys,time,platform
from pathlib import Path
import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.special import softmax
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from share_models import ShareRegressor,losses

class CLR:
    def __init__(self,alpha):self.alpha=alpha
    def fit(self,X,y):
        z=np.maximum(y,1e-5);z/=z.sum(1,keepdims=True);z=np.log(z);z-=z.mean(1,keepdims=True)
        self.model=make_pipeline(StandardScaler(),Ridge(alpha=self.alpha)).fit(X.reshape(len(X),-1),z);return self
    def predict(self,X):return softmax(self.model.predict(X.reshape(len(X),-1)),axis=1)

class AugmentedShare(ShareRegressor):
    def fit(self,X,y):
        rng=np.random.default_rng(self.random_state);xx=[X];yy=[y]
        for _ in range(3):
            p=rng.permutation(X.shape[2]);xx.append(X[:,:,p]);yy.append(y[:,p])
        return super().fit(np.concatenate(xx),np.concatenate(yy))

def run(dataset,fold,family,seeds):
    meta=json.loads((ROOT/'data'/f'{dataset}.json').read_text());path=ROOT/'data'/f'{dataset}.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256']
    d=np.load(path);X=d['X'].astype(float);y=d['y'].astype(float);t=d['times'];cfg=meta['folds'][fold]
    tr=t<=cfg['train_end'];va=(t>cfg['train_end'])&(t<=cfg['val_end']);te=(t>cfg['val_end'])&(t<=cfg['test_end'])
    assert tr.any() and va.any() and te.any() and t[tr].max()<t[va].min() and t[va].max()<t[te].min()
    assert (d['origins']<t).all()
    if family=='gpu':
        import torch
        from neural_models import NeuralFit
        torch.set_num_threads(4)
        if not torch.cuda.is_available():raise RuntimeError('GPU job requires allocated CUDA GPU')
        models=['mnl','dirichlet','shared_mlp','deepsets','attention']
        hardware=torch.cuda.get_device_name();torch_version=torch.__version__
    else:
        models=['uniform','persistence','clr_ridge','individual_ridge','pooled_ridge','full_ridge','individual_boost','pooled_boost','full_boost','full_mc16_boost','augmented_full_boost']
        hardware=platform.processor();torch_version=None
    for seed in seeds:
        for name in models:
            key=f'{dataset}_f{fold}_{name}_s{seed}'
            output=ROOT/'results'/f'{key}.json'
            if output.exists():continue
            start=time.perf_counter();candidates=[];selected=None;best=np.inf
            if name in ('uniform','persistence'):
                pred=np.full_like(y[te],1/y.shape[1]) if name=='uniform' else X[te,0,:]
                chosen={};fit_time=0.;pstart=time.perf_counter()
            else:
                configs=([dict(width=32,lr=.001),dict(width=64,lr=.003)] if family=='gpu' else
                         [dict(alpha=1.),dict(alpha=100.)] if 'ridge' in name else
                         [dict(max_leaf_nodes=15,l2_regularization=1.),dict(max_leaf_nodes=31,l2_regularization=10.)])
                if name in ('mnl','dirichlet'):configs=[dict(width=32,lr=.001),dict(width=32,lr=.01)]
                for config in configs:
                    if family=='gpu':
                        model=NeuralFit(name,seed=seed,**config).fit(X[tr],y[tr],X[va],y[va])
                    elif name=='clr_ridge':model=CLR(**config).fit(X[tr],y[tr])
                    else:
                        strategy='individual' if name.startswith('individual') else 'pooled' if name.startswith('pooled') else 'full'
                        base=make_pipeline(StandardScaler(),Ridge(**config)) if 'ridge' in name else HistGradientBoostingRegressor(max_iter=150,early_stopping=False,random_state=seed,**config)
                        cls=AugmentedShare if name.startswith('augmented') else ShareRegressor
                        model=cls(base,strategy,symmetry='mc' if 'mc16' in name else 'none',n_permutations=16,random_state=seed).fit(X[tr],y[tr])
                    score=float(losses(y[va],model.predict(X[va]))['tv'].mean())
                    candidates.append(dict(config=config,validation_tv=score,best_epoch=getattr(model,'best_epoch',None)))
                    if score<best:best=score;selected=model;chosen=config
                fit_time=time.perf_counter()-start;pstart=time.perf_counter();pred=selected.predict(X[te])
            pred_seconds=time.perf_counter()-pstart
            metric=losses(y[te],pred)
            # Held-out input permutations. A single fixed test permutation per seed,
            # used only to diagnose order sensitivity, not tune the model.
            equivariance=None
            if selected is not None:
                ix=np.arange(min(128,te.sum()));p=np.random.default_rng(seed+812).permutation(y.shape[1])
                equivariance=float(np.abs(selected.predict(X[te][ix][:,:,p])-pred[ix][:,p]).max())
            record=dict(dataset=dataset,fold=fold,model=name,seed=seed,family=family,
                        n_train=int(tr.sum()),n_val=int(va.sum()),n_test=int(te.sum()),split=cfg,
                        chosen=chosen,tuning=candidates,fit_seconds=fit_time,predict_seconds=pred_seconds,
                        metrics={k:float(v.mean()) for k,v in metric.items()},max_equivariance_defect=equivariance,
                        dataset_sha256=meta['sha256'],hardware=hardware,slurm_job_id=os.getenv('SLURM_JOB_ID'),
                        versions=dict(python=sys.version,numpy=np.__version__,sklearn=sklearn.__version__,torch=torch_version))
            np.savez_compressed(ROOT/'results'/f'{key}.npz',prediction=pred,target=y[te],groups=d['groups'][te],times=t[te],**metric)
            output.write_text(json.dumps(record,indent=2));print(key,record['metrics'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--fold',type=int,required=True);p.add_argument('--family',choices=['cpu','gpu'],required=True);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);a=p.parse_args();run(a.dataset,a.fold,a.family,a.seeds)
