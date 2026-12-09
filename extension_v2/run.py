"""Frozen v2 experiment, including reproducible conditional-set stress tests."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,time,hashlib,argparse,platform
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from share_models import losses
from models import Fit,persistence
MODELS=['persistence','direct_shared','direct_context','residual_shared','residual_context','residual_context_eps6','residual_context_eps2','residual_context_maskaug','blend_context']

def load(dataset,fold):
    folder=ROOT/'data' if dataset=='aviation2026' else ROOT.parent/'benchmark/data'
    p=folder/f'{dataset}.npz'; meta=json.loads(p.with_suffix('.json').read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['sha256']
    d=dict(np.load(p)); cfg=meta['folds'][fold]; t=d['times']
    tr=t<=cfg['train_end'];va=(t>cfg['train_end'])&(t<=cfg['val_end']);te=(t>cfg['val_end'])&(t<=cfg['test_end'])
    assert tr.any() and va.any() and te.any() and (d['origins']<t).all()
    return d,meta,cfg,tr,va,te

def conditional_masks(n,b,k):
    rng=np.random.default_rng(909+k)
    ranking=np.argsort(rng.random((n,b)),axis=1)
    mask=np.zeros((n,b),bool);np.put_along_axis(mask,ranking[:,:k],True,axis=1)
    return mask

def evaluate(predict,X,y):
    pred=predict(X); result=dict(prediction=pred,**losses(y,pred))
    assert np.isfinite(pred).all() and (pred>=0).all()
    np.testing.assert_allclose(pred.sum(1),1,atol=2e-6)
    for k in [X.shape[2]-1,max(2,X.shape[2]//2)]:
        mask=conditional_masks(len(X),X.shape[2],k)
        mass=(y*mask).sum(1);good=mass>0
        target=np.divide(y*mask,mass[:,None],out=np.zeros_like(y),where=mass[:,None]>0)
        pp=predict(X,mask)
        assert (pp[~mask]==0).all()
        metric=losses(target[good],pp[good])
        tv=np.full(len(X),np.nan);tv[good]=metric['tv']
        result.update({f'k{k}_tv':tv,f'k{k}_mass':mass})
    perm=np.random.default_rng(112).permutation(X.shape[2]); small=X[:128]
    defect=float(np.abs(predict(small[:,:,perm])-pred[:len(small),perm]).max())
    assert defect<2e-5,defect
    return result,defect

def run(dataset,fold):
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('Use Slurm allocated GPU')
    d,meta,cfg,tr,va,te=load(dataset,fold)
    X=d['X'].astype(float);y=d['y'].astype(float)
    # Entry/exit uses future targets ONLY as evaluation strata.
    entry=((y[te]>0)&(X[te,0]==0)).any(1)
    leave=((y[te]==0)&(X[te,0]>0)).any(1)
    strata=entry.astype(int)+2*leave.astype(int)
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'models.py',ROOT/'run.py',ROOT/'PROTOCOL.md']}
    for seed in range(3):
        main=None
        for name in MODELS:
            stem=ROOT/'results'/f'{dataset}_f{fold}_{name}_s{seed}'
            # Always rebuild selected main model if blend still needs it.
            if stem.with_suffix('.json').exists() and not (name=='residual_context' and not (ROOT/'results'/f'{dataset}_f{fold}_blend_context_s{seed}.json').exists()):continue
            start=time.perf_counter(); tuning=[];chosen={};fit=None
            if name=='persistence': predict=persistence
            elif name=='blend_context':
                assert main is not None
                v=main.predict(X[va]);base=persistence(X[va])
                scores=[float(losses(y[va],w*v+(1-w)*base)['tv'].mean()) for w in [0,.25,.5,.75,1]]
                weight=[0,.25,.5,.75,1][int(np.argmin(scores))]
                chosen=dict(weight=weight,parent='residual_context')
                tuning=[dict(weight=w,validation_tv=s) for w,s in zip([0,.25,.5,.75,1],scores)]
                def predict(xx,mask=None):return weight*main.predict(xx,mask)+(1-weight)*persistence(xx,mask)
            else:
                config=dict(context='shared' not in name,residual=name.startswith('residual'),epsilon=1e-6 if name.endswith('eps6') else 1e-2 if name.endswith('eps2') else 1e-4,augment=name.endswith('maskaug'),seed=seed)
                best=float('inf')
                for lr in [.001,.003]:
                    candidate=Fit(**config,lr=lr).fit(X[tr],y[tr],X[va],y[va])
                    score=float(losses(y[va],candidate.predict(X[va]))['tv'].mean())
                    tuning.append(dict(lr=lr,validation_tv=score,best_epoch=candidate.best_epoch))
                    if score<best:best=score;fit=candidate;chosen={**config,'lr':lr,'best_epoch':fit.best_epoch}
                predict=fit.predict; fit.save(stem.with_suffix('.pt'))
                if name=='residual_context':main=fit
            elapsed=time.perf_counter()-start; tick=time.perf_counter()
            result,defect=evaluate(predict,X[te],y[te])
            np.savez_compressed(stem.with_suffix('.npz'),target=y[te],groups=d['groups'][te],times=d['times'][te],strata=strata,**result)
            record=dict(dataset=dataset,fold=fold,model=name,seed=seed,split=cfg,n_train=int(tr.sum()),n_val=int(va.sum()),n_test=int(te.sum()),chosen=chosen,tuning=tuning,fit_seconds=elapsed,evaluation_seconds=time.perf_counter()-tick,metrics={k:float(result[k].mean()) for k in ['tv','js','mae']},max_equivariance_defect=defect,dataset_sha256=meta['sha256'],source_hashes=source_hashes,slurm_job_id=os.environ.get('SLURM_JOB_ID'),hardware=torch.cuda.get_device_name(),versions=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__))
            stem.with_suffix('.json').write_text(json.dumps(record,indent=2));print(stem.name,record['metrics'],chosen,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--fold',type=int,default=0);a=p.parse_args();run(a.dataset,a.fold)
