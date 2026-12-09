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
def load(dataset,fold):
    folder=ROOT.parent/'extension_v2/data' if dataset=='aviation2026' else ROOT.parent/'benchmark/data'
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
    if not torch.cuda.is_available():raise RuntimeError('Use allocated GPU')
    d,meta,cfg,tr,va,te=load(dataset,fold)
    X=d['X'].astype(float);y=d['y'].astype(float)
    hashes={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'models.py',ROOT/'run.py',ROOT/'PROTOCOL.md',ROOT.parent/'extension_v2/models.py',ROOT.parent/'deephalo_upstream/DeepHalo-Code/Model/FeatureBased.py']}
    for seed in range(3):
        for name in ['deephalo_l1','deephalo_l2','residual_shared_capacity']:
            stem=ROOT/'results'/f'{dataset}_f{fold}_{name}_s{seed}'
            if stem.with_suffix('.json').exists():continue
            start=time.perf_counter();best=float('inf');tuning=[]
            for lr in [.001,.003]:
                candidate=Fit(kind=name,lr=lr,seed=seed).fit(X[tr],y[tr],X[va],y[va])
                score=float(losses(y[va],candidate.predict(X[va]))['tv'].mean())
                tuning.append(dict(lr=lr,validation_tv=score,best_epoch=candidate.best_epoch))
                if score<best:best=score;fit=candidate;chosen=dict(lr=lr,best_epoch=fit.best_epoch)
            elapsed=time.perf_counter()-start
            fit.save(stem.with_suffix('.pt'))
            result,defect=evaluate(fit.predict,X[te],y[te])
            np.savez_compressed(stem.with_suffix('.npz'),target=y[te],past=X[te,0],groups=d['groups'][te],times=d['times'][te],**result)
            record=dict(dataset=dataset,fold=fold,model=name,seed=seed,chosen=chosen,tuning=tuning,metrics={k:float(result[k].mean()) for k in ['tv','js','mae']},max_equivariance_defect=defect,fit_seconds=elapsed,n_parameters=sum(p.numel() for p in fit.model.parameters()),source_hashes=hashes,dataset_sha256=meta['sha256'],slurm_job_id=os.environ.get('SLURM_JOB_ID'),versions=dict(torch=torch.__version__,numpy=np.__version__,python=platform.python_version()))
            stem.with_suffix('.json').write_text(json.dumps(record,indent=2));print(stem.name,record['metrics'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--fold',type=int,default=0);a=p.parse_args();run(a.dataset,a.fold)
