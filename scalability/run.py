import os
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingRegressor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from share_models import ShareRegressor,losses

def main():
    for b in [3,5,10,20]:
        for noise in [0.,.3]:
            for seed in range(3):
                output=ROOT/'results'/f'b{b}_noise{noise}_s{seed}.json'
                if output.exists():continue
                rng=np.random.default_rng(seed+100*b)
                X=rng.normal(size=(576,4,b))
                logits=X[:,0]+.7*X[:,1]*np.tanh(X[:,2]).mean(1,keepdims=True)+.5*X[:,3]**2
                y=softmax(logits+noise*rng.normal(size=logits.shape),axis=1)
                tr=slice(0,512);te=slice(512,None); perm=np.random.default_rng(122).permutation(b)
                records=[]
                for strategy in ['individual','pooled','full']:
                    start=time.perf_counter()
                    model=ShareRegressor(HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,l2_regularization=1.,early_stopping=False,random_state=seed),strategy=strategy,random_state=seed).fit(X[tr],y[tr])
                    fit_seconds=time.perf_counter()-start
                    for normalization in ['clipped_linear','softmax']:
                        model.normalization=normalization;model.symmetry='none';model.predict(X[te][:2])
                        exact=None
                        if strategy=='full' and b<=5:
                            model.symmetry='exact'; start=time.perf_counter();exact=model.predict(X[te]);exact_time=time.perf_counter()-start
                            defect=float(np.abs(model.predict(X[te][:,:,perm])-exact[:,perm]).max());assert defect<1e-10
                            records.append(dict(b=b,noise=noise,seed=seed,strategy=strategy,normalization=normalization,symmetry='exact',K=None,fit_seconds=fit_seconds,predict_seconds=exact_time,tv=float(losses(y[te],exact)['tv'].mean()),js=float(losses(y[te],exact)['js'].mean()),equivariance_defect=defect,approximation_tv=0.))
                        configurations=[('none',1)]+([('mc',k) for k in [1,4,16,64,256]] if strategy=='full' else [])
                        for symmetry,K in configurations:
                            model.symmetry=symmetry;model.n_permutations=K
                            start=time.perf_counter();p=model.predict(X[te]);duration=time.perf_counter()-start
                            defect=float(np.abs(model.predict(X[te][:,:,perm])-p[:,perm]).max())
                            if strategy!='full':assert defect<1e-10
                            records.append(dict(b=b,noise=noise,seed=seed,strategy=strategy,normalization=normalization,symmetry=symmetry,K=K,fit_seconds=fit_seconds,predict_seconds=duration,tv=float(losses(y[te],p)['tv'].mean()),js=float(losses(y[te],p)['js'].mean()),equivariance_defect=defect,approximation_tv=None if exact is None else float(losses(exact,p)['tv'].mean())))
                output.write_text(json.dumps(dict(records=records,slurm_job_id=os.environ.get('SLURM_JOB_ID'),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)); print(output.name,len(records),flush=True)
if __name__=='__main__':main()
