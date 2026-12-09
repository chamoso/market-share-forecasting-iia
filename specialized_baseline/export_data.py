from pathlib import Path
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'extension_v2'))
from run import load

def main():
    # Imported runner needs torch; export on the allocated HPC with its existing environment.
    for dataset in ['orange','tuna','aviation','aviation2026']:
        for fold in range(1 if dataset=='aviation2026' else 3):
            d,meta,cfg,tr,va,te=load(dataset,fold)
            folder=ROOT/'data'/f'{dataset}_f{fold}';folder.mkdir(parents=True,exist_ok=True)
            X=d['X'].reshape(len(d['X']),-1).astype(float)
            mean=X[tr].mean(0);scale=X[tr].std(0);keep=scale>1e-6
            X=(X[:,keep]-mean[keep])/scale[keep]
            for label,mask in [('train',tr),('valid',va),('test',te)]:
                np.savetxt(folder/f'X_{label}.csv',X[mask],delimiter=',',header=','.join(f'x{i}' for i in range(X.shape[1])),comments='')
                np.savetxt(folder/f'y_{label}.csv',d['y'][mask],delimiter=',',header=','.join(f'y{i}' for i in range(d['y'].shape[1])),comments='')
            np.savez_compressed(folder/'index.npz',groups=d['groups'][te],times=d['times'][te],target=d['y'][te])
            provenance=dict(dataset=dataset,fold=fold,split=cfg,parent_sha256=meta['sha256'],kept_columns=np.flatnonzero(keep).tolist(),files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob('*')})
            (folder/'meta.json').write_text(json.dumps(provenance,indent=2))
            print(dataset,fold,len(provenance['kept_columns']),flush=True)
if __name__=='__main__':main()
