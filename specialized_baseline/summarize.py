from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from share_models import losses
sys.path.insert(0,str(ROOT.parent/'benchmark'))
from summarize import interval

def main():
    rows=[];pairs=[];foldrows=[]
    lines=['# Comparador especializado de Dirichlet','','Familia de Balzer et al., glmboostLSS no cíclico, selección100/300/1000por validación. Una ejecución determinista por fold. VerPROTOCOL.md yCOMPATIBILITY.md.','', '| Dataset | TV | JS | TV por fold |','|---|---:|---:|---|']
    for ds in ['orange','tuna','aviation','aviation2026']:
        parts=[]
        for fold in range(1 if ds=='aviation2026' else 3):
            stem=ROOT/'results'/f'{ds}_f{fold}'
            record=json.loads(stem.with_suffix('.json').read_text())
            index=dict(np.load(ROOT/'data'/f'{ds}_f{fold}/index.npz'))
            pred=np.loadtxt(str(stem)+'_prediction.csv',delimiter=',',skiprows=1)
            metric=losses(index['target'],pred)
            part={**index,**metric};parts.append(part)
            record.update(metrics={k:float(v.mean()) for k,v in metric.items()})
            foldrows.append(record)
            np.savez_compressed(stem.with_suffix('.npz'),prediction=pred,**part)
        data={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        row=dict(dataset=ds,model='balzer_dirichlet_boost',tv=float(data['tv'].mean()),js=float(data['js'].mean()),fold_tv=[float(p['tv'].mean()) for p in parts]);rows.append(row)
        lines.append(f"| {ds} | {row['tv']:.5f} | {row['js']:.5f} | {' / '.join(f'{v:.5f}' for v in row['fold_tv'])} |")
        for model in ['persistence','residual_context','blend_context']:
            reference=[]
            for fold in range(len(parts)):
                draws=[dict(np.load(ROOT.parent/'extension_v2/results'/f'{ds}_f{fold}_{model}_s{seed}.npz')) for seed in range(3)]
                for k in ['groups','times','target']:np.testing.assert_allclose(parts[fold][k],draws[0][k]) if k=='target' else np.testing.assert_array_equal(parts[fold][k],draws[0][k])
                reference.append(np.mean([d['tv'] for d in draws],axis=0))
            diff=data['tv']-np.concatenate(reference)
            ci=interval(data['groups'],data['times'],diff,block=3 if ds.startswith('aviation') else 8)
            pairs.append(dict(dataset=ds,a='balzer_dirichlet_boost',b=model,mean=float(diff.mean()),interval95=ci))
    lines+=['','| Dataset | Dirichlet menos referencia | DiferenciaTV | IC95% exploratorio |','|---|---|---:|---|']
    for r in pairs:lines.append(f"| {r['dataset']} | {r['b']} | {r['mean']:.5f} | [{r['interval95'][0]:.5f}, {r['interval95'][1]:.5f}] |")
    lines+=['','No generalizar a toda la familia Dirichlet ni a todas las configuraciones del artículo: aquí se utilizan bases lineales, suelo de ceros fijo y búsqueda acotada. No hay inferencia causal ni tratamiento explícito de ceros estructurales.']
    (ROOT/'summary.json').write_text(json.dumps(dict(results=rows,paired=pairs,folds=foldrows),indent=2))
    (ROOT/'RESULTADOS.md').write_text('\n'.join(lines)+'\n')
    print('Complete:10 specialized fits')
if __name__=='__main__':main()
