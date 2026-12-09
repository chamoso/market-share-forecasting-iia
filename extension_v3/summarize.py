"""Complete v3 comparison and budgeted monitoring across all existing baselines."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from decision import evaluate,weights
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'benchmark'))
from summarize import interval,CPU,GPU
V2=['persistence','direct_shared','direct_context','residual_shared','residual_context','residual_context_eps6','residual_context_eps2','residual_context_maskaug','blend_context']
V3=['deephalo_l1','deephalo_l2','residual_shared_capacity']

def main():
    expected=[ROOT/'results'/f'{ds}_f{f}_{m}_s{s}.json' for ds in ['orange','tuna','aviation','aviation2026'] for f in range(1 if ds=='aviation2026' else 3) for m in V3 for s in range(3)]
    if not all(p.exists() for p in expected):raise RuntimeError(f'{sum(not p.exists() for p in expected)} of90 missing')
    rows=[];pairs=[];decisions=[];decision_pairs=[]
    for ds in ['orange','tuna','aviation','aviation2026']:
        nf=1 if ds=='aviation2026' else 3
        folder=ROOT.parent/('extension_v2/data' if ds=='aviation2026' else 'benchmark/data')
        panel=dict(np.load(folder/f'{ds}.npz'));meta=json.loads((folder/f'{ds}.json').read_text())
        pasts=[];ys=[];gs=[];ts=[]
        for f in range(nf):
            cfg=meta['folds'][f];ix=(panel['times']>cfg['val_end'])&(panel['times']<=cfg['test_end'])
            pasts.append(panel['X'][ix,0]);ys.append(panel['y'][ix]);gs.append(panel['groups'][ix]);ts.append(panel['times'][ix])
        y=np.concatenate(ys);past=np.concatenate(pasts);g=np.concatenate(gs);t=np.concatenate(ts)
        methods=[('extension_v2',m,3) for m in V2]+[('extension_v3',m,3) for m in V3]+[('specialized_baseline','balzer_dirichlet_boost',1)]
        if ds!='aviation2026':methods += [('benchmark',m,3) for m in CPU+GPU if m!='persistence']
        loss={};regrets={1:{},2:{}}
        for source,m,ns in methods:
            name=m if source!='benchmark' else 'v1_'+m
            per_fold=[];dec={1:[],2:[]};captures={1:[],2:[]};params=[]
            for f in range(nf):
                vals=[];dd={1:[],2:[]};cc={1:[],2:[]}
                for s in range(ns):
                    stem=f'{ds}_f{f}' if source=='specialized_baseline' else f'{ds}_f{f}_{m}_s{s}'
                    path=ROOT.parent/source/'results'/f'{stem}.npz';a=dict(np.load(path))
                    for key,b in [('target',ys[f]),('groups',gs[f]),('times',ts[f])]:np.testing.assert_allclose(a[key],b,atol=1e-12) if key=='target' else np.testing.assert_array_equal(a[key],b)
                    vals.append(a['tv'])
                    for k in [1,2]:
                        d=evaluate(ys[f],pasts[f],a['prediction'],k);dd[k].append(d['regret']);cc[k].append(d['capture'])
                    if source=='extension_v3':
                        r=json.loads(path.with_suffix('.json').read_text());assert r['max_equivariance_defect']<2e-5;params.append(r['n_parameters'])
                per_fold.append(np.mean(vals,axis=0))
                for k in [1,2]:dec[k].append(np.mean(dd[k],axis=0));captures[k].append(np.mean(cc[k],axis=0))
            loss[name]=np.concatenate(per_fold)
            rows.append(dict(dataset=ds,model=name,tv=float(loss[name].mean()),fold_tv=[float(v.mean()) for v in per_fold],n_parameters=sorted(set(params))))
            for k in [1,2]:
                regrets[k][name]=np.concatenate(dec[k]);decisions.append(dict(dataset=ds,model=name,k=k,regret=float(regrets[k][name].mean()),capture=float(np.concatenate(captures[k]).mean())))
        for k in [1,2]:
            change=abs(y-past);oracle=np.sort(change,axis=1)[:,-k:].sum(1)
            capture=(weights(past,k)*change).sum(1)
            regrets[k]['largest_past_share']=oracle-capture
            decisions.append(dict(dataset=ds,model='largest_past_share',k=k,regret=float((oracle-capture).mean()),capture=float(capture.mean())))
            decisions.append(dict(dataset=ds,model='oracle',k=k,regret=0.,capture=float(oracle.mean())))
            for m,v in regrets[k].items():
                for ref in ['largest_past_share','residual_context']:
                    if m==ref:continue
                    diff=v-regrets[k][ref];decision_pairs.append(dict(dataset=ds,model=m,reference=ref,k=k,mean=float(diff.mean()),interval95=interval(g,t,diff,block=3 if ds.startswith('aviation') else 8)))
        for a,b in [('deephalo_l1','residual_context'),('deephalo_l2','residual_context'),('residual_context','residual_shared_capacity')]:
            diff=loss[a]-loss[b];pairs.append(dict(dataset=ds,a=a,b=b,mean=float(diff.mean()),interval95=interval(g,t,diff,block=3 if ds.startswith('aviation') else 8)))
    result=dict(results=rows,paired=pairs,decisions=decisions,decision_paired=decision_pairs)
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2))
    lines=['# Etapa v3: resultados completos','','90 evaluaciones nuevas. Adaptación del código oficial DeepHalo a cuotas agregadas. Todos los resultados son exploratorios. Menor TV y menor regret son mejores. Regret de seguimiento en unidades de cuota absoluta, sin valoración monetaria.','']
    for ds in ['orange','tuna','aviation','aviation2026']:
        lines += [f'## {ds}','','| Modelo | TV | Regret k1 | Regret k2 |','|---|---:|---:|---:|']
        for r in [r for r in rows if r['dataset']==ds]:
            vals=[next(v['regret'] for v in decisions if v['dataset']==ds and v['model']==r['model'] and v['k']==k) for k in [1,2]]
            lines.append(f"| {r['model']} | {r['tv']:.5f} | {vals[0]:.5f} | {vals[1]:.5f} |")
        lines+=['','| Comparación TV | Diferencia | IC95% exploratorio |','|---|---:|---|']
        for r in [r for r in pairs if r['dataset']==ds]:lines.append(f"| {r['a']} − {r['b']} | {r['mean']:.5f} | {r['interval95']} |")
        lines+=['','| Seguimiento k1: modelo − mayores cuotas pasadas | Diferencia regret | IC95% exploratorio |','|---|---:|---|']
        for r in [r for r in decision_pairs if r['dataset']==ds and r['k']==1 and r['reference']=='largest_past_share']:lines.append(f"| {r['model']} | {r['mean']:.5f} | {r['interval95']} |")
    lines+=['','IC sin ajuste por multiplicidad; tres semillas no son tres datasets. Dos dominios/fuentes, tuna una sola cadena, 2026 seis meses de rutas conocidas. Consultar PROTOCOL.md y el JSON para todas las comparaciones k1/k2. No escoger una conclusión solo por el intervalo más favorable.']
    (ROOT/'RESULTADOS.md').write_text('\n'.join(lines)+'\n');print('Complete:90 new evaluations and',len(decisions),'decision rows')
if __name__=='__main__':main()
