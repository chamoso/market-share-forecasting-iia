"""Read complete benchmark results; never silently summarize partial runs."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent
CPU=['uniform','persistence','clr_ridge','individual_ridge','pooled_ridge','full_ridge','individual_boost','pooled_boost','full_boost','full_mc16_boost','augmented_full_boost']
GPU=['mnl','dirichlet','shared_mlp','deepsets','attention']
SETS=['orange','tuna','aviation']
PAIRS=[('pooled_boost','individual_boost'),('full_mc16_boost','full_boost'),('augmented_full_boost','full_boost'),('deepsets','shared_mlp'),('attention','deepsets')]

def load_model(dataset,model):
    folds=[];metadata=[]
    for fold in range(3):
        arrays=[]
        for seed in range(3):
            stem=ROOT/'results'/f'{dataset}_f{fold}_{model}_s{seed}'
            metadata.append(json.loads(stem.with_suffix('.json').read_text()))
            arrays.append(dict(np.load(stem.with_suffix('.npz'))))
        for v in arrays[1:]:
            assert np.array_equal(v['times'],arrays[0]['times'])
            assert np.array_equal(v['groups'],arrays[0]['groups'])
            assert np.array_equal(v['target'],arrays[0]['target'])
        folds.append({**{k:arrays[0][k] for k in ['groups','times','target']},
                      **{k:np.mean([v[k] for v in arrays],axis=0) for k in ['tv','js','mae']}})
    return {k:np.concatenate([v[k] for v in folds]) for k in folds[0]},metadata

def interval(g,t,d,block=8,reps=2000):
    # Crossed cluster/time-block bootstrap; exploratory for these panel sizes.
    groups,gi=np.unique(g,return_inverse=True);calendar=np.arange(t.min(),t.max()+1);ti=t-calendar[0]
    sums=np.zeros((len(groups),len(calendar)));counts=np.zeros_like(sums)
    np.add.at(sums,(gi,ti),d);np.add.at(counts,(gi,ti),1)
    rng=np.random.default_rng(183);draw=[]
    for _ in range(reps):
        gw=np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))
        starts=rng.integers(len(calendar),size=int(np.ceil(len(calendar)/block)))
        inds=((starts[:,None]+np.arange(block))%len(calendar)).ravel()[:len(calendar)]
        tw=np.bincount(inds,minlength=len(calendar));den=gw@counts@tw
        if den>0:draw.append((gw@sums@tw)/den)
    return np.quantile(draw,[.025,.975]).tolist()

def main():
    absent=[f'{ds}_f{f}_{m}_s{s}' for ds in SETS for f in range(3) for m in CPU+GPU for s in range(3)
            if not (ROOT/'results'/f'{ds}_f{f}_{m}_s{s}.json').exists()]
    if absent:raise RuntimeError(f'{len(absent)} final results missing: {absent[:8]}')
    allrows=[];comparisons=[]
    lines=['# Benchmark multiconjunto v1: resultados','',
           '432 evaluaciones finales completas: 3 conjuntos × 3 cortes × 3 semillas × 16 métodos. '
           'Se promedian pérdidas por semilla, no se selecciona la mejor semilla de test. Menor TV/JS es mejor. '
           'Los conjuntos comerciales orange y tuna comparten origen Dominick\'s; aviation es una fuente independiente.','']
    for ds in SETS:
        panel={};rows=[]
        info=json.loads((ROOT/'data'/f'{ds}.json').read_text())
        lines += [f'## {ds}', '',f"{info['n']} observaciones; {info['competitors']} alternativas; {info['groups']} mercados/grupos. Fracción de componentes cero: {info['zeros']:.3f}.",'']
        for name in CPU+GPU:
            data,meta=load_model(ds,name);panel[name]=data
            row=dict(dataset=ds,model=name,**{k:float(data[k].mean()) for k in ['tv','js','mae']},
                     fit_seconds_total=sum(v['fit_seconds'] for v in meta),
                     predict_seconds_total=sum(v['predict_seconds'] for v in meta),
                     max_equivariance_defect=max((v['max_equivariance_defect'] or 0) for v in meta),
                     fold_tv=[float(np.mean([v['metrics']['tv'] for v in meta if v['fold']==f])) for f in range(3)])
            if name in ['individual_ridge','pooled_ridge','individual_boost','pooled_boost','mnl','shared_mlp','deepsets','attention']:
                if row['max_equivariance_defect'] > 1e-5:
                    raise AssertionError(f"Equivariance audit failed: {ds} {name} {row['max_equivariance_defect']}")
            rows.append(row);allrows.append(row)
        rows.sort(key=lambda v:v['tv'])
        lines+=['| Modelo | TV | JS | MAE | TV fold 0 / 1 / 2 |','|---|---:|---:|---:|---|']
        for v in rows:lines.append(f"| {v['model']} | {v['tv']:.5f} | {v['js']:.5f} | {v['mae']:.5f} | {' / '.join(f'{x:.5f}' for x in v['fold_tv'])} |")
        lines+=['','### Comparaciones pareadas predefinidas','','Diferencia TV (primer modelo menos segundo); negativa favorece al primero. Intervalos percentiles exploratorios 95%. No ajustados por comparaciones múltiples.','', '| Comparación | Diferencia | Intervalo |','|---|---:|---|']
        for a,b in PAIRS+[(m,'persistence') for m in CPU+GPU if m!='persistence']:
            da,db=panel[a],panel[b]
            assert np.array_equal(da['groups'],db['groups']) and np.array_equal(da['times'],db['times'])
            diff=da['tv']-db['tv'];ci=interval(da['groups'],da['times'],diff,block=3 if ds=='aviation' else 8)
            item=dict(dataset=ds,a=a,b=b,mean=float(diff.mean()),interval95=ci);comparisons.append(item)
            if (a,b) in PAIRS:lines.append(f"| {a} − {b} | {diff.mean():.5f} | [{ci[0]:.5f}, {ci[1]:.5f}] |")
        lines+=['']
    lines+=['## Lectura y límites','','Los intervalos remuestrean mercados y bloques circulares de tiempo (8 semanas en retail, 3 meses en aviación), después de promediar pérdidas sobre semillas. Con tuna existe una única cadena; solo se remuestrea tiempo. No son garantías de cobertura exacta con paneles pequeños o cambios estructurales. Los resultados por fold deben acompañar a cualquier media.', '',
            'Los tiempos son de configuraciones concretas en recursos Slurm compartidos. GPU y CPU tienen hardware distinto; no comparar tiempo bruto como si los presupuestos fueran idénticos. Los métodos deterministas repetidos no añaden observaciones independientes. La búsqueda de dos candidatos es acotada, no exhaustiva.','',
            'La Dirichlet lineal requiere suavizar ceros al ajustar; aviation tiene ceros reportados y una categoría OTHER heterogénea. Las redes Deep Sets/atención son comparadores establecidos, no aportaciones nuevas ni reproducciones de DeepHalo. No hay todavía estudio de máscaras, entradas/salidas, cardinalidad variable ni impacto en decisiones.','',
            'Las predicciones y pérdidas por instancia están en results/*.npz. Cada JSON registra selección por validación, semillas, cortes, hashes del dataset, versiones, Slurm y tiempos. PROTOCOL.md fija alcance y configuración.']
    (ROOT/'RESULTADOS.md').write_text('\n'.join(lines)+'\n')
    (ROOT/'summary.json').write_text(json.dumps(dict(results=allrows,paired=comparisons),indent=2))
    print('Complete: 432 evaluations, 48 summary rows,',len(comparisons),'paired comparisons')
if __name__=='__main__':main()
