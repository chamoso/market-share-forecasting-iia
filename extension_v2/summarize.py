"""Report full v2 runs without choosing models or seeds on test."""
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'benchmark'))
from summarize import interval
MODELS=['persistence','direct_shared','direct_context','residual_shared','residual_context','residual_context_eps6','residual_context_eps2','residual_context_maskaug','blend_context']
DATASETS=['orange','tuna','aviation','aviation2026']

def load(dataset,model):
    parts=[];records=[]
    for fold in range(1 if dataset=='aviation2026' else 3):
        draws=[]
        for seed in range(3):
            p=ROOT/'results'/f'{dataset}_f{fold}_{model}_s{seed}'
            record=json.loads(p.with_suffix('.json').read_text());records.append(record)
            assert record['max_equivariance_defect']<2e-5
            draws.append(dict(np.load(p.with_suffix('.npz'))))
        for d in draws[1:]:
            for key in ['target','groups','times','strata']:np.testing.assert_array_equal(d[key],draws[0][key])
        fixed=['target','groups','times','strata']+[k for k in draws[0] if k.endswith('_mass')]
        part={k:draws[0][k] for k in fixed}
        part.update({k:np.mean([d[k] for d in draws],axis=0) for k in draws[0] if k not in fixed and k!='prediction'})
        parts.append(part)
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]},records

def main():
    expected=[ROOT/'results'/f'{ds}_f{f}_{m}_s{s}.json' for ds in DATASETS for f in range(1 if ds=='aviation2026' else 3) for m in MODELS for s in range(3)]
    missing=[str(p) for p in expected if not p.exists()]
    if missing:raise RuntimeError(f'{len(missing)}/270 missing; refusing partial report')
    rows=[];pairs=[];conditional=[];stratified=[]
    lines=['# Extensión v2.1: resultados completos','','270 evaluaciones. Tres semillas, pérdidas promediadas por observación. Los test históricos son exploratorios después de v1; aviation2026 es la reserva temporal, con corrección estructural tras su primera inspección (CHANGELOG.md); no un test completamente intacto. TV y JS: menor es mejor.','']
    for ds in DATASETS:
        panels={};metadata={}
        for model in MODELS:
            data,records=load(ds,model);panels[model]=data;metadata[model]=records
            row=dict(dataset=ds,model=model,n=len(data['tv']),tv=float(data['tv'].mean()),js=float(data['js'].mean()),fold_tv=[float(np.mean([r['metrics']['tv'] for r in records if r['fold']==f])) for f in range(1 if ds=='aviation2026' else 3)],max_equivariance_defect=max(r['max_equivariance_defect'] for r in records),fit_seconds=sum(r['fit_seconds'] for r in records))
            rows.append(row)
            for k in [k for k in data if k.startswith('k') and k.endswith('_tv')]:
                good=np.isfinite(data[k]);mass=data[k.replace('_tv','_mass')]
                conditional.append(dict(dataset=ds,model=model,k=int(k[1:-3]),n=int(good.sum()),excluded=int((~good).sum()),tv=float(data[k][good].mean()),mean_retained_mass=float(mass[good].mean())))
            for code,name in [(0,'stable'),(1,'entry'),(2,'exit'),(3,'entry_and_exit')]:
                mask=data['strata']==code
                if mask.any():stratified.append(dict(dataset=ds,model=model,stratum=name,n=int(mask.sum()),tv=float(data['tv'][mask].mean())))
        lines += [f'## {ds}','','| Método | TV | JS | TV por fold |','|---|---:|---:|---|']
        for r in [r for r in rows if r['dataset']==ds]:lines.append(f"| {r['model']} | {r['tv']:.5f} | {r['js']:.5f} | {' / '.join(f'{v:.5f}' for v in r['fold_tv'])} |")
        lines+=['','Diferencia TV: negativo favorece al primer modelo. IC exploratorios95%, sin corrección por multiplicidad.','','| Comparación | Diferencia | IC95% |','|---|---:|---|']
        comparisons=[('residual_context','residual_shared'),('residual_context','persistence'),('residual_shared','direct_shared'),('residual_context','direct_context'),('residual_context_maskaug','residual_context'),('blend_context','persistence'),('residual_context_eps6','residual_context'),('residual_context_eps2','residual_context')]
        for a,b in comparisons:
            da,db=panels[a],panels[b]
            for key in ['target','groups','times']:np.testing.assert_array_equal(da[key],db[key])
            diff=da['tv']-db['tv'];ci=interval(da['groups'],da['times'],diff,block=3 if ds.startswith('aviation') else 8)
            item=dict(dataset=ds,a=a,b=b,mean=float(diff.mean()),interval95=ci);pairs.append(item)
            lines.append(f'| {a} − {b} | {diff.mean():.5f} | [{ci[0]:.5f}, {ci[1]:.5f}] |')
        lines+=['','### Restricción artificial del conjunto','','Predicción condicional; no representa el efecto causal de retirar empresas. Masa media conservada respecto al mercado original.','','| Método | Alternativas | n | Excluidos sin masa | Masa conservada | TV |','|---|---:|---:|---:|---:|---:|']
        for r in [r for r in conditional if r['dataset']==ds]:lines.append(f"| {r['model']} | {r['k']} | {r['n']} | {r['excluded']} | {r['mean_retained_mass']:.3f} | {r['tv']:.5f} |")
        if ds.startswith('aviation'):
            lines+=['','### Cambios de soporte observado','','Entrada/salida se refiere a tráfico positivo frente a cero reportado, no prueba de disponibilidad económica. Los estratos usan targets únicamente después de predecir.','','| Método | Estrato | n | TV |','|---|---|---:|---:|']
            for r in [r for r in stratified if r['dataset']==ds]:lines.append(f"| {r['model']} | {r['stratum']} | {r['n']} | {r['tv']:.5f} |")
        if ds=='aviation2026':
            a=panels['residual_context'];b=panels['persistence']
            lines+=['','### Estabilidad mensual de la comparación principal','','| Mes2026 | n | Residual contexto − persistencia |','|---|---:|---:|']
            for t in np.unique(a['times']):
                ix=a['times']==t
                lines.append(f"| {int(t-96)} | {ix.sum()} | {(a['tv'][ix]-b['tv'][ix]).mean():.5f} |")
        lines+=['']
    lines+=['## Límites','','2026 contiene solo seis meses y las mismas rutas: generalización temporal, no geográfica ni a un nuevo dominio. Los intervalos remuestrean mercados y bloques circulares de3meses/8semanas; seis meses proporcionan muy poca información sobre incertidumbre temporal. No interpretar los270ajustes como270réplicas independientes.','', 'La identidad sigue codificada dentro del universo conocido. El estrés de cardinalidad comprueba restricción condicional a alternativas conocidas; no prueba comportamiento de marcas nuevas ni modela entrada económica. El contexto medio es una arquitectura establecida. El blend selecciona su peso por validación y no tiene garantía de superar persistencia en test.']
    (ROOT/'summary.json').write_text(json.dumps(dict(results=rows,paired=pairs,conditional=conditional,stratified=stratified),indent=2))
    (ROOT/'RESULTADOS.md').write_text('\n'.join(lines)+'\n')
    print('Complete:270 evaluations;',len(rows),'summary rows')
if __name__=='__main__':main()
