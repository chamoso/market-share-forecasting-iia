from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":14,"axes.labelsize":15,"xtick.labelsize":14,"ytick.labelsize":14})
ROOT=Path(__file__).resolve().parent

def main():
    files=list((ROOT/'results').glob('*.json'));assert len(files)==24,len(files)
    raw=[r for p in files for r in json.loads(p.read_text())['records']]
    keys=['b','noise','strategy','normalization','symmetry','K'];groups={}
    for r in raw:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    rows=[]
    for key,values in sorted(groups.items(),key=lambda kv:str(kv[0])):
        assert len(values)==3
        row=dict(zip(keys,key))
        for metric in ['tv','js','predict_seconds','equivariance_defect','approximation_tv']:
            v=[x[metric] for x in values if x[metric] is not None]
            row[metric]=None if not v else float(np.mean(v))
            if v:row[metric+'_sd']=float(np.std(v,ddof=1))
        rows.append(row)
    (ROOT/'summary.json').write_text(json.dumps(dict(raw_evaluations=len(raw),results=rows),indent=2))
    lines=['# Escalabilidad y normalización','','408 configuraciones evaluadas:24 problemas simulados × variantes. Tres semillas por celda; desviación estándar descriptiva, no IC poblacional. Tiempos para64mercados por configuración.','', '| b | Ruido | Adaptador | Normalización | Simetría | K | TV | Segundos | Error vs exacto |','|---:|---:|---|---|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['b']} | {r['noise']} | {r['strategy']} | {r['normalization']} | {r['symmetry']} | {r['K'] or '-'} | {r['tv']:.5f} | {r['predict_seconds']:.4f} | "+('-' if r['approximation_tv'] is None else f"{r['approximation_tv']:.5f}")+' |')
    lines+=['','El error vs exacto mide aproximación del operador, no exactitud predictiva frente al target. El tiempo de medición incluye overhead Python y comparte nodo; no es una comparación de presupuestos computacionales idénticos. Softmax sobre scores ajustados por pérdida cuadrática es una ablación de normalización, no una red entrenada por entropía cruzada.']
    assert len(raw)==408,len(raw)
    (ROOT/'RESULTADOS.md').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(12,4.4))
    for b in [3,5,10,20]:
        rr=sorted([r for r in rows if r['b']==b and r['noise']==.3 and r['normalization']=='clipped_linear' and r['symmetry']=='mc'],key=lambda r:r['K'])
        axes[0].plot([r['K'] for r in rr],[r['predict_seconds'] for r in rr],marker='o',label=f'b={b}')
        if b<=5:axes[1].errorbar([r['K'] for r in rr],[r['approximation_tv'] for r in rr],yerr=[r['approximation_tv_sd'] for r in rr],marker='o',capsize=2,label=f'b={b}')
        axes[2].plot([r['K'] for r in rr],[r['tv'] for r in rr],marker='o',label=f'b={b}')
    for ax in axes:ax.set_xscale('log',base=2);ax.set_xticks([1,4,16,64,256]);ax.set_xticklabels(['1','4','16','64','256']);ax.set_xlabel('Sampled permutations K');ax.grid(alpha=.2);ax.legend(fontsize=13)
    axes[0].set_yscale('log');axes[0].set_ylabel('Prediction seconds / 64 markets')
    axes[1].set_ylabel('TV distance to exact group average')
    axes[2].set_ylabel('TV prediction error')
    fig.tight_layout();fig.savefig(ROOT/'cost_curves.png',dpi=180);fig.savefig(ROOT/'cost_curves.svg');fig.savefig(ROOT/'cost_curves.pdf')
    print(len(raw),'evaluations',len(rows),'summary rows')
if __name__=='__main__':main()
