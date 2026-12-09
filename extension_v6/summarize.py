"""Aggregate stage 6 with the analysis fixed in PROTOCOL.md section 3."""
import json, sys, glob
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent
V4 = ROOT.parent / "extension_v4"
sys.path.insert(0, str(V4))
from summarize import interval, paired_interval, DEGENERATE   # stage 4 analysis helpers

BLOCK = 8
PANELS = [f"{d}_{v}" for d in ("orange", "tuna") for v in ("lag", "mix")]


def pooled(panel, model):
    """Per-market TV, averaged over seeds, pooled over folds."""
    blocks = []
    for fold in range(3):
        per = [np.load(f) for f in sorted(glob.glob(str(ROOT / f"results/{panel}_f{fold}_{model}_s*.npz")))]
        assert len(per) == 3, (panel, fold, model)
        blocks.append((np.mean([x["tv"] for x in per], 0), per[0]["groups"], per[0]["times"]))
    return tuple(np.concatenate([b[i] for b in blocks]) for i in range(3))


def cross(a, b):
    d = a[0] - b[0]
    lo, hi = interval(a[1], a[2], d, block=BLOCK)
    return float(d.mean()), lo, hi


def main():
    rows = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(ROOT / "results/*.json")))]
    assert len(rows) == 720, len(rows)
    for r in rows:
        r["panel"] = f"{r['dataset']}_{r['variant']}"
    tv, val = defaultdict(list), defaultdict(list)
    for r in rows:
        tv[(r["panel"], r["model"])].append(r["metrics"]["tv"])
        val[(r["panel"], r["model"])].append(r["validation_tv"])
    contrasts, families, best = [], [], {}
    for panel in PANELS:
        for readout in ("linear", "mlp"):
            for norm in ("softmax", "clipped"):
                own = f"own_none_{readout}_{norm}"
                for pooling in ("mean", "max", "sum", "attention"):
                    ctx = f"ctx_{pooling}_{readout}_{norm}"
                    pair = [(np.load(ROOT / f"results/{panel}_f{f}_{ctx}_s{s}.npz"),
                             np.load(ROOT / f"results/{panel}_f{f}_{own}_s{s}.npz"))
                            for f in range(3) for s in range(3)]
                    m, lo, hi, _ = paired_interval(
                        np.concatenate([a["tv"] for a, _ in pair]), np.concatenate([b["tv"] for _, b in pair]),
                        np.concatenate([a["groups"] for a, _ in pair]), np.concatenate([a["times"] for a, _ in pair]),
                        block=BLOCK)
                    contrasts.append(dict(panel=panel, pooling=pooling, readout=readout, normalisation=norm,
                                          degenerate=(pooling, readout, norm) in DEGENERATE,
                                          mean=m, lo=lo, hi=hi, control_tv=float(np.mean(tv[(panel, own)]))))
        models = sorted({m for p, m in tv if p == panel})
        non_iia = [m for m in models if m.startswith("ctx_") and tuple(m.split("_")[1:]) not in DEGENERATE]
        iia = [m for m in models if m.startswith("own_")]
        pick = lambda pool: min(pool, key=lambda m: np.mean(val[(panel, m)]))
        bc, bo = pick(non_iia), pick(iia)
        best[panel] = pick(non_iia + iia)
        m, lo, hi = cross(pooled(panel, bc), pooled(panel, bo))
        pers = float(np.mean([r["persistence_tv"] for r in rows if r["panel"] == panel]))
        families.append(dict(panel=panel, best_non_iia=bc, best_iia=bo, best_overall=best[panel],
                             tv_non_iia=float(np.mean(tv[(panel, bc)])), tv_iia=float(np.mean(tv[(panel, bo)])),
                             persistence_tv=pers, mean=m, lo=lo, hi=hi))
        nd = [c for c in contrasts if c["panel"] == panel and not c["degenerate"]]
        print(f"{panel:<12} persistence {pers:.5f}  best IIA {bo} {np.mean(tv[(panel, bo)]):.5f}  "
              f"best non-IIA {bc} {np.mean(tv[(panel, bc)]):.5f}  diff {m:+.5f} [{lo:+.5f},{hi:+.5f}]  "
              f"favour ctx/IIA/inconclusive {sum(c['hi'] < 0 for c in nd)}/{sum(c['lo'] > 0 for c in nd)}/"
              f"{sum(c['lo'] <= 0 <= c['hi'] for c in nd)}")
    info = []
    for d in ("orange", "tuna"):
        a, b = pooled(f"{d}_mix", best[f"{d}_mix"]), pooled(f"{d}_lag", best[f"{d}_lag"])
        m, lo, hi = cross(a, b)
        info.append(dict(dataset=d, mix_model=best[f"{d}_mix"], lag_model=best[f"{d}_lag"],
                         tv_mix=float(a[0].mean()), tv_lag=float(b[0].mean()), mean=m, lo=lo, hi=hi))
        print(f"{d}: known mix minus lagged {m:+.5f} [{lo:+.5f},{hi:+.5f}] ({100 * m / b[0].mean():+.1f}%)")
    (ROOT / "summary.json").write_text(json.dumps(
        dict(n=len(rows), records=rows, contrasts=contrasts, families=families, information=info), indent=1))
    print("written summary.json")


if __name__ == "__main__":
    main()
