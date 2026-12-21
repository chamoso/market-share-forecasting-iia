"""Stage 11 summary: the stage 10 analysis under strict-origin folds, plus persistence."""
import json, importlib.util
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
spec = importlib.util.spec_from_file_location("v9summarize", PROJ / "extension_v9/summarize.py")
v9 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v9)      # stage 9 analysis, unmodified
v9.ROOT = ROOT
v9.CONFIGS = ("w32_lr2", "w32_lr8", "w128_lr8")
PANELS = ("aviation", "aviation2026", "vendors")
RATES = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
clean = lambda r: {k: v for k, v in r.items() if not k.startswith("_")}


def reproduction(p, key):
    """Seeds 0-2, base configuration, cells without attention, against stage 7."""
    worst, n = 0.0, 0
    for fi, runs in enumerate(p.folds):
        for s in (0, 1, 2):
            for r in runs[s][0]["records"]:
                if r["config"] != "w32_lr2" or (r["context"] and r["pooling"] == "attention"):
                    continue
                old = json.loads((PROJ / f"extension_v7/results/{key}_f{fi}_{r['model']}_s{s}.json").read_text())
                worst, n = max(worst, abs(old["metrics"]["tv"] - r["metrics"]["tv"])), n + 1
    return dict(max_abs_tv=worst, n=n)


def persistence(p, config):
    """Validation-selected best cell of the whole grid against persistence."""
    best = min(p.models, key=lambda m: p.fit_mean(m, config, "val"))
    pers = [runs[p.seeds[0]][1]["persistence_tv"] for runs in p.folds]
    D = [l - q[None, :] for l, q in zip(p.loss(best, config), pers)]
    base = float(np.concatenate(pers).mean())
    mean = float(np.concatenate([d.mean(0) for d in D]).mean())
    lo, hi = v9.seed_interval(D, p.g, p.t, p.block, resample_seeds=True)
    return dict(best=best, tv_best=p.fit_mean(best, config), tv_persistence=base,
                rel=mean / base, sa_lo=lo / base, sa_hi=hi / base)


def main():
    out = {}
    for key in PANELS:
        p = v9.Panel(key)
        res = dict(block=p.block, reproduction=reproduction(p, key), configs={}, capacity={})
        for config in p.configs:
            a, _ = p.analyse(config)
            for k in ("lr_at_grid_edge", "lr_lowest", "lr_highest"):
                a.pop(k, None)
            fits = [r for (m, c), v in p.rec.items() if c == config for r in v if not r["failed"]]
            n = Counter(r["chosen_lr"] for r in fits)
            a["lr_share"] = {f"{lr:g}": n.get(lr, 0) / len(fits) for lr in RATES}
            a["lr_edge"] = (n.get(RATES[0], 0) + n.get(RATES[-1], 0)) / len(fits)
            a["interior"] = bool(a["lr_edge"] <= 0.10)
            a["persistence"] = persistence(p, config)
            res["configs"][config] = a
        for target in ("w32_lr8", "w128_lr8"):
            res["capacity"][target] = {
                fam: clean(p.contrast((res["configs"][target][f"best_{fam}"], target),
                                      (res["configs"]["w32_lr2"][f"best_{fam}"], "w32_lr2")))
                for fam in ("iia", "non_iia")}
        out[key] = res
        for config, c in res["configs"].items():
            x, j, q = c["cross"], c["cross_js"], c["persistence"]
            print(f"{key:<13}{config:<9} S={c['seeds']} within sa {c['seed_aware']['within']:>2}/13 ctx/iia "
                  f"{c['seed_aware']['favour_ctx']}/{c['seed_aware']['favour_iia']} cross {100*x['rel']:+.2f}% "
                  f"sa[{100*x['sa_lo']:+.2f},{100*x['sa_hi']:+.2f}] js {100*j['rel']:+.2f}% [{100*j['sa_lo']:+.2f},{100*j['sa_hi']:+.2f}] "
                  f"TV iia {c['tv_iia']:.5f} non {c['tv_non_iia']:.5f} {c['best_iia']} {c['best_non_iia']} "
                  f"pers {q['tv_persistence']:.5f} best-pers {100*q['rel']:+.2f}% [{100*q['sa_lo']:+.2f},{100*q['sa_hi']:+.2f}] "
                  f"edge {c['lr_edge']:.2f} fail {c['failed']}")
        print(f"{'':<13}repro {res['reproduction']['max_abs_tv']:.1e} (n={res['reproduction']['n']}) | " + " | ".join(
            f"{t} - w32_lr2: " + " ".join(f"{fam} {100*c['rel']:+.2f}% [{100*c['sa_lo']:+.2f},{100*c['sa_hi']:+.2f}]"
                                           for fam, c in d.items()) for t, d in res["capacity"].items()))
    (ROOT / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
