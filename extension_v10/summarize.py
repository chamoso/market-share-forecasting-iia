"""Stage 10 summary: the stage 9 analysis for eight learning rates and two widths on every panel."""
import json, sys, importlib.util
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
spec = importlib.util.spec_from_file_location("v9summarize", PROJ / "extension_v9/summarize.py")
v9 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v9)      # stage 9 analysis, unmodified
v9.ROOT = ROOT
v9.CONFIGS = ("w32_lr2", "w32_lr8", "w128_lr8")
PANELS = ("orange", "tuna", "aviation", "aviation2026", "vendors", "orange_mix", "tuna_mix")
RATES = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
clean = lambda r: {k: v for k, v in r.items() if not k.startswith("_")}


def main():
    out = {}
    for key in PANELS:
        p = v9.Panel(key)
        res = dict(block=p.block, reproduction=v9.reproduction(key), configs={}, capacity={})
        for config in p.configs:
            a, _ = p.analyse(config)
            for k in ("lr_at_grid_edge", "lr_lowest", "lr_highest"):     # defined for the stage 9 grid
                a.pop(k, None)
            fits = [r for (m, c), v in p.rec.items() if c == config for r in v if not r["failed"]]
            n = Counter(r["chosen_lr"] for r in fits)
            a["lr_share"] = {f"{lr:g}": n.get(lr, 0) / len(fits) for lr in RATES}
            a["lr_edge"] = (n.get(RATES[0], 0) + n.get(RATES[-1], 0)) / len(fits)
            a["interior"] = bool(a["lr_edge"] <= 0.10)
            a["failed_rate_fits"] = sum(1 for r in fits for t in r["tuning"] if t["failed"]) // 3
            res["configs"][config] = a
        for target in ("w32_lr8", "w128_lr8"):
            res["capacity"][target] = {
                fam: clean(p.contrast((res["configs"][target][f"best_{fam}"], target),
                                      (res["configs"]["w32_lr2"][f"best_{fam}"], "w32_lr2")))
                for fam in ("iia", "non_iia")}
        out[key] = res
        for config, c in res["configs"].items():
            x = c["cross"]
            print(f"{key:<13}{config:<9} S={c['seeds']} within sa {c['seed_aware']['within']:>2}/13 ctx/iia sa "
                  f"{c['seed_aware']['favour_ctx']}/{c['seed_aware']['favour_iia']} cross {100*x['rel']:+.2f}% "
                  f"sa[{100*x['sa_lo']:+.2f},{100*x['sa_hi']:+.2f}] TV iia {c['tv_iia']:.5f} non {c['tv_non_iia']:.5f} "
                  f"coll {c['collapsed']} edge {c['lr_edge']:.2f} lr " + " ".join(f"{100*v:.0f}" for v in c["lr_share"].values()))
        print(f"{'':<13}repro {res['reproduction']['max_abs_tv']:.1e} | " + " | ".join(
            f"{t} - w32_lr2: " + " ".join(f"{fam} {100*c['rel']:+.2f}% [{100*c['sa_lo']:+.2f},{100*c['sa_hi']:+.2f}]"
                                           for fam, c in d.items()) for t, d in res["capacity"].items()))
    (ROOT / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
