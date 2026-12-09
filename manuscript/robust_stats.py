"""Robustness of the equivalence reading: margins, bootstrap block length, JS divergence.

Recomputed from the stored per-market predictions of stages 4 to 6. Writes
robust_stats.json, which build_robustness.py turns into text.
"""
import json, glob, sys
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(PROJ / "extension_v4"))
from summarize import interval, DEGENERATE
import build_paper as bp

MARGINS = (0.01, 0.025, 0.05, 0.10)
BLOCKS = {8: (4, 8, 13), 3: (1, 3, 6)}


def stack(folder, key, model, metric):
    """Per-market loss of every fold and seed, concatenated as in the stage summaries."""
    v, g, t = [], [], []
    for f in sorted(glob.glob(str(PROJ / folder / f"results/{key}_f*_{model}_s*.npz"))):
        z = np.load(f); v.append(z[metric]); g.append(z["groups"]); t.append(z["times"])
    return np.concatenate(v), np.concatenate(g), np.concatenate(t)


def main():
    rec, con, v5, v6 = bp.load()
    out = {}
    for key, label, folder, block in bp.PANELS:
        A = bp.analyse(key, folder, block, rec, con)
        models = sorted(A["tv"])
        non_iia = [m for m in models if m.startswith("ctx_") and not bp.is_degenerate(m)]
        res = dict(label=label, block=block, matched={}, cross={})
        for metric in ("tv", "js"):
            ctrl_cache = {}
            for b in BLOCKS[block]:
                rows = []
                for m in non_iia:
                    _, pooling, readout, norm = m.split("_")
                    c = f"own_none_{readout}_{norm}"
                    a = stack(folder, key, m, metric)
                    if c not in ctrl_cache:
                        ctrl_cache[c] = stack(folder, key, c, metric)
                    d = a[0] - ctrl_cache[c][0]
                    lo, hi = interval(a[1], a[2], d, block=b)
                    base = float(ctrl_cache[c][0].mean())
                    if metric == "tv":   # same denominator as the main tables: mean of the fit-level means
                        base = A["tv"][c]
                    rows.append(dict(model=m, rel=float(d.mean()) / base, rel_lo=lo / base, rel_hi=hi / base, lo=lo))
                res["matched"][f"{metric}_b{b}"] = dict(
                    rows=rows, **{f"within_{int(1000 * mg)}": sum(1 for r in rows if -mg < r["rel_lo"] and r["rel_hi"] < mg)
                                  for mg in MARGINS},
                    favour_ctx=sum(1 for r in rows if r["rel_hi"] < 0), favour_iia=sum(1 for r in rows if r["rel_lo"] > 0))
                a, c = stack(folder, key, A["best_non_iia"], metric), stack(folder, key, A["best_iia"], metric)
                d = a[0] - c[0]
                lo, hi = interval(a[1], a[2], d, block=b)
                base = float(c[0].mean())
                res["cross"][f"{metric}_b{b}"] = dict(non_iia=float(a[0].mean()), iia=base, rel=float(d.mean()) / base,
                                                      rel_lo=lo / base, rel_hi=hi / base)
        # check: default block and TV reproduce the stage summaries
        ref = {c["pooling"] + c["readout"] + c["normalisation"]: c for c in A["nd"]}
        for r in res["matched"][f"tv_b{block}"]["rows"]:
            _, p, ro, n = r["model"].split("_")
            assert abs(r["lo"] - ref[p + ro + n]["lo"]) < 1e-9, (key, r["model"], r["lo"], ref[p + ro + n]["lo"])
        out[key] = res
        cr = res["cross"]
        print(key, {k: v[f"within_50"] for k, v in res["matched"].items()},
              " cross TV %+.1f [%+.1f,%+.1f]  JS %+.1f [%+.1f,%+.1f]" % tuple(100 * cr[f"{m}_b{block}"][q] for m in ("tv", "js") for q in ("rel", "rel_lo", "rel_hi")))
    (ROOT / "robust_stats.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
