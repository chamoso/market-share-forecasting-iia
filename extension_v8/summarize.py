"""Stage 8 summary: is a planted departure from IIA detected as a forecast gain?"""
import json, glob, sys
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
sys.path.insert(0, str(PROJ / "extension_v4"))
from summarize import DEGENERATE

MARGIN = 0.05


def degenerate(model):
    return tuple(model.split("_")[1:]) in DEGENERATE


def boot(d, reps=2000, seed=183):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(len(d), size=(reps, len(d)))].mean(1)
    return float(np.quantile(m, .025)), float(np.quantile(m, .975))


def main():
    by = defaultdict(list)
    for f in sorted(glob.glob(str(ROOT / "results/*.json"))):
        r = json.loads(Path(f).read_text()); r["_stem"] = f[:-5]
        by[(r["dgp"], r["gamma"], r["kappa"], r["n_train"])].append(r)
    out = []
    for (dgp, gamma, kappa, n), rec in sorted(by.items()):
        if len(rec) < 60:
            continue
        per = defaultdict(list)
        for r in rec:
            per[r["model"]].append(r)
        tv = {m: np.mean([np.load(r["_stem"] + ".npz")["tv"] for r in rows], 0) for m, rows in per.items()}
        truth = {m: float(np.mean([r["tv_to_truth"] for r in rows])) for m, rows in per.items()}
        val = {m: float(np.mean([r["validation_tv"] for r in rows])) for m, rows in per.items()}
        non_iia = [m for m in per if m.startswith("ctx_") and not degenerate(m)]
        iia = [m for m in per if m.startswith("own_")]
        rows = []
        for m in sorted(non_iia):
            c = "own_none_" + "_".join(m.split("_")[2:])
            d = tv[m] - tv[c]; lo, hi = boot(d); base = float(tv[c].mean())
            rows.append(dict(model=m, rel=float(d.mean()) / base, rel_lo=lo / base, rel_hi=hi / base))
        bc, bo = min(sorted(non_iia), key=val.get), min(sorted(iia), key=val.get)
        d = tv[bc] - tv[bo]; lo, hi = boot(d); base = float(tv[bo].mean())
        fitted = [r["float64"]["swap_cov_mean"] for m in non_iia for r in per[m]
                  if r["normalisation"] == "softmax" and r["best_epoch"] > 0]
        best_fit = float(np.mean([r["float64"]["swap_cov_mean"] for r in per[bc]]))
        res = dict(dgp=dgp, gamma=gamma, kappa=kappa, n_train=n, n=len(rec),
                   oracle_tv=rec[0]["oracle_tv"], planted_swap=rec[0]["planted_swap_mean"],
                   best_non_iia=bc, best_iia=bo, tv_non_iia=float(tv[bc].mean()), tv_iia=base,
                   truth_non_iia=truth[bc], truth_iia=truth[bo],
                   cross_rel=float(d.mean()) / base, cross_rel_lo=lo / base, cross_rel_hi=hi / base,
                   favour_ctx=sum(1 for r in rows if r["rel_hi"] < 0), favour_iia=sum(1 for r in rows if r["rel_lo"] > 0),
                   within=sum(1 for r in rows if -MARGIN < r["rel_lo"] and r["rel_hi"] < MARGIN),
                   fitted_swap_median=float(np.median(fitted)) if fitted else float("nan"),
                   fitted_swap_best=best_fit, matched=rows)
        out.append(res)
        print(f"{dgp:<10} g={gamma:<4} k={int(kappa):<3} n={n:<4} oracle {res['oracle_tv']:.4f} IIA {base:.4f} nonIIA {res['tv_non_iia']:.4f} "
              f"cross {100*res['cross_rel']:+5.1f}% [{100*res['cross_rel_lo']:+5.1f},{100*res['cross_rel_hi']:+5.1f}] "
              f"matched ctx/iia/within {res['favour_ctx']:>2}/{res['favour_iia']}/{res['within']:>2} "
              f"truthTV {truth[bo]:.4f}->{truth[bc]:.4f} swap planted {res['planted_swap']:.4f} fitted {best_fit:.4f}")
    (ROOT / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
