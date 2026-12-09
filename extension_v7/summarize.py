"""Stage 7 summary: strict-origin folds (part A) and float64 diagnostics (part B)."""
import json, glob, sys
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
sys.path.insert(0, str(PROJ / "extension_v4"))
import importlib.util as _u
_spec = _u.spec_from_file_location("v4summarize", PROJ / "extension_v4/summarize.py")
_v4 = _u.module_from_spec(_spec); _spec.loader.exec_module(_v4)
interval, DEGENERATE = _v4.interval, _v4.DEGENERATE

MARGIN = 0.05
ORIGINAL = dict(aviation="extension_v4", aviation2026="extension_v4", vendors="extension_v5")


def degenerate(model):
    return tuple(model.split("_")[1:]) in DEGENERATE


def stack(folder, key, model, metric="tv"):
    v, g, t = [], [], []
    for f in sorted(glob.glob(str(folder / f"{key}_f*_{model}_s*.npz"))):
        z = np.load(f); v.append(z[metric]); g.append(z["groups"]); t.append(z["times"])
    return np.concatenate(v), np.concatenate(g), np.concatenate(t)


def records(folder, key):
    return [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(folder / f"{key}_f*.json")))]


def design(folder, key, with_persistence):
    """Matched contrasts, validation-selected cross-family contrast, best cell against persistence."""
    rec = records(folder, key)
    tv, val = defaultdict(list), defaultdict(list)
    for r in rec:
        tv[r["model"]].append(r["metrics"]["tv"]); val[r["model"]].append(r["validation_tv"])
    models = sorted(tv)
    non_iia = [m for m in models if m.startswith("ctx_") and not degenerate(m)]
    iia = [m for m in models if m.startswith("own_")]
    rows = []
    for m in non_iia:
        c = "own_none_" + "_".join(m.split("_")[2:])
        a, b = stack(folder, key, m), stack(folder, key, c)
        d = a[0] - b[0]
        lo, hi = interval(a[1], a[2], d, block=3)
        base = float(np.mean(tv[c]))
        rows.append(dict(model=m, mean=float(d.mean()), rel=float(d.mean()) / base, rel_lo=lo / base, rel_hi=hi / base))
    pick = lambda pool: min(pool, key=lambda m: np.mean(val[m]))
    bc, bo, ball = pick(non_iia), pick(iia), pick(models)
    a, b = stack(folder, key, bc), stack(folder, key, bo)
    d = a[0] - b[0]
    lo, hi = interval(a[1], a[2], d, block=3)
    base = float(b[0].mean())
    out = dict(n=len(rec), matched=rows,
               within=sum(1 for r in rows if -MARGIN < r["rel_lo"] and r["rel_hi"] < MARGIN),
               favour_ctx=sum(1 for r in rows if r["rel_hi"] < 0), favour_iia=sum(1 for r in rows if r["rel_lo"] > 0),
               best_non_iia=bc, best_iia=bo, tv_non_iia=float(a[0].mean()), tv_iia=base,
               cross_rel=float(d.mean()) / base, cross_rel_lo=lo / base, cross_rel_hi=hi / base,
               collapsed=sum(1 for r in rec if r["best_epoch"] == 0),
               persistence_tv=float(np.mean([r.get("persistence_tv", np.nan) for r in rec if r["seed"] == 0 and r["model"] == models[0]])))
    if with_persistence:
        a = stack(folder, key, ball)
        p = stack(folder, key, ball, "persistence_tv")
        d = a[0] - p[0]
        lo, hi = interval(a[1], a[2], d, block=3)
        out.update(best_all=ball, tv_best=float(a[0].mean()), pers_pooled=float(p[0].mean()),
                   vs_pers_rel=float(d.mean() / p[0].mean()), vs_pers_rel_lo=lo / float(p[0].mean()),
                   vs_pers_rel_hi=hi / float(p[0].mean()))
    return out


def part_a():
    out = {}
    for key, orig in ORIGINAL.items():
        out[key] = dict(strict=design(ROOT / "results", key, True),
                        original=design(PROJ / orig / "results", key, False))
        s, o = out[key]["strict"], out[key]["original"]
        print(f"{key:<13} strict: n={s['n']} within {s['within']}/13 ctx/iia {s['favour_ctx']}/{s['favour_iia']} "
              f"cross {100*s['cross_rel']:+.1f}% [{100*s['cross_rel_lo']:+.1f},{100*s['cross_rel_hi']:+.1f}] "
              f"best {s['tv_best']:.5f} pers {s['pers_pooled']:.5f} ({100*s['vs_pers_rel']:+.1f}% "
              f"[{100*s['vs_pers_rel_lo']:+.1f},{100*s['vs_pers_rel_hi']:+.1f}]) collapsed {s['collapsed']}"
              f" | original: within {o['within']}/13 cross {100*o['cross_rel']:+.1f}% tv_iia {o['tv_iia']:.5f}")
    return out


def part_b():
    out = {}
    for key in ("orange_lag", "orange_mix", "tuna_lag", "tuna_mix"):
        rec = records(ROOT / "diag", key)
        if not rec:
            continue
        v6 = {(r["fold"], r["seed"], r["model"]): r for r in
              (json.loads(Path(f).read_text()) for f in glob.glob(str(PROJ / f"extension_v6/results/{key}_f*.json")))}
        repro = max(abs(r["metrics"]["tv"] - v6[(r["fold"], r["seed"], r["model"])]["metrics"]["tv"])
                    for r in rec if r["pooling"] != "attention" or not r["context"])
        groups = dict(
            degenerate=[r for r in rec if r["context"] and degenerate(r["model"])],
            iia_softmax=[r for r in rec if not r["context"] and r["normalisation"] == "softmax"],
            iia_clipped=[r for r in rec if not r["context"] and r["normalisation"] == "clipped"],
            non_iia_softmax=[r for r in rec if r["context"] and not degenerate(r["model"])
                             and r["normalisation"] == "softmax" and r["best_epoch"] > 0],
            non_iia_clipped=[r for r in rec if r["context"] and r["normalisation"] == "clipped" and r["best_epoch"] > 0])
        res = dict(n=len(rec), reproduction_max_abs_tv=repro)
        for g, rows in groups.items():
            res[g] = dict(n=len(rows), float32_gaussian_max=max(r["third_party_sensitivity"] for r in rows),
                          **{f"{k}_{stat}": float(f([r["float64"][k] for r in rows]))
                             for k in ("gaussian_max", "swap_all_mean", "swap_cov_mean", "swap_within_mean",
                                       "zero_share_fraction", "any_zero_market_fraction")
                             for stat, f in (("median", np.nanmedian), ("max", np.nanmax))})
        out[key] = res
        print(f"{key:<11} n={len(rec)} repro {repro:.1e} | degenerate gaussian f32 {res['degenerate']['float32_gaussian_max']:.1e} "
              f"f64 {res['degenerate']['gaussian_max_max']:.1e} | non-IIA softmax swap all/cov/within "
              f"{res['non_iia_softmax']['swap_all_mean_median']:.4f}/{res['non_iia_softmax']['swap_cov_mean_median']:.4f}/"
              f"{res['non_iia_softmax']['swap_within_mean_median']:.4f} | clipped {res['non_iia_clipped']['swap_all_mean_median']:.4f}/"
              f"{res['non_iia_clipped']['swap_cov_mean_median']:.4f}/{res['non_iia_clipped']['swap_within_mean_median']:.4f} "
              f"zeros {res['non_iia_clipped']['zero_share_fraction_median']:.4f} (IIA clipped {res['iia_clipped']['zero_share_fraction_max']:.4f}, "
              f"markets {res['iia_clipped']['any_zero_market_fraction_max']:.4f}; IIA swap max {res['iia_softmax']['swap_all_mean_max']:.1e} "
              f"clipped {res['iia_clipped']['swap_all_mean_max']:.1e})")
    return out


if __name__ == "__main__":
    (ROOT / "summary.json").write_text(json.dumps(dict(strict=part_a(), diagnostics=part_b()), indent=1))
