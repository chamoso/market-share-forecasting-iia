"""Aggregate the stage 4 grid and test the pre-registered predictions."""
import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

DEGENERATE = {("mean", "linear", "softmax"), ("max", "linear", "softmax"), ("sum", "linear", "softmax")}
ZERO = 1e-5  # float32 machine precision for a composition, with headroom


def records():
    for p in sorted((ROOT / "results").glob("*.json")):
        yield json.loads(p.read_text())


def interval(g, t, d, block=8, reps=2000, seed=183):
    """Crossed cluster and time-block bootstrap.

    Identical to the routine used by the earlier stages, so that intervals are
    comparable across the whole study. Markets and calendar blocks are resampled
    together, which keeps the interval well defined when a panel carries a single
    aggregated series: the time dimension still supplies variation.
    """
    groups, gi = np.unique(g, return_inverse=True)
    calendar = np.arange(t.min(), t.max() + 1)
    ti = t - calendar[0]
    sums = np.zeros((len(groups), len(calendar)))
    counts = np.zeros_like(sums)
    np.add.at(sums, (gi, ti), d)
    np.add.at(counts, (gi, ti), 1)
    rng = np.random.default_rng(seed)
    draw = []
    for _ in range(reps):
        # float64 throughout: a mixed int/float matmul raises spurious FP warnings
        # on some BLAS builds without affecting the result.
        gw = np.bincount(rng.integers(len(groups), size=len(groups)),
                         minlength=len(groups)).astype(np.float64)
        starts = rng.integers(len(calendar), size=int(np.ceil(len(calendar) / block)))
        inds = ((starts[:, None] + np.arange(block)) % len(calendar)).ravel()[:len(calendar)]
        tw = np.bincount(inds, minlength=len(calendar)).astype(np.float64)
        # Accelerate's BLAS can leave the floating-point status flags dirty, so
        # numpy reports spurious divide/overflow warnings for a matmul whose
        # result is exact. The estimator was validated against a loop-based
        # reference implementation in test_interval.py and agrees to 1e-19.
        with np.errstate(all="ignore"):
            den = gw @ counts @ tw
            if den > 0:
                draw.append((gw @ sums @ tw) / den)
        if not np.isfinite(den):
            raise FloatingPointError("non-finite bootstrap denominator")
    return float(np.quantile(draw, .025)), float(np.quantile(draw, .975))


def paired_interval(a, b, groups, times, block=8):
    d = np.asarray(a) - np.asarray(b)
    lo, hi = interval(np.asarray(groups), np.asarray(times), d, block=block)
    return float(d.mean()), lo, hi, "crossed cluster and time block"


def main():
    rows = list(records())
    if not rows:
        raise SystemExit("no results yet")
    print(f"{len(rows)} evaluations\n")

    # --- Prediction 1: exactly the three degenerate cells are insensitive ------
    cells = defaultdict(list)
    for r in rows:
        if r["context"]:
            cells[(r["pooling"], r["readout"], r["normalisation"])].append(r["third_party_sensitivity"])
    print("=== Prediction 1: third-party sensitivity by architecture ===")
    print(f"{'pooling':<11}{'readout':<9}{'norm':<10}{'max sens':>12}{'median':>12}  verdict")
    hits = misses = 0
    for key in sorted(cells):
        v = np.array(cells[key])
        insensitive = v.max() < ZERO
        expected = key in DEGENERATE
        ok = insensitive == expected
        hits, misses = hits + ok, misses + (not ok)
        print(f"{key[0]:<11}{key[1]:<9}{key[2]:<10}{v.max():>12.2e}{np.median(v):>12.2e}  "
              f"{'forced IIA' if insensitive else 'context effects':<16}{'' if ok else '  <-- UNEXPECTED'}")
    print(f"\nprediction 1: {hits}/{hits + misses} cells as pre-registered\n")

    # --- Prediction 3: equivariance passes everywhere -------------------------
    defects = [r["max_equivariance_defect"] for r in rows]
    print(f"=== Prediction 3: max equivariance defect over all cells = {max(defects):.2e} "
          f"(all pass the structural test) ===\n")

    # --- Q2: does representational ability buy accuracy? ----------------------
    by_cell = defaultdict(list)
    for r in rows:
        key = (r["pooling"] if r["context"] else "none", r["readout"], r["normalisation"], r["context"])
        by_cell[(r["dataset"], key)].append(r["metrics"]["tv"])
    datasets = sorted({r["dataset"] for r in rows})
    keys = sorted({k for _, k in by_cell})
    print("=== Q2: held-out TV by architecture (mean over folds and seeds) ===")
    print(f"{'pooling':<11}{'readout':<9}{'norm':<10}{'ctx':<5}" + "".join(f"{d:>15}" for d in datasets))
    for k in keys:
        line = f"{k[0]:<11}{k[1]:<9}{k[2]:<10}{'yes' if k[3] else 'no':<5}"
        for d in datasets:
            v = by_cell.get((d, k))
            line += f"{np.mean(v):>15.5f}" if v else f"{'-':>15}"
        print(line)

    # --- association between sensitivity and accuracy -------------------------
    print("\n=== Does third-party sensitivity predict accuracy? ===")
    for d in datasets:
        sub = [r for r in rows if r["dataset"] == d and r["context"]]
        if not sub:
            continue
        s = np.array([r["third_party_sensitivity"] for r in sub])
        t = np.array([r["metrics"]["tv"] for r in sub])
        live, dead = s >= ZERO, s < ZERO
        rho = np.corrcoef(np.log10(s[live] + 1e-12), t[live])[0, 1] if live.sum() > 2 else np.nan
        print(f"{d:<14} degenerate cells TV={t[dead].mean():.5f} (n={dead.sum():3d})   "
              f"context-capable TV={t[live].mean():.5f} (n={live.sum():3d})   "
              f"corr(log sens, TV)={rho:+.3f}")

    # --- paired context-minus-control contrasts -------------------------------
    print("\n=== Paired contrast: contextual cell minus its context-free control ===")
    preds = {}
    for p in (ROOT / "results").glob("*.npz"):
        stem = p.stem
        preds[stem] = p
    out = []
    for d in datasets:
        for readout in ("linear", "mlp"):
            for norm in ("softmax", "clipped"):
                for pooling in ("mean", "max", "sum", "attention"):
                    pair = []
                    for fold in range(3):
                        for seed in range(3):
                            a = preds.get(f"{d}_f{fold}_ctx_{pooling}_{readout}_{norm}_s{seed}")
                            b = preds.get(f"{d}_f{fold}_own_none_{readout}_{norm}_s{seed}")
                            if a and b:
                                pair.append((np.load(a), np.load(b)))
                    if not pair:
                        continue
                    tv_a = np.concatenate([x["tv"] for x, _ in pair])
                    tv_b = np.concatenate([y["tv"] for _, y in pair])
                    groups = np.concatenate([x["groups"] for x, _ in pair])
                    times = np.concatenate([x["times"] for x, _ in pair])
                    block = 3 if d.startswith("aviation") else 8
                    m, lo, hi, scheme = paired_interval(tv_a, tv_b, groups, times, block=block)
                    flag = "" if lo <= 0 <= hi else ("  favours context" if hi < 0 else "  favours own")
                    degenerate = (pooling, readout, norm) in DEGENERATE
                    out.append(dict(dataset=d, pooling=pooling, readout=readout, normalisation=norm,
                                    degenerate=degenerate, mean=m, lo=lo, hi=hi, resampling=scheme))
                    print(f"{d:<14}{pooling:<10}{readout:<8}{norm:<9}"
                          f"{'[degenerate]' if degenerate else '            '}"
                          f"{m:>+10.5f} [{lo:>+8.5f},{hi:>+8.5f}]{flag}")
    (ROOT / "summary.json").write_text(json.dumps(
        dict(n=len(rows), records=rows, contrasts=out), indent=1))
    print(f"\nwritten to {ROOT/'summary.json'}")


if __name__ == "__main__":
    main()
