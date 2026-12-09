"""Aggregate the replication and test the predictions inherited from stage 4."""
import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent
V4 = ROOT.parent / "extension_v4"
sys.path.insert(0, str(V4))
sys.path.insert(0, str(ROOT.parent))
from summarize import interval, DEGENERATE, ZERO      # sealed stage 4 analysis helpers

BLOCK = 3


def records(folder):
    for p in sorted((folder / "results").glob("*.json")):
        yield json.loads(p.read_text())


def contrast(folder, dataset, pooling, readout, norm, folds, seeds):
    pairs = []
    for fold in folds:
        for seed in seeds:
            a = folder / "results" / f"{dataset}_f{fold}_ctx_{pooling}_{readout}_{norm}_s{seed}.npz"
            b = folder / "results" / f"{dataset}_f{fold}_own_none_{readout}_{norm}_s{seed}.npz"
            if a.exists() and b.exists():
                pairs.append((np.load(a), np.load(b)))
    if not pairs:
        return None
    d = np.concatenate([x["tv"] for x, _ in pairs]) - np.concatenate([y["tv"] for _, y in pairs])
    g = np.concatenate([x["groups"] for x, _ in pairs])
    t = np.concatenate([x["times"] for x, _ in pairs])
    lo, hi = interval(g, t, d, block=BLOCK)
    return dict(pooling=pooling, readout=readout, normalisation=norm,
                degenerate=(pooling, readout, norm) in DEGENERATE,
                mean=float(d.mean()), lo=lo, hi=hi)


def main():
    rows = list(records(ROOT))
    if not rows:
        raise SystemExit("no results yet")
    meta = json.loads((ROOT / "data/vendors.json").read_text())
    print(f"Replication on the vendor panel: {len(rows)} evaluations, "
          f"{meta['n_markets']} markets, {meta['competitors']} alternatives\n")

    # --- Prediction 1 --------------------------------------------------------
    cells = defaultdict(list)
    for r in rows:
        if r["context"]:
            cells[(r["pooling"], r["readout"], r["normalisation"])].append(r["third_party_sensitivity"])
    print("=== Prediction 1: third-party sensitivity by architecture ===")
    print(f"{'pooling':<11}{'readout':<9}{'norm':<10}{'max sens':>12}{'median':>12}  verdict")
    hits = 0
    for key in sorted(cells):
        v = np.array(cells[key])
        insensitive = v.max() < ZERO
        expected = key in DEGENERATE
        hits += insensitive == expected
        print(f"{key[0]:<11}{key[1]:<9}{key[2]:<10}{v.max():>12.2e}{np.median(v):>12.2e}  "
              f"{'forced IIA' if insensitive else 'context effects':<16}"
              f"{'' if insensitive == expected else '  <-- UNEXPECTED'}")
    print(f"\nprediction 1: {hits}/{len(cells)} cells as inherited from stage 4\n")

    # --- Prediction 3 --------------------------------------------------------
    print(f"=== Prediction 3: max equivariance defect = "
          f"{max(r['max_equivariance_defect'] for r in rows):.2e} ===\n")

    # --- Predictions 2 and 4 -------------------------------------------------
    folds = sorted({r["fold"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    out = []
    for pooling in ("mean", "max", "sum", "attention"):
        for readout in ("linear", "mlp"):
            for norm in ("softmax", "clipped"):
                c = contrast(ROOT, "vendors", pooling, readout, norm, folds, seeds)
                if c:
                    out.append(c)
    dg = [c for c in out if c["degenerate"]]
    nd = [c for c in out if not c["degenerate"]]
    ctx = sum(1 for c in nd if c["hi"] < 0)
    own = sum(1 for c in nd if c["lo"] > 0)
    print("=== Prediction 2: degenerate cells reproduce their controls ===")
    for c in dg:
        print(f"  {c['pooling']:<10}{c['mean']:>+11.2e} [{c['lo']:>+10.2e},{c['hi']:>+10.2e}]")
    print(f"  max |difference| = {max(abs(c['mean']) for c in dg):.2e}\n")

    print("=== Prediction 4 (open): contextual cell minus its context-free control ===")
    for c in nd:
        flag = "  favours context" if c["hi"] < 0 else ("  favours own" if c["lo"] > 0 else "")
        print(f"  {c['pooling']:<10}{c['readout']:<8}{c['normalisation']:<9}"
              f"{c['mean']:>+10.5f} [{c['lo']:>+9.5f},{c['hi']:>+9.5f}]{flag}")
    print(f"\n  {len(nd)} contrasts: {ctx} favour context, {own} favour the control, "
          f"{len(nd) - ctx - own} inconclusive")

    # --- comparison with stage 4 --------------------------------------------
    s4 = json.loads((V4 / "summary.json").read_text())
    n4 = [c for c in s4["contrasts"] if not c["degenerate"]]
    c4 = sum(1 for c in n4 if c["hi"] < 0)
    o4 = sum(1 for c in n4 if c["lo"] > 0)
    print(f"\n=== For comparison, stage 4 on the other panels ===")
    print(f"  {len(n4)} contrasts: {c4} favour context, {o4} favour the control, "
          f"{len(n4) - c4 - o4} inconclusive")

    # Preserve blocks written by other steps (monitoring.py appends its own), so
    # re-running this summary never silently discards them.
    summary = dict(n=len(rows), panel={k: v for k, v in meta.items() if k != "markets"},
                   markets=meta["markets"], records=rows, contrasts=out)
    existing = ROOT / "summary.json"
    if existing.exists():
        for key, value in json.loads(existing.read_text()).items():
            if key not in summary:
                summary[key] = value
                print(f"(preserved '{key}' from the previous summary)")
    existing.write_text(json.dumps(summary, indent=1))
    print(f"\nwritten {ROOT/'summary.json'}")


if __name__ == "__main__":
    main()
