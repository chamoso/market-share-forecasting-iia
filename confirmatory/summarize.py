"""Report the four pre-stated confirmatory predictions with verdicts.

Each prediction of PROTOCOL.md is a claim of absence and is falsified only by an
interval lying entirely on the stated side of zero. Nothing here is negotiable at
run time: the comparisons, the direction of each test and the interval method are
fixed by the protocol.
"""
import argparse, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
BLOCK = 3   # months, matching the aviation panels elsewhere in the study


def interval(g, t, d, block=BLOCK, reps=2000, seed=183):
    """Crossed cluster and time-block bootstrap, as used throughout the study."""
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
        gw = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
        starts = rng.integers(len(calendar), size=int(np.ceil(len(calendar) / block)))
        inds = ((starts[:, None] + np.arange(block)) % len(calendar)).ravel()[:len(calendar)]
        tw = np.bincount(inds, minlength=len(calendar))
        den = gw @ counts @ tw
        if den > 0:
            draw.append((gw @ sums @ tw) / den)
    return float(np.quantile(draw, .025)), float(np.quantile(draw, .975))


def stack(out, dataset, model, field):
    """Average the per-seed losses before aggregating, as the study does elsewhere."""
    runs = [np.load(out / f"{dataset}_{model}_s{s}.npz") for s in SEEDS
            if (out / f"{dataset}_{model}_s{s}.npz").exists()]
    if not runs:
        raise SystemExit(f"missing results for {model}")
    return np.mean([r[field] for r in runs], axis=0), runs[0]["groups"], runs[0]["times"], len(runs)


def contrast(out, dataset, a, b, field):
    va, g, t, na = stack(out, dataset, a, field)
    vb, _, _, nb = stack(out, dataset, b, field)
    d = va - vb
    lo, hi = interval(g, t, d)
    return float(d.mean()), lo, hi, min(na, nb)


def verdict(mean, lo, hi, fails_when="below"):
    if fails_when == "below" and hi < 0:
        return "FALSIFIED"
    if fails_when == "above" and lo > 0:
        return "FALSIFIED"
    return "held" if lo <= 0 <= hi else "held (interval on the predicted side)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="confirmatory")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "results"

    print(f"Confirmatory report — dataset '{a.dataset}'\n")
    rows = []
    for label, x, y, field, fails in (
            ("P1  no incremental context value", "residual_context", "residual_shared", "tv", "below"),
            ("P2  no temporal gain on aviation", "residual_shared", "persistence", "tv", "below"),
            ("P3  decision does not follow accuracy", "residual_context", "lag_share_rule", "regret_k1", "below")):
        m, lo, hi, n = contrast(out, a.dataset, x, y, field)
        v = verdict(m, lo, hi, fails)
        print(f"{label:<40} {x} - {y}")
        print(f"{'':<40} {m:+.5f}  [{lo:+.5f}, {hi:+.5f}]   seeds={n}   -> {v}\n")
        rows.append(dict(prediction=label.split()[0], a=x, b=y, field=field,
                         mean=m, lo=lo, hi=hi, seeds=n, verdict=v))

    # P4: structural control. The comparison must be against the control with the
    # SAME readout: Proposition 1 equates the degenerate contextual model with its
    # own linear-readout context-free special case, not with the MLP-readout model.
    meta = [json.loads((out / f"{a.dataset}_degenerate_context_s{s}.json").read_text())
            for s in SEEDS if (out / f"{a.dataset}_degenerate_context_s{s}.json").exists()]
    sens = [m["third_party_sensitivity"] for m in meta if m.get("third_party_sensitivity") is not None]
    epochs = [m.get("best_epoch") for m in meta]
    preds = []
    for s in SEEDS:
        fc = out / f"{a.dataset}_degenerate_context_s{s}.npz"
        fo = out / f"{a.dataset}_degenerate_own_s{s}.npz"
        if fc.exists() and fo.exists():
            preds.append(np.abs(np.load(fc)["prediction"] - np.load(fo)["prediction"]).sum(1).mean() / 2)
    gap = float(np.mean(preds)) if preds else float("nan")
    trained = [e for e in epochs if e]
    held = (max(sens) < 1e-5 if sens else False) and gap < 1e-4
    note = "" if trained else "  (all seeds selected the initialisation: the sensitivity check is uninformative here)"
    print(f"{'P4  structural control':<40} degenerate_context vs degenerate_own")
    print(f"{'':<40} third-party sensitivity max={max(sens) if sens else float('nan'):.2e}   "
          f"mean TV gap={gap:.2e}   -> {'held' if held else 'FALSIFIED (implementation error)'}{note}\n")
    rows.append(dict(prediction="P4", sensitivity=max(sens) if sens else None,
                     mean_tv_gap=gap, best_epochs=epochs,
                     verdict="held" if held else "FALSIFIED"))

    failed = [r for r in rows if "FALSIFIED" in r["verdict"]]
    print(f"{len(rows) - len(failed)} of {len(rows)} predictions held.")
    if failed:
        print("Falsified: " + ", ".join(r["prediction"] for r in failed))
        print("Per the protocol, the affected conclusion is withdrawn or qualified in the manuscript.")
    (out / "confirmatory_report.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
