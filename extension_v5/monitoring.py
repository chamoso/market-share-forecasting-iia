"""Budgeted monitoring on the vendor panel, using the stage 3 policy code unchanged."""
import glob, importlib.util, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "extension_v4"))
sys.path.insert(0, str(ROOT.parent))
from summarize import interval

_spec = importlib.util.spec_from_file_location("decision", ROOT.parent / "extension_v3/decision.py")
decision = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(decision)


def load():
    d = dict(np.load(ROOT / "data/vendors.npz"))
    meta = json.loads((ROOT / "data/vendors.json").read_text())
    return d, meta


def blocks(d, meta):
    """Per-fold test slices with the renormalised lagged composition."""
    for fold, f in enumerate(meta["folds"]):
        mask = (d["times"] > f["val_end"]) & (d["times"] <= f["test_end"])
        past = d["X"].astype(float)[mask][:, 0, :]
        yield fold, mask, past / past.sum(1, keepdims=True), d["y"].astype(float)[mask]


def model_regret(d, meta, model, k):
    out, groups, times = [], [], []
    for fold, mask, past, y in blocks(d, meta):
        files = sorted(glob.glob(str(ROOT / f"results/vendors_f{fold}_{model}_s*.npz")))
        if not files:
            return None
        per = [np.load(f)["prediction"] for f in files]
        out.append(np.mean([decision.evaluate(y, past, p, k)["regret"] for p in per], axis=0))
        groups.append(d["groups"][mask])
        times.append(d["times"][mask])
    return np.concatenate(out), np.concatenate(groups), np.concatenate(times)


def lag_share_regret(d, meta, k):
    out = []
    for _, _, past, y in blocks(d, meta):
        change = np.abs(y - past)
        oracle = np.sort(change, axis=1)[:, -k:].sum(1)
        capture = (decision.weights(past, k) * change).sum(1)
        out.append(np.maximum(oracle - capture, 0))
    return np.concatenate(out)


def main():
    d, meta = load()
    summary = json.loads((ROOT / "summary.json").read_text())
    means = defaultdict(list)
    for r in summary["records"]:
        means[r["model"]].append(r["metrics"]["tv"])
    best = {"context": min((m for m in means if m.startswith("ctx_")), key=lambda m: np.mean(means[m])),
            "own": min((m for m in means if m.startswith("own_")), key=lambda m: np.mean(means[m]))}

    report = []
    print("Budgeted monitoring, vendor panel\n")
    for k in (1, 2):
        lag = lag_share_regret(d, meta, k)
        print(f"  k={k}  largest lagged shares: regret {lag.mean():.5f}")
        for label, model in best.items():
            r, g, t = model_regret(d, meta, model, k)
            diff = r - lag
            lo, hi = interval(g, t, diff, block=3)
            verdict = ("favours the model" if hi < 0 else
                       "favours the simple rule" if lo > 0 else "inconclusive")
            print(f"        best {label:<8} ({model}): regret {r.mean():.5f}  "
                  f"difference {diff.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]  {verdict}")
            report.append(dict(k=k, role=label, model=model, regret=float(r.mean()),
                               lag_share_regret=float(lag.mean()), mean=float(diff.mean()),
                               lo=lo, hi=hi, verdict=verdict))
        print()
    summary["monitoring"] = report
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"appended to {ROOT/'summary.json'}")


if __name__ == "__main__":
    main()
