"""Stage 12 evaluation: score the hashed forecasts against months retrieved after they were made.

usage: evaluate.py --raw DIR --through YYYY-MM
  DIR      a fresh download of the StatCounter files (extension_v5/download.py format)
  YYYY-MM  last complete calendar month to score
"""
import sys, json, glob, hashlib, argparse, importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
sys.path.insert(0, str(PROJ))
from share_models import losses


def module(path, alias):
    spec = importlib.util.spec_from_file_location(alias, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


v9s = module(PROJ / "extension_v9/summarize.py", "v9summarize")      # seed_interval, degenerate
prep = module(PROJ / "extension_v5/prepare.py", "v5prepare")          # read_country, month_index
_seal5 = dict(line.split()[::-1] for line in (PROJ / "extension_v5/protocol.sha256").read_text().splitlines())
assert hashlib.sha256((PROJ / "extension_v5/prepare.py").read_bytes()).hexdigest() == _seal5["prepare.py"], "stage 5 prepare.py differs from its seal"
CONFIGS = ("w32_lr2", "w32_lr8", "w128_lr8")
PRIMARY = "w128_lr8"
BLOCK = 3


def check_seal():
    for line in (ROOT / "forecasts.sha256").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((ROOT / "forecasts" / name).read_bytes()).hexdigest() == digest, f"{name} differs from its hash"


def targets(raw, vendors, markets, months):
    """Compositions over the frozen vendor universe, as in extension_v5/prepare.py."""
    out = {}
    for code in markets:
        header, series = prep.read_country(Path(raw) / f"{code}.csv")
        for t in months:
            if t not in series:
                continue
            by_name = dict(zip(header, series[t]))
            head = [max(0.0, float(by_name.get(n, 0.0))) for n in vendors[:-1]]
            share = np.array(head + [max(0.0, float(series[t].sum()) - sum(head))])
            if share.sum() > 0:
                out[(code, t)] = share / share.sum()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw"); ap.add_argument("--through")
    ap.add_argument("--dry-run", action="store_true", help="synthetic targets, to exercise the code only")
    ap.add_argument("--folder", default="forecasts")
    a = ap.parse_args()
    meta = json.loads((PROJ / "extension_v5/data/vendors.json").read_text())
    runs = {}
    for f in sorted(glob.glob(str(ROOT / a.folder / "vendors_future_s*.json"))):
        m = json.loads(Path(f).read_text())
        runs[m["seed"]] = (m, np.load(f[:-5] + ".npz"))
    seeds = sorted(runs)
    z0 = runs[seeds[0]][1]
    G, T = z0["groups"], z0["times"]
    if a.dry_run:
        rng = np.random.default_rng(0)
        months = sorted(set(T.tolist()))[:3]
        y = {(g, t): (lambda v: v / v.sum())(np.abs(p + rng.normal(0, .03, len(p))) + 1e-9)
             for g, t, p in zip(G, T, z0["persistence"]) if t in months}
    else:
        check_seal()
        year, month = map(int, a.through.split("-"))
        months = [t for t in sorted(set(T.tolist())) if t <= prep.month_index(year, month)]
        y = targets(a.raw, meta["vendors"], meta["markets"], months)
        months = [t for t in months if all((g, t) in y for g in meta["markets"])]     # complete months only
    keep = np.array([t in months for t in T])
    assert keep.any(), "no complete forecast month is available"
    Y = np.array([y[(g, t)] for g, t in zip(G[keep], T[keep])])
    g, t = G[keep], T[keep]
    pers = losses(Y, z0["persistence"][keep])
    val = lambda m, c: float(np.mean([next(r["validation_tv"] for r in runs[s][0]["records"]
                                           if r["model"] == m and r["config"] == c) for s in seeds]))
    models = sorted({r["model"] for r in runs[seeds[0]][0]["records"]})
    non_iia = [m for m in models if m.startswith("ctx_") and not v9s.degenerate(m)]
    iia = [m for m in models if m.startswith("own_")]
    loss = lambda m, c, k: np.stack([losses(Y, runs[s][1][f"{m}|{c}"][keep])[k] for s in seeds])

    def contrast(A, B, k):
        D = A - B
        base = float(B.mean())
        mt = v9s.seed_interval([D], [g], [t], BLOCK, resample_seeds=False)
        sa = v9s.seed_interval([D], [g], [t], BLOCK, resample_seeds=True)
        return dict(rel=float(D.mean()) / base, mt_lo=mt[0] / base, mt_hi=mt[1] / base,
                    sa_lo=sa[0] / base, sa_hi=sa[1] / base, mean_a=float(A.mean()), mean_b=base)

    out = dict(months=months, n=int(keep.sum()), seeds=len(seeds), dry_run=a.dry_run, configs={})
    for c in CONFIGS:
        pick = lambda pool: min(sorted(pool), key=lambda m: val(m, c))
        bc, bo, ball = pick(non_iia), pick(iia), pick(models)
        res = dict(best_non_iia=bc, best_iia=bo, best=ball)
        for k in ("tv", "js"):
            P = np.broadcast_to(pers[k], (len(seeds), keep.sum()))
            res[k] = dict(cross=contrast(loss(bc, c, k), loss(bo, c, k), k),
                          non_iia_vs_persistence=contrast(loss(bc, c, k), P, k),
                          iia_vs_persistence=contrast(loss(bo, c, k), P, k),
                          best_vs_persistence=contrast(loss(ball, c, k), P, k))
        out["configs"][c] = res
        x = res["tv"]
        print(f"{c:<9} {bc} vs {bo}: cross {100*x['cross']['rel']:+.2f}% [{100*x['cross']['sa_lo']:+.2f},{100*x['cross']['sa_hi']:+.2f}]"
              f" | non-IIA vs pers {100*x['non_iia_vs_persistence']['rel']:+.2f}% [{100*x['non_iia_vs_persistence']['sa_lo']:+.2f},{100*x['non_iia_vs_persistence']['sa_hi']:+.2f}]"
              f" | IIA vs pers {100*x['iia_vs_persistence']['rel']:+.2f}% [{100*x['iia_vs_persistence']['sa_lo']:+.2f},{100*x['iia_vs_persistence']['sa_hi']:+.2f}]")
    name = "dry_run.json" if a.dry_run else f"evaluation_through_{a.through}.json"
    (ROOT / name).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
