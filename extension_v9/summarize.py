"""Stage 9 summary: seed-aware intervals, capacity and tuning, synthetic control with ten seeds."""
import json, glob, sys
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
sys.path.insert(0, str(PROJ / "extension_v4"))
from summarize import interval, DEGENERATE

MARGIN, REPS = 0.05, 2000
PANELS = dict(orange=("extension_v4", 8), tuna=("extension_v4", 8), aviation=("extension_v4", 3),
              aviation2026=("extension_v4", 3), vendors=("extension_v5", 3), orange_lag=("extension_v6", 8),
              orange_mix=("extension_v6", 8), tuna_lag=("extension_v6", 8), tuna_mix=("extension_v6", 8))
LAGGED = ("orange", "tuna", "aviation", "aviation2026", "vendors")
CONFIGS = ("w32_lr2", "w32_lr4", "w128_lr2", "w128_lr4")


def degenerate(model):
    return tuple(model.split("_")[1:]) in DEGENERATE


def seed_interval(D, g, t, block, resample_seeds=True, reps=REPS, seed=183):
    """Crossed market and time-block bootstrap of stage 4, with the seeds of each fold resampled.

    D, g, t: per fold, an array of paired differences (seeds x observations) and the
    market and period of each observation. The market and block draws use the stage 4
    random stream; seed draws use a separate one, so with resample_seeds=False the
    result equals extension_v4.summarize.interval on the seed-averaged differences.
    """
    gall, tall = np.concatenate(g), np.concatenate(t)
    groups = np.unique(gall)
    calendar = np.arange(tall.min(), tall.max() + 1)
    sums, counts = [], np.zeros((len(groups), len(calendar)))
    for d, gf, tf in zip(D, g, t):
        gi, ti = np.searchsorted(groups, gf), tf - calendar[0]
        s = np.zeros((len(d), len(groups), len(calendar)))
        for k in range(len(d)):
            np.add.at(s[k], (gi, ti), d[k])
        np.add.at(counts, (gi, ti), 1)
        sums.append(s)
    rng, srng = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    draw = []
    for _ in range(reps):
        gw = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups)).astype(np.float64)
        starts = rng.integers(len(calendar), size=int(np.ceil(len(calendar) / block)))
        inds = ((starts[:, None] + np.arange(block)) % len(calendar)).ravel()[:len(calendar)]
        tw = np.bincount(inds, minlength=len(calendar)).astype(np.float64)
        with np.errstate(all="ignore"):
            den = gw @ counts @ tw
            num = 0.0
            for s in sums:
                n = len(s)
                w = (np.bincount(srng.integers(n, size=n), minlength=n) if resample_seeds else np.ones(n)) / n
                num += w @ (s @ tw @ gw)
        if den > 0:
            draw.append(num / den)
    return float(np.quantile(draw, .025)), float(np.quantile(draw, .975))


def load(folder, tag):
    """tag -> {fold or '': {seed: (meta, npz)}}"""
    out = {}
    for f in sorted(glob.glob(str(ROOT / folder / f"{tag}_s*.json"))):
        meta = json.loads(Path(f).read_text())
        out[meta["seed"]] = (meta, np.load(f[:-5] + ".npz"))
    return out


class Panel:
    def __init__(self, key, seeds=None):
        self.key, self.block = key, PANELS[key][1]
        self.folds = []
        for fold in range(3):
            runs = load("results", f"{key}_f{fold}")
            if runs:
                if seeds is not None:
                    runs = {s: runs[s] for s in seeds}
                self.folds.append(runs)
        self.seeds = sorted(self.folds[0])
        assert all(sorted(f) == self.seeds for f in self.folds), f"{key}: incomplete seeds"
        self.rec = defaultdict(list)                       # (model, config) -> fit records
        for runs in self.folds:
            for s in self.seeds:
                for r in runs[s][0]["records"]:
                    self.rec[(r["model"], r["config"])].append(r)
        self.configs = [c for c in CONFIGS if any(k[1] == c for k in self.rec)]
        self.models = sorted({k[0] for k in self.rec})
        self.g = [runs[self.seeds[0]][1]["groups"] for runs in self.folds]
        self.t = [runs[self.seeds[0]][1]["times"] for runs in self.folds]

    def loss(self, model, config, metric="tv"):
        return [np.stack([runs[s][1][f"{model}|{config}|{metric}"] for s in self.seeds]) for runs in self.folds]

    def fit_mean(self, model, config, what="tv"):
        rows = self.rec[(model, config)]
        return float(np.mean([r["validation_tv"] if what == "val" else r["metrics"][what] for r in rows]))

    def contrast(self, a, b, base=None, metric="tv"):
        """a and b are (model, config). Relative paired difference with both intervals."""
        la, lb = self.loss(*a, metric), self.loss(*b, metric)
        D = [x - y for x, y in zip(la, lb)]
        pooled = np.concatenate([d.mean(0) for d in D])
        mean = float(pooled.mean())
        if base is None:
            base = float(np.concatenate([y.mean(0) for y in lb]).mean())
        mt = seed_interval(D, self.g, self.t, self.block, resample_seeds=False)
        sa = seed_interval(D, self.g, self.t, self.block, resample_seeds=True)
        per_seed = np.concatenate(D, 1).mean(1)             # pooled contrast of each seed label
        return dict(rel=mean / base, mt_lo=mt[0] / base, mt_hi=mt[1] / base, sa_lo=sa[0] / base, sa_hi=sa[1] / base,
                    seed_sd=float(per_seed.std(ddof=1)) / base, mean=mean, base=base, _pooled=pooled, _mt=mt)

    def analyse(self, config):
        non_iia = [m for m in self.models if m.startswith("ctx_") and not degenerate(m)]
        iia = [m for m in self.models if m.startswith("own_")]
        rows = []
        for m in non_iia:
            c = "own_none_" + "_".join(m.split("_")[2:])
            r = self.contrast((m, config), (c, config), base=self.fit_mean(c, config))
            r["model"] = m
            rows.append(r)
        pick = lambda pool: min(sorted(pool), key=lambda m: self.fit_mean(m, config, "val"))
        bc, bo = pick(non_iia), pick(iia)
        cross = self.contrast((bc, config), (bo, config))
        cross_js = self.contrast((bc, config), (bo, config), metric="js")
        count = lambda lo, hi: dict(
            within=sum(1 for r in rows if -MARGIN < r[lo] and r[hi] < MARGIN),
            favour_ctx=sum(1 for r in rows if r[hi] < 0), favour_iia=sum(1 for r in rows if r[lo] > 0))
        clean = lambda r: {k: v for k, v in r.items() if not k.startswith("_")}
        fits = [r for k, v in self.rec.items() if k[1] == config for r in v]
        return dict(config=config, seeds=len(self.seeds), n_fits=len(fits),
                    failed=sum(1 for r in fits if r["failed"]),
                    collapsed=sum(1 for r in fits if not r["failed"] and r["best_epoch"] == 0),
                    lr_at_grid_edge=float(np.mean([r["chosen_lr"] in (3e-4, 1e-2) for r in fits if not r["failed"]])),
                    lr_lowest=float(np.mean([r["chosen_lr"] == 3e-4 for r in fits if not r["failed"]])),
                    lr_highest=float(np.mean([r["chosen_lr"] == 1e-2 for r in fits if not r["failed"]])),
                    market_time=count("mt_lo", "mt_hi"), seed_aware=count("sa_lo", "sa_hi"),
                    matched=[clean(r) for r in rows], best_non_iia=bc, best_iia=bo,
                    tv_non_iia=self.fit_mean(bc, config), tv_iia=self.fit_mean(bo, config),
                    cross=clean(cross), cross_js=clean(cross_js)), rows


def reproduction(key):
    """Largest deviation of seeds 0-2, base configuration, cells without attention, from the stored stage."""
    folder = PROJ / PANELS[key][0] / "results"
    worst, n = 0.0, 0
    p = Panel(key, seeds=(0, 1, 2))
    for fi, runs in enumerate(p.folds):
        for s in (0, 1, 2):
            for r in runs[s][0]["records"]:
                if r["config"] != "w32_lr2" or (r["context"] and r["pooling"] == "attention"):
                    continue
                f = folder / f"{key}_f{fi}_{r['model']}_s{s}.json"
                old = json.loads(f.read_text())
                worst, n = max(worst, abs(old["metrics"]["tv"] - r["metrics"]["tv"])), n + 1
    return dict(max_abs_tv=worst, n=n)


def real():
    out = {}
    for key in PANELS:
        if not glob.glob(str(ROOT / f"results/{key}_f0_s*.json")):
            continue
        p = Panel(key)
        res = dict(block=p.block, reproduction=reproduction(key), configs={})
        for config in p.configs:
            res["configs"][config], rows = p.analyse(config)
            if config == "w32_lr2":                       # the routine reproduces the stage 4 interval
                r = rows[0]
                ref = interval(np.concatenate(p.g), np.concatenate(p.t), r["_pooled"], block=p.block)
                assert np.allclose(ref, r["_mt"], atol=1e-12), (key, ref, r["_mt"])
        res["three_seeds"] = Panel(key, seeds=(0, 1, 2)).analyse("w32_lr2")[0]
        if len(p.configs) > 1:                             # does capacity or tuning lower the loss at all?
            res["capacity"] = {}
            for fam in ("iia", "non_iia"):
                a = res["configs"]["w128_lr4"][f"best_{fam}"], "w128_lr4"
                b = res["configs"]["w32_lr2"][f"best_{fam}"], "w32_lr2"
                c = p.contrast(a, b)
                res["capacity"][fam] = {k: v for k, v in c.items() if not k.startswith("_")}
        out[key] = res
        for config, c in res["configs"].items():
            x = c["cross"]
            print(f"{key:<13}{config:<9} S={c['seeds']} within mt {c['market_time']['within']:>2}/13 sa {c['seed_aware']['within']:>2}/13 "
                  f"ctx/iia mt {c['market_time']['favour_ctx']}/{c['market_time']['favour_iia']} sa {c['seed_aware']['favour_ctx']}/{c['seed_aware']['favour_iia']} "
                  f"cross {100*x['rel']:+.2f}% mt[{100*x['mt_lo']:+.2f},{100*x['mt_hi']:+.2f}] sa[{100*x['sa_lo']:+.2f},{100*x['sa_hi']:+.2f}] "
                  f"sd {100*x['seed_sd']:.2f} TV iia {c['tv_iia']:.5f} non {c['tv_non_iia']:.5f} fail {c['failed']} coll {c['collapsed']} edge {c['lr_at_grid_edge']:.2f}")
        t = res["three_seeds"]
        print(f"{'':<13}3 seeds   within mt {t['market_time']['within']}/13 cross {100*t['cross']['rel']:+.2f}% "
              f"[{100*t['cross']['mt_lo']:+.2f},{100*t['cross']['mt_hi']:+.2f}]  repro {res['reproduction']['max_abs_tv']:.1e} (n={res['reproduction']['n']})")
        if "capacity" in res:
            print(f"{'':<13}w128_lr4 - w32_lr2: " + "  ".join(
                f"{fam} {100*c['rel']:+.2f}% sa[{100*c['sa_lo']:+.2f},{100*c['sa_hi']:+.2f}]" for fam, c in res["capacity"].items()))
    tot = {k: sum(out[p]["configs"]["w32_lr2"][k]["within"] for p in LAGGED if p in out) for k in ("market_time", "seed_aware")}
    tot["three_seeds"] = sum(out[p]["three_seeds"]["market_time"]["within"] for p in LAGGED if p in out)
    print("lagged panels, contrasts within the margin:", tot)
    return out, tot


def synthetic():
    out = []
    tags = sorted({Path(f).name.rsplit("_s", 1)[0] for f in glob.glob(str(ROOT / "synthetic/*.json"))})
    for tag in tags:
        runs = load("synthetic", tag)
        if len(runs) < 10:
            continue
        seeds = sorted(runs)
        meta = runs[0][0]
        rec = defaultdict(list)
        for s in seeds:
            for r in runs[s][0]["records"]:
                rec[r["model"]].append(r)
        val = {m: float(np.mean([r["validation_tv"] for r in v])) for m, v in rec.items()}
        non_iia = [m for m in rec if m.startswith("ctx_") and not degenerate(m)]
        iia = [m for m in rec if m.startswith("own_")]
        bc, bo = min(sorted(non_iia), key=val.get), min(sorted(iia), key=val.get)
        res = dict(tag=tag, dgp=meta["dgp"], gamma=meta["gamma"], kappa=meta["kappa"], n_train=meta["n_train"],
                   best_non_iia=bc, best_iia=bo)
        for label, use in (("ten", seeds), ("three", seeds[:3])):
            D = np.stack([runs[s][1][f"{bc}|w32_lr2|tv"] - runs[s][1][f"{bo}|w32_lr2|tv"] for s in use])
            base = float(np.mean([runs[s][1][f"{bo}|w32_lr2|tv"].mean() for s in use]))
            n = D.shape[1]
            g, t = [np.arange(n)], [np.zeros(n, int)]
            mt = seed_interval([D], g, t, 1, resample_seeds=False)
            sa = seed_interval([D], g, t, 1, resample_seeds=True)
            res[label] = dict(rel=float(D.mean()) / base, mt_lo=mt[0] / base, mt_hi=mt[1] / base,
                              sa_lo=sa[0] / base, sa_hi=sa[1] / base, seed_sd=float(D.mean(1).std(ddof=1)) / base)
        out.append(res)
        x = res["ten"]; y = res["three"]
        print(f"{tag:<28} 10 seeds {100*x['rel']:+.2f}% mt[{100*x['mt_lo']:+.2f},{100*x['mt_hi']:+.2f}] sa[{100*x['sa_lo']:+.2f},{100*x['sa_hi']:+.2f}] "
              f"sd {100*x['seed_sd']:.2f} | 3 seeds {100*y['rel']:+.2f}% mt[{100*y['mt_lo']:+.2f},{100*y['mt_hi']:+.2f}]  {bc} vs {bo}")
    null = [r for r in out if r["gamma"] == 0]
    excl = lambda r, lab, lo, hi: not (r[lab][lo] <= 0 <= r[lab][hi])
    counts = dict(n_null=len(null),
                  three_market=sum(excl(r, "three", "mt_lo", "mt_hi") for r in null),
                  ten_market=sum(excl(r, "ten", "mt_lo", "mt_hi") for r in null),
                  ten_seed_aware=sum(excl(r, "ten", "sa_lo", "sa_hi") for r in null),
                  max_abs_rel_ten=max((abs(r["ten"]["rel"]) for r in null), default=float("nan")))
    print("gamma = 0, intervals excluding zero:", counts)
    return out, counts


if __name__ == "__main__":
    panels, totals = real()
    syn, null = synthetic()
    (ROOT / "summary.json").write_text(json.dumps(dict(panels=panels, lagged_within=totals, synthetic=syn,
                                                       synthetic_null=null), indent=1))
