"""Stage 13 summary: retuned DeepHalo and Dirichlet boosting against the stage 10 reference cells."""
import json, sys, importlib.util
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
sys.path.insert(0, str(PROJ))
from share_models import losses
spec = importlib.util.spec_from_file_location("v9summarize", PROJ / "extension_v9/summarize.py")
v9 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v9)      # stage 9 analysis, unmodified

PANELS = ("orange", "tuna", "aviation", "aviation2026", "vendors", "orange_mix", "tuna_mix")
STAGE3 = ("orange", "tuna", "aviation", "aviation2026")
CONFIGS = ("w32_lr2", "w32_lr8", "w128_lr8")
WIDE = ("w32_lr8", "w128_lr8")
VARIANTS = ("deephalo_l1", "deephalo_l2", "deephalo_l1_offset", "deephalo_l2_offset")
RATES = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
SEEDS = range(10)
S10 = json.loads((PROJ / "extension_v10/summary.json").read_text())


class Panel:
    def __init__(self, key):
        self.key, self.block = key, v9.PANELS[key][1]
        self.new, self.ref, self.meta = [], [], []
        for fold in range(1 if key == "aviation2026" else 3):
            a = {s: np.load(ROOT / f"results/{key}_f{fold}_s{s}.npz") for s in SEEDS}
            b = {s: np.load(PROJ / f"extension_v10/results/{key}_f{fold}_s{s}.npz") for s in SEEDS}
            for s in SEEDS:
                for k in ("groups", "times"):
                    np.testing.assert_array_equal(a[s][k], b[s][k])
            self.new.append(a); self.ref.append(b)
            self.meta.append({s: json.loads((ROOT / f"results/{key}_f{fold}_s{s}.json").read_text()) for s in SEEDS})
        self.g = [f[0]["groups"] for f in self.new]
        self.t = [f[0]["times"] for f in self.new]
        self.rec = {}
        for f in self.meta:
            for s in SEEDS:
                for r in f[s]["records"]:
                    self.rec.setdefault((r["model"], r["config"]), []).append(r)

    def halo(self, variant, config, metric="tv"):
        return [np.stack([f[s][f"{variant}|{config}|{metric}"] for s in SEEDS]) for f in self.new]

    def cell(self, model, config, metric="tv"):
        return [np.stack([f[s][f"{model}|{config}|{metric}"] for s in SEEDS]) for f in self.ref]

    def persistence(self, metric="tv"):
        return [f[0][f"persistence_{metric}"][None, :] for f in self.new]

    def contrast(self, la, lb):
        D = [x - y for x, y in zip(la, lb)]
        mean = float(np.concatenate([d.mean(0) for d in D]).mean())
        base = float(np.concatenate([np.broadcast_to(y, d.shape).mean(0) for y, d in zip(lb, D)]).mean())
        lo, hi = v9.seed_interval(D, self.g, self.t, self.block, resample_seeds=True)
        return dict(rel=mean / base, sa_lo=lo / base, sa_hi=hi / base, mean=mean, base=base)

    def mean(self, la):
        return float(np.concatenate([x.mean(0) for x in la]).mean())

    def validation(self, variant, config):
        rows = self.rec[(variant, config)]
        assert not any(r["failed"] for r in rows), (self.key, variant, config)
        return float(np.mean([r["validation_tv"] for r in rows]))


def deephalo(key):
    p = Panel(key)
    out = dict(block=p.block, configs={})
    for config in CONFIGS:
        ref = S10[key]["configs"][config]
        cells = dict(non_iia=p.cell(ref["best_non_iia"], config), iia=p.cell(ref["best_iia"], config),
                     persistence=p.persistence())
        selected = min(VARIANTS, key=lambda v: p.validation(v, config))
        res = dict(reference=dict(non_iia=ref["best_non_iia"], iia=ref["best_iia"],
                                  tv_non_iia=p.mean(cells["non_iia"]), tv_iia=p.mean(cells["iia"]),
                                  tv_persistence=p.mean(cells["persistence"])),
                   selected=selected, variants={})
        for v in VARIANTS:
            la = p.halo(v, config)
            fits = p.rec[(v, config)]
            n = Counter(r["chosen_lr"] for r in fits)
            res["variants"][v] = dict(
                tv=p.mean(la), js=p.mean(p.halo(v, config, "js")), validation_tv=p.validation(v, config),
                **{f"vs_{k}": p.contrast(la, c) for k, c in cells.items()},
                lr_share={f"{lr:g}": n.get(lr, 0) / len(fits) for lr in RATES},
                lr_edge=(n.get(RATES[0], 0) + n.get(RATES[-1], 0)) / len(fits),
                collapsed=sum(1 for r in fits if r["best_epoch"] == 0),
                failed_rate_fits=sum(1 for r in fits for t in r["tuning"] if t["failed"]) // len(CONFIGS))
        js = dict(non_iia=p.cell(ref["best_non_iia"], config, "js"), iia=p.cell(ref["best_iia"], config, "js"),
                  persistence=p.persistence("js"))
        res["selected_js"] = {f"vs_{k}": p.contrast(p.halo(selected, config, "js"), c) for k, c in js.items()}
        res["offset"] = {f"l{L}": p.contrast(p.halo(f"deephalo_l{L}_offset", config), p.halo(f"deephalo_l{L}", config))
                         for L in (1, 2)}
        out["configs"][config] = res
    if key in STAGE3:                                   # seeds 0-2, base configuration, against stage 3
        worst = 0.0
        for fold, f in enumerate(p.meta):
            for s in (0, 1, 2):
                for r in f[s]["records"]:
                    if r["config"] == "w32_lr2" and not r["model"].endswith("offset"):
                        old = json.loads((PROJ / f"extension_v3/results/{key}_f{fold}_{r['model']}_s{s}.json").read_text())
                        worst = max(worst, abs(old["metrics"]["tv"] - r["metrics"]["tv"]))
        out["reproduction_max_abs_tv"] = worst
    return out, p


def dirichlet(key, p):
    new, old, chosen = [], [], []
    for fold in range(len(p.new)):
        index = np.load(PROJ / f"specialized_baseline/data/{key}_f{fold}/index.npz")
        np.testing.assert_array_equal(index["groups"], p.g[fold]); np.testing.assert_array_equal(index["times"], p.t[fold])
        pred = np.loadtxt(ROOT / f"dirichlet/{key}_f{fold}_prediction.csv", delimiter=",", skiprows=1)
        new.append(losses(index["target"], pred))
        old.append(np.load(PROJ / f"specialized_baseline/results/{key}_f{fold}.npz"))
        chosen.append(json.loads((ROOT / f"dirichlet/{key}_f{fold}.json").read_text()))
    tv = [m["tv"][None, :] for m in new]
    out = dict(tv=p.mean(tv), js=p.mean([m["js"][None, :] for m in new]), tv_stage_september=p.mean([o["tv"][None, :] for o in old]),
               vs_september=p.contrast(tv, [o["tv"][None, :] for o in old]),
               chosen=[dict(fold=i, **c["chosen"], validation_tv=c["validation_tv"]) for i, c in enumerate(chosen)],
               failed=[dict(fold=i, nu=t["nu"], mstop=t["mstop"]) for i, c in enumerate(chosen) for t in c["tuning"]
                       if t["validation_tv"] is None],
               vs_persistence=p.contrast(tv, p.persistence()), configs={})
    for config in WIDE:
        ref = S10[key]["configs"][config]
        out["configs"][config] = {f"vs_{fam}": p.contrast(tv, p.cell(ref[f"best_{fam}"], config)) for fam in ("non_iia", "iia")}
    return out


def fmt(c):
    return f"{100*c['rel']:+.1f}% [{100*c['sa_lo']:+.1f},{100*c['sa_hi']:+.1f}]"


def main():
    out = dict(deephalo={}, dirichlet={})
    for key in PANELS:
        res, p = deephalo(key)
        out["deephalo"][key] = res
        for config in CONFIGS:
            c = res["configs"][config]
            r = c["reference"]
            print(f"{key:<13}{config:<9} ref non {r['tv_non_iia']:.5f} iia {r['tv_iia']:.5f} pers {r['tv_persistence']:.5f} selected {c['selected']}")
            for v, x in c["variants"].items():
                print(f"{'':<6}{v:<19} TV {x['tv']:.5f} val {x['validation_tv']:.5f} vs non {fmt(x['vs_non_iia'])} vs iia {fmt(x['vs_iia'])} "
                      f"vs pers {fmt(x['vs_persistence'])} edge {x['lr_edge']:.2f} fail {x['failed_rate_fits']} coll {x['collapsed']}")
            print(f"{'':<6}offset - none: l1 {fmt(c['offset']['l1'])} l2 {fmt(c['offset']['l2'])}")
        if "reproduction_max_abs_tv" in res:
            print(f"{'':<6}reproduction of stage 3: {res['reproduction_max_abs_tv']:.1e}")
        if key in STAGE3:
            d = dirichlet(key, p)
            out["dirichlet"][key] = d
            print(f"{key:<13}dirichlet TV {d['tv']:.5f} (September {d['tv_stage_september']:.5f}, {fmt(d['vs_september'])}) vs pers {fmt(d['vs_persistence'])} "
                  + " ".join(f"{cfg} non {fmt(c['vs_non_iia'])} iia {fmt(c['vs_iia'])}" for cfg, c in d["configs"].items())
                  + f" chosen {[(c['nu'], c['mstop']) for c in d['chosen']]} failed {len(d['failed'])}")
    (ROOT / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
