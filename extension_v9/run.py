"""Stage 9: ten seeds on every panel, capacity and tuning on the retail panels,
and the stage 8 synthetic control with ten seeds."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys, json, time, hashlib, argparse, platform, itertools
import importlib.util
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
V4, V7, V8 = PROJ / "extension_v4", PROJ / "extension_v7", PROJ / "extension_v8"
for q in (V7, PROJ, V4):
    sys.path.insert(0, str(q))
from share_models import losses
from fit import Fit                                   # sealed stage 4 code, unmodified
from models import POOLINGS, READOUTS, NORMALISATIONS

SEEDS = range(10)
PATHS = dict(orange=PROJ / "benchmark/data/orange.npz", tuna=PROJ / "benchmark/data/tuna.npz",
             aviation=PROJ / "benchmark/data/aviation.npz",
             aviation2026=PROJ / "extension_v2/data/aviation2026.npz",
             vendors=PROJ / "extension_v5/data/vendors.npz",
             **{k: PROJ / f"extension_v6/data/{k}.npz" for k in ("orange_lag", "orange_mix", "tuna_lag", "tuna_mix")})
RETAIL = ("orange", "tuna", "orange_lag", "orange_mix", "tuna_lag", "tuna_mix")
FOLDS = dict(aviation2026=1)
REAL = [(p, f, s) for p in PATHS for f in range(FOLDS.get(p, 3)) for s in SEEDS]
BASE_LR, WIDE_LR = (1e-3, 3e-3), (3e-4, 1e-3, 3e-3, 1e-2)
CONFIGS = dict(w32_lr2=(32, BASE_LR), w32_lr4=(32, WIDE_LR), w128_lr2=(128, BASE_LR), w128_lr4=(128, WIDE_LR))
SYNTHETIC_GAMMAS = (0.0, 0.25)


def sealed_sources():
    seal = dict(line.split()[::-1] for line in (V4 / "protocol.sha256").read_text().splitlines())
    out = {}
    for name in ("models.py", "fit.py", "sensitivity.py"):
        out[name] = hashlib.sha256((V4 / name).read_bytes()).hexdigest()
        assert out[name] == seal[name], f"{name} differs from the stage 4 seal"
    seal8 = dict(line.split()[::-1] for line in (V8 / "protocol.sha256").read_text().splitlines())
    out["v8/run.py"] = hashlib.sha256((V8 / "run.py").read_bytes()).hexdigest()
    assert out["v8/run.py"] == seal8["run.py"], "stage 8 run.py differs from its seal"
    for p in (ROOT / "run.py", ROOT / "PROTOCOL.md"):
        out[f"v9/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def architectures():
    for pooling, readout, normalisation in itertools.product(POOLINGS, READOUTS, NORMALISATIONS):
        yield dict(pooling=pooling, readout=readout, normalisation=normalisation, context=True)
    for readout, normalisation in itertools.product(READOUTS, NORMALISATIONS):
        yield dict(pooling="mean", readout=readout, normalisation=normalisation, context=False)


def name(spec):
    tag = "ctx" if spec["context"] else "own"
    return f"{tag}_{spec['pooling'] if spec['context'] else 'none'}_{spec['readout']}_{spec['normalisation']}"


def fit_grid(spec, seed, configs, Xtr, ytr, Xva, yva, Xte, epochs):
    """Fit every (width, learning rate) once; return the selection of each configuration."""
    fits = {}
    for width, lr in sorted({(w, lr) for w, lrs in configs.values() for lr in lrs}):
        start = time.perf_counter()
        try:
            f = Fit(**spec, lr=lr, seed=seed, width=width, **epochs).fit(Xtr, ytr, Xva, yva)
            value = float(losses(yva, f.predict(Xva))["tv"].mean())
            fits[(width, lr)] = dict(validation_tv=value, best_epoch=f.best_epoch, prediction=f.predict(Xte),
                                     seconds=time.perf_counter() - start, failed=False)
        except FloatingPointError:
            fits[(width, lr)] = dict(validation_tv=float("inf"), best_epoch=None, prediction=None,
                                     seconds=time.perf_counter() - start, failed=True)
    chosen = {}
    for cfg, (width, lrs) in configs.items():
        best, pick = float("inf"), None
        for lr in lrs:                                # ascending: ties go to the smaller rate
            if fits[(width, lr)]["validation_tv"] < best:
                best, pick = fits[(width, lr)]["validation_tv"], lr
        chosen[cfg] = (width, pick)
    return fits, chosen


def evaluate(tag, seed, configs, Xtr, ytr, Xva, yva, Xte, yte, out, extra, arrays, epochs, renormalise=False):
    stem = out / f"{tag}_s{seed}"
    if stem.with_suffix(".json").exists():
        return
    sources, records, store = sealed_sources(), [], dict(arrays)
    for spec in architectures():
        fits, chosen = fit_grid(spec, seed, configs, Xtr, ytr, Xva, yva, Xte, epochs)
        tuning = [dict(width=w, lr=lr, **{k: v for k, v in f.items() if k != "prediction"})
                  for (w, lr), f in sorted(fits.items())]
        for cfg, (width, lr) in chosen.items():
            if lr is None:
                records.append(dict(model=name(spec), config=cfg, failed=True, **spec, tuning=tuning))
                continue
            f = fits[(width, lr)]
            pred = f["prediction"]
            assert np.isfinite(pred).all() and (pred >= 0).all()
            if renormalise:                           # as in stage 8
                pred = pred / pred.sum(1, keepdims=True)
            np.testing.assert_allclose(pred.sum(1), 1, atol=2e-6)
            m = losses(yte, pred)
            rec = dict(model=name(spec), config=cfg, failed=False, **spec, width=width, chosen_lr=lr,
                       best_epoch=f["best_epoch"], validation_tv=f["validation_tv"],
                       metrics={k: float(m[k].mean()) for k in ("tv", "js", "mae")}, tuning=tuning)
            if "truth" in extra:
                rec["tv_to_truth"] = float(losses(extra["truth"], pred)["tv"].mean())
            records.append(rec)
            store[f"{name(spec)}|{cfg}|tv"], store[f"{name(spec)}|{cfg}|js"] = m["tv"], m["js"]
        print(f"{stem.name} {name(spec)} " + " ".join(
            f"{c}={r['metrics']['tv']:.5f}" for r in records[-len(chosen):] for c in [r["config"]] if not r["failed"]),
            flush=True)
    np.savez_compressed(stem.with_suffix(".npz"), **store)
    meta = dict(tag=tag, seed=seed, **{k: v for k, v in extra.items() if k != "truth"}, source_hashes=sources,
                slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                hardware=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__),
                records=records)
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=1))


def real(task, out, epochs):
    panel, fold, seed = REAL[task]
    path = PATHS[panel]
    meta = json.loads(path.with_suffix(".json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"], "dataset hash mismatch"
    d = dict(np.load(path))
    cfg, t = meta["folds"][fold], d["times"]
    tr = t <= cfg["train_end"]
    va = (t > cfg["train_end"]) & (t <= cfg["val_end"])
    te = (t > cfg["val_end"]) & (t <= cfg["test_end"])
    assert tr.any() and va.any() and te.any()
    X, y = d["X"].astype(float), d["y"].astype(float)
    configs = CONFIGS if panel in RETAIL else dict(w32_lr2=CONFIGS["w32_lr2"])
    evaluate(f"{panel}_f{fold}", seed, configs, X[tr], y[tr], X[va], y[va], X[te], y[te], out,
             dict(panel=panel, fold=fold, split=cfg, n_train=int(tr.sum()), n_val=int(va.sum()),
                  n_test=int(te.sum()), dataset_sha256=meta["sha256"]),
             dict(groups=d["groups"][te], times=t[te]), epochs)


def synthetic(task, out, epochs):
    spec = importlib.util.spec_from_file_location("v8run", V8 / "run.py")
    v8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v8)   # sealed stage 8 generator
    ids = [i for i, c in enumerate(v8.TASKS) if c[1] in SYNTHETIC_GAMMAS]
    v8task = ids[task]
    dgp, gamma, kappa, n = v8.TASKS[v8task]
    rng = np.random.default_rng(1000 + v8task)        # the stage 8 stream: identical data
    Xtr, ytr, _, _ = v8.simulate(n, dgp, gamma, kappa, rng)
    Xva, yva, _, _ = v8.simulate(n // 4, dgp, gamma, kappa, rng)
    Xte, yte, qte, _ = v8.simulate(v8.N_TEST, dgp, gamma, kappa, rng)
    tag = f"{dgp}_g{int(round(100 * gamma)):03d}_k{int(kappa)}_n{n}"
    for seed in SEEDS:
        evaluate(tag, seed, dict(w32_lr2=CONFIGS["w32_lr2"]), Xtr, ytr, Xva, yva, Xte, yte, out,
                 dict(dgp=dgp, gamma=gamma, kappa=kappa, n_train=n, v8_task=v8task,
                      oracle_tv=float(losses(yte, qte)["tv"].mean()), truth=qte), {}, epochs, renormalise=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("real", "synthetic"), required=True)
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--smoke", action="store_true", help="two epochs, output in smoke/, never analysed")
    a = ap.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available() and not a.smoke:
        raise RuntimeError("Use a Slurm allocated GPU")
    epochs = dict(max_epochs=2) if a.smoke else {}
    folder = ROOT / ("smoke" if a.smoke else "results" if a.mode == "real" else "synthetic")
    folder.mkdir(exist_ok=True)
    (real if a.mode == "real" else synthetic)(a.task, folder, epochs)
