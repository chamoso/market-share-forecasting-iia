"""Stage 7: strict-origin folds for the multi-step panels, and float64 diagnostics.

mode strict  aviation, aviation2026 and vendors refitted with folds in which the
             validation block ends at the first forecast origin of the test block.
mode diag    the retail panels of stage 6 refitted with the stage 6 folds, to
             evaluate the diagnostics of diag.py on the fitted models.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys, json, time, hashlib, argparse, platform, itertools
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
V4 = PROJ / "extension_v4"
sys.path.insert(0, str(V4)); sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(ROOT))
from share_models import losses
from fit import Fit                                   # sealed stage 4 code, unmodified
from models import POOLINGS, READOUTS, NORMALISATIONS
from diag import diagnostics

PANELS = dict(aviation=PROJ / "benchmark/data/aviation.npz",
              aviation2026=PROJ / "extension_v2/data/aviation2026.npz",
              vendors=PROJ / "extension_v5/data/vendors.npz")
VAL_LENGTH = dict(aviation=6, aviation2026=12, vendors=6)   # as in the original folds
STRICT = [(d, f, s) for d, nf in (("aviation", 3), ("aviation2026", 1), ("vendors", 3))
          for f in range(nf) for s in range(3)]
DIAG = list(itertools.product(("orange_mix", "tuna_mix", "orange_lag", "tuna_lag"), range(3), range(3)))


def strict_fold(original, lag, val_length):
    """Validation ends at the first forecast origin of the unchanged test block."""
    first_origin = original["val_end"] + 1 - lag
    return dict(train_end=first_origin - val_length, val_end=first_origin,
                test_start=original["val_end"] + 1, test_end=original["test_end"])


def sealed_sources():
    seal = dict(line.split()[::-1] for line in (V4 / "protocol.sha256").read_text().splitlines())
    out = {}
    for name in ("models.py", "fit.py", "sensitivity.py"):
        out[name] = hashlib.sha256((V4 / name).read_bytes()).hexdigest()
        assert out[name] == seal[name], f"{name} differs from the stage 4 seal"
    for p in (ROOT / "run.py", ROOT / "diag.py", ROOT / "PROTOCOL.md"):
        out[f"v7/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def architectures():
    for pooling, readout, normalisation in itertools.product(POOLINGS, READOUTS, NORMALISATIONS):
        yield dict(pooling=pooling, readout=readout, normalisation=normalisation, context=True)
    for readout, normalisation in itertools.product(READOUTS, NORMALISATIONS):
        yield dict(pooling="mean", readout=readout, normalisation=normalisation, context=False)


def name(spec):
    tag = "ctx" if spec["context"] else "own"
    return f"{tag}_{spec['pooling'] if spec['context'] else 'none'}_{spec['readout']}_{spec['normalisation']}"


def load(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"], "dataset hash mismatch"
    return dict(np.load(path)), meta


def run(mode, task):
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("Use a Slurm allocated GPU")
    if mode == "strict":
        dataset, fold, seed = STRICT[task]
        d, meta = load(PANELS[dataset])
        t = d["times"]
        lag = int(np.unique(t - d["origins"]).item())
        cfg = strict_fold(meta["folds"][fold], lag, VAL_LENGTH[dataset])
        out = ROOT / "results"
    else:
        dataset, fold, seed = DIAG[task]
        d, meta = load(PROJ / "extension_v6/data" / f"{dataset}.npz")
        t = d["times"]
        cfg = dict(meta["folds"][fold]); cfg["test_start"] = cfg["val_end"] + 1
        out = ROOT / "diag"
    X, y = d["X"].astype(float), d["y"].astype(float)
    tr = t <= cfg["train_end"]
    va = (t > cfg["train_end"]) & (t <= cfg["val_end"])
    te = (t >= cfg["test_start"]) & (t <= cfg["test_end"])
    assert tr.any() and va.any() and te.any()
    if mode == "strict":   # every training and validation target is observed at every test origin
        assert t[va].max() <= d["origins"][te].min(), "validation target after a forecast origin"
    sources = sealed_sources()
    for spec in architectures():
        stem = out / f"{dataset}_f{fold}_{name(spec)}_s{seed}"
        if stem.with_suffix(".json").exists():
            continue
        start = time.perf_counter()
        best, fit, tuning = float("inf"), None, []
        for lr in (1e-3, 3e-3):
            candidate = Fit(**spec, lr=lr, seed=seed).fit(X[tr], y[tr], X[va], y[va])
            value = float(losses(y[va], candidate.predict(X[va]))["tv"].mean())
            tuning.append(dict(lr=lr, validation_tv=value, best_epoch=candidate.best_epoch))
            if value < best:
                best, fit = value, candidate
        elapsed = time.perf_counter() - start
        pred = fit.predict(X[te])
        assert np.isfinite(pred).all() and (pred >= 0).all()
        np.testing.assert_allclose(pred.sum(1), 1, atol=2e-6)
        metrics = losses(y[te], pred)
        pers = losses(y[te], X[te][:, 0, :])
        record = dict(mode=mode, dataset=dataset, fold=fold, seed=seed, model=name(spec), **spec,
                      split=cfg, n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()),
                      chosen_lr=fit.config["lr"], best_epoch=fit.best_epoch, tuning=tuning,
                      fit_seconds=elapsed, validation_tv=best,
                      metrics={k: float(metrics[k].mean()) for k in ("tv", "js", "mae")},
                      persistence_tv=float(pers["tv"].mean()),
                      third_party_sensitivity=fit.diagnostics(X[te]),
                      dataset_sha256=meta["sha256"], source_hashes=sources,
                      slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                      hardware=torch.cuda.get_device_name(),
                      versions=dict(python=platform.python_version(), numpy=np.__version__,
                                    torch=torch.__version__))
        if mode == "diag":
            record["float64"] = diagnostics(fit, X[te], d["groups"][te])
        np.savez_compressed(stem.with_suffix(".npz"), target=y[te], prediction=pred,
                            groups=d["groups"][te], times=t[te], persistence_tv=pers["tv"],
                            persistence_js=pers["js"], **{k: metrics[k] for k in ("tv", "js", "mae")})
        stem.with_suffix(".json").write_text(json.dumps(record, indent=2))
        print(f"{stem.name}  TV={record['metrics']['tv']:.5f}  pers={record['persistence_tv']:.5f}  "
              f"val={best:.5f}  {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("strict", "diag"), required=True)
    ap.add_argument("--task", type=int, required=True)
    a = ap.parse_args()
    run(a.mode, a.task)
