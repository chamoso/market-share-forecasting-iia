"""Stage 4: architecture audit of forced IIA and its predictive consequence.

Every cell of the design (pooling x readout x normalisation) is trained under an
identical budget. For each fitted model we record the third-party sensitivity
index and the held-out predictive loss, so that the question

    does the ability to represent context effects buy predictive accuracy?

is answered within a single controlled grid rather than across papers.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys, json, time, hashlib, argparse, platform, itertools
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
from share_models import losses
from fit import Fit
from models import POOLINGS, READOUTS, NORMALISATIONS, persistence

DATASET_FOLDS = [("orange", 0), ("orange", 1), ("orange", 2),
                 ("tuna", 0), ("tuna", 1), ("tuna", 2),
                 ("aviation", 0), ("aviation", 1), ("aviation", 2),
                 ("aviation2026", 0)]


def architectures():
    """16 contextual cells plus the 4 context-free controls they are judged against."""
    for pooling, readout, normalisation in itertools.product(POOLINGS, READOUTS, NORMALISATIONS):
        yield dict(pooling=pooling, readout=readout, normalisation=normalisation, context=True)
    for readout, normalisation in itertools.product(READOUTS, NORMALISATIONS):
        yield dict(pooling="mean", readout=readout, normalisation=normalisation, context=False)


def name(spec):
    tag = "ctx" if spec["context"] else "own"
    return f"{tag}_{spec['pooling'] if spec['context'] else 'none'}_{spec['readout']}_{spec['normalisation']}"


def load(dataset, fold):
    folder = ROOT.parent / ("extension_v2/data" if dataset == "aviation2026" else "benchmark/data")
    p = folder / f"{dataset}.npz"
    meta = json.loads(p.with_suffix(".json").read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest() == meta["sha256"], "dataset hash mismatch"
    d = dict(np.load(p))
    cfg = meta["folds"][fold]
    t = d["times"]
    tr = t <= cfg["train_end"]
    va = (t > cfg["train_end"]) & (t <= cfg["val_end"])
    te = (t > cfg["val_end"]) & (t <= cfg["test_end"])
    assert tr.any() and va.any() and te.any() and (d["origins"] < t).all()
    return d, meta, cfg, tr, va, te


def run(dataset, fold, seed):
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("Use a Slurm allocated GPU")
    d, meta, cfg, tr, va, te = load(dataset, fold)
    X, y = d["X"].astype(float), d["y"].astype(float)
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in [ROOT / "models.py", ROOT / "fit.py", ROOT / "run.py",
                         ROOT / "sensitivity.py", ROOT / "PROTOCOL.md"]}
    for spec in architectures():
        stem = ROOT / "results" / f"{dataset}_f{fold}_{name(spec)}_s{seed}"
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
        # Equivariance holds in every cell, including the degenerate ones.
        perm = np.random.default_rng(112).permutation(X.shape[2])
        small = X[te][:128]
        defect = float(np.abs(fit.predict(small[:, :, perm]) - pred[:len(small)][:, perm]).max())
        sensitivity = fit.diagnostics(X[te])
        record = dict(dataset=dataset, fold=fold, seed=seed, model=name(spec), **spec,
                      split=cfg, n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()),
                      chosen_lr=fit.config["lr"], best_epoch=fit.best_epoch, tuning=tuning,
                      fit_seconds=elapsed, validation_tv=best,
                      metrics={k: float(metrics[k].mean()) for k in ("tv", "js", "mae")},
                      third_party_sensitivity=sensitivity,
                      max_equivariance_defect=defect,
                      n_parameters=int(sum(q.numel() for q in fit.model.parameters())),
                      dataset_sha256=meta["sha256"], source_hashes=sources,
                      slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                      hardware=torch.cuda.get_device_name(),
                      versions=dict(python=platform.python_version(), numpy=np.__version__,
                                    torch=torch.__version__))
        np.savez_compressed(stem.with_suffix(".npz"), target=y[te], prediction=pred,
                            groups=d["groups"][te], times=d["times"][te],
                            **{k: metrics[k] for k in ("tv", "js", "mae")})
        stem.with_suffix(".json").write_text(json.dumps(record, indent=2))
        print(f"{stem.name}  TV={record['metrics']['tv']:.5f}  "
              f"sens={sensitivity:.3e}  defect={defect:.2e}  {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run(a.dataset, a.fold, a.seed)
