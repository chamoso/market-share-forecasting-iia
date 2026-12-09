"""Stage 5: run the sealed stage 4 grid against the vendor panel.

The architecture list, the training loop, the diagnostic and the selection rule
are imported from `extension_v4`, whose sources are hash-sealed. Only the data
loading differs, so any difference in outcome is a property of the panel and not
of the code.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
V4 = ROOT.parent / "extension_v4"
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(V4))
from share_models import losses
import run as v4run                      # sealed: architectures(), name()
from fit import Fit                      # sealed training loop

LEARNING_RATES = (1e-3, 3e-3)


def load(fold):
    p = ROOT / "data/vendors.npz"
    meta = json.loads((ROOT / "data/vendors.json").read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest() == meta["sha256"], "dataset hash mismatch"
    d = dict(np.load(p))
    cfg = meta["folds"][fold]
    t = d["times"]
    tr = t <= cfg["train_end"]
    va = (t > cfg["train_end"]) & (t <= cfg["val_end"])
    te = (t > cfg["val_end"]) & (t <= cfg["test_end"])
    assert tr.any() and va.any() and te.any() and (d["origins"] < t).all()
    return d, meta, cfg, tr, va, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("Use a Slurm allocated GPU")
    d, meta, cfg, tr, va, te = load(a.fold)
    X, y = d["X"].astype(float), d["y"].astype(float)
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (V4 / "models.py", V4 / "fit.py", V4 / "run.py", V4 / "sensitivity.py",
                         V4 / "PROTOCOL.md", ROOT / "PROTOCOL.md", ROOT / "prepare.py")}
    (ROOT / "results").mkdir(exist_ok=True)

    for spec in v4run.architectures():
        stem = ROOT / "results" / f"vendors_f{a.fold}_{v4run.name(spec)}_s{a.seed}"
        if stem.with_suffix(".json").exists():
            continue
        start = time.perf_counter()
        best, fit, tuning = float("inf"), None, []
        for lr in LEARNING_RATES:
            candidate = Fit(**spec, lr=lr, seed=a.seed).fit(X[tr], y[tr], X[va], y[va])
            value = float(losses(y[va], candidate.predict(X[va]))["tv"].mean())
            tuning.append(dict(lr=lr, validation_tv=value, best_epoch=candidate.best_epoch))
            if value < best:
                best, fit = value, candidate
        elapsed = time.perf_counter() - start
        pred = fit.predict(X[te])
        assert np.isfinite(pred).all() and (pred >= 0).all()
        np.testing.assert_allclose(pred.sum(1), 1, atol=2e-6)
        metrics = losses(y[te], pred)
        perm = np.random.default_rng(112).permutation(X.shape[2])
        small = X[te][:128]
        defect = float(np.abs(fit.predict(small[:, :, perm]) - pred[:len(small)][:, perm]).max())
        record = dict(dataset="vendors", fold=a.fold, seed=a.seed, model=v4run.name(spec), **spec,
                      split=cfg, n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()),
                      chosen_lr=fit.config["lr"], best_epoch=fit.best_epoch, tuning=tuning,
                      fit_seconds=elapsed, validation_tv=best,
                      metrics={k: float(metrics[k].mean()) for k in ("tv", "js", "mae")},
                      third_party_sensitivity=fit.diagnostics(X[te]),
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
              f"sens={record['third_party_sensitivity']:.3e}  {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
