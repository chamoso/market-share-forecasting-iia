"""Stage 6: the stage 4 grid under two information sets (lagged vs known marketing mix)."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys, json, time, hashlib, argparse, platform, itertools
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
V4 = ROOT.parent / "extension_v4"
sys.path.insert(0, str(V4))
sys.path.insert(0, str(ROOT.parent))
from share_models import losses
from fit import Fit                                   # sealed stage 4 code, unmodified
from models import POOLINGS, READOUTS, NORMALISATIONS

TASKS = list(itertools.product(("orange", "tuna"), ("lag", "mix"), range(3), range(3)))


def sealed_sources():
    """Hashes of the imported stage 4 files, checked against the stage 4 seal."""
    seal = dict(line.split()[::-1] for line in (V4 / "protocol.sha256").read_text().splitlines())
    out = {}
    for name in ("models.py", "fit.py", "sensitivity.py"):
        out[name] = hashlib.sha256((V4 / name).read_bytes()).hexdigest()
        assert out[name] == seal[name], f"{name} differs from the stage 4 seal"
    for p in (ROOT / "run.py", ROOT / "PROTOCOL.md"):
        out[f"v6/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def architectures():
    for pooling, readout, normalisation in itertools.product(POOLINGS, READOUTS, NORMALISATIONS):
        yield dict(pooling=pooling, readout=readout, normalisation=normalisation, context=True)
    for readout, normalisation in itertools.product(READOUTS, NORMALISATIONS):
        yield dict(pooling="mean", readout=readout, normalisation=normalisation, context=False)


def name(spec):
    tag = "ctx" if spec["context"] else "own"
    return f"{tag}_{spec['pooling'] if spec['context'] else 'none'}_{spec['readout']}_{spec['normalisation']}"


@torch.no_grad()
def donor_swap(fit, X, max_markets=256, seed=0):
    """Third-party effect on the data distribution.

    Alternative k's attributes are replaced by those of the same alternative in
    another held-out market, and the change in q_i/(q_i+q_j) is averaged over
    markets and triples. The lagged-share offset is left untouched.
    """
    x, p, m = fit.tensors(X[:max_markets])
    model = fit.model
    base = model.log_composition(x, p, m)
    perm = torch.as_tensor(np.random.default_rng(seed).permutation(len(x)), device=x.device)
    b, total, worst, count = x.shape[1], 0.0, 0.0, 0
    for k in range(b):
        moved_x = x.clone()
        moved_x[:, k, :] = x[perm, k, :]
        moved = model.log_composition(moved_x, p, m)
        for i in range(b):
            for j in range(i + 1, b):
                if k in (i, j):
                    continue
                d = (torch.sigmoid(moved[:, i] - moved[:, j]) - torch.sigmoid(base[:, i] - base[:, j])).abs()
                total += float(d.sum()); count += len(d); worst = max(worst, float(d.max()))
    return total / count, worst


def run(task):
    dataset, variant, fold, seed = TASKS[task]
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("Use a Slurm allocated GPU")
    p = ROOT / "data" / f"{dataset}_{variant}.npz"
    meta = json.loads(p.with_suffix(".json").read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest() == meta["sha256"], "dataset hash mismatch"
    d = dict(np.load(p))
    X, y, t = d["X"].astype(float), d["y"].astype(float), d["times"]
    cfg = meta["folds"][fold]
    tr = t <= cfg["train_end"]
    va = (t > cfg["train_end"]) & (t <= cfg["val_end"])
    te = (t > cfg["val_end"]) & (t <= cfg["test_end"])
    assert tr.any() and va.any() and te.any()
    sources = sealed_sources()
    for spec in architectures():
        stem = ROOT / "results" / f"{dataset}_{variant}_f{fold}_{name(spec)}_s{seed}"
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
        pers = losses(y[te], X[te][:, 0, :])["tv"]
        swap_mean, swap_max = donor_swap(fit, X[te])
        record = dict(dataset=dataset, variant=variant, fold=fold, seed=seed, model=name(spec), **spec,
                      split=cfg, n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()),
                      chosen_lr=fit.config["lr"], best_epoch=fit.best_epoch, tuning=tuning,
                      fit_seconds=elapsed, validation_tv=best,
                      metrics={k: float(metrics[k].mean()) for k in ("tv", "js", "mae")},
                      persistence_tv=float(pers.mean()),
                      third_party_sensitivity=fit.diagnostics(X[te]),
                      donor_swap_mean=swap_mean, donor_swap_max=swap_max,
                      n_parameters=int(sum(q.numel() for q in fit.model.parameters())),
                      dataset_sha256=meta["sha256"], source_hashes=sources,
                      slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                      hardware=torch.cuda.get_device_name(),
                      versions=dict(python=platform.python_version(), numpy=np.__version__,
                                    torch=torch.__version__))
        np.savez_compressed(stem.with_suffix(".npz"), target=y[te], prediction=pred,
                            groups=d["groups"][te], times=t[te], persistence_tv=pers,
                            **{k: metrics[k] for k in ("tv", "js", "mae")})
        stem.with_suffix(".json").write_text(json.dumps(record, indent=2))
        print(f"{stem.name}  TV={record['metrics']['tv']:.5f}  val={best:.5f}  "
              f"swap={swap_mean:.2e}  {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, required=True)
    run(ap.parse_args().task)
