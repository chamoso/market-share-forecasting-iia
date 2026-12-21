"""Execute the sealed confirmatory comparison. No choices remain at run time.

The model list, hyperparameter candidates, splits and selection rule are fixed by
PROTOCOL.md. `--dataset` exists only so the pipeline can be smoke-tested against
an already-reported window; the confirmatory run uses the default.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, hashlib, importlib.util, json, platform, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.append(str(ROOT.parent / "extension_v4"))   # for the sensitivity diagnostic
from share_models import losses


def _load(alias, path):
    """Both stages ship a module named `models`; load each by path under its own name."""
    spec = importlib.util.spec_from_file_location(alias, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


v2models = _load("v2models", ROOT.parent / "extension_v2/models.py")
v4models = _load("models", ROOT.parent / "extension_v4/models.py")
v4fit = _load("v4fit", ROOT.parent / "extension_v4/fit.py")
decision = _load("decision", ROOT.parent / "extension_v3/decision.py")
TemporalFit, persistence = v2models.Fit, v2models.persistence
GridFit = v4fit.Fit

MODELS = ("persistence", "residual_shared", "residual_context",
          "degenerate_context", "degenerate_own")
LEARNING_RATES = (1e-3, 3e-3)


def load(dataset):
    folder = ROOT / "data" if dataset == "confirmatory" else ROOT.parent / "extension_v2/data"
    p = folder / f"{dataset}.npz"
    meta = json.loads(p.with_suffix(".json").read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest() == meta["sha256"], "dataset hash mismatch"
    d = dict(np.load(p))
    cfg = meta["folds"][0]
    t = d["times"]
    tr = t <= cfg["train_end"]
    va = (t > cfg["train_end"]) & (t <= cfg["val_end"])
    te = (t > cfg["val_end"]) & (t <= cfg["test_end"])
    assert tr.any() and va.any() and te.any() and (d["origins"] < t).all()
    return d, meta, cfg, tr, va, te


def monitoring_regret(y, q, r, k=1):
    """Missed share movement under a budget of k, via the stage 3 policy code.

    Reuses `extension_v3/decision.py` rather than reimplementing it: ties at the
    cutoff must receive uniform expected selection weight, which a plain argsort
    does not do and which matters because persistence ties every score.
    """
    return decision.evaluate(y, r, q, k)["regret"]


def largest_lagged_share_regret(y, r, k=1):
    """The untrained reference policy: inspect the alternatives with the largest lagged shares."""
    change = np.abs(y - r)
    oracle = np.sort(change, axis=1)[:, -k:].sum(1)
    capture = (decision.weights(r, k) * change).sum(1)
    return np.maximum(oracle - capture, 0)


def build(name, seed, X, y, Xv, yv):
    if name == "persistence":
        return persistence, {}, None
    best, fit, tuning = float("inf"), None, []
    for lr in LEARNING_RATES:
        if name.startswith("degenerate"):
            candidate = GridFit(pooling="mean", readout="linear", normalisation="softmax",
                                context=(name == "degenerate_context"), residual=True,
                                lr=lr, seed=seed).fit(X, y, Xv, yv)
        else:
            candidate = TemporalFit(context=(name == "residual_context"), residual=True,
                                    epsilon=1e-4, lr=lr, seed=seed).fit(X, y, Xv, yv)
        score = float(losses(yv, candidate.predict(Xv))["tv"].mean())
        tuning.append(dict(lr=lr, validation_tv=score))
        if score < best:
            best, fit = score, candidate
    return fit.predict, dict(lr=fit.config["lr"], validation_tv=best, tuning=tuning), fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="confirmatory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    d, meta, cfg, tr, va, te = load(a.dataset)
    X, y = d["X"].astype(float), d["y"].astype(float)
    lagged = X[te][:, 0, :]
    lagged = lagged / lagged.sum(1, keepdims=True)
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (ROOT / "PROTOCOL.md", ROOT / "prepare.py", ROOT / "run.py")}

    for name in MODELS:
        stem = out / f"{a.dataset}_{name}_s{a.seed}"
        if stem.with_suffix(".json").exists():
            continue
        start = time.perf_counter()
        predict, chosen, fit = build(name, a.seed, X[tr], y[tr], X[va], y[va])
        pred = predict(X[te])
        np.testing.assert_allclose(pred.sum(1), 1, atol=2e-6)
        metrics = losses(y[te], pred)
        record = dict(dataset=a.dataset, model=name, seed=a.seed, split=cfg,
                      n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()),
                      chosen=chosen, fit_seconds=time.perf_counter() - start,
                      metrics={k: float(metrics[k].mean()) for k in ("tv", "js", "mae")},
                      regret_k1=float(monitoring_regret(y[te], pred, lagged, 1).mean()),
                      third_party_sensitivity=(fit.diagnostics(X[te]) if name.startswith("degenerate") else None),
                      best_epoch=(fit.best_epoch if fit is not None else None),
                      dataset_sha256=meta["sha256"], source_hashes=sources,
                      versions=dict(python=platform.python_version(), numpy=np.__version__,
                                    torch=torch.__version__))
        np.savez_compressed(stem.with_suffix(".npz"), target=y[te], prediction=pred, lagged=lagged,
                            groups=d["groups"][te], times=d["times"][te],
                            regret_k1=monitoring_regret(y[te], pred, lagged, 1),
                            **{k: metrics[k] for k in ("tv", "js", "mae")})
        stem.with_suffix(".json").write_text(json.dumps(record, indent=2))
        print(f"{stem.name}  TV={record['metrics']['tv']:.5f}  R1={record['regret_k1']:.5f}", flush=True)

    # The untrained monitoring reference: inspect the largest lagged shares.
    stem = out / f"{a.dataset}_lag_share_rule_s{a.seed}"
    if not stem.with_suffix(".json").exists():
        regret = largest_lagged_share_regret(y[te], lagged, 1)
        np.savez_compressed(stem.with_suffix(".npz"), target=y[te], prediction=lagged, lagged=lagged,
                            groups=d["groups"][te], times=d["times"][te], regret_k1=regret,
                            **{k: losses(y[te], lagged)[k] for k in ("tv", "js", "mae")})
        stem.with_suffix(".json").write_text(json.dumps(
            dict(dataset=a.dataset, model="lag_share_rule", seed=a.seed,
                 metrics={k: float(losses(y[te], lagged)[k].mean()) for k in ("tv", "js", "mae")},
                 regret_k1=float(regret.mean()), note="untrained reference policy"), indent=2))
        print(f"{stem.name}  R1={regret.mean():.5f}", flush=True)


if __name__ == "__main__":
    main()
