"""Stage 11: the stage 10 grid under the strict-origin folds of stage 7."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys, json, hashlib, argparse, importlib.util
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent


def sealed(stage, alias):
    folder = PROJ / stage
    seal = dict(line.split()[::-1] for line in (folder / "protocol.sha256").read_text().splitlines())
    assert hashlib.sha256((folder / "run.py").read_bytes()).hexdigest() == seal["run.py"], f"{stage} run.py differs from its seal"
    spec = importlib.util.spec_from_file_location(alias, folder / "run.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


v7 = sealed("extension_v7", "v7run")                  # strict_fold and VAL_LENGTH, unmodified
v9 = sealed("extension_v9", "v9run")                  # grid fit and evaluation, unmodified
from share_models import losses

RATES = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)     # as in stage 10
CONFIGS = dict(w32_lr2=(32, v9.BASE_LR), w32_lr8=(32, RATES), w128_lr8=(128, RATES))
TASKS = [(p, f, s) for p, nf in (("aviation", 3), ("aviation2026", 1), ("vendors", 3))
         for f in range(nf) for s in v9.SEEDS]
_sources = v9.sealed_sources


def sources():
    out = _sources()
    out["v7/run.py"] = hashlib.sha256((PROJ / "extension_v7/run.py").read_bytes()).hexdigest()
    for p in (ROOT / "run.py", ROOT / "PROTOCOL.md"):
        out[f"v11/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


v9.sealed_sources = sources


def run(task, out, epochs):
    panel, fold, seed = TASKS[task]
    d, meta = v7.load(v7.PANELS[panel])
    t = d["times"]
    lag = int(np.unique(t - d["origins"]).item())
    cfg = v7.strict_fold(meta["folds"][fold], lag, v7.VAL_LENGTH[panel])
    tr = t <= cfg["train_end"]
    va = (t > cfg["train_end"]) & (t <= cfg["val_end"])
    te = (t >= cfg["test_start"]) & (t <= cfg["test_end"])
    assert tr.any() and va.any() and te.any()
    assert t[va].max() <= d["origins"][te].min(), "validation target after a forecast origin"
    X, y = d["X"].astype(float), d["y"].astype(float)
    pers = losses(y[te], X[te][:, 0, :])
    v9.evaluate(f"{panel}_f{fold}", seed, CONFIGS, X[tr], y[tr], X[va], y[va], X[te], y[te], out,
                dict(panel=panel, fold=fold, split=cfg, lag=lag, n_train=int(tr.sum()), n_val=int(va.sum()),
                     n_test=int(te.sum()), dataset_sha256=meta["sha256"]),
                dict(groups=d["groups"][te], times=t[te], persistence_tv=pers["tv"], persistence_js=pers["js"]),
                epochs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--smoke", action="store_true", help="two epochs, output in smoke/, never analysed")
    a = ap.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available() and not a.smoke:
        raise RuntimeError("Use a Slurm allocated GPU")
    folder = ROOT / ("smoke" if a.smoke else "results")
    folder.mkdir(exist_ok=True)
    run(a.task, folder, dict(max_epochs=2) if a.smoke else {})
