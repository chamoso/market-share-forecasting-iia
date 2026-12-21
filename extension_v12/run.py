"""Stage 12: forecasts of the vendor panel for October 2026 to September 2027,
produced and hashed before those months are retrieved."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys, json, hashlib, argparse, platform, importlib.util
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


v7 = sealed("extension_v7", "v7run")                  # data loader and strict_fold, unmodified
v9 = sealed("extension_v9", "v9run")                  # grid fit, unmodified
from share_models import losses

RATES = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)     # as in stages 10 and 11
CONFIGS = dict(w32_lr2=(32, v9.BASE_LR), w32_lr8=(32, RATES), w128_lr8=(128, RATES))
HORIZON = 12                                          # months forecast beyond the stored panel


def design():
    """Training, validation and future inputs. No target of the forecast months exists in the data."""
    d, meta = v7.load(v7.PANELS["vendors"])
    t, lag, last = d["times"], meta["lag"], meta["last_target"]
    assert lag == 12 and int(t.max()) == last and int(np.unique(t - d["origins"]).item()) == lag
    cfg = v7.strict_fold(dict(val_end=last, test_end=last + HORIZON), lag, v7.VAL_LENGTH["vendors"])
    assert cfg["test_start"] == last + 1 and cfg["val_end"] == last + 1 - lag
    tr = t <= cfg["train_end"]
    va = (t > cfg["train_end"]) & (t <= cfg["val_end"])
    X, y, b = d["X"].astype(float), d["y"].astype(float), d["y"].shape[1]
    Xf, G, T = [], [], []
    for code in meta["markets"]:                      # the feature map of extension_v5/prepare.py
        for target in range(cfg["test_start"], cfg["test_end"] + 1):
            row = (d["groups"] == code) & (t == target - lag)
            assert row.sum() == 1
            past = y[row][0]
            Xf.append(np.vstack([past, np.full(b, np.sin(2 * np.pi * target / 12)),
                                 np.full(b, np.cos(2 * np.pi * target / 12)), np.eye(b)]))
            G.append(code); T.append(target)
    Xf = np.array(Xf, "float32").astype(float)
    row = (d["groups"] == meta["markets"][0]) & (t == last)       # the feature map reproduces a stored row
    check = np.vstack([y[(d["groups"] == meta["markets"][0]) & (t == last - lag)][0],
                       np.full(b, np.sin(2 * np.pi * last / 12)), np.full(b, np.cos(2 * np.pi * last / 12)), np.eye(b)])
    np.testing.assert_allclose(X[row][0], check, atol=1e-6)
    assert t[va].max() <= min(T) - lag, "validation target after a forecast origin"
    return X[tr], y[tr], X[va], y[va], Xf, np.array(G), np.array(T), cfg, meta


def run(seed, out, epochs):
    stem = out / f"vendors_future_s{seed}"
    if stem.with_suffix(".json").exists():
        return
    Xtr, ytr, Xva, yva, Xf, G, T, cfg, meta = design()
    sources = v9.sealed_sources()
    sources["v7/run.py"] = hashlib.sha256((PROJ / "extension_v7/run.py").read_bytes()).hexdigest()
    for p in (ROOT / "run.py", ROOT / "PROTOCOL.md"):
        sources[f"v12/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    store = dict(groups=G, times=T, persistence=Xf[:, 0, :])
    records = []
    for spec in v9.architectures():
        fits, chosen = v9.fit_grid(spec, seed, CONFIGS, Xtr, ytr, Xva, yva, Xf, epochs)
        for cfg_name, (width, lr) in chosen.items():
            assert lr is not None, "every rate failed"
            f = fits[(width, lr)]
            pred = f["prediction"]
            assert np.isfinite(pred).all() and (pred >= 0).all()
            np.testing.assert_allclose(pred.sum(1), 1, atol=2e-6)
            store[f"{v9.name(spec)}|{cfg_name}"] = pred.astype("float64")
            records.append(dict(model=v9.name(spec), config=cfg_name, **spec, width=width, chosen_lr=lr,
                                best_epoch=f["best_epoch"], validation_tv=f["validation_tv"]))
        print(f"{stem.name} {v9.name(spec)} " + " ".join(
            f"{r['config']}={r['validation_tv']:.5f}" for r in records[-len(chosen):]), flush=True)
    np.savez_compressed(stem.with_suffix(".npz"), **store)
    stem.with_suffix(".json").write_text(json.dumps(dict(
        seed=seed, split=cfg, n_train=len(Xtr), n_val=len(Xva), n_forecast=len(Xf),
        dataset_sha256=meta["sha256"], retrieved=meta["retrieved"], source_hashes=sources,
        validation_persistence_tv=float(losses(yva, Xva[:, 0, :])["tv"].mean()),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        hardware=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__),
        records=records), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, required=True, help="seed, 0 to 9")
    ap.add_argument("--smoke", action="store_true", help="two epochs, output in smoke/, never analysed")
    a = ap.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available() and not a.smoke:
        raise RuntimeError("Use a Slurm allocated GPU")
    folder = ROOT / ("smoke" if a.smoke else "forecasts")
    folder.mkdir(exist_ok=True)
    run(a.task, folder, dict(max_epochs=2) if a.smoke else {})
