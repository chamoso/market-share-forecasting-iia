"""Stage 13: DeepHalo with the search of stage 10 (eight learning rates, two widths, ten seeds)."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys, json, time, hashlib, argparse, platform, importlib.util
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
sys.path.insert(0, str(PROJ))
from share_models import losses

PINNED = {
    "extension_v2/models.py": "5445c4aadfb5f43746fffd08fc5e35e521cf99a7abf2e6e9908b9f97f54fb60f",
    "deephalo_upstream/DeepHalo-Code/Model/FeatureBased.py": "fe8e05ae5349ad92dc80f36eb8b1aa8ef4455bea632b248a4c1b07905e47de6a",
}


def pinned(rel, name):
    path = PROJ / rel
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PINNED[rel], f"{rel} differs from its pinned hash"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


v2 = pinned("extension_v2/models.py", "v2models")                       # training loop of stages 2 and 3
upstream = pinned("deephalo_upstream/DeepHalo-Code/Model/FeatureBased.py", "official_halo")

SEEDS = range(10)
PATHS = dict(orange=PROJ / "benchmark/data/orange.npz", tuna=PROJ / "benchmark/data/tuna.npz",
             aviation=PROJ / "benchmark/data/aviation.npz",
             aviation2026=PROJ / "extension_v2/data/aviation2026.npz",
             vendors=PROJ / "extension_v5/data/vendors.npz",
             orange_mix=PROJ / "extension_v6/data/orange_mix.npz", tuna_mix=PROJ / "extension_v6/data/tuna_mix.npz")
FOLDS = dict(aviation2026=1)
TASKS = [(p, f, s) for p in PATHS for f in range(FOLDS.get(p, 3)) for s in SEEDS]
RATES = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
CONFIGS = dict(w32_lr2=(32, (1e-3, 3e-3)), w32_lr8=(32, RATES), w128_lr8=(128, RATES))
VARIANTS = dict(deephalo_l1=(1, False), deephalo_l2=(2, False),
                deephalo_l1_offset=(1, True), deephalo_l2_offset=(2, True))
EPSILON = 1e-4


class Net(nn.Module):
    """The official DeepHalo class, unmodified. With offset, its last linear layer starts at
    zero and the log of the lagged composition is added to its logits."""

    def __init__(self, attributes, layers, embed, offset):
        super().__init__()
        self.offset = offset
        self.net = upstream.DeepHalo(n=1, input_dim=attributes, H=4, L=layers, embed=embed, dropout=0)
        if offset:
            nn.init.zeros_(self.net.final_linear.weight); nn.init.zeros_(self.net.final_linear.bias)

    def forward(self, x, past, mask=None):
        if mask is not None and not mask.all():
            raise ValueError("Masked alternatives are not supported")
        lengths = torch.full((len(x),), x.shape[1], device=x.device, dtype=torch.long)
        logits = self.net(x, lengths)[1]
        return logits + torch.log(past + EPSILON) if self.offset else logits


class Fit(v2.Fit):
    def __init__(self, variant, embed, **kwargs):
        super().__init__(**kwargs)
        self.variant, self.embed = variant, embed

    def fit(self, *args):
        original = v2.OffsetSetNet
        layers, offset = VARIANTS[self.variant]

        def factory(attributes, *unused):
            v2.OffsetSetNet = original
            try:
                return Net(attributes, layers, self.embed, offset)
            finally:
                v2.OffsetSetNet = factory
        v2.OffsetSetNet = factory
        try:
            return super().fit(*args)
        finally:
            v2.OffsetSetNet = original


def sources():
    out = dict(PINNED)
    for p in (ROOT / "run.py", ROOT / "PROTOCOL.md"):
        out[f"v13/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def run(task, out, epochs):
    panel, fold, seed = TASKS[task]
    stem = out / f"{panel}_f{fold}_s{seed}"
    if stem.with_suffix(".json").exists():
        return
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
    base = losses(y[te], v2.persistence(X[te]))
    store = dict(groups=d["groups"][te], times=t[te], persistence_tv=base["tv"], persistence_js=base["js"])
    records = []
    for variant in VARIANTS:
        fits = {}
        for width, lr in sorted({(w, lr) for w, lrs in CONFIGS.values() for lr in lrs}):
            start = time.perf_counter()
            try:
                f = Fit(variant, width, lr=lr, seed=seed, **epochs).fit(X[tr], y[tr], X[va], y[va])
                value = float(losses(y[va], f.predict(X[va]))["tv"].mean())
                pred = f.predict(X[te])
                if not np.isfinite(value) or not np.isfinite(pred).all():
                    raise FloatingPointError("Non-finite prediction")
                fits[(width, lr)] = dict(validation_tv=value, best_epoch=f.best_epoch, prediction=pred,
                                         seconds=time.perf_counter() - start, failed=False,
                                         n_parameters=sum(p.numel() for p in f.model.parameters()))
            except FloatingPointError:
                fits[(width, lr)] = dict(validation_tv=float("inf"), best_epoch=None, prediction=None,
                                         seconds=time.perf_counter() - start, failed=True)
        tuning = [dict(width=w, lr=lr, **{k: v for k, v in f.items() if k != "prediction"})
                  for (w, lr), f in sorted(fits.items())]
        for config, (width, lrs) in CONFIGS.items():
            best, pick = float("inf"), None
            for lr in lrs:                                # ascending: ties go to the smaller rate
                if fits[(width, lr)]["validation_tv"] < best:
                    best, pick = fits[(width, lr)]["validation_tv"], lr
            if pick is None:
                records.append(dict(model=variant, config=config, failed=True, tuning=tuning))
                continue
            f = fits[(width, pick)]
            pred = f["prediction"]
            assert (pred >= 0).all()
            np.testing.assert_allclose(pred.sum(1), 1, atol=2e-6)
            m = losses(y[te], pred)
            records.append(dict(model=variant, config=config, failed=False, width=width, chosen_lr=pick,
                                best_epoch=f["best_epoch"], validation_tv=f["validation_tv"],
                                metrics={k: float(m[k].mean()) for k in ("tv", "js", "mae")}, tuning=tuning))
            store[f"{variant}|{config}|tv"], store[f"{variant}|{config}|js"] = m["tv"], m["js"]
        print(f"{stem.name} {variant} " + " ".join(
            f"{r['config']}={r['metrics']['tv']:.5f}" for r in records[-len(CONFIGS):] if not r["failed"]), flush=True)
    np.savez_compressed(stem.with_suffix(".npz"), **store)
    stem.with_suffix(".json").write_text(json.dumps(dict(
        panel=panel, fold=fold, seed=seed, split=cfg, n_train=int(tr.sum()), n_val=int(va.sum()),
        n_test=int(te.sum()), dataset_sha256=meta["sha256"], source_hashes=sources(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        hardware=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__),
        records=records), indent=1))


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
