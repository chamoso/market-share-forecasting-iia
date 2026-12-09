"""Stage 8: synthetic positive control with a known departure from IIA.

Markets are simulated from an attraction model plus a context term of strength
gamma. gamma = 0 is an exact IIA market. The stage 4 grid is fitted unchanged and
the stage 6 analysis asks whether relaxing IIA is detected as a forecast gain.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys, json, time, hashlib, argparse, itertools
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
V4, V7 = PROJ / "extension_v4", PROJ / "extension_v7"
for q in (V4, PROJ, V7):
    sys.path.insert(0, str(q))
from share_models import losses
from fit import Fit                                   # sealed stage 4 code, unmodified
from models import POOLINGS, READOUTS, NORMALISATIONS
from diag import diagnostics, _pairs

B = 6                                  # alternatives
GAMMAS = (0.0, 0.25, 0.5, 1.0, 2.0)
TASKS = list(itertools.product(("clutter", "similarity"), GAMMAS, (30.0, 300.0), (500, 5000)))
N_TEST = 4000
ALPHA = np.linspace(-0.5, 0.5, B)      # alternative intercepts
KERNEL = np.exp(-np.abs(np.subtract.outer(np.arange(B), np.arange(B))).astype(float))
np.fill_diagonal(KERNEL, 0.0)


def mean_share(r, price, promo, dgp, gamma):
    """True expected composition. r lagged shares, price ~ N(0,1), promo in {0,1}."""
    u = 0.7 * np.log(r) + ALPHA - 1.0 * price + 1.0 * promo
    if dgp == "clutter":
        # own promotion is worth less when rivals promote: own x context interaction
        rivals = (promo.sum(1, keepdims=True) - promo) / (B - 1)
        u = u - gamma * 2.0 * promo * rivals
    else:
        # a promotion takes more from adjacent alternatives: asymmetric substitution
        u = u - gamma * promo @ KERNEL
    e = np.exp(u - u.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def simulate(n, dgp, gamma, kappa, rng):
    r = rng.dirichlet(np.full(B, 2.0), size=n).clip(1e-4); r /= r.sum(1, keepdims=True)
    price = rng.normal(size=(n, B))
    promo = (rng.random((n, B)) < 0.3).astype(float)
    q = mean_share(r, price, promo, dgp, gamma)
    y = np.vstack([rng.dirichlet(kappa * w + 1e-3) for w in q])
    y = y.clip(1e-9); y /= y.sum(1, keepdims=True)
    X = np.concatenate([r[:, None], price[:, None], promo[:, None],
                        np.broadcast_to(np.eye(B), (n, B, B))], 1)
    return X, y, q, (r, price, promo)


def truth_swap(parts, dgp, gamma, seed=0):
    """Covariate donor swap applied to the true model: the size of the planted effect."""
    r, price, promo = (v[:512] for v in parts)
    perm = np.random.default_rng(seed).permutation(len(r))
    q = torch.as_tensor(mean_share(r, price, promo, dgp, gamma))
    out = []
    for k in range(B):
        p2, m2 = price.copy(), promo.copy()
        p2[:, k], m2[:, k] = price[perm, k], promo[perm, k]
        out.append(_pairs(q, torch.as_tensor(mean_share(r, p2, m2, dgp, gamma)), k))
    return float(torch.cat(out).mean())


def architectures():
    for pooling, readout, normalisation in itertools.product(POOLINGS, READOUTS, NORMALISATIONS):
        yield dict(pooling=pooling, readout=readout, normalisation=normalisation, context=True)
    for readout, normalisation in itertools.product(READOUTS, NORMALISATIONS):
        yield dict(pooling="mean", readout=readout, normalisation=normalisation, context=False)


def name(spec):
    tag = "ctx" if spec["context"] else "own"
    return f"{tag}_{spec['pooling'] if spec['context'] else 'none'}_{spec['readout']}_{spec['normalisation']}"


def run(task):
    dgp, gamma, kappa, n = TASKS[task]
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("Use a Slurm allocated GPU")
    seal = dict(line.split()[::-1] for line in (V4 / "protocol.sha256").read_text().splitlines())
    for f in ("models.py", "fit.py", "sensitivity.py"):
        assert hashlib.sha256((V4 / f).read_bytes()).hexdigest() == seal[f], f"{f} differs from the stage 4 seal"
    rng = np.random.default_rng(1000 + task)
    Xtr, ytr, _, _ = simulate(n, dgp, gamma, kappa, rng)
    Xva, yva, _, _ = simulate(n // 4, dgp, gamma, kappa, rng)
    Xte, yte, qte, parts = simulate(N_TEST, dgp, gamma, kappa, rng)
    tag = f"{dgp}_g{int(round(100 * gamma)):03d}_k{int(kappa)}_n{n}"   # no dot: Path.with_suffix would cut at it
    oracle = losses(yte, qte)
    planted = truth_swap(parts, dgp, gamma)
    for spec in architectures():
        for seed in range(3):
            stem = ROOT / "results" / f"{tag}_{name(spec)}_s{seed}"
            if stem.with_suffix(".json").exists():
                continue
            start = time.perf_counter()
            best, fit = float("inf"), None
            for lr in (1e-3, 3e-3):
                candidate = Fit(**spec, lr=lr, seed=seed).fit(Xtr, ytr, Xva, yva)
                value = float(losses(yva, candidate.predict(Xva))["tv"].mean())
                if value < best:
                    best, fit = value, candidate
            pred = fit.predict(Xte)
            pred = pred / pred.sum(1, keepdims=True)
            m, to_truth = losses(yte, pred), losses(qte, pred)
            pers = losses(yte, Xte[:, 0, :])
            record = dict(task=task, dgp=dgp, gamma=gamma, kappa=kappa, n_train=n, seed=seed,
                          model=name(spec), **spec, chosen_lr=fit.config["lr"], best_epoch=fit.best_epoch,
                          validation_tv=best, fit_seconds=time.perf_counter() - start,
                          metrics={k: float(m[k].mean()) for k in ("tv", "js", "mae")},
                          tv_to_truth=float(to_truth["tv"].mean()),
                          oracle_tv=float(oracle["tv"].mean()), oracle_js=float(oracle["js"].mean()),
                          persistence_tv=float(pers["tv"].mean()), planted_swap_mean=planted,
                          float64=diagnostics(fit, Xte, np.zeros(len(Xte), int)),
                          slurm_job_id=os.environ.get("SLURM_JOB_ID"))
            np.savez_compressed(stem.with_suffix(".npz"), tv=m["tv"], js=m["js"],
                                tv_to_truth=to_truth["tv"], oracle_tv=oracle["tv"])
            stem.with_suffix(".json").write_text(json.dumps(record, indent=2))
            print(f"{stem.name}  TV={record['metrics']['tv']:.5f}  oracle={record['oracle_tv']:.5f}  "
                  f"truth={record['tv_to_truth']:.5f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, required=True)
    run(ap.parse_args().task)
