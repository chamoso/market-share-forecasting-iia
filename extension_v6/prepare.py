"""Build the stage 6 panels locally (needs rdata, absent on the cluster)."""
import json, hashlib
from pathlib import Path
import numpy as np, rdata
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent


def orange(variant):
    df = rdata.read_rda(PROJ / "data/orangeJuice.rda")["orangeJuice"]["yx"]
    groups = {}
    for (store, week), g in df.groupby(["store", "week"]):
        g = g.sort_values("brand")
        if list(g.brand) != list(range(1, 12)):
            continue
        y = softmax(g.logmove.to_numpy(float))
        own = np.array([g.iloc[j][f"price{j+1}"] for j in range(11)])
        groups[(int(store), int(week))] = (y, np.vstack([own, g.deal.to_numpy(float), g.feat.to_numpy(float)]))
    X, Y, S, W = [], [], [], []
    for (s, w), (y, mix) in sorted(groups.items()):
        if (s, w - 1) not in groups:
            continue
        y0, mix0 = groups[(s, w - 1)]
        rows = [y0[None], mix0] if variant == "lag" else [y0[None], mix, mix0]
        X.append(np.vstack(rows + [np.eye(11)])); Y.append(y); S.append(s); W.append(w)
    folds = [dict(train_end=c - 15, val_end=c, test_end=c + 20) for c in (100, 120, 140)]
    return np.array(X), np.array(Y), np.array(S), np.array(W), folds


def tuna(variant):
    d = rdata.read_rda(PROJ / "benchmark/data/tuna.rda")["tuna"].sort_values("WEEK")
    y = d[[f"MOVE{i}" for i in range(1, 8)]].to_numpy(float); y /= y.sum(1, keepdims=True)
    mix = np.stack([d[[f"{c}{i}" for i in range(1, 8)]].to_numpy(float)
                    for c in ("LPRICE", "NSALE", "LWHPRIC")], 1)
    t = d.WEEK.to_numpy(int); good = np.flatnonzero(np.diff(t) == 1) + 1
    eye = np.broadcast_to(np.eye(7), (len(good), 7, 7))
    lagged = [y[good - 1][:, None], mix[good - 1]]
    parts = lagged if variant == "lag" else [lagged[0], mix[good], mix[good - 1]]
    targets = t[good]; u = np.unique(targets)
    cuts = [int(u[int(len(u) * q)]) for q in (.55, .70, .85)]; ends = cuts[1:] + [int(u[-1])]
    folds = [dict(train_end=c - 30, val_end=c, test_end=e) for c, e in zip(cuts, ends)]
    return np.concatenate(parts + [eye], 1), y[good], np.zeros(len(good), int), targets, folds


if __name__ == "__main__":
    for name, f in (("orange", orange), ("tuna", tuna)):
        for v in ("lag", "mix"):
            X, y, g, t, folds = f(v)
            if v == "lag":   # must be the stage 1 panel, bit for bit up to float32
                ref = np.load(PROJ / f"benchmark/data/{name}.npz")
                assert np.allclose(X, ref["X"], atol=1e-6) and np.allclose(y, ref["y"], atol=1e-6)
                assert (t == ref["times"]).all()
            p = ROOT / "data" / f"{name}_{v}.npz"
            np.savez_compressed(p, X=X.astype("float32"), y=y.astype("float32"), groups=g, times=t)
            meta = dict(name=f"{name}_{v}", n=len(y), attributes=X.shape[1], competitors=X.shape[2],
                        folds=folds, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            p.with_suffix(".json").write_text(json.dumps(meta, indent=2))
            print(meta)
