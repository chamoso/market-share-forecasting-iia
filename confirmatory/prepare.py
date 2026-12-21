"""Build the sealed Jul-Dec 2026 confirmatory window.

Fails loudly rather than silently truncating: the protocol fixes t=103..108, and
a partial window is a reason to wait, not a reason to evaluate fewer months.
"""
import hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "benchmark/data"
FIRST, LAST = 103, 108          # Jul 2026 .. Dec 2026, fixed by PROTOCOL.md
LAG = 6


def load_year(year, routes, carriers, hashes):
    f = SOURCE / f"bts_market_{year}.zip"
    raw = f.read_bytes()
    hashes[str(year)] = hashlib.sha256(raw).hexdigest()
    with zipfile.ZipFile(f) as z:
        name = max((v for v in z.infolist() if v.filename.lower().endswith(".csv")),
                   key=lambda v: v.file_size).filename
        d = pd.read_csv(io.BytesIO(z.read(name)),
                        usecols=["YEAR", "MONTH", "CLASS", "PASSENGERS", "UNIQUE_CARRIER",
                                 "ORIGIN_AIRPORT_ID", "DEST_AIRPORT_ID"])
    assert set(d.YEAR) == {year}, f"{year}: unexpected years {set(d.YEAR)}"
    d = d[(d.CLASS == "F") & (d.PASSENGERS >= 0)].copy()
    d["route"] = d.ORIGIN_AIRPORT_ID.astype(str) + "-" + d.DEST_AIRPORT_ID.astype(str)
    d = d[d.route.isin(routes)]
    d["alternative"] = d.UNIQUE_CARRIER.where(d.UNIQUE_CARRIER.isin(carriers[:-1]), "OTHER")
    d["time"] = (d.YEAR - 2018) * 12 + d.MONTH
    return d


def main():
    old = np.load(SOURCE / "aviation.npz")
    meta = json.loads((SOURCE / "aviation.json").read_text())
    carriers = meta["description"]["carriers"]
    routes = set(old["groups"])
    hashes = {}
    frames = [load_year(y, routes, carriers, hashes) for y in (2025, 2026)]
    d = pd.concat(frames)

    published = sorted(int(t) for t in d.time.unique())
    missing = [t for t in range(FIRST, LAST + 1) if t not in published]
    if missing:
        months = ", ".join(f"{2018 + (t - 1) // 12}-{(t - 1) % 12 + 1:02d}" for t in missing)
        raise SystemExit(
            f"Confirmatory window incomplete: {len(missing)} of {LAST - FIRST + 1} months absent "
            f"({months}). BTS has published through t={max(published)}. "
            "The protocol fixes the window; wait for publication rather than shortening it.")

    count = (d.groupby(["route", "time", "alternative"]).PASSENGERS.sum()
             .unstack("alternative", fill_value=0).reindex(columns=carriers, fill_value=0))
    values = {k: row.to_numpy(float) for k, row in count.iterrows() if row.sum() > 0}
    distances = {g: float(old["X"][np.flatnonzero(old["groups"] == g)[0], 2, 0]) for g in routes}

    X, Y, G, T, O = [], [], [], [], []
    for (g, t), y in sorted(values.items()):
        if t <= 96 or t > LAST or (g, t - LAG) not in values:
            continue
        previous = values[(g, t - LAG)]
        b = len(y)
        X.append(np.vstack([previous / previous.sum(),
                            np.full(b, np.log1p(previous.sum())),
                            np.full(b, distances[g]),
                            np.full(b, np.sin(2 * np.pi * t / 12)),
                            np.full(b, np.cos(2 * np.pi * t / 12)),
                            np.eye(b)]))
        Y.append(y / y.sum())
        G.append(g); T.append(t); O.append(t - LAG)
    assert np.array_equal(np.unique(T), np.arange(97, LAST + 1)), "gap in the 2026 sequence"

    new = dict(X=np.array(X, "float32"), y=np.array(Y, "float32"),
               groups=np.array(G), times=np.array(T), origins=np.array(O))
    for key in new:
        new[key] = np.concatenate([old[key], new[key]])
    assert (new["origins"] < new["times"]).all()
    np.testing.assert_allclose(new["y"].sum(1), 1, atol=2e-7)

    dest = ROOT / "data/confirmatory.npz"
    np.savez_compressed(dest, **new)
    test = (new["times"] >= FIRST) & (new["times"] <= LAST)
    info = dict(name="confirmatory", folds=[dict(train_end=96, val_end=102, test_end=LAST)],
                n_test=int(test.sum()), test_months=list(range(FIRST, LAST + 1)),
                sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                parent_sha256=meta["sha256"], source_hashes=hashes,
                description="Sealed Jul-Dec 2026 confirmatory window; frozen 2018 universe; lag 6.")
    (ROOT / "data/confirmatory.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
