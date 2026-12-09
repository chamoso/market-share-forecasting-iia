"""Build the mobile device-vendor panel in the format the study already uses.

Structure mirrors the aviation panel: many markets, a fixed alternative universe
frozen in a base year, monthly frequency, an expanding-window design with
six-month validation blocks and non-overlapping twelve-month tests.
"""
import csv, hashlib, io, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"

BASE_YEAR = 2018          # universe frozen here, before the study window
FIRST_TARGET = (2020, 1)
LAG = 12                  # one-year horizon; see PROTOCOL.md §2 for why not three months
N_VENDORS = 7             # plus a residual OTHER, mirroring the aviation universe
MIN_COVERAGE = 1.0        # a market must have every month in the window


def month_index(year, month):
    return (year - 2010) * 12 + month


def read_country(path):
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8", errors="replace"))))
    header = rows[0][1:]
    out = {}
    for row in rows[1:]:
        if not row or "-" not in row[0]:
            continue
        year, month = row[0].split("-")
        if not year.isdigit():
            continue
        values = np.array([float(v) if v not in ("", None) else 0.0 for v in row[1:]])
        if values.sum() <= 0:
            continue
        out[month_index(int(year), int(month))] = values
    return header, out


def main():
    files = sorted(RAW.glob("*.csv"))
    if not files:
        raise SystemExit("no raw files; run download.py first")
    manifest_path = ROOT / "data/download_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        # A partial download has no manifest yet; the panel can still be built for
        # a dry run, and the provenance fields fall back to the known source.
        manifest = dict(source="https://gs.statcounter.com", retrieved="incomplete-download")

    panels, headers = {}, {}
    for f in files:
        header, series = read_country(f)
        if series:
            panels[f.stem] = series
            headers[f.stem] = header

    # --- alternative universe, frozen in the base year -----------------------
    totals = {}
    for code, series in panels.items():
        header = headers[code]
        for t, v in series.items():
            if month_index(BASE_YEAR, 1) <= t <= month_index(BASE_YEAR, 12):
                for name, value in zip(header, v):
                    totals[name] = totals.get(name, 0.0) + float(value)
    ranked = [n for n, _ in sorted(totals.items(), key=lambda kv: -kv[1])
              if n.lower() not in ("unknown", "other")]
    vendors = ranked[:N_VENDORS] + ["OTHER"]

    first = month_index(*FIRST_TARGET)
    last = min(max(s) for s in panels.values())
    window = list(range(first, last + 1))

    # --- markets with complete coverage over the window ----------------------
    kept = []
    for code, series in panels.items():
        need = set(window) | {t - LAG for t in window}
        have = sum(1 for t in need if t in series)
        if have / len(need) >= MIN_COVERAGE:
            kept.append(code)
    kept.sort()

    def composition(code, t):
        header, v = headers[code], panels[code][t]
        by_name = dict(zip(header, v))
        head = [max(0.0, float(by_name.get(name, 0.0))) for name in vendors[:-1]]
        rest = max(0.0, float(v.sum()) - sum(head))
        share = np.array(head + [rest], dtype=float)
        total = share.sum()
        return share / total if total > 0 else None

    X, Y, G, T, O = [], [], [], [], []
    b = len(vendors)
    for code in kept:
        for t in window:
            now, past = composition(code, t), composition(code, t - LAG)
            if now is None or past is None:
                continue
            X.append(np.vstack([past,
                                np.full(b, np.sin(2 * np.pi * t / 12)),
                                np.full(b, np.cos(2 * np.pi * t / 12)),
                                np.eye(b)]))
            Y.append(now)
            G.append(code)
            T.append(t)
            O.append(t - LAG)

    data = dict(X=np.array(X, "float32"), y=np.array(Y, "float32"),
                groups=np.array(G), times=np.array(T), origins=np.array(O))
    assert (data["origins"] < data["times"]).all()
    np.testing.assert_allclose(data["y"].sum(1), 1, atol=2e-6)

    # --- expanding-window folds, mirroring the aviation design ---------------
    end = int(data["times"].max())
    folds = []
    for test_end in (end - 24, end - 12, end):
        folds.append(dict(train_end=test_end - 18, val_end=test_end - 12, test_end=test_end))

    dest = ROOT / "data/vendors.npz"
    np.savez_compressed(dest, **data)
    info = dict(name="vendors", n=len(X), attributes=int(data["X"].shape[1]),
                competitors=b, vendors=vendors, markets=kept, n_markets=len(kept),
                first_target=first, last_target=end, lag=LAG, folds=folds,
                base_year=BASE_YEAR,
                sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                source=manifest["source"], retrieved=manifest["retrieved"],
                description=("StatCounter mobile device-vendor usage share; universe frozen on "
                             f"{BASE_YEAR} totals; {LAG}-month lag; usage share of page views, "
                             "not unit sales."))
    (ROOT / "data/vendors.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k != "markets"}, indent=2))
    print(f"markets ({len(kept)}): {', '.join(kept)}")


if __name__ == "__main__":
    main()
