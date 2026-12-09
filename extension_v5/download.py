"""Download StatCounter mobile device-vendor shares by country.

StatCounter reports the share of page views served to each handset vendor, so
this is a usage share of the installed base, not a share of unit sales. That
distinction is stated in the protocol and in the manuscript; it is a genuine
market share of a branded consumer-durable category, which is what the panel is
here to supply, but it is not a sales series.
"""
import csv, hashlib, io, json, sys, time, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "data/raw"
AGENT = {"User-Agent": "academic market-share benchmark (contact: guillehg@usal.es)"}

# Fixed, externally defined market list: G20 members plus the remaining EU
# economies and the largest markets of each region. Chosen before any share was
# inspected, so selection cannot depend on the outcome.
COUNTRIES = {
    "US": "United States Of America", "CN": "China", "JP": "Japan", "DE": "Germany",
    "IN": "India", "GB": "United Kingdom", "FR": "France", "IT": "Italy",
    "BR": "Brazil", "CA": "Canada", "RU": "Russian Federation", "KR": "South Korea",
    "AU": "Australia", "ES": "Spain", "MX": "Mexico", "ID": "Indonesia",
    "TR": "Turkey", "SA": "Saudi Arabia", "AR": "Argentina", "ZA": "South Africa",
    "NL": "Netherlands", "PL": "Poland", "SE": "Sweden", "BE": "Belgium",
    "AT": "Austria", "IE": "Ireland", "DK": "Denmark", "FI": "Finland",
    "PT": "Portugal", "GR": "Greece", "CZ": "Czech Republic", "RO": "Romania",
    "HU": "Hungary", "NO": "Norway", "CH": "Switzerland",
    "NG": "Nigeria", "EG": "Egypt", "KE": "Kenya", "MA": "Morocco",
    "TH": "Thailand", "VN": "Vietnam", "PH": "Philippines", "MY": "Malaysia",
    "PK": "Pakistan", "BD": "Bangladesh", "CO": "Colombia", "CL": "Chile",
    "PE": "Peru", "NZ": "New Zealand", "IL": "Israel",
}


def url_for(code, name):
    return ("https://gs.statcounter.com/chart.php?device=Mobile&device_hidden=mobile"
            f"&statType_hidden=mobile_vendor&region_hidden={code}&granularity=monthly"
            f"&statType={urllib.parse.quote('Device Vendor')}"
            f"&region={urllib.parse.quote(name)}&csv=1")


def download(code, name, attempts=3):
    dest = DEST / f"{code}.csv"
    if dest.exists():
        return "cached"
    last = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url_for(code, name), headers=AGENT)
            with urllib.request.urlopen(req, timeout=90) as response:
                raw = response.read()
            text = raw.decode("utf-8", "replace")
            rows = list(csv.reader(io.StringIO(text)))
            if len(rows) < 24 or rows[0][0] != "Date":
                raise RuntimeError(f"unexpected payload: {text[:80]!r}")
            dest.write_bytes(raw)
            return f"{len(rows)-1} months"
        except Exception as exc:                      # noqa: BLE001 - reported, then retried
            last = exc
            time.sleep(4 * (attempt + 1))
    return f"FAILED {type(last).__name__}: {last}"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    report = {}
    for code, name in COUNTRIES.items():
        status = download(code, name)
        report[code] = status
        print(f"  {code} {name:<26} {status}", flush=True)
        time.sleep(1.0)
    manifest = {code: dict(name=COUNTRIES[code], status=report[code],
                           sha256=hashlib.sha256((DEST / f"{code}.csv").read_bytes()).hexdigest()
                           if (DEST / f"{code}.csv").exists() else None)
                for code in COUNTRIES}
    (ROOT / "data/download_manifest.json").write_text(json.dumps(
        dict(source="https://gs.statcounter.com", statistic="Device Vendor, Mobile, monthly",
             retrieved=time.strftime("%Y-%m-%d"), countries=manifest), indent=2))
    ok = sum(1 for v in report.values() if not str(v).startswith("FAILED"))
    print(f"\n{ok}/{len(COUNTRIES)} countries retrieved")


if __name__ == "__main__":
    main()
