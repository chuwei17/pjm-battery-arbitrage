"""Download hourly day-ahead LMPs for the PJM Dominion zone (pnode 34964545) from PJM Data Miner 2.

Needs your own Data Miner 2 API key in the environment variable PJM_API_KEY (never in the code):
    PowerShell:  setx PJM_API_KEY "your-key"   (then open a new terminal)
    bash:        export PJM_API_KEY=your-key

Rate limit: non-members may make at most 6 data connections per minute, so every request waits 11 s.
Data older than ~731 days is archived and cannot be filtered by pnode_id; those years are requested
for type=ZONE (all zones, a few MB) and filtered to DOM locally.

Terms of use: Data Miner 2 data are for internal use; the data and data derived from them may not be
redistributed without a PJM Redistribution License. That is why ./data and ./outputs are git-ignored.

Output: $BATTERY_DATA_DIR/da_hrl_lmps_<year>.csv
Usage:  python scripts/01_download_prices.py [first_year last_year]
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battery.config import DATA_DIR, PNODE_ID, LAST_DAY  # noqa: E402

BASE = "https://api.pjm.com/api/v1/"
FEED = "da_hrl_lmps"
PAGE = 50_000
PAUSE = 11                     # seconds before every request (<= 6 per minute)
KEEP = ["datetime_beginning_utc", "datetime_beginning_ept", "pnode_id", "pnode_name",
        "total_lmp_da", "row_is_current", "version_nbr"]


def api_key():
    k = os.environ.get("PJM_API_KEY")
    if not k:
        raise SystemExit("Set the environment variable PJM_API_KEY to your Data Miner 2 key first.")
    return k


def get(params, tries=6):
    for t in range(tries):
        time.sleep(PAUSE)
        try:
            r = requests.get(BASE + FEED, params=params, timeout=300,
                             headers={"Ocp-Apim-Subscription-Key": api_key()})
        except requests.exceptions.RequestException as e:
            print(f"  no answer ({type(e).__name__}); retrying in {60 * (t + 1)} s", flush=True)
            time.sleep(60 * (t + 1)); continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            print(f"  HTTP {r.status_code}; retrying in {60 * (t + 1)} s", flush=True)
            time.sleep(60 * (t + 1)); continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    raise RuntimeError(f"giving up on {params}")


def download(params):
    rows, start = [], 1
    while True:
        js = get({**params, "rowCount": PAGE, "startRow": start})
        items = js.get("items", [])
        rows += items
        total = js.get("totalRows", len(rows))
        print(f"  {len(rows):,} / {total:,} rows", flush=True)
        if len(items) < PAGE or len(rows) >= total:
            return pd.DataFrame(rows)
        start += PAGE


if __name__ == "__main__":
    y0, y1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (2022, int(LAST_DAY[:4]))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive_cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=729)
    for year in range(y0, y1 + 1):
        path = DATA_DIR / f"da_hrl_lmps_{year}.csv"
        if path.exists():
            print(f"{year}: already downloaded"); continue
        end = min(pd.Timestamp(f"{year}-12-31 23:59"), pd.Timestamp(LAST_DAY) + pd.Timedelta(hours=23, minutes=59))
        span = f"{pd.Timestamp(f'{year}-01-01'):%m/%d/%Y %H:%M} to {end:%m/%d/%Y %H:%M}"
        if pd.Timestamp(f"{year}-01-01") < archive_cutoff:
            params = {"type": "ZONE", "datetime_beginning_ept": span}         # archived: no pnode filter
        else:
            params = {"pnode_id": PNODE_ID, "datetime_beginning_ept": span}
        print(f"{year}: {params}")
        df = download(params)
        df.columns = [c.lower() for c in df.columns]
        df = df[df["pnode_id"] == PNODE_ID]
        df[[c for c in KEEP if c in df.columns]].to_csv(path, index=False)
        print(f"{year}: {len(df):,} DOM rows -> {path}")
