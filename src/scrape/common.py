"""Shared helpers for the scrapers: camera list, study period, polite HTTP."""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data" / "external"
UA = {"User-Agent": "ds-student-project (university coursework)"}


def cameras() -> pd.DataFrame:
    cams = pd.read_csv(ROOT / "data" / "raw" / "cctv_info.csv")
    return cams[["camera_id", "latitude", "longitude"]]


def period() -> tuple[str, str]:
    """First and last date (YYYY-MM-DD) covered by the CCTV images."""
    ts = pd.read_csv(ROOT / "data" / "interim" / "images_raw.csv", usecols=["captured_at"],
                     parse_dates=["captured_at"]).captured_at
    return ts.min().strftime("%Y-%m-%d"), ts.max().strftime("%Y-%m-%d")


def get_json(url: str, params: dict | None = None, post: dict | None = None,
             retries: int = 4, pause: float = 1.0):
    if params:
        url += "?" + urllib.parse.urlencode(params, safe=",")
    data = urllib.parse.urlencode(post).encode() if post else None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=UA),
                                        timeout=90) as r:
                out = json.load(r)
            time.sleep(pause)  # be polite to free public APIs
            return out
        except Exception as e:  # noqa: BLE001 - retry on any network/HTTP error
            if attempt == retries - 1:
                raise
            wait = 5 * 2 ** attempt
            print(f"  retry in {wait}s ({e})")
            time.sleep(wait)


def save(df: pd.DataFrame, name: str):
    EXT.mkdir(parents=True, exist_ok=True)
    df.to_csv(EXT / name, index=False, encoding="utf-8")
    print(f"-> data/external/{name} ({len(df):,} rows)")
