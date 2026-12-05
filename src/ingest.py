"""Step 1: Ingest — scan raw CCTV images and build the image index.

Usage:
    python src/ingest.py      # scan data/raw (download first: python src/download.py <url>)

Output: data/interim/images_raw.csv
    image_id, image_path, camera_id, captured_at, ts_source, file_size

camera_id  = name of the folder directly above the image (fallback: filename prefix)
captured_at is parsed from the filename; if no pattern matches, the file mtime is
used and ts_source = "mtime" so it can be checked later.
"""
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT = ROOT / "data" / "interim" / "images_raw.csv"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Timestamp patterns tried in order. Adjust once the real filename format is known.
TS_PATTERNS = [
    (re.compile(r"(\d{4})-?(\d{2})-?(\d{2})[ _T-]?(\d{2})[-:_.]?(\d{2})[-:_.]?(\d{2})"), "ymdhms"),
    (re.compile(r"(?<!\d)(1[6-9]\d{8})(?:\d{3})?(?!\d)"), "epoch"),  # unix seconds (+ optional ms)
]


def parse_timestamp(name: str):
    for pat, kind in TS_PATTERNS:
        m = pat.search(name)
        if not m:
            continue
        try:
            if kind == "ymdhms":
                return datetime(*map(int, m.groups()))
            return datetime.fromtimestamp(int(m.group(1)))
        except ValueError:
            continue
    return None


def camera_from_path(path: Path) -> str:
    if path.parent != RAW_DIR:
        return path.parent.name
    return re.split(r"[_\-]", path.stem)[0]  # e.g. "cam012_2026...jpg" -> "cam012"


def build_index(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    rows = []
    for p in sorted(raw_dir.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        ts = parse_timestamp(p.name)
        stat = p.stat()
        rows.append({
            "image_path": str(p.relative_to(ROOT)).replace("\\", "/"),
            "camera_id": camera_from_path(p),
            "captured_at": ts or datetime.fromtimestamp(stat.st_mtime),
            "ts_source": "filename" if ts else "mtime",
            "file_size": stat.st_size,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["camera_id", "captured_at"]).reset_index(drop=True)
    df.insert(0, "image_id", range(len(df)))
    return df


def main():
    df = build_index()
    if df.empty:
        raise SystemExit(f"No images found under {RAW_DIR}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)

    print(f"{len(df):,} images from {df.camera_id.nunique()} cameras -> {OUT.relative_to(ROOT)}")
    print(f"timestamp from filename: {(df.ts_source == 'filename').mean():.1%}")
    print(df.groupby("camera_id").size().describe().round(1).to_string())


if __name__ == "__main__":
    main()
