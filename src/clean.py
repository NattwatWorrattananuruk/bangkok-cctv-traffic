"""Step 2: Clean — flag unusable images and add image-condition features.

Usage:
    python src/clean.py [--workers 8]

Input : data/interim/images_raw.csv   (from ingest.py)
Output: data/interim/images_clean.csv (every row + flags + `keep`)
        data/interim/quality_report.csv (per-camera summary)

Flags (an image is kept only if none of the first four are set):
    is_corrupt   file can't be decoded
    is_dup_file  byte-identical to an earlier file
    is_blank     near-uniform frame (black / grey / "No signal" screen)
    is_frozen    almost identical to the camera's previous frame (stuck feed)
    bad_ts       duplicate timestamp within the camera (kept, but worth checking)
Features: width, height, brightness, contrast, is_low_light, is_night
"""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "data" / "interim" / "images_raw.csv"
OUT = ROOT / "data" / "interim" / "images_clean.csv"
REPORT = ROOT / "data" / "interim" / "quality_report.csv"

# Thresholds — tune after eyeballing a sample of flagged images.
BLANK_STD = 8.0        # grey-level std below this = uniform frame
BLANK_MODE_FRAC = 0.85 # or this share of pixels has the same value
FROZEN_DIFF = 1.0      # mean abs diff (0-255) vs previous thumbnail
LOW_LIGHT = 50.0       # mean brightness
THUMB = (64, 64)


def inspect(path: str) -> dict:
    """Per-image stats. Runs in worker processes."""
    full = ROOT / path
    out = {"md5": None, "width": None, "height": None, "brightness": None,
           "contrast": None, "mode_frac": None, "thumb": None, "is_corrupt": False}
    try:
        data = full.read_bytes()
        out["md5"] = hashlib.md5(data).hexdigest()
        with Image.open(full) as im:
            im.load()
            out["width"], out["height"] = im.size
            g = np.asarray(im.convert("L").resize((256, 256)), dtype=np.uint8)
        out["brightness"] = float(g.mean())
        out["contrast"] = float(g.std())
        out["mode_frac"] = float(np.bincount(g.ravel(), minlength=256).max() / g.size)
        out["thumb"] = np.asarray(
            Image.fromarray(g).resize(THUMB), dtype=np.int16).tobytes()
    except Exception:
        out["is_corrupt"] = True
    return out


def flag_frozen(df: pd.DataFrame) -> pd.Series:
    """Compare each frame with the previous usable frame of the same camera."""
    frozen = np.zeros(len(df), dtype=bool)
    for _, idx in df.groupby("camera_id").indices.items():
        prev = None
        for i in idx:  # df is sorted by camera_id, captured_at
            t = df.at[i, "thumb"]
            if t is None:
                continue
            cur = np.frombuffer(t, dtype=np.int16)
            if prev is not None and np.abs(cur - prev).mean() < FROZEN_DIFF:
                frozen[i] = True
            prev = cur
    return pd.Series(frozen, index=df.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    df = pd.read_csv(IN, parse_dates=["captured_at"])
    df = df.sort_values(["camera_id", "captured_at"]).reset_index(drop=True)

    with ProcessPoolExecutor(args.workers) as ex:
        stats = list(ex.map(inspect, df.image_path, chunksize=64))
    df = pd.concat([df, pd.DataFrame(stats)], axis=1)

    df["is_dup_file"] = df.md5.notna() & df.duplicated("md5")
    df["is_blank"] = ~df.is_corrupt & ((df.contrast < BLANK_STD) | (df.mode_frac > BLANK_MODE_FRAC))
    df["is_frozen"] = flag_frozen(df) & ~df.is_dup_file
    df["bad_ts"] = df.duplicated(["camera_id", "captured_at"], keep=False)

    df["is_low_light"] = df.brightness < LOW_LIGHT
    hour = df.captured_at.dt.hour + df.captured_at.dt.minute / 60
    df["is_night"] = (hour >= 18.5) | (hour < 6)

    df["keep"] = ~(df.is_corrupt | df.is_dup_file | df.is_blank | df.is_frozen)

    df = df.drop(columns=["thumb", "mode_frac"])
    df.to_csv(OUT, index=False)

    flags = ["is_corrupt", "is_dup_file", "is_blank", "is_frozen", "bad_ts"]
    report = df.groupby("camera_id").agg(
        n_images=("image_id", "size"), n_keep=("keep", "sum"),
        **{f: (f, "sum") for f in flags},
        night_share=("is_night", "mean"), mean_brightness=("brightness", "mean"),
    )
    report["keep_rate"] = report.n_keep / report.n_images
    report.sort_values("keep_rate").to_csv(REPORT)

    print(f"{len(df):,} images, kept {df.keep.sum():,} ({df.keep.mean():.1%})")
    print(df[flags].sum().to_string())
    print(f"\nWorst cameras:\n{report.sort_values('keep_rate').head(5)[['n_images', 'keep_rate']]}")
    print(f"\n-> {OUT.relative_to(ROOT)}, {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
