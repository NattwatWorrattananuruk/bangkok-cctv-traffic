"""Build the hand-count validation set (run once).

Picks 25 day + 25 night kept images from 50 different cameras, copies them to
data/validation/images/val_XX.jpg (raw, NO boxes so counting isn't biased by YOLO)
and writes an empty count sheet data/validation/counts.csv to fill in.
"""
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "data" / "validation"
N_PER_GROUP = 25

imgs = pd.read_csv(ROOT / "data" / "interim" / "images_clean.csv", parse_dates=["captured_at"])
imgs = imgs[imgs.keep]

# one image per camera, 50 distinct cameras, half day / half night
cams = imgs.camera_id.drop_duplicates().sample(2 * N_PER_GROUP, random_state=42)
picks = []
for i, cam in enumerate(cams):
    night = i % 2 == 1
    pool = imgs[(imgs.camera_id == cam) & (imgs.is_night == night)]
    picks.append(pool.sample(1, random_state=i))
val = pd.concat(picks).sample(frac=1, random_state=0).reset_index(drop=True)  # shuffle

out_dir = VAL / "images"
out_dir.mkdir(parents=True, exist_ok=True)
val["val_id"] = [f"val_{i + 1:02d}" for i in range(len(val))]
for vid, p in zip(val.val_id, val.image_path):
    shutil.copy(ROOT / p, out_dir / f"{vid}.jpg")

sheet = val[["val_id", "image_id", "camera_id", "captured_at", "is_night"]].copy()
for c in ["n_car", "n_motorcycle", "n_bus", "n_truck", "counted_by", "note"]:
    sheet[c] = ""
sheet.to_csv(VAL / "counts.csv", index=False, encoding="utf-8-sig")  # BOM so Excel opens Thai fine
print(f"{len(sheet)} images ({sheet.is_night.sum()} night) -> {VAL.relative_to(ROOT)}")
