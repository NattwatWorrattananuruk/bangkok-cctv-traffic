"""Step 3b: Parked-vehicle filter — drop vehicles that sit still across many frames.

Without a road mask (ROI), YOLO also counts cars parked by the kerb, in car parks or
at petrol stations, so a quiet road with 10 parked cars looks as busy as a jam.
The cameras never move, so a parked car shows up as a box in the same place in frame
after frame, while moving traffic does not (frames are ~10 min apart).

Method, per camera:
  1. Link each vehicle box to the best-overlapping vehicle box (IoU >= IOU_MIN) in each
     of the previous LOOKBACK frames, so a single missed detection doesn't break a track.
  2. Tracks (connected boxes) that span >= MIN_MINUTES are "parked"; their boxes are dropped.
  3. Queues at a red light can put *different* cars in the same spot two frames in a row;
     a crop check (mean abs pixel difference <= MAX_DIFF) keeps those links out, so only
     the same-looking car in the same place builds a track.

Input : data/interim/boxes_yolo26m.csv, data/interim/images_clean.csv
Output: data/interim/boxes_flagged.csv    every box + track_id, track_minutes, is_parked
        data/processed/detections.csv     per image, counts of MOVING vehicles only
                                          (+ n_vehicle_all, n_parked for reference)
        data/interim/parked_samples/*.jpg images with parked boxes drawn red, for checking
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
BOXES = ROOT / "data" / "interim" / "boxes_yolo26m.csv"
IMGS = ROOT / "data" / "interim" / "images_clean.csv"
OUT_BOXES = ROOT / "data" / "interim" / "boxes_flagged.csv"
OUT = ROOT / "data" / "processed" / "detections.csv"
SAMPLES = ROOT / "data" / "interim" / "parked_samples"

VEHICLES = ["car", "motorcycle", "bus", "truck"]
CLASSES = ["person"] + VEHICLES
IOU_MIN = 0.7
LOOKBACK = 2          # frames back to look for the same box
MAX_GAP_MIN = 35      # never link frames further apart than this
MIN_MINUTES = 30      # track must last this long to count as parked
MAX_DIFF = 30.0       # mean abs grey-level difference of the two crops (0-255)
CROP = 16             # crops are resized to CROP x CROP before comparing


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def crops(path: Path, xyxy: np.ndarray) -> np.ndarray:
    im = Image.open(path).convert("L")
    w, h = im.size
    out = []
    for x1, y1, x2, y2 in xyxy:
        box = (int(x1 * w), int(y1 * h), max(int(x2 * w), int(x1 * w) + 1), max(int(y2 * h), int(y1 * h) + 1))
        out.append(np.asarray(im.crop(box).resize((CROP, CROP)), dtype=np.float32))
    return np.stack(out) if out else np.zeros((0, CROP, CROP), np.float32)


def flag_camera(veh: pd.DataFrame, frames: pd.DataFrame, use_crops: bool) -> pd.DataFrame:
    """veh: vehicle boxes of one camera (index = global box row). frames: its images in time order."""
    by_img = {i: g for i, g in veh.groupby("image_id")}
    xy = {i: g[["x1", "y1", "x2", "y2"]].to_numpy() for i, g in by_img.items()}
    cr = {}
    if use_crops:
        for i, p in zip(frames.image_id, frames.image_path):
            if i in xy:
                cr[i] = crops(ROOT / p, xy[i])

    ids, times = frames.image_id.to_numpy(), frames.captured_at.to_numpy()
    rows, cols = [], []
    pos = {r: k for k, r in enumerate(veh.index)}  # global row -> local node id
    for t in range(len(ids)):
        if ids[t] not in xy:
            continue
        for back in range(1, LOOKBACK + 1):
            s = t - back
            if s < 0 or ids[s] not in xy:
                continue
            if (times[t] - times[s]) / np.timedelta64(1, "m") > MAX_GAP_MIN:
                break
            m = iou(xy[ids[t]], xy[ids[s]])
            if use_crops:
                diff = np.abs(cr[ids[t]][:, None] - cr[ids[s]][None, :]).mean(axis=(2, 3))
                m = np.where(diff <= MAX_DIFF, m, 0)
            best = m.argmax(axis=1)
            ok = m[np.arange(len(best)), best] >= IOU_MIN
            a, b = by_img[ids[t]].index[ok], by_img[ids[s]].index[best[ok]]
            rows += [pos[r] for r in a]; cols += [pos[r] for r in b]

    n = len(veh)
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, label = connected_components(g, directed=False)
    out = veh[["captured_at"]].copy()
    out["track"] = label
    span = out.groupby("track").captured_at.agg(lambda s: (s.max() - s.min()) / pd.Timedelta(minutes=1))
    out["track_minutes"] = out.track.map(span)
    return out[["track", "track_minutes"]]


def draw_samples(flagged: pd.DataFrame, imgs: pd.DataFrame, n: int = 30):
    SAMPLES.mkdir(parents=True, exist_ok=True)
    for f in SAMPLES.glob("*.jpg"):
        f.unlink()
    rng = np.random.default_rng(1)
    has = flagged[flagged.is_parked].image_id.unique()
    pick = rng.choice(has, min(n, len(has)), replace=False)
    paths = imgs.set_index("image_id")
    for i in pick:
        row = paths.loc[i]
        im = Image.open(ROOT / row.image_path).convert("RGB")
        w, h = im.size
        d = ImageDraw.Draw(im)
        for b in flagged[flagged.image_id == i].itertuples():
            if b.cls == "person":
                continue
            d.rectangle((b.x1 * w, b.y1 * h, b.x2 * w, b.y2 * h),
                        outline=(255, 0, 0) if b.is_parked else (0, 255, 0), width=2)
        im.save(SAMPLES / f"{row.camera_id}_{i}.jpg")


def main():
    global IOU_MIN, MAX_DIFF, LOOKBACK
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-crops", action="store_true", help="position only (faster, more false 'parked')")
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--iou", type=float, default=IOU_MIN)
    ap.add_argument("--max-diff", type=float, default=MAX_DIFF)
    ap.add_argument("--lookback", type=int, default=LOOKBACK)
    ap.add_argument("--dry-run", action="store_true", help="print stats, write nothing")
    args = ap.parse_args()
    IOU_MIN, MAX_DIFF, LOOKBACK = args.iou, args.max_diff, args.lookback

    imgs = pd.read_csv(IMGS, parse_dates=["captured_at"])
    imgs = imgs[imgs.keep].sort_values(["camera_id", "captured_at"]).reset_index(drop=True)
    boxes = pd.read_csv(BOXES).drop_duplicates()
    boxes = boxes.merge(imgs[["image_id", "camera_id", "captured_at"]], on="image_id")
    veh = boxes[boxes.cls.isin(VEHICLES)]
    print(f"{len(boxes):,} boxes ({len(veh):,} vehicles) in {imgs.camera_id.nunique()} cameras")

    parts = []
    for k, (cam, g) in enumerate(veh.groupby("camera_id")):
        parts.append(flag_camera(g, imgs[imgs.camera_id == cam], not args.no_crops)
                     .assign(track=lambda d, c=cam: f"{c}_" + d.track.astype(str)))
        if (k + 1) % 20 == 0:
            print(f"  {k + 1} cameras", flush=True)
    tr = pd.concat(parts)
    boxes = boxes.join(tr)
    boxes["is_parked"] = boxes.track_minutes.fillna(0) >= MIN_MINUTES
    if args.dry_run:
        vb = boxes[boxes.cls.isin(VEHICLES)]
        print(f"iou={IOU_MIN} max_diff={MAX_DIFF} lookback={LOOKBACK}: parked {vb.is_parked.mean():.1%}")
        return
    boxes.drop(columns=["camera_id", "captured_at"]).to_csv(OUT_BOXES, index=False)

    # per-image counts of moving vehicles
    mv = boxes[~boxes.is_parked]
    cnt = mv.pivot_table(index="image_id", columns="cls", values="conf", aggfunc="size", fill_value=0)
    cnt = cnt.reindex(columns=CLASSES, fill_value=0).add_prefix("n_")
    area = ((mv.x2 - mv.x1) * (mv.y2 - mv.y1))[mv.cls.isin(VEHICLES)].groupby(mv.image_id).sum()
    det = imgs[["image_id", "camera_id", "captured_at", "brightness", "is_night", "is_low_light"]]
    det = det.set_index("image_id").join(cnt).fillna({c: 0 for c in cnt.columns})
    for c in cnt.columns:
        det[c] = det[c].astype(int)
    det["n_vehicle"] = det[[f"n_{v}" for v in VEHICLES]].sum(axis=1)
    det["congestion_idx"] = area.reindex(det.index).fillna(0).clip(upper=1)
    det["mean_conf"] = boxes.groupby("image_id").conf.mean()
    v_all = boxes[boxes.cls.isin(VEHICLES)].groupby("image_id").size()
    det["n_vehicle_all"] = v_all.reindex(det.index).fillna(0).astype(int)
    det["n_parked"] = det.n_vehicle_all - det.n_vehicle
    det.reset_index().to_csv(OUT, index=False)

    vb = boxes[boxes.cls.isin(VEHICLES)]
    print(f"\nparked vehicle boxes: {vb.is_parked.sum():,} / {len(vb):,} ({vb.is_parked.mean():.1%})")
    print(f"mean vehicles per image: all {det.n_vehicle_all.mean():.2f} -> moving {det.n_vehicle.mean():.2f}")
    per_cam = det.groupby("camera_id")[["n_vehicle_all", "n_parked"]].mean()
    per_cam["share"] = per_cam.n_parked / per_cam.n_vehicle_all
    print("\ncameras with the most parked vehicles (mean per image):")
    print(per_cam.sort_values("n_parked", ascending=False).head(10).round(2).to_string())
    print(f"\n-> {OUT.relative_to(ROOT)} ({len(det):,} rows), {OUT_BOXES.relative_to(ROOT)}")
    if args.samples:
        draw_samples(boxes, imgs, args.samples)
        print(f"-> {SAMPLES.relative_to(ROOT)}/ (red = parked, green = moving)")


if __name__ == "__main__":
    main()
