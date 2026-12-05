"""Compare YOLO counts with the hand counts in data/validation/counts.csv.

Usage:
    python src/validate.py                              # yolo26m vs yolo11m
    python src/validate.py --models yolo26m.pt yolo26s.pt

Only rows with all four counts filled are used, so it can be run while the
sheet is still half done. Output: table on screen + data/validation/results.csv

Metrics per model, overall / day / night:
    MAE   mean |pred - true| vehicles per image (lower is better)
    bias  mean (pred - true): negative = YOLO misses vehicles, positive = over-counts
    ratio sum(pred) / sum(true): 0.8 = YOLO sees 80% of the vehicles
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from detect import CLASSES, VEHICLES, load_bgr, summarise  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "data" / "validation"
COUNT_COLS = [f"n_{v}" for v in VEHICLES]


def predict(model_name: str, sheet: pd.DataFrame, imgsz: int, conf: float) -> pd.DataFrame:
    import torch
    from ultralytics import YOLO

    model = YOLO(model_name)
    device = 0 if torch.cuda.is_available() else "cpu"
    rows = []
    for vid, img_id in zip(sheet.val_id, sheet.image_id):
        r = model.predict(load_bgr(VAL / "images" / f"{vid}.jpg"), imgsz=imgsz, conf=conf,
                          classes=list(CLASSES), device=device, verbose=False)[0]
        rows.append(summarise(r, img_id)[0])
    return pd.DataFrame(rows)


def scores(true: pd.DataFrame, pred: pd.DataFrame) -> dict:
    t, p = true[COUNT_COLS].sum(axis=1), pred[COUNT_COLS].sum(axis=1)
    out = {"n": len(t), "MAE": (p - t).abs().mean(), "bias": (p - t).mean(),
           "ratio": p.sum() / max(t.sum(), 1)}
    for c in COUNT_COLS:
        out[f"MAE_{c[2:]}"] = (pred[c] - true[c]).abs().mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["yolo26m.pt", "yolo11m.pt"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    sheet = pd.read_csv(VAL / "counts.csv", encoding="utf-8-sig")
    sheet = sheet.dropna(subset=COUNT_COLS).reset_index(drop=True)
    if sheet.empty:
        raise SystemExit("No fully counted rows in counts.csv yet.")
    sheet[COUNT_COLS] = sheet[COUNT_COLS].astype(int)
    print(f"{len(sheet)} counted images ({sheet.is_night.sum()} night)\n")

    results = []
    for m in args.models:
        pred = predict(m, sheet, args.imgsz, args.conf)
        for part, mask in [("all", slice(None)), ("day", ~sheet.is_night), ("night", sheet.is_night)]:
            if sheet[mask].empty:
                continue
            results.append({"model": Path(m).stem, "subset": part,
                            **scores(sheet[mask], pred[mask])})

    res = pd.DataFrame(results)
    res.to_csv(VAL / "results.csv", index=False)
    print(res.round(2).to_string(index=False))
    print(f"\n-> {(VAL / 'results.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
