"""Step 3: Detect — count vehicles in every kept image with YOLO26m (COCO-pretrained).

Usage:
    python src/detect.py                  # all kept images (resumes if interrupted)
    python src/detect.py --limit 200      # quick test on the first 200
    python src/detect.py --model yolo11m.pt
    python src/detect.py --device dml     # AMD / Intel GPU on Windows (DirectML), see load_dml

Input : data/interim/images_clean.csv (keep == True)
Output: data/interim/boxes_<model>.csv  one row per detected box (for ROI work later)
        data/processed/detections.csv   one row per image:
            image_id, camera_id, captured_at, n_person, n_car, n_motorcycle, n_bus,
            n_truck, n_vehicle, congestion_idx, mean_conf, brightness, is_night, is_low_light
        data/interim/samples/*.jpg      annotated images for eyeballing / slides

congestion_idx = total vehicle box area / image area (clipped to 1). Rough, but it
weights a bus more than a motorcycle, which a plain count doesn't.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "data" / "interim" / "images_clean.csv"
BOXES = ROOT / "data" / "interim" / "boxes.csv"
OUT = ROOT / "data" / "processed" / "detections.csv"
SAMPLES = ROOT / "data" / "interim" / "samples"

CLASSES = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # COCO ids
VEHICLES = ["car", "motorcycle", "bus", "truck"]
CHUNK = 512  # images per write; also the resume granularity


def load_bgr(path: Path) -> np.ndarray:
    # PIL instead of cv2.imread: cv2 can't open the Thai filenames on Windows
    return np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1].copy()


def summarise(r, image_id: int) -> tuple[dict, list[dict]]:
    h, w = r.orig_shape
    cls = r.boxes.cls.cpu().numpy().astype(int)
    conf = r.boxes.conf.cpu().numpy()
    xyxy = r.boxes.xyxy.cpu().numpy()
    names = [CLASSES[c] for c in cls]

    row = {"image_id": image_id}
    for n in CLASSES.values():
        row[f"n_{n}"] = names.count(n)
    is_veh = np.isin(names, VEHICLES)
    area = ((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])) / (w * h)
    row["n_vehicle"] = int(is_veh.sum())
    row["congestion_idx"] = float(min(area[is_veh].sum(), 1.0)) if is_veh.any() else 0.0
    row["mean_conf"] = float(conf.mean()) if len(conf) else np.nan

    boxes = [{"image_id": image_id, "cls": n, "conf": round(float(c), 3),
              "x1": round(float(b[0]) / w, 4), "y1": round(float(b[1]) / h, 4),
              "x2": round(float(b[2]) / w, 4), "y2": round(float(b[3]) / h, 4)}
             for n, c, b in zip(names, conf, xyxy)]
    return row, boxes


def load_dml(weights: str, imgsz: int):
    """YOLO on ONNX Runtime + DirectML, for GPUs that PyTorch can't use on Windows (AMD, Intel).

    Ultralytics has no DirectML option: for an ONNX model it picks CUDA, CoreML or Windows ML
    and otherwise falls back to CPU. So we export to ONNX once and pin the providers of the
    ONNX Runtime session ourselves. Counts match the PyTorch CPU run exactly (checked on 512 images).
    """
    import onnxruntime as ort
    from ultralytics import YOLO

    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise SystemExit("DirectML not available. Run: pip uninstall -y onnxruntime && "
                         "pip install onnx onnxslim onnxruntime-directml")
    onnx = Path(weights).with_suffix(".onnx")
    if not onnx.exists():
        onnx = Path(YOLO(weights).export(format="onnx", imgsz=imgsz, dynamic=True, simplify=True))
    session = ort.InferenceSession
    ort.InferenceSession = lambda path, sess_options=None, providers=None, **kw: session(
        path, sess_options, providers=["DmlExecutionProvider", "CPUExecutionProvider"], **kw)
    return YOLO(str(onnx), task="detect")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26m.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=8)  # fastest on RTX 3050 4 GB (fp32)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--samples", type=int, default=40, help="annotated images to save")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda", "dml"], default="auto",
                    help="auto = CUDA if available, else CPU; dml = DirectML (AMD/Intel GPU on Windows)")
    args = ap.parse_args()

    if args.device == "dml":
        # ultralytics would otherwise install the CPU-only 'onnxruntime' over onnxruntime-directml
        os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO

    imgs = pd.read_csv(IN, parse_dates=["captured_at"])
    imgs = imgs[imgs.keep].reset_index(drop=True)
    if args.limit:
        imgs = imgs.head(args.limit)

    tag = Path(args.model).stem  # keep outputs of different models apart
    out = OUT if args.model == "yolo26m.pt" else OUT.with_name(f"detections_{tag}.csv")
    raw_out = ROOT / "data" / "interim" / f"detections_{tag}.partial.csv"
    boxes_out = BOXES.with_name(f"boxes_{tag}.csv")
    done = set(pd.read_csv(raw_out).image_id) if raw_out.exists() else set()
    todo = imgs[~imgs.image_id.isin(done)]
    print(f"{len(imgs):,} kept images, {len(done):,} already done, {len(todo):,} to go")

    rng = np.random.default_rng(0)
    sample_ids = set(rng.choice(imgs.image_id, min(args.samples, len(imgs)), replace=False))
    SAMPLES.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda: no CUDA GPU found (AMD/Intel on Windows: use --device dml)")
    if args.device == "dml":
        model, device = load_dml(args.model, args.imgsz), "cpu"  # "cpu" = host arrays; DirectML runs the model
    else:
        model = YOLO(args.model)
        device = 0 if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    print(f"model={args.model} device={args.device if args.device == 'dml' else device}")

    for start in range(0, len(todo), CHUNK):
        chunk = todo.iloc[start:start + CHUNK]
        frames = [load_bgr(ROOT / p) for p in chunk.image_path]
        # Slice batches ourselves: given a list of arrays, ultralytics runs the whole
        # list as ONE batch (ignores `batch`), which overflows a 4 GB GPU and crawls.
        results = []
        for i in range(0, len(frames), args.batch):
            results += model.predict(frames[i:i + args.batch], imgsz=args.imgsz,
                                     conf=args.conf, classes=list(CLASSES),
                                     device=device, verbose=False)
        rows, boxes = [], []
        for img_id, cam, r in zip(chunk.image_id, chunk.camera_id, results):
            row, b = summarise(r, img_id)
            rows.append(row)
            boxes += b
            if img_id in sample_ids:
                Image.fromarray(r.plot()[:, :, ::-1]).save(SAMPLES / f"{cam}_{img_id}.jpg")

        pd.DataFrame(rows).to_csv(raw_out, mode="a", header=not raw_out.exists(), index=False)
        pd.DataFrame(boxes, columns=["image_id", "cls", "conf", "x1", "y1", "x2", "y2"]).to_csv(
            boxes_out, mode="a", header=not boxes_out.exists(), index=False)
        print(f"  {min(start + CHUNK, len(todo)):,}/{len(todo):,}", flush=True)

    det = pd.read_csv(raw_out).drop_duplicates("image_id")
    meta = imgs[["image_id", "camera_id", "captured_at", "brightness", "is_night", "is_low_light"]]
    det = meta.merge(det, on="image_id")
    det.to_csv(out, index=False)

    print(f"\n-> {out.relative_to(ROOT)} ({len(det):,} rows)")
    print(det[["n_vehicle", "n_car", "n_motorcycle", "n_bus", "n_truck", "n_person",
               "congestion_idx"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
