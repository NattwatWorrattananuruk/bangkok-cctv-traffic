"""Run the whole pipeline end-to-end, in order.

    python run_pipeline.py                      # everything (data must be in data/raw)
    python run_pipeline.py --download           # first download the dataset from Drive
    python run_pipeline.py --from integrate     # resume from a step
    python run_pipeline.py --only scrape_osm    # a single step

Every step reads the previous step's files and is safe to rerun.
detect resumes where it stopped; osm reuses data/external/osm_raw.json if present.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DRIVE_URL = "https://drive.google.com/drive/folders/1k2-KxXe4wbDmFGcGXI-pK7TdSXjBHTni"

STEPS = [  # (name, script, what it does)
    ("ingest", "src/ingest.py", "index raw images"),
    ("clean", "src/clean.py", "flag corrupt / blank / frozen images"),
    ("detect", "src/detect.py", "YOLO26m vehicle counts (GPU, ~30 min)"),
    ("parked", "src/parked.py", "drop vehicles parked in the same spot >= 30 min"),
    ("scrape_weather", "src/scrape/open_meteo.py", "Open-Meteo weather + air quality"),
    ("scrape_traffy", "src/scrape/traffy.py", "Traffy Fondue complaints"),
    ("scrape_osm", "src/scrape/osm.py", "OpenStreetMap road context"),
    ("integrate", "src/integrate.py", "build DuckDB warehouse"),
    ("analysis", "src/analysis.py", "EDA, clustering, effects, anomalies, forecast -> reports/"),
    ("insights", "src/insights.py", "evidence tables/figures for reports/INSIGHTS.md"),
]
NAMES = [s[0] for s in STEPS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=NAMES, default=NAMES[0])
    ap.add_argument("--only", choices=NAMES)
    ap.add_argument("--download", action="store_true", help="download + unzip dataset first")
    args = ap.parse_args()

    steps = [s for s in STEPS if s[0] == args.only] if args.only else STEPS[NAMES.index(args.start):]
    if args.download:
        print("== download")
        subprocess.run([sys.executable, "src/download.py", DRIVE_URL], cwd=ROOT, check=True)

    t0 = time.time()
    for name, script, what in steps:
        print(f"\n== {name}: {what}", flush=True)
        t = time.time()
        r = subprocess.run([sys.executable, script], cwd=ROOT,
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        if r.returncode:
            sys.exit(f"!! step '{name}' failed — fix it, then: python run_pipeline.py --from {name}")
        print(f"   ({time.time() - t:.0f}s)")
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
