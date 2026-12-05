"""Step 9: Insights — the extra evidence behind reports/INSIGHTS.md.

    python src/insights.py

Writes reports/tables/insight_*.csv and reports/figures/insight_*.png.
Needs the warehouse (src/integrate.py) and images_clean.csv (src/clean.py).
"""
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / "reports" / "figures", ROOT / "reports" / "tables"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK2, GRID = "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "font.family": ["Tahoma", "DejaVu Sans"],  # Tahoma has Thai glyphs on Windows
})


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(ROOT / "data" / "warehouse.duckdb"), read_only=True)
    ch = con.sql("SELECT * FROM camera_hour").df()
    cam = con.sql("SELECT * FROM dim_camera").df()
    tr = con.sql("SELECT * FROM fact_traffy").df()
    con.close()

    # 1. camera coverage vs where people complain about traffic
    t = tr[tr.category == "traffic"]
    cov = t.groupby("district").agg(traffic_reports=("ticket_id", "size"),
                                    median_dist_to_camera_m=("dist_m", "median"),
                                    share_within_500m=("dist_m", lambda s: (s <= 500).mean()))
    cov["cameras"] = cov.index.map(cam.district.value_counts()).fillna(0).astype(int)
    cov = cov.sort_values("traffic_reports", ascending=False)
    cov.round(3).to_csv(TAB / "insight_coverage_by_district.csv", encoding="utf-8-sig")
    print(f"traffic complaints within 500 m of a camera: {(t.dist_m <= 500).mean():.1%} (n={len(t)})")

    top = cov.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    colors = [PAL[1] if c == 0 else PAL[0] for c in top.cameras]
    ax.barh(top.index, top.traffic_reports, color=colors, height=0.65)
    for y, (n, c) in enumerate(zip(top.traffic_reports, top.cameras)):
        ax.text(n + 1, y, f"{c} cams", va="center", fontsize=8, color=INK2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Traffy 'traffic' complaints, 25–31 Aug")
    ax.set_title("Districts with the most traffic complaints (orange = no camera in dataset)")
    fig.savefig(FIG / "insight_coverage_gap.png"); plt.close(fig)

    # 2. when frames go blank
    q = pd.read_csv(ROOT / "data" / "interim" / "images_clean.csv", parse_dates=["captured_at"])
    blank = q[q.is_blank].captured_at.dt.hour.value_counts().reindex(range(6, 22), fill_value=0)
    frozen = q[q.is_frozen].camera_id.value_counts().head(6)
    pd.DataFrame({"blank_frames": blank}).to_csv(TAB / "insight_blank_by_hour.csv")
    frozen.rename("frozen_frames").to_csv(TAB / "insight_frozen_cameras.csv")
    print(f"blank frames in the 07:00 hour: {blank[7]} of {blank.sum()} ({blank[7] / blank.sum():.0%})")

    # 3. detection blind spots: motorcycle share by hour
    mh = ch.groupby("hour")[["motorcycles", "vehicles"]].sum()
    share = (mh.motorcycles / mh.vehicles).rename("motorcycle_share")
    share.round(3).to_csv(TAB / "insight_motorcycle_share_by_hour.csv")
    print(f"motorcycle share: day {share.loc[7:17].mean():.1%}, after 19:00 {share.loc[19:].mean():.1%}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    axes[0].bar(blank.index, blank.values, color=PAL[0], width=0.7)
    axes[0].set_title("Blank (all-white) frames by hour"); axes[0].set_xlabel("hour")
    axes[0].grid(axis="x", visible=False)
    axes[1].plot(share.index, 100 * share.values, color=PAL[1], lw=2, marker="o", ms=4)
    axes[1].set_ylim(0, None); axes[1].set_ylabel("% of detected vehicles")
    axes[1].set_title("Motorcycle share of detections"); axes[1].set_xlabel("hour")
    fig.savefig(FIG / "insight_data_blind_spots.png"); plt.close(fig)

    # 4. rain intensity bins (raw means; the FE model is in effects_fe_ols.csv)
    bins = pd.cut(ch.precipitation, [-1, 0.1, 1, 5, 100], labels=["dry", "<1 mm", "1–5 mm", "≥5 mm"])
    rb = ch.groupby(bins, observed=True).agg(camera_hours=("vehicles", "size"),
                                              vehicles=("vehicles", "mean"),
                                              congestion=("congestion", "mean"))
    rb.round(3).to_csv(TAB / "insight_rain_bins.csv")

    # 5. what about a camera's surroundings predicts its traffic? (Spearman, n=100)
    cm = ch.groupby("camera_id").vehicles.mean().rename("vehicles").reset_index().merge(cam, on="camera_id")
    cols = ["max_lanes", "n_school", "n_mall", "n_market", "n_hospital", "n_rail_station",
            "n_bus_stop", "traffy_traffic_500m"]
    rho = pd.Series({c: cm[c].corr(cm.vehicles, method="spearman") for c in cols}, name="spearman_rho")
    rho.round(3).to_csv(TAB / "insight_context_correlation.csv")
    print("context vs vehicles (rho):", rho.round(2).to_dict())

    # 6. peak hour per camera on weekdays — how spread out are the peaks?
    wd = ch[~ch.is_weekend].groupby(["camera_id", "hour"]).vehicles.mean().reset_index()
    peak = wd.loc[wd.groupby("camera_id").vehicles.idxmax()]
    peak.hour.value_counts().sort_index().rename("cameras").to_csv(TAB / "insight_peak_hour_count.csv")
    print("weekday peak hour per camera:", peak.hour.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
