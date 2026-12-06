"""Step 5+6: Integrate all sources into a DuckDB warehouse (star schema).

    python src/integrate.py

Input : data/processed/detections.csv, data/interim/images_clean.csv,
        data/raw/cctv_info.csv, data/external/*.csv
Output: data/warehouse.duckdb
          dim_camera   one row per camera: location, OSM road context, district,
                       Traffy complaints nearby, image keep-rate
          dim_time     one row per hour in the study period
          fact_image   one row per kept image (YOLO counts, parked vehicles removed)
          fact_weather camera x hour (Open-Meteo ERA5)
          fact_air     camera x hour (Open-Meteo CAMS)
          fact_traffy  one row per complaint, with nearest camera + distance
          camera_hour  VIEW: analysis-ready camera x hour table joining all of the above
        data/processed/camera_hour.csv  (same view, for Power BI / Excel / Streamlit)

Join key between images and hourly sources: (camera_id, hour_ts) where
hour_ts = captured_at floored to the hour, all in local Bangkok time.
Exception: precipitation is joined at hour_ts + 1h (Open-Meteo stamps each hour's rain
total at the END of the hour).
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
DB = ROOT / "data" / "warehouse.duckdb"
CSV_OUT = ROOT / "data" / "processed" / "camera_hour.csv"

RAIN_MM = 1.0          # ERA5 drizzles almost every hour; >= 1 mm/h counts as rain
NEAR_M = 500           # Traffy complaints within this distance belong to a camera
RUSH = [(7, 9), (16, 19)]  # weekday rush hours, [start, end)


def metres_matrix(lat_a, lon_a, lat_b, lon_b):
    """Pairwise equirectangular distances (len(a) x len(b)) in metres."""
    k = 111_320
    dlat = (lat_a[:, None] - lat_b[None, :]) * k
    dlon = (lon_a[:, None] - lon_b[None, :]) * k * np.cos(np.radians(lat_a[:, None]))
    return np.hypot(dlat, dlon)


def load():
    det = pd.read_csv(ROOT / "data" / "processed" / "detections.csv", parse_dates=["captured_at"])
    imgs = pd.read_csv(ROOT / "data" / "interim" / "images_clean.csv", parse_dates=["captured_at"])
    info = pd.read_csv(ROOT / "data" / "raw" / "cctv_info.csv")
    osm = pd.read_csv(EXT / "osm_camera_context.csv")
    weather = pd.read_csv(EXT / "weather_hourly.csv", parse_dates=["time"])
    air = pd.read_csv(EXT / "air_quality_hourly.csv", parse_dates=["time"])
    traffy = pd.read_csv(EXT / "traffy_reports.csv", parse_dates=["reported_at"])
    return det, imgs, info, osm, weather, air, traffy


def build_traffy(traffy: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    d = metres_matrix(traffy.lat.values, traffy.lon.values, info.latitude.values, info.longitude.values)
    nearest = d.argmin(axis=1)
    out = traffy.copy()
    out["nearest_camera_id"] = info.camera_id.values[nearest]
    out["dist_m"] = d[np.arange(len(d)), nearest].round(0)
    out["hour_ts"] = out.reported_at.dt.floor("h")
    return out


def build_dim_camera(info, osm, imgs, traffy) -> pd.DataFrame:
    cam = info.rename(columns={"location": "name_th", "location_detail": "detail_th",
                               "location_en": "name_en", "location_detail_en": "detail_en",
                               "latitude": "lat", "longitude": "lon"}).drop(columns=["ip_address"])
    cam = cam.merge(osm, on="camera_id", how="left")

    # district comes from OSM admin boundaries (src/scrape/osm.py, Nominatim)
    d = metres_matrix(cam.lat.values, cam.lon.values, traffy.lat.values, traffy.lon.values)
    near = d <= NEAR_M
    cam["traffy_500m"] = near.sum(axis=1)
    for cat in ["traffic", "road", "flood"]:
        cam[f"traffy_{cat}_500m"] = (near & (traffy.category.values == cat)[None, :]).sum(axis=1)

    q = imgs.groupby("camera_id").agg(n_images=("image_id", "size"), keep_rate=("keep", "mean"))
    return cam.merge(q.reset_index(), on="camera_id", how="left")


def build_dim_time(start, end) -> pd.DataFrame:
    hours = pd.date_range(start.floor("h"), end.floor("h"), freq="h")
    t = pd.DataFrame({"hour_ts": hours})
    t["date"] = t.hour_ts.dt.date
    t["hour"] = t.hour_ts.dt.hour
    t["weekday"] = t.hour_ts.dt.day_of_week      # 0 = Monday
    t["day_name"] = t.hour_ts.dt.day_name()
    t["is_weekend"] = t.weekday >= 5
    in_rush = np.zeros(len(t), dtype=bool)
    for a, b in RUSH:
        in_rush |= t.hour.between(a, b - 1)
    t["is_rush_hour"] = in_rush & ~t.is_weekend
    t["time_of_day"] = pd.cut(t.hour, [-1, 5, 9, 15, 18, 23],
                              labels=["night", "morning", "midday", "evening", "night_late"]).astype(str)
    return t


def main():
    det, imgs, info, osm, weather, air, traffy = load()

    fact_image = det.assign(hour_ts=det.captured_at.dt.floor("h"))
    fact_weather = weather.rename(columns={"time": "hour_ts"}).assign(
        is_rain=lambda w: w.precipitation >= RAIN_MM)
    fact_air = air.rename(columns={"time": "hour_ts"})
    fact_traffy = build_traffy(traffy, info)
    dim_camera = build_dim_camera(info, osm, imgs, traffy)
    dim_time = build_dim_time(det.captured_at.min(), det.captured_at.max())

    DB.unlink(missing_ok=True)  # rebuild from scratch every run: idempotent
    con = duckdb.connect(str(DB))
    for name, df in [("dim_camera", dim_camera), ("dim_time", dim_time),
                     ("fact_image", fact_image), ("fact_weather", fact_weather),
                     ("fact_air", fact_air), ("fact_traffy", fact_traffy)]:
        con.register("tmp", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM tmp")
        con.unregister("tmp")

    con.execute(f"""
        CREATE VIEW camera_hour AS
        WITH img AS (
            SELECT camera_id, hour_ts,
                   count(*)                AS n_images,
                   avg(n_vehicle)          AS vehicles,
                   avg(n_car)              AS cars,
                   avg(n_motorcycle)       AS motorcycles,
                   avg(n_bus)              AS buses,
                   avg(n_truck)            AS trucks,
                   avg(congestion_idx)     AS congestion,
                   max(n_vehicle)          AS vehicles_max,
                   avg(n_vehicle_all)      AS vehicles_all,
                   avg(n_parked)           AS parked,
                   avg(brightness)         AS brightness,
                   bool_or(is_night)       AS is_night
            FROM fact_image GROUP BY ALL
        ),
        tr AS (
            SELECT nearest_camera_id AS camera_id, hour_ts, count(*) AS traffy_reports
            FROM fact_traffy WHERE dist_m <= {NEAR_M} GROUP BY ALL
        )
        SELECT img.*,
               t.date, t.hour, t.weekday, t.day_name, t.is_weekend, t.is_rush_hour,
               p.precipitation, p.is_rain, w.temperature, w.humidity, w.cloud_cover, w.wind_speed,
               a.pm2_5, a.pm10, a.no2, a.co,
               coalesce(tr.traffy_reports, 0) AS traffy_reports,
               c.name_en, c.district, c.road_class, c.max_lanes, c.lat, c.lon
        FROM img
        JOIN dim_time    t USING (hour_ts)
        JOIN dim_camera  c USING (camera_id)
        LEFT JOIN fact_weather w USING (camera_id, hour_ts)
        -- Open-Meteo precipitation at T is the total for (T-1h, T], so frames taken in
        -- hour H..H+59 get the value stamped H+1. Other weather fields are instantaneous.
        LEFT JOIN fact_weather p
               ON p.camera_id = img.camera_id AND p.hour_ts = img.hour_ts + INTERVAL 1 HOUR
        LEFT JOIN fact_air     a USING (camera_id, hour_ts)
        LEFT JOIN tr             USING (camera_id, hour_ts)
        ORDER BY camera_id, hour_ts
    """)

    ch = con.execute("SELECT * FROM camera_hour").df()
    ch.to_csv(CSV_OUT, index=False, encoding="utf-8-sig")

    # --- sanity checks: fail loudly if a join silently dropped data ---
    n_img = con.execute("SELECT sum(n_images) FROM camera_hour").fetchone()[0]
    assert n_img == len(fact_image), f"camera_hour lost images: {n_img} vs {len(fact_image)}"
    for col in ["precipitation", "pm2_5", "district", "road_class"]:
        miss = ch[col].isna().mean()
        print(f"  missing {col:13s} {miss:.1%}")

    for name in ["dim_camera", "dim_time", "fact_image", "fact_weather", "fact_air", "fact_traffy"]:
        print(f"  {name:13s} {con.execute(f'SELECT count(*) FROM {name}').fetchone()[0]:>7,} rows")
    print(f"  {'camera_hour':13s} {len(ch):>7,} rows (view)")
    con.close()
    print(f"-> {DB.relative_to(ROOT)}, {CSV_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
