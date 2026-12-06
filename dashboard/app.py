"""Bangkok CCTV traffic dashboard.

    streamlit run dashboard/app.py

Reads data/warehouse.duckdb (src/integrate.py) and reports/tables (src/analysis.py).
"""
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "warehouse.duckdb"
TAB = ROOT / "reports" / "tables"
BOXES = ROOT / "data" / "interim" / "boxes_flagged.csv"  # YOLO boxes + is_parked (src/parked.py)
IMAGES = ROOT / "data" / "interim" / "images_clean.csv"

PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
CLS_COLOR = {"car": PAL[0], "motorcycle": PAL[1], "bus": PAL[2], "truck": PAL[3], "person": PAL[4]}
PARKED_COLOR = "#9a9a9a"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CAVEAT = ("Counts are YOLO26m detections on 352×288 frames, not yet checked against hand counts; "
          "vehicles parked in the same spot for 30+ min are excluded. "
          "Night counts are probably undercounts. PM2.5 is modelled (CAMS), not measured.")

st.set_page_config(page_title="Bangkok CCTV Traffic", page_icon="🚦", layout="wide")


@st.cache_data
def load():
    con = duckdb.connect(str(DB), read_only=True)
    ch = con.sql("SELECT * FROM camera_hour").df()
    cam = con.sql("SELECT * FROM dim_camera").df()
    traffy = con.sql("SELECT * FROM fact_traffy").df()
    con.close()
    for df in (ch, cam, traffy):
        if "camera_id" in df:
            df["camera_id"] = df["camera_id"].astype(str)
    ch["hour_ts"] = pd.to_datetime(ch["hour_ts"])
    ch["date"] = pd.to_datetime(ch["date"]).dt.date
    cam["label"] = cam.camera_id + " · " + cam.name_en.str.strip().str[:60]
    clusters = pd.read_csv(TAB / "camera_clusters.csv", dtype={"camera_id": str})
    cam = cam.merge(clusters[["camera_id", "cluster", "cluster_name"]], on="camera_id", how="left")
    return ch, cam, traffy


@st.cache_data
def table(name):
    return pd.read_csv(TAB / f"{name}.csv")


@st.cache_data
def camera_images(camera_id):
    q = f"""SELECT i.image_id, i.image_path, i.captured_at, f.n_vehicle, f.n_parked, f.brightness
            FROM read_csv_auto('{IMAGES.as_posix()}') i
            JOIN read_csv_auto('{(ROOT / 'data/processed/detections.csv').as_posix()}') f USING (image_id)
            WHERE CAST(i.camera_id AS VARCHAR) = '{camera_id}' AND i.keep
            ORDER BY i.captured_at"""
    return duckdb.sql(q).df()


def boxes_for(image_id):
    return duckdb.sql(f"SELECT * FROM read_csv_auto('{BOXES.as_posix()}') WHERE image_id = {int(image_id)}").df()


def draw_boxes(path, boxes):
    im = Image.open(ROOT / path).convert("RGB")
    scale = 2  # frames are tiny (352x288); upscale so boxes are readable
    im = im.resize((im.width * scale, im.height * scale))
    d = ImageDraw.Draw(im)
    for b in boxes.itertuples():
        xy = [b.x1 * im.width, b.y1 * im.height, b.x2 * im.width, b.y2 * im.height]
        if b.is_parked:  # grey + "P" so parked cars are visibly not counted
            d.rectangle(xy, outline=PARKED_COLOR, width=2)
            d.text((xy[0] + 3, xy[1] + 2), "P", fill=PARKED_COLOR)
        else:
            d.rectangle(xy, outline=CLS_COLOR.get(b.cls, "#ffffff"), width=2)
    return im


@st.cache_data
def road_lines():
    """Main-road polylines from the OSM scrape, as lon/lat arrays with None breaks."""
    import json
    els = json.loads((ROOT / "data" / "external" / "osm_raw.json").read_text(encoding="utf-8"))
    out = {}
    for group, kinds in {"major": {"motorway", "trunk", "primary"}, "minor": {"secondary"}}.items():
        lon, lat = [], []
        for e in els:
            if e.get("tags", {}).get("highway") in kinds and "geometry" in e:
                lon += [p["lon"] for p in e["geometry"]] + [None]
                lat += [p["lat"] for p in e["geometry"]] + [None]
        out[group] = (lon, lat)
    return out


def road_map(h=520):
    """SVG map (no WebGL / tiles needed) with Bangkok main roads as the background."""
    fig = go.Figure()
    for group, (color, width) in {"minor": ("#c9c8c2", 0.6), "major": ("#9a9992", 1.1)}.items():
        lon, lat = road_lines()[group]
        fig.add_scatter(x=lon, y=lat, mode="lines", line=dict(color=color, width=width),
                        hoverinfo="skip", showlegend=False)
    fig.update_xaxes(visible=False, range=[cam.lon.min() - 0.01, cam.lon.max() + 0.01])
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1.03)  # 1/cos(13.75°)
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.02), hovermode="closest")
    return fig


def style(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="",
                      font=dict(size=13), hoverlabel=dict(font_size=13))
    return fig


ch, cam, traffy = load()
CLUSTER_COLOR = {n: PAL[int(c)] for c, n in cam[["cluster", "cluster_name"]].drop_duplicates().values}

st.title("Bangkok CCTV Traffic, 25–31 Aug 2026")
st.caption(f"100 BMA cameras · {ch.n_images.sum():,} usable frames, one every ~10 min, 06:00–21:00 · {CAVEAT}")

tab_map, tab_cam, tab_pat, tab_wx, tab_anom = st.tabs(
    ["City map", "Camera detail", "Patterns", "Weather & air", "Anomalies"])

# ------------------------------------------------------------------ map
with tab_map:
    c1, c2, c3 = st.columns([1.2, 2, 1.2])
    dates = sorted(ch.date.unique())
    mode = c1.radio("Show", ["Selected hour", "Weekly average"], horizontal=True)
    day = c2.select_slider("Day", options=dates, value=dates[2],
                           format_func=lambda d: pd.Timestamp(d).strftime("%a %d %b"),
                           disabled=mode != "Selected hour")
    hour = c3.slider("Hour", 6, 21, 17, disabled=mode != "Selected hour")
    if mode == "Selected hour":
        snap = ch[(ch.date == day) & (ch.hour == hour)]
    else:
        snap = ch
    agg = snap.groupby("camera_id").agg(vehicles=("vehicles", "mean"), congestion=("congestion", "mean"),
                                        rain=("precipitation", "mean")).reset_index()
    m = cam.merge(agg, on="camera_id", how="left")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cameras reporting", f"{agg.camera_id.nunique()} / 100")
    k2.metric("Vehicles per frame", f"{agg.vehicles.mean():.1f}")
    top = m.loc[m.vehicles.idxmax()] if agg.size else None
    k3.metric("Busiest camera", f"{top.vehicles:.0f} veh" if top is not None else "–",
              top.name_en.strip()[:40] if top is not None else None, delta_color="off", delta_arrow="off")
    k4.metric("Mean rain", f"{agg.rain.mean():.1f} mm/h")

    mm = m.dropna(subset=["vehicles"]).sort_values("vehicles")
    fig = road_map(600)
    fig.add_scatter(x=mm.lon, y=mm.lat, mode="markers", showlegend=False,
                    marker=dict(size=7 + mm.vehicles.clip(0, 20) * 0.8, color=mm.vehicles,
                                colorscale="Blues", cmin=0, cmax=20, line=dict(color="white", width=1.5),
                                colorbar=dict(title="vehicles<br>per frame")),
                    customdata=mm[["name_en", "vehicles", "congestion", "road_class", "district"]],
                    hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]:.1f} vehicles/frame"
                                  "<br>congestion %{customdata[2]:.2f}<br>%{customdata[3]} · "
                                  "%{customdata[4]}<extra></extra>")
    fig.update_layout(title="Cameras sized and coloured by vehicles per frame")
    st.plotly_chart(fig, use_container_width=True)
    if mode == "Selected hour" and len(agg) < 50:
        st.warning(f"Only {len(agg)} cameras sent images for this hour (collection gap).")

# --------------------------------------------------------------- camera
with tab_cam:
    busiest = ch.groupby("camera_id").vehicles.mean().sort_values(ascending=False).index
    labels = {str(c): str(l) for c, l in cam.set_index("camera_id").loc[busiest, "label"].items()}
    pick = st.selectbox("Camera (sorted busiest first)", list(labels), format_func=labels.get)
    info = cam.set_index("camera_id").loc[pick]
    st.caption(f"{info.name_th} · {info.detail_th} · district {info.district} · road: {info.road_class}"
               f" ({info.road_name or 'unnamed'}, {info.max_lanes or '?'} lanes) · cluster: {info.cluster_name}")

    d = ch[ch.camera_id == pick].sort_values("hour_ts")
    left, right = st.columns([2, 1])
    # break the line overnight (no frames 21:00-06:00)
    full = pd.date_range(d.hour_ts.min().normalize(), d.hour_ts.max().normalize() + pd.Timedelta(hours=23), freq="h")
    dd = d.set_index("hour_ts").reindex(full)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.06)
    fig.add_scatter(x=dd.index, y=dd.vehicles, name="vehicles per frame", mode="lines+markers",
                    line=dict(color=PAL[0], width=2), marker=dict(size=5), connectgaps=False, row=1, col=1)
    fig.add_bar(x=dd.index, y=dd.precipitation, name="rain (mm/h)", marker_color=PAL[2], row=2, col=1)
    fig.update_yaxes(title_text="vehicles", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(title_text="rain mm/h", rangemode="tozero", row=2, col=1)
    fig.update_layout(title="Vehicles through the week, with rain below", showlegend=False)
    left.plotly_chart(style(fig, 400), use_container_width=True)

    prof = d.groupby(["is_weekend", "hour"]).vehicles.mean().reset_index()
    prof["day type"] = prof.is_weekend.map({False: "weekday", True: "weekend"})
    fig = px.line(prof, x="hour", y="vehicles", color="day type", markers=True,
                  color_discrete_sequence=PAL, title="Average by hour")
    right.plotly_chart(style(fig, 380), use_container_width=True)

    mix = d[["cars", "motorcycles", "buses", "trucks"]].mean()
    imgs = camera_images(pick)
    st.subheader("Frames with YOLO boxes")
    if imgs.empty:
        st.info("No usable frames for this camera.")
    else:
        idx = st.slider("Frame", 0, len(imgs) - 1, int(imgs.n_vehicle.idxmax()),
                        help="Starts on the frame with the most vehicles")
        row = imgs.iloc[idx]
        b = boxes_for(row.image_id)
        a, c = st.columns([1.3, 1])
        a.image(draw_boxes(row.image_path, b), use_container_width=True,
                caption=f"{pd.Timestamp(row.captured_at):%a %d %b %H:%M} · {int(row.n_vehicle)} moving vehicles"
                        f" · {int(row.n_parked)} parked (grey, not counted)")
        c.markdown("**Box colours** " + " · ".join(
            f"<span style='color:{v}'>■</span> {k}" for k, v in {**CLS_COLOR, "parked": PARKED_COLOR}.items()),
            unsafe_allow_html=True)
        c.dataframe(b.groupby("cls").agg(count=("conf", "size"), parked=("is_parked", "sum"),
                                         mean_conf=("conf", "mean")).round(2),
                    use_container_width=True)
        c.markdown("**Weekly vehicle mix at this camera**")
        c.dataframe(mix.round(2).rename("per frame"), use_container_width=True)

# ------------------------------------------------------------- patterns
with tab_pat:
    hm = ch.pivot_table(index="day_name", columns="hour", values="vehicles", aggfunc="mean")
    ncam = ch.pivot_table(index="day_name", columns="hour", values="camera_id", aggfunc="nunique")
    hm = hm.where(ncam >= 50).reindex([x for x in DAYS if x in hm.index])
    fig = px.imshow(hm, color_continuous_scale="Blues", aspect="auto", text_auto=".1f",
                    labels=dict(x="hour", y="", color="vehicles"),
                    title="Vehicles per frame by day and hour (blank = fewer than 50 cameras reporting)")
    st.plotly_chart(style(fig, 380), use_container_width=True)

    l, r = st.columns(2)
    prof = table("eda_profile_weekday_weekend").melt("hour", var_name="day type", value_name="vehicles")
    fig = px.line(prof, x="hour", y="vehicles", color="day type", markers=True,
                  color_discrete_sequence=PAL, title="City-wide hourly profile")
    l.plotly_chart(style(fig), use_container_width=True)

    rc = table("eda_road_class").sort_values("vehicles")
    fig = px.bar(rc, x="vehicles", y="road_class", orientation="h", text="cameras",
                 color_discrete_sequence=PAL, title="Vehicles per frame by OSM road class (label = cameras)")
    fig.update_traces(texttemplate="%{text} cams", textposition="outside", cliponaxis=False)
    r.plotly_chart(style(fig), use_container_width=True)

    st.subheader("Camera clusters (weekday hourly shape)")
    sil = table("cluster_silhouette").iloc[:, 1]
    st.caption(f"KMeans on each camera's z-scored weekday profile. Best k by silhouette = "
               f"{cam.cluster.nunique()} (score {sil.max():.2f}, so the split is soft, not crisp).")
    wd = ch[~ch.is_weekend]
    z = wd.groupby(["camera_id", "hour"]).vehicles.mean().reset_index()
    z["z"] = z.groupby("camera_id").vehicles.transform(lambda s: (s - s.mean()) / (s.std() or 1))
    z = z.merge(cam[["camera_id", "cluster_name"]], on="camera_id")
    cent = z.groupby(["cluster_name", "hour"]).z.mean().reset_index()
    l, r = st.columns(2)
    fig = px.line(cent, x="hour", y="z", color="cluster_name", markers=True, color_discrete_map=CLUSTER_COLOR,
                  title="Cluster centroids (z-score within camera)")
    l.plotly_chart(style(fig), use_container_width=True)
    fig = road_map(420)
    for name, g in cam.groupby("cluster_name"):
        fig.add_scatter(x=g.lon, y=g.lat, mode="markers", name=name, hovertext=g.name_en,
                        hoverinfo="text", marker=dict(size=10, color=CLUSTER_COLOR[name], line=dict(color="white", width=1.5)))
    fig.update_layout(title="Where they are")
    r.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------------------- weather
with tab_wx:
    eff = table("effects_fe_ols")
    v = eff[eff.outcome == "vehicles"].copy()
    v["label"] = v.term + " · " + v["sample"]
    st.subheader("Does rain or the weekend change traffic?")
    st.caption("Fixed-effects regression: vehicles ~ rain + weekend + camera + hour, standard errors "
               "clustered by camera and hour; weekend p from a day-level permutation test (p_day_perm). "
               "Rain = ERA5 precipitation ≥ 1 mm/h, matched to the hour the frames were taken.")
    l, r = st.columns([1.3, 1])
    fig = go.Figure(go.Scatter(x=v.coef, y=v.label, mode="markers",
                               marker=dict(size=11, color=PAL[0]),
                               error_x=dict(type="data", symmetric=False, array=v.ci_high - v.coef,
                                            arrayminus=v.coef - v.ci_low, thickness=2, width=0)))
    fig.add_vline(0, line_color="#52514e", line_width=1)
    fig.update_layout(title="Effect on vehicles per frame (95% CI)", xaxis_title="change in vehicles")
    l.plotly_chart(style(fig, 320), use_container_width=True)
    r.dataframe(v[["term", "sample", "coef", "pct_of_mean", "ci_low", "ci_high", "p"]]
                .rename(columns={"pct_of_mean": "% of mean"}).round(3), hide_index=True,
                use_container_width=True)

    l, r = st.columns(2)
    rh = ch.groupby(["hour", "is_rain"]).vehicles.mean().reset_index()
    rh["condition"] = rh.is_rain.map({True: "raining", False: "dry"})
    fig = px.line(rh, x="hour", y="vehicles", color="condition", markers=True,
                  color_discrete_sequence=[PAL[0], PAL[2]], title="Raw hourly average: rain vs dry")
    l.plotly_chart(style(fig), use_container_width=True)
    gap = table("effects_weekend_gap_by_hour")
    fig = px.bar(gap, x="hour", y="weekend_vs_weekday_pct", color_discrete_sequence=[PAL[1]],
                 title="Weekend vs weekday, % difference by hour")
    fig.update_yaxes(title="% difference")
    r.plotly_chart(style(fig), use_container_width=True)

    st.subheader("Traffic and air quality")
    city = ch.groupby("hour_ts").agg(vehicles=("vehicles", "mean"), pm2_5=("pm2_5", "mean"),
                                      cams=("camera_id", "nunique"))
    city.loc[city.cams < 50, "vehicles"] = None  # collection gaps
    city = city.reindex(pd.date_range(city.index.min(), city.index.max(), freq="h"))  # breaks overnight
    city = city.rename_axis("hour_ts").reset_index()
    l, r = st.columns(2)
    fig = px.line(city, x="hour_ts", y="vehicles", color_discrete_sequence=[PAL[0]],
                  title="City-wide vehicles per frame")
    fig.update_traces(connectgaps=False)
    l.plotly_chart(style(fig, 300), use_container_width=True)
    fig = px.line(city, x="hour_ts", y="pm2_5", color_discrete_sequence=[PAL[1]],
                  title="City-wide PM2.5 (µg/m³, CAMS model)")
    r.plotly_chart(style(fig, 300), use_container_width=True)
    corr = table("pm25_traffic_corr")
    st.caption("Correlation with vehicles after removing the daily hour-of-day cycle: "
               + ", ".join(f"{x.pollutant} lag {x.lag_h} h r={x.r_hour_adjusted:+.2f}"
                           for x in corr.itertuples() if x.pollutant == "pm2_5")
               + ". Essentially no link at this resolution.")

# ------------------------------------------------------------ anomalies
with tab_anom:
    an = pd.read_csv(TAB / "anomalies.csv", dtype={"camera_id": str}, parse_dates=["hour_ts"])
    stats = table("anomaly_vs_traffy_rain")
    st.caption("A camera-hour is anomalous when its count is more than 3.5 robust z-scores away from that "
               "camera's median for the same hour and day type (weekday/weekend). Hours with < 4 frames are skipped.")
    k = st.columns(3)
    for col, (_, s) in zip(k, stats.iterrows()):
        col.metric(f"{s.anomaly} hours", f"{int(s.hours):,}",
                   f"Traffy nearby {s.traffy_rate:.1%} · rain {s.rain_rate:.1%}", delta_color="off",
                   delta_arrow="off")
    kind = st.radio("Type", ["high", "low"], horizontal=True)
    sub = an[an.anomaly == kind]
    sub = sub.sort_values("z", ascending=kind == "low")
    st.dataframe(sub[["name_en", "hour_ts", "vehicles", "expected", "z", "precipitation",
                      "traffy_reports", "n_images"]], hide_index=True, use_container_width=True, height=320)
    per_cam = sub.groupby("name_en").size().sort_values().tail(10)
    fig = px.bar(per_cam, orientation="h", color_discrete_sequence=[PAL[0] if kind == "high" else PAL[1]],
                 title=f"Cameras with the most '{kind}' hours")
    fig.update_layout(showlegend=False, yaxis_title="", xaxis_title="hours")
    st.plotly_chart(style(fig, 360), use_container_width=True)

    near = traffy[traffy.dist_m <= 500]
    st.subheader("Traffy Fondue reports within 500 m of a camera")
    st.caption(f"{len(near):,} of {len(traffy):,} reports in the week are within 500 m of a camera.")
    all_cats = sorted(traffy.category.unique())
    cat_color = {c: (PAL + ["#6250d6", "#e34948", "#52514e"])[1 + i] for i, c in enumerate(all_cats)}
    cats = st.multiselect("Categories", all_cats, default=["traffic", "flood"])
    t = traffy[traffy.category.isin(cats)]
    fig = road_map(560)
    for name, g in t.groupby("category"):
        fig.add_scatter(x=g.lon, y=g.lat, mode="markers", name=f"{name} ({len(g):,})",
                        hovertext=g.district, hoverinfo="text",
                        marker=dict(size=5, color=cat_color[name], opacity=0.55))
    fig.add_scatter(x=cam.lon, y=cam.lat, mode="markers", name="camera", hovertext=cam.name_en,
                    hoverinfo="text", marker=dict(size=9, color=PAL[0], symbol="square",
                                                  line=dict(color="white", width=1.5)))
    fig.update_yaxes(range=[cam.lat.min() - 0.02, cam.lat.max() + 0.02])
    st.plotly_chart(fig, use_container_width=True)
