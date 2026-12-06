"""Step 8: Data Science — analyses on the warehouse (data/warehouse.duckdb).

    python src/analysis.py

Outputs
    reports/figures/*.png      charts for slides / dashboard
    reports/tables/*.csv       result tables (dashboard reads these too)
    reports/analysis_summary.md   key numbers, written for the insights section

Analyses
    1. EDA            day x hour heatmap, weekday vs weekend profile, busiest cameras, road class
    2. Clustering     KMeans on each camera's weekday hourly *shape* (z-scored profile)
    3. Effects        fixed-effects OLS: vehicles ~ rain + weekend + camera FE + hour FE,
                      SEs clustered two-way (camera x hour_ts); repeated on daytime-only.
                      Weekend is constant within a day and there is one Saturday and one
                      Sunday, so its p-value comes from an exact day-level permutation test
    4. Anomalies      robust z-score vs the camera's usual level for that hour/day-type,
                      on camera-hours with >= 4 frames;
                      then: are Traffy complaints more common in anomalous hours?
    5. PM2.5          city-wide hourly traffic vs CAMS PM2.5, lags 0-3 h
    6. Forecast       next-hour vehicles per camera (HistGradientBoosting) vs naive baselines,
                      time split: train 25-29 Aug, test 30-31 Aug

Caveats baked into the summary: counts are YOLO26m on 352x288 frames, not yet validated
by hand counts; night counts are probably undercounts; PM2.5 is modelled (CAMS), not measured.
"""
import itertools
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, silhouette_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "warehouse.duckdb"
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"

# reference palette (light mode), fixed order
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "lines.linewidth": 2,
    "legend.frameon": False,
})
MIN_IMAGES = 4  # camera-hours with fewer frames are too noisy for anomaly z-scores
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
summary: list[str] = []


def say(line=""):
    print(line)
    summary.append(line)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def load():
    con = duckdb.connect(str(DB), read_only=True)
    ch = con.sql("SELECT * FROM camera_hour").df()
    cam = con.sql("SELECT * FROM dim_camera").df()
    con.close()
    ch["hour_ts"] = pd.to_datetime(ch["hour_ts"])
    ch["camera_id"] = ch["camera_id"].astype(str)
    cam["camera_id"] = cam["camera_id"].astype(str)
    return ch, cam


# ---------------------------------------------------------------- 1. EDA
def eda(ch):
    say("## 1. EDA")
    say(f"- camera-hours: {len(ch):,}, cameras: {ch.camera_id.nunique()}, "
        f"mean vehicles per frame: {ch.vehicles.mean():.2f}")

    # day x hour heatmap (city-wide mean)
    hm = ch.pivot_table(index="day_name", columns="hour", values="vehicles", aggfunc="mean")
    hm = hm.reindex([d for d in DAYS if d in hm.index])
    # hide cells where collection was down: Thu 27 Aug 06:00-08:49 had 3 cameras, and its
    # 08:00 cell has every camera but only from the 08:50 round. A cell is a gap when <50
    # cameras reported or frames per camera are under half that hour's usual (relative,
    # because 21:00 always has a single frame)
    ncam = ch.pivot_table(index="day_name", columns="hour", values="camera_id", aggfunc="nunique")
    ncam = ncam.reindex(hm.index)
    nimg = ch.pivot_table(index="day_name", columns="hour", values="n_images", aggfunc="mean")
    nimg = nimg.reindex(hm.index)
    ok = (ncam >= 50) & (nimg >= 0.5 * nimg.median())
    gaps = [f"{d[:3]} {h}:00 ({int(ncam.loc[d, h])} cams, {nimg.loc[d, h]:.1f} frames/cam)"
            for d in hm.index for h in hm.columns if not ok.loc[d, h]]
    hm = hm.where(ok)
    if gaps:
        say(f"- collection gaps hidden from the heatmap: {', '.join(gaps)}")
    fig, ax = plt.subplots(figsize=(9, 3.4))
    cmap = matplotlib.colormaps["Blues"].copy()
    cmap.set_bad("#e4e3df")
    im = ax.imshow(hm.values, aspect="auto", cmap=cmap, vmin=0)
    for d, h in [(i, j) for i in range(hm.shape[0]) for j in range(hm.shape[1]) if np.isnan(hm.values[i, j])]:
        ax.text(h, d, "no data", ha="center", va="center", fontsize=7, color=INK2)
    ax.set_xticks(range(hm.shape[1]), hm.columns)
    ax.set_yticks(range(hm.shape[0]), hm.index)
    ax.grid(False)
    ax.set_xlabel("hour of day")
    ax.set_title("Vehicles per frame, mean across 100 cameras")
    fig.colorbar(im, ax=ax, shrink=0.8, label="vehicles")
    save(fig, "eda_heatmap_day_hour")
    hm.round(2).to_csv(TAB / "eda_heatmap_day_hour.csv")

    # weekday vs weekend profile
    prof = ch.groupby(["is_weekend", "hour"]).vehicles.mean().unstack(0)
    prof.columns = ["weekday", "weekend"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, col in enumerate(prof.columns):
        ax.plot(prof.index, prof[col], color=PAL[i], label=col)
        ax.annotate(col, (prof.index[-1], prof[col].iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", color=INK2)
    ax.set_xlabel("hour of day"); ax.set_ylabel("vehicles per frame")
    ax.set_ylim(bottom=0); ax.legend(loc="upper left")
    ax.set_title("Hourly profile: weekday vs weekend")
    save(fig, "eda_profile_weekday_weekend")
    prof.round(2).to_csv(TAB / "eda_profile_weekday_weekend.csv")
    pk_wd, pk_we = prof.weekday.idxmax(), prof.weekend.idxmax()
    say(f"- weekday peak at {pk_wd}:00 ({prof.weekday.max():.1f}), "
        f"weekend peak at {pk_we}:00 ({prof.weekend.max():.1f})")

    # busiest cameras
    top = (ch.groupby(["camera_id", "name_en"]).vehicles.mean()
             .sort_values(ascending=False).reset_index())
    top.round(2).to_csv(TAB / "eda_camera_ranking.csv", index=False)
    t10 = top.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh([n[:45] for n in t10.name_en], t10.vehicles, color=PAL[0], height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean vehicles per frame")
    ax.set_title("10 busiest cameras")
    save(fig, "eda_top10_cameras")
    say("- busiest: " + "; ".join(f"{r.name_en[:40]} ({r.vehicles:.1f})" for r in top.head(3).itertuples()))

    # road class
    rc = (ch.groupby("road_class").agg(cameras=("camera_id", "nunique"),
                                        vehicles=("vehicles", "mean"),
                                        congestion=("congestion", "mean"))
            .sort_values("vehicles", ascending=False))
    rc.round(3).to_csv(TAB / "eda_road_class.csv")
    say("- by road class: " + ", ".join(f"{k} {v:.1f}" for k, v in rc.vehicles.items()))


# --------------------------------------------------------- 2. clustering
def clustering(ch, cam):
    say("\n## 2. Camera clustering (weekday hourly shape)")
    wd = ch[~ch.is_weekend]
    P = wd.pivot_table(index="camera_id", columns="hour", values="vehicles", aggfunc="mean")
    P = P.interpolate(axis=1, limit_direction="both").dropna()
    Z = P.sub(P.mean(axis=1), axis=0).div(P.std(axis=1).replace(0, 1), axis=0)

    scores = {k: silhouette_score(Z, KMeans(k, n_init=20, random_state=0).fit_predict(Z))
              for k in range(2, 7)}
    k = max(scores, key=scores.get)
    if k > 4:  # keep it explainable / colour-safe
        k = max((kk for kk in scores if kk <= 4), key=scores.get)
    km = KMeans(k, n_init=50, random_state=0).fit(Z)
    lab = pd.Series(km.labels_, index=Z.index, name="cluster")

    # name clusters by where the peak of the centroid sits
    cent = pd.DataFrame(km.cluster_centers_, columns=Z.columns)
    names = {}
    for c, row in cent.iterrows():
        pk = row.idxmax()
        names[c] = ("morning peak" if pk < 11 else "midday peak" if pk < 15
                    else "evening peak" if pk < 19 else "late evening")
    # disambiguate duplicates
    seen = {}
    for c in names:
        seen[names[c]] = seen.get(names[c], 0) + 1
        if list(names.values()).count(names[c]) > 1:
            names[c] = f"{names[c]} {seen[names[c]]}"
    order = sorted(names, key=lambda c: cent.loc[c].idxmax())
    remap = {old: new for new, old in enumerate(order)}
    lab = lab.map(remap)
    names = {remap[c]: n for c, n in names.items()}
    cent.index = cent.index.map(remap); cent = cent.sort_index()

    out = cam[["camera_id", "name_en", "road_class", "lat", "lon"]].merge(
        lab.reset_index(), on="camera_id")
    out["cluster_name"] = out.cluster.map(names)
    out["mean_vehicles"] = out.camera_id.map(ch.groupby("camera_id").vehicles.mean()).round(2)
    out.to_csv(TAB / "camera_clusters.csv", index=False, encoding="utf-8-sig")
    pd.Series(scores).round(3).rename("silhouette").to_csv(TAB / "cluster_silhouette.csv")

    say(f"- k={k} (silhouette {scores[k]:.2f}; tried 2-6: "
        + ", ".join(f"{kk}:{s:.2f}" for kk, s in scores.items()) + ")")
    for c in range(k):
        g = out[out.cluster == c]
        say(f"- cluster {c} '{names[c]}': {len(g)} cameras, mean {g.mean_vehicles.mean():.1f} veh, "
            f"roads {g.road_class.value_counts().to_dict()}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    for c in range(k):
        ax.plot(cent.columns, cent.loc[c], color=PAL[c], label=f"{names[c]} (n={int((lab == c).sum())})")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("hour of day"); ax.set_ylabel("z-score of vehicles (within camera)")
    ax.set_title("Cluster centroids: weekday shape"); ax.legend(loc="lower left", fontsize=8)
    ax = axes[1]
    for c in range(k):
        g = out[out.cluster == c]
        ax.scatter(g.lon, g.lat, s=40, color=PAL[c], edgecolor="white", lw=1.5, label=names[c])
    ax.set_title("Where the clusters are"); ax.set_aspect("equal")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    save(fig, "cluster_profiles_map")
    return out


# ------------------------------------------------------------ 3. effects
def weekend_day_perm(ch: pd.DataFrame, hours=range(9, 21)) -> tuple[float, float, int]:
    """Exact permutation test with the DAY as the unit.

    Uses (camera, hour) cells observed on every day, so each day is the mean of the same
    cells. Statistic: mean of the weekend days / mean of the other days - 1. The p-value is
    one-sided (weekend lower) over every way of picking that many days out of the week.
    """
    sub = ch[ch.hour.isin(hours)]
    days = sorted(sub.date.unique())
    cnt = sub.groupby(["camera_id", "hour"]).date.nunique()
    keep = cnt[cnt == len(days)].index
    dm = sub.set_index(["camera_id", "hour"]).loc[keep].groupby("date").vehicles.mean()
    we = sorted(sub.loc[sub.is_weekend, "date"].unique())
    obs = dm[we].mean() / dm.drop(we).mean() - 1
    perms = [dm[list(c)].mean() / dm.drop(list(c)).mean() - 1
             for c in itertools.combinations(days, len(we))]
    return obs, float(np.mean(np.array(perms) <= obs + 1e-12)), len(perms)


def effects(ch):
    say("\n## 3. Rain and weekend effects (fixed-effects OLS, SE clustered by camera x hour_ts)")
    d = ch.assign(rain=ch.is_rain.astype(int), weekend=ch.is_weekend.astype(int))
    rows = []
    for label, sub in [("all hours", d), ("daytime only", d[~d.is_night])]:
        # two-way: cameras share the same hour (rain comes from 9 grid cells city-wide)
        groups = np.column_stack([sub.camera_id.astype("category").cat.codes,
                                  sub.hour_ts.astype("category").cat.codes])
        for y in ["vehicles", "congestion"]:
            m = smf.ols(f"{y} ~ rain + weekend + C(camera_id) + C(hour)", data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": groups})
            base = sub[y].mean()
            for term in ["rain", "weekend"]:
                lo, hi = m.conf_int().loc[term]
                rows.append({"sample": label, "outcome": y, "term": term, "coef": m.params[term],
                             "ci_low": lo, "ci_high": hi, "p": m.pvalues[term],
                             "pct_of_mean": 100 * m.params[term] / base, "n": int(m.nobs)})
    res = pd.DataFrame(rows)
    ratio, p_day, n_perm = weekend_day_perm(ch)
    res["p_day_perm"] = np.where(res.term == "weekend", p_day, np.nan)
    res.round(4).to_csv(TAB / "effects_fe_ols.csv", index=False)
    for r in res[res.outcome == "vehicles"].itertuples():
        say(f"- {r.term:7s} [{r.sample}]: {r.coef:+.2f} veh/frame ({r.pct_of_mean:+.1f}%), "
            f"95% CI [{r.ci_low:+.2f}, {r.ci_high:+.2f}], p={r.p:.3f}")
    say(f"- weekend, day-level exact permutation test (09:00-20:00, {n_perm} day splits): "
        f"{ratio:+.1%} vs weekdays, one-sided p={p_day:.3f} (smallest possible {1 / n_perm:.3f}). "
        "Use this p for the weekend: the OLS p treats hours of the same day as independent")

    # weekend gap by hour
    gap = d.groupby(["hour", "weekend"]).vehicles.mean().unstack()
    gap = (100 * (gap[1] / gap[0] - 1)).rename("weekend_vs_weekday_pct")
    gap.round(1).to_csv(TAB / "effects_weekend_gap_by_hour.csv")
    say(f"- weekend gap is largest at {gap.idxmin()}:00 ({gap.min():+.0f}%), "
        f"smallest at {gap.idxmax()}:00 ({gap.max():+.0f}%)")

    v = res[(res.outcome == "vehicles")]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ylab = [f"{r.term} · {r.sample}" for r in v.itertuples()]
    ax.errorbar(v.coef, range(len(v)), xerr=[v.coef - v.ci_low, v.ci_high - v.coef],
                fmt="o", color=PAL[0], ms=8, capsize=0, lw=2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(v)), ylab); ax.grid(axis="y", visible=False)
    ax.set_xlabel("change in vehicles per frame (95% CI)")
    ax.set_title("Effect after controlling for camera and hour")
    save(fig, "effects_coefficients")
    return res


# ---------------------------------------------------------- 4. anomalies
def anomalies(ch):
    say(f"\n## 4. Anomalies (robust z vs camera x day-type x hour, camera-hours with >= {MIN_IMAGES} frames)")
    d = ch[ch.n_images >= MIN_IMAGES].copy()
    say(f"- skipped {len(ch) - len(d):,} camera-hours with fewer than {MIN_IMAGES} frames "
        "(21:00 and collection gaps): one frame is too noisy to call an hour unusual")
    key = ["camera_id", "is_weekend", "hour"]
    med = d.groupby(key).vehicles.transform("median")
    # spread per camera (pooled over hours) — per-cell MAD with 2-5 points is too noisy
    dev = (d.vehicles - med).abs()
    mad = dev.groupby(d.camera_id).transform("median").replace(0, np.nan)
    d["expected"] = med
    d["z"] = (d.vehicles - med) / (1.4826 * mad)
    d["anomaly"] = np.select([d.z > 3.5, d.z < -3.5], ["high", "low"], "normal")
    an = d[d.anomaly != "normal"].sort_values("z", ascending=False)
    an[["camera_id", "name_en", "hour_ts", "vehicles", "expected", "z", "anomaly",
        "is_rain", "precipitation", "traffy_reports", "n_images"]].round(2).to_csv(
        TAB / "anomalies.csv", index=False, encoding="utf-8-sig")
    n_hi, n_lo = (d.anomaly == "high").sum(), (d.anomaly == "low").sum()
    say(f"- flagged {n_hi} high and {n_lo} low camera-hours out of {len(d):,} ({(n_hi + n_lo) / len(d):.1%})")

    t = d.groupby("anomaly").agg(hours=("z", "size"),
                                  traffy_rate=("traffy_reports", lambda s: (s > 0).mean()),
                                  rain_rate=("is_rain", "mean"))
    t.round(3).to_csv(TAB / "anomaly_vs_traffy_rain.csv")
    for a, r in t.iterrows():
        say(f"- {a:6s}: {r.hours:5.0f} hours, Traffy report within 500 m in {r.traffy_rate:.1%}, "
            f"raining {r.rain_rate:.1%}")
    say("- top high anomalies: " + "; ".join(
        f"{r.name_en[:30]} {r.hour_ts:%a %d %H:00} ({r.vehicles:.0f} vs {r.expected:.0f})"
        for r in an.head(3).itertuples()))
    return d


# --------------------------------------------------------------- 5. PM2.5
def pm25(ch):
    say("\n## 5. Traffic vs PM2.5 (city-wide hourly, CAMS model)")
    city = ch.groupby("hour_ts").agg(vehicles=("vehicles", "mean"), pm2_5=("pm2_5", "mean"),
                                      no2=("no2", "mean")).sort_index()
    # hours are 06-21 each day, so shift within a day only
    city["date"] = city.index.date
    rows = []
    for lag in range(4):
        lagged = city.groupby("date").vehicles.shift(lag)
        for pol in ["pm2_5", "no2"]:
            ok = lagged.notna()
            # de-trend by hour-of-day so we don't just correlate two daily cycles
            hr = city.index.hour
            a = (lagged - lagged.groupby(hr).transform("mean"))[ok]
            b = (city[pol] - city[pol].groupby(hr).transform("mean"))[ok]
            rows.append({"lag_h": lag, "pollutant": pol, "r_raw": lagged[ok].corr(city[pol][ok]),
                         "r_hour_adjusted": a.corr(b), "n": int(ok.sum())})
    r = pd.DataFrame(rows)
    r.round(3).to_csv(TAB / "pm25_traffic_corr.csv", index=False)
    for x in r.itertuples():
        say(f"- {x.pollutant} vs vehicles lag {x.lag_h} h: r={x.r_raw:+.2f} "
            f"(after removing hour-of-day cycle {x.r_hour_adjusted:+.2f})")

    fig, ax = plt.subplots(figsize=(9, 3.2))
    z = lambda s: (s - s.mean()) / s.std()  # noqa: E731
    x = np.arange(len(city))
    ax.plot(x, z(city.vehicles), color=PAL[0], label="vehicles (z)")
    ax.plot(x, z(city.pm2_5), color=PAL[1], label="PM2.5 (z)")
    ticks = [i for i, ts in enumerate(city.index) if ts.hour == 6]
    ax.set_xticks(ticks, [city.index[i].strftime("%a %d") for i in ticks])
    ax.set_ylabel("standardised"); ax.legend(loc="upper right", ncols=2)
    ax.set_title("City-wide traffic and PM2.5, 06-21 h each day (both indexed to z-scores)")
    save(fig, "pm25_vs_traffic")
    return r


# ------------------------------------------------------------ 6. forecast
def forecast(ch):
    say("\n## 6. Next-hour forecast (HistGradientBoosting)")
    d = ch.sort_values(["camera_id", "hour_ts"]).copy()
    g = d.groupby(["camera_id", "date"]).vehicles
    d["lag1"] = g.shift(1)
    d["lag2"] = g.shift(2)
    d["same_hour_yday"] = d.groupby(["camera_id", "hour"]).vehicles.shift(1)
    d["cam_code"] = d.camera_id.astype("category").cat.codes
    d["date"] = pd.to_datetime(d["date"])
    train = d[d.date <= "2026-08-29"]
    test = d[d.date >= "2026-08-30"].dropna(subset=["lag1"])
    # camera x hour mean from training only (avoid leakage)
    cam_hr = train.groupby(["camera_id", "hour"]).vehicles.mean().rename("cam_hour_mean")
    train = train.join(cam_hr, on=["camera_id", "hour"]).dropna(subset=["lag1"])
    test = test.join(cam_hr, on=["camera_id", "hour"])

    feats = ["lag1", "lag2", "same_hour_yday", "cam_hour_mean", "hour", "weekday",
             "is_weekend", "precipitation", "cam_code"]
    X = lambda df: df[feats].astype(float)  # noqa: E731
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0,
                                      categorical_features=[feats.index("cam_code")])
    m.fit(X(train), train.vehicles)
    pred = m.predict(X(test))
    res = pd.DataFrame([
        {"model": "persistence (last hour)", "mae": mean_absolute_error(test.vehicles, test.lag1)},
        {"model": "camera x hour mean", "mae": mean_absolute_error(test.vehicles, test.cam_hour_mean.fillna(test.lag1))},
        {"model": "HistGradientBoosting", "mae": mean_absolute_error(test.vehicles, pred)},
    ])
    res["n_test"] = len(test)
    res.round(3).to_csv(TAB / "forecast_mae.csv", index=False)
    for r in res.itertuples():
        say(f"- {r.model}: MAE {r.mae:.2f} veh/frame (test 30-31 Aug, n={r.n_test:,})")
    return res


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    ch, cam = load()
    say("# Analysis summary (auto-generated by src/analysis.py)")
    say("_Counts = YOLO26m detections, not yet validated against hand counts; "
        "night counts likely undercount; PM2.5 is CAMS-modelled._\n")
    eda(ch)
    clustering(ch, cam)
    effects(ch)
    anomalies(ch)
    pm25(ch)
    forecast(ch)
    (ROOT / "reports" / "analysis_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"\n-> {FIG.relative_to(ROOT)}, {TAB.relative_to(ROOT)}, reports/analysis_summary.md")


if __name__ == "__main__":
    main()
