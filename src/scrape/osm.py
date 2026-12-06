"""Source 3: OpenStreetMap (Overpass API) — road type and surroundings of each camera.

    python src/scrape/osm.py

-> data/external/osm_raw.json            raw Overpass response (cached; delete to refetch)
-> data/external/osm_districts_raw.json  raw Nominatim addresses per camera (cached)
-> data/external/osm_camera_context.csv
   camera_id, district, road_class, road_name, max_lanes, oneway,
   n_school, n_mall, n_market, n_hospital, n_rail_station, n_bus_stop  (within 500 m)

ONE query for the bounding box of all cameras, then distances are computed locally.
(100 per-camera queries kept failing: the public Overpass servers are overloaded.)
Explains WHY cameras differ, which feeds the camera clustering in the analysis.
District comes from Nominatim reverse geocoding (OSM admin boundaries), one request
per camera at 1 req/s, as the Nominatim usage policy asks.
"""
import json
import re

import numpy as np
import pandas as pd

from common import EXT, cameras, get_json, save

MIRRORS = ["https://overpass-api.de/api/interpreter",
           "https://overpass.kumi.systems/api/interpreter",
           "https://overpass.private.coffee/api/interpreter"]
RAW = EXT / "osm_raw.json"
NOMINATIM = "https://nominatim.openstreetmap.org/reverse"
DISTRICT_RAW = EXT / "osm_districts_raw.json"
ROAD_RADIUS, POI_RADIUS = 100, 500  # metres
ROAD_RANK = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential"]
POIS = {  # column -> (tag, regex)
    "n_school": ("amenity", "^(school|university|college|kindergarten)$"),
    "n_mall": ("shop", "^(mall|department_store)$"),
    "n_market": ("amenity", "^marketplace$"),
    "n_hospital": ("amenity", "^hospital$"),
    "n_rail_station": ("railway", "^station$"),
    "n_bus_stop": ("highway", "^bus_stop$"),
}


def build_query(cams: pd.DataFrame) -> str:
    pad = 0.006  # ~650 m, covers POI_RADIUS
    bbox = (f"{cams.latitude.min() - pad},{cams.longitude.min() - pad},"
            f"{cams.latitude.max() + pad},{cams.longitude.max() + pad}")
    road_re = "|".join(f"{r}(_link)?" for r in ROAD_RANK)
    parts = [f'way["highway"~"^({road_re})$"]({bbox});out tags geom;']
    parts += [f'nwr["{tag}"~"{rx}"]({bbox});out tags center;' for tag, rx in POIS.values()]
    return "[out:json][timeout:300];" + "".join(parts)


def fetch(q: str) -> list:
    if RAW.exists():
        return json.loads(RAW.read_text(encoding="utf-8"))
    for url in MIRRORS:
        try:
            elements = get_json(url, post={"data": q}, retries=2, pause=1)["elements"]
            EXT.mkdir(parents=True, exist_ok=True)
            RAW.write_text(json.dumps(elements, ensure_ascii=False), encoding="utf-8")
            return elements
        except Exception as e:  # noqa: BLE001
            print(f"  {url.split('/')[2]} failed ({e}), trying next mirror")
    raise RuntimeError("all Overpass mirrors failed — try again later")


def fetch_districts(cams: pd.DataFrame) -> dict[str, str]:
    """camera_id -> Bangkok district (khet) name without the "เขต" prefix."""
    addr = json.loads(DISTRICT_RAW.read_text(encoding="utf-8")) if DISTRICT_RAW.exists() else {}
    todo = [c for c in cams.itertuples() if str(c.camera_id) not in addr]
    for i, c in enumerate(todo, 1):
        r = get_json(NOMINATIM, {"lat": c.latitude, "lon": c.longitude, "format": "jsonv2",
                                 "zoom": 14, "accept-language": "th"}, pause=1.1)
        addr[str(c.camera_id)] = r.get("address", {})
        if i % 20 == 0 or i == len(todo):
            print(f"  nominatim {i}/{len(todo)}")
            EXT.mkdir(parents=True, exist_ok=True)
            DISTRICT_RAW.write_text(json.dumps(addr, ensure_ascii=False), encoding="utf-8")
    out = {k: a.get("suburb", "").removeprefix("เขต").strip() or None for k, a in addr.items()}
    missing = [k for k, v in out.items() if v is None]
    if missing:
        raise RuntimeError(f"no district for cameras {missing}: check {DISTRICT_RAW.name}")
    return out


def metres(lat0, lon0, lat, lon):
    """Equirectangular distance in metres; plenty accurate at city scale."""
    k = 111_320
    return np.hypot((lat - lat0) * k, (lon - lon0) * k * np.cos(np.radians(lat0)))


def main():
    cams = cameras()
    elements = fetch(build_query(cams))
    districts = fetch_districts(cams)

    roads, pois = [], []
    for e in elements:
        t = e.get("tags", {})
        if e["type"] == "way" and "geometry" in e and t.get("highway", "").removesuffix("_link") in ROAD_RANK:
            g = np.array([[p["lat"], p["lon"]] for p in e["geometry"]])
            roads.append((t, g))
        pos = e.get("center") or ({"lat": e["lat"], "lon": e["lon"]} if "lat" in e else None)
        if pos:
            for col, (tag, rx) in POIS.items():
                if tag in t and re.search(rx, t[tag]):
                    pois.append((col, pos["lat"], pos["lon"]))
    pois = pd.DataFrame(pois, columns=["col", "lat", "lon"])
    print(f"  {len(roads):,} road ways, {len(pois):,} POIs in bbox")

    rows = []
    for c in cams.itertuples():
        row = {"camera_id": c.camera_id, "district": districts[str(c.camera_id)]}
        near = [t for t, g in roads
                if metres(c.latitude, c.longitude, g[:, 0], g[:, 1]).min() <= ROAD_RADIUS]
        if near:
            main_road = min(near, key=lambda t: ROAD_RANK.index(t["highway"].removesuffix("_link")))
            lanes = pd.to_numeric(pd.Series([t.get("lanes") for t in near]), errors="coerce")
            row.update(road_class=main_road["highway"].removesuffix("_link"),
                       road_name=main_road.get("name", main_road.get("name:en")),
                       max_lanes=lanes.max(), oneway=main_road.get("oneway") == "yes")
        d = metres(c.latitude, c.longitude, pois.lat.values, pois.lon.values)
        for col in POIS:
            row[col] = int(((pois.col == col).values & (d <= POI_RADIUS)).sum())
        rows.append(row)

    cols = ["camera_id", "district", "road_class", "road_name", "max_lanes", "oneway", *POIS]
    df = pd.DataFrame(rows).reindex(columns=cols)
    save(df, "osm_camera_context.csv")
    print(df.road_class.value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
