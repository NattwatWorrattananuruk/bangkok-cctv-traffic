"""Source 2: Traffy Fondue — Bangkok citizen complaints (public API).

    python src/scrape/traffy.py

-> data/external/traffy_reports.csv
   ticket_id, reported_at (Asia/Bangkok), lat, lon, district, category, state, description

The API's problem-type field is empty for this period, so `category` is derived
from keywords in the description (first match wins, order matters: "traffic
light" must be checked before "electric light").
"""
import ast

import pandas as pd

from common import get_json, period, save

URL = "https://publicapi.traffy.in.th/share/teamchadchart/search"
PAGE = 1000

CATEGORIES = [  # (category, keywords)
    ("flood", ["น้ำท่วม", "ท่วม", "น้ำขัง", "ระบายน้ำ", "ท่อระบาย", "ท่อตัน"]),
    ("traffic", ["จราจร", "รถติด", "สัญญาณไฟ", "ไฟแดง", "จอดรถ", "จอดซ้อน", "กีดขวาง", "ย้อนศร"]),
    ("road", ["ถนน", "หลุม", "ผิวทาง", "ทางเท้า", "ฟุตบาท", "บ่อพัก", "ฝาท่อ", "สะพาน"]),
    ("light", ["ไฟฟ้า", "ไฟส่องสว่าง", "เสาไฟ", "ไฟดับ", "ไฟทาง"]),
    ("waste", ["ขยะ", "สิ่งปฏิกูล"]),
    ("tree", ["ต้นไม้", "กิ่งไม้"]),
    ("noise", ["เสียงดัง", "เสียง"]),
]


def categorise(text: str) -> str:
    text = text or ""
    for cat, words in CATEGORIES:
        if any(w in text for w in words):
            return cat
    return "other"


def parse_coords(c) -> tuple[float, float]:
    """API gives "['100.61', '13.65']" (lon, lat) as a string, sometimes a list."""
    try:
        lon, lat = (ast.literal_eval(c) if isinstance(c, str) else c)[:2]
        return float(lat), float(lon)
    except Exception:  # noqa: BLE001
        return float("nan"), float("nan")


def main():
    start, end = period()
    # widen by a day each side: the API filters in UTC, we filter in Bangkok time below
    q_start = (pd.Timestamp(start) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    q_end = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    rows, offset, total = [], 0, None
    while total is None or offset < total:
        resp = get_json(URL, {"start": q_start, "end": q_end, "limit": PAGE, "offset": offset})
        total = resp["total"]
        rows += resp["results"]
        offset += PAGE
        print(f"  {min(offset, total):,}/{total:,}")
        if not resp["results"]:
            break

    df = pd.DataFrame(rows).drop_duplicates("ticket_id")
    df[["lat", "lon"]] = df.coords.apply(lambda c: pd.Series(parse_coords(c)))
    df["reported_at"] = (pd.to_datetime(df.timestamp, utc=True, format="mixed")
                         .dt.tz_convert("Asia/Bangkok").dt.tz_localize(None))
    df["district"] = df.address.str.extract(r"เขต\s*(\S+)", expand=False)
    df["category"] = df.description.apply(categorise)

    in_period = df.reported_at.between(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1))
    df = df[in_period & df.lat.notna()]
    out = df[["ticket_id", "reported_at", "lat", "lon", "district", "category", "state",
              "description"]].sort_values("reported_at")
    save(out, "traffy_reports.csv")
    print(out.category.value_counts().to_string())


if __name__ == "__main__":
    main()
