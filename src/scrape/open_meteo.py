"""Source 1: Open-Meteo APIs — hourly weather and air quality at every camera.

    python src/scrape/open_meteo.py

-> data/external/weather_hourly.csv      camera_id, time, temperature, humidity,
                                          precipitation, rain, cloud_cover, weather_code, wind_speed
-> data/external/air_quality_hourly.csv  camera_id, time, pm2_5, pm10, no2, co

Weather is ERA5 reanalysis (archive API, ~9 km grid). Air quality is the CAMS
model (~10 km grid) — modelled, not measured: Air4Thai's history endpoint only
keeps recent weeks, so measured PM2.5 for Aug 2026 is no longer available there.
Times are local (Asia/Bangkok), same as the CCTV timestamps.
"""
import pandas as pd

from common import cameras, get_json, period, save

WEATHER = ("https://archive-api.open-meteo.com/v1/archive",
           {"temperature_2m": "temperature", "relative_humidity_2m": "humidity",
            "precipitation": "precipitation", "rain": "rain", "cloud_cover": "cloud_cover",
            "weather_code": "weather_code", "wind_speed_10m": "wind_speed"})
AIR = ("https://air-quality-api.open-meteo.com/v1/air-quality",
       {"pm2_5": "pm2_5", "pm10": "pm10", "nitrogen_dioxide": "no2", "carbon_monoxide": "co"})
BATCH = 50  # locations per request


def fetch(url: str, variables: dict, cams: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    frames = []
    for i in range(0, len(cams), BATCH):
        part = cams.iloc[i:i + BATCH]
        resp = get_json(url, {
            "latitude": ",".join(part.latitude.astype(str)),
            "longitude": ",".join(part.longitude.astype(str)),
            "start_date": start, "end_date": end,
            "hourly": ",".join(variables), "timezone": "Asia/Bangkok",
        })
        resp = resp if isinstance(resp, list) else [resp]
        for cam_id, loc in zip(part.camera_id, resp):
            df = pd.DataFrame(loc["hourly"]).rename(columns=variables)
            df.insert(0, "camera_id", cam_id)
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["time"] = pd.to_datetime(out.time)
    return out


def main():
    cams, (start, end) = cameras(), period()
    print(f"{len(cams)} cameras, {start} .. {end}")

    weather = fetch(*WEATHER, cams, start, end)
    save(weather, "weather_hourly.csv")
    rainy = weather[weather.precipitation > 0]
    print(f"  rain in {len(rainy) / len(weather):.1%} of camera-hours, "
          f"max {weather.precipitation.max()} mm/h")

    air = fetch(*AIR, cams, start, end)
    save(air, "air_quality_hourly.csv")
    print(f"  PM2.5 mean {air.pm2_5.mean():.1f}, max {air.pm2_5.max():.1f} ug/m3")


if __name__ == "__main__":
    main()
