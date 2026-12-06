# Pipeline Draft: Bangkok CCTV Image Analysis

> **สถานะ (22 พ.ย.)**: ข้อ 1–2 (ingest + clean) รันกับข้อมูลจริงแล้ว
> - ภาพ 61,319 ภาพ กล้อง 100 ตัว ช่วง 25–31 ส.ค. 2026 ถ่ายทุก 10 นาที ระหว่าง 06:00–21:00
> - ชื่อไฟล์เป็น `<cam>_<location>_<detail>_YYYYMMDD_HHMMSS.jpg` ชื่อไทยใน zip เป็น cp874 ต้อง decode ตอนแตกไฟล์
> - เก็บไว้ 60,228 ภาพ (98.2%) คัดออกภาพขาวล้วน 508 ภาพ และภาพค้าง 602 ภาพ (ส่วนใหญ่มาจากกล้อง 150, 938, 206, 939 และ 395)
> - ข้อ 3 (detect) เสร็จแล้ว: ใช้ YOLO26m, imgsz 640, conf 0.25 ได้ `data/processed/detections.csv` (60,228 แถว) เฉลี่ย 7.2 คันต่อภาพ
>   - `n_person` นับคนขี่มอเตอร์ไซค์ด้วย / ยังไม่ได้ทำ ROI / ยังไม่ได้ validate ด้วยการนับมือ (ชุดภาพเตรียมไว้แล้วที่ `data/validation/`)
> - ข้อ 3b (ตัดรถจอด, 5 ธ.ค.) เสร็จแล้ว: `src/parked.py` เชื่อมกรอบรถข้ามภาพของกล้องเดียวกัน (IoU ≥ 0.7 และหน้าตารถในกรอบต้องเหมือนกัน)
>   กรอบที่อยู่ที่เดิม ≥ 30 นาทีถือว่าจอดอยู่และไม่นับ ตัดออก 5.0% ค่าเฉลี่ยจาก 7.24 เหลือ 6.88 คันต่อภาพ
>   `detections.csv` จึงเป็นจำนวนรถที่ไม่ได้จอด (มี `n_vehicle_all`, `n_parked` เก็บไว้ด้วย) กรอบทุกอันพร้อม flag อยู่ใน `data/interim/boxes_flagged.csv`
>   ใช้แทน ROI ได้บางส่วน คือตัดรถจอดได้ แต่ยังนับรถบนถนนเส้นอื่นที่อยู่ไกลในภาพ
> - ข้อ 4 (scraping) เสร็จแล้ว ได้ 3 แหล่ง ผลอยู่ใน `data/external/`
>   1. **Open-Meteo API**: สภาพอากาศรายชั่วโมง (ERA5) และคุณภาพอากาศ PM2.5/PM10/NO2/CO (CAMS) ของทุกกล้อง เวลาเป็นเวลาไทย
>      ERA5 รายงานฝนปรอยแทบทุกชั่วโมง เลยนับว่า "ฝนตก" เมื่อ ≥1 mm/h (18% ของชั่วโมงที่มีภาพ)
>   2. **Traffy Fondue API**: เรื่องร้องเรียน 7,247 เรื่องช่วง 25–31 ส.ค. API ไม่ได้ใส่ประเภทมาให้ เลยจัดหมวดเองด้วย keyword
>   3. **OSM Overpass API**: ประเภทถนน จำนวนเลน และสถานที่รอบกล้องในรัศมี 500 ม. (โรงเรียน ห้าง ตลาด รพ. สถานีรถไฟ ป้ายรถเมล์)
>   - Air4Thai เก็บประวัติย้อนหลังแค่ช่วงสั้นๆ ข้อมูล ส.ค. ไม่มีแล้ว เลยใช้ PM2.5 จาก CAMS แทน
>   - ช่วง 25–31 ส.ค. 2026 ไม่มีวันหยุดราชการ ข้อมูลวันหยุดเลยไม่มีประโยชน์ ใช้วันธรรมดาเทียบเสาร์อาทิตย์แทน
> - ข้อ 5–6 (integrate + warehouse) เสร็จแล้ว: `data/warehouse.duckdb` มี dim_camera, dim_time, fact_image, fact_weather, fact_air, fact_traffy
>   และ view `camera_hour` ที่พร้อมวิเคราะห์ (10,584 แถว, export เป็น `data/processed/camera_hour.csv` ด้วย)
> - ข้อ 7 (Data Science) เสร็จแล้ว: `src/analysis.py` → กราฟใน `reports/figures/` ตารางผลใน `reports/tables/` สรุปตัวเลขใน `reports/analysis_summary.md`
>   - วันเสาร์อาทิตย์รถน้อยกว่าวันธรรมดา 20% (ควบคุมกล้องและชั่วโมงแล้ว, p<0.001) ต่างกันมากสุดช่วง 06:00 (-47%) แต่ช่วงเที่ยงแทบเท่ากัน
>   - ฝน (≥1 mm/h) แทบไม่มีผล: -1% และไม่มีนัยสำคัญ
>   - แบ่งกล้องตามรูปแบบรายชั่วโมงได้ 2 กลุ่ม: พีคเช้า/ทั้งวัน 72 ตัว กับพีคเย็น 17:00 28 ตัว (silhouette 0.28 แยกกันไม่ชัดมาก)
>   - ค่าผิดปกติ 3.2% ของ camera-hour และไม่ได้มีเรื่อง Traffy มากกว่าปกติ / PM2.5 (CAMS) ไม่สัมพันธ์กับปริมาณรถหลังตัดรอบรายวันออก
>   - พยากรณ์ชั่วโมงถัดไป: MAE 1.58 คัน ดีกว่า baseline (1.64) แค่นิดเดียว
>   - ช่วงเก็บข้อมูลขาด: พฤหัส 27 ส.ค. 06–07 น. มีแค่ 2 กล้อง, จันทร์/ศุกร์ 21 น. ราว 44 กล้อง
> - ข้อ 8 (Dashboard) เสร็จแล้ว: `streamlit run dashboard/app.py` (ต้องรัน run_pipeline ให้ครบก่อน) มี 5 แท็บ:
>   City map (เลือกวัน/ชั่วโมงได้), Camera detail (กราฟรายกล้อง + ภาพจริงพร้อมกรอบ YOLO รถจอดเป็นกรอบสีเทา), Patterns (heatmap, cluster),
>   Weather & air (ผลของฝน/เสาร์อาทิตย์, PM2.5), Anomalies (ตารางชั่วโมงผิดปกติ + แผนที่ Traffy)
>   - แผนที่วาดถนนจาก OSM ที่ scrape มาเอง ไม่ต้องใช้ tile ออนไลน์ เปิดแบบออฟไลน์ได้
> - Insights เสร็จแล้ว: [`reports/INSIGHTS.md`](reports/INSIGHTS.md) มี 11 ข้อพร้อมหลักฐาน ข้อจำกัด และสิ่งที่แนะนำให้ทำต่อ
>   (กราฟและตารางประกอบสร้างจาก `src/insights.py` ไฟล์ชื่อ `insight_*`)
> - ข้อ 9: รันทั้ง pipeline ได้ด้วยคำสั่งเดียว `python run_pipeline.py` (เริ่มต่อจาก step ไหนก็ได้ด้วย `--from <step>`)

## ภาพรวม

```mermaid
flowchart LR
    A[Raw CCTV images<br/>Google Drive] --> B[1. Ingest<br/>download + parse metadata]
    B --> C[2. Clean<br/>corrupt / dup / no-signal]
    C --> D[3. Extract<br/>YOLO vehicle detection]
    S[4. Web scraping<br/>weather, AQ, holidays, traffic] --> E
    D --> E[5. Integrate<br/>join camera_id + hour]
    E --> F[(6. Warehouse<br/>DuckDB / Postgres)]
    F --> G[7. Data Science<br/>EDA, clustering, models]
    F --> H[8. Dashboard]
    G --> H
    G --> I[9. Insights]
    O[Orchestrator: Prefect / Airflow] -.-> B & C & D & S & E
```

---

## 1. Ingest (Data Engineering)
- ดาวน์โหลดจาก Drive ด้วย `gdown --folder` หรือ `rclone`
- อ่าน metadata จากชื่อไฟล์หรือโฟลเดอร์ (`camera_id`, `timestamp`) และจาก EXIF ถ้ามี
- ได้ตาราง `images_raw(image_path, camera_id, captured_at, width, height, file_size)`

## 2. Clean
| ปัญหา | วิธีจัดการ |
|---|---|
| ไฟล์เสียหรือเปิดไม่ได้ | ลองเปิดด้วย PIL ถ้า error ให้ drop |
| ภาพซ้ำ | perceptual hash (`imagehash`) ซ้ำกันใน camera เดียวกันให้ drop |
| ภาพจอดำ / "No signal" / ภาพค้าง | เช็ค mean/std ของ pixel ต่ำผิดปกติ หรือ hash ซ้ำติดกันนานๆ |
| timestamp ผิด | เช็คช่วงเวลา และดูว่ามีช่วงที่ขาดหายไหม |
| กลางคืน / แสงจ้า | ไม่ drop แต่ติด flag `is_night`, `brightness` (ใช้เป็น feature) |

- ใช้ `pandera` หรือ Great Expectations ทำ data quality check (ข้อนี้ช่วยเรื่องคะแนน "quality")

## 3. Feature Extraction (ภาพ → ตาราง)
- **Vehicle detection**: YOLOv8/YOLO11 (ultralytics) ที่ pretrained บน COCO
  - class: car, motorcycle, bus, truck, person
  - output: จำนวนแต่ละ class, ผลรวม bbox area / ROI = **congestion index**
- **ROI mask ต่อกล้อง**: วาด polygon ถนนครั้งเดียวต่อกล้อง เพื่อตัดรถที่จอดหรืออยู่ไกล
- **Image condition**: brightness, contrast, wet road / rain (ถ้ามีเวลาค่อยทำ classifier เล็กๆ หรือใช้ CLIP zero-shot)
- **Validation**: นับมือ 100–200 ภาพ แล้วเทียบกับ YOLO รายงาน MAE (ใส่ในพรีเซนต์ได้)
- รันบน Colab GPU: ภาพราว 62,000 ภาพ ใช้ไม่ถึงชั่วโมงด้วย yolov8s
- ได้ตาราง `detections(image_id, camera_id, captured_at, n_car, n_moto, n_bus, n_truck, n_person, congestion_idx, brightness, is_night)`

## 4. Web Scraping (งานบังคับ แยกจาก DE)
เลือกอย่างน้อย 3 แหล่ง (หรือ 1 แหล่งที่ต้องใช้ Playwright)

| แหล่ง | ข้อมูล | วิธี |
|---|---|---|
| ~~BMA Traffic / Longdo~~ | ~~lat/lon ของกล้อง~~ มีใน `cctv_info.csv` แล้ว ไม่ต้อง scrape | — |
| Open-Meteo Historical API | ฝน อุณหภูมิ รายชั่วโมง | API |
| Air4Thai (กรมควบคุมมลพิษ) | PM2.5 รายชั่วโมงตามสถานี | API |
| วันหยุดไทย (Calendarific / ปฏิทินราชการ) | holiday flag | API / scrape |
| Traffy Fondue | เรื่องร้องเรียนถนนหรือน้ำท่วมใกล้กล้อง | API |
| Longdo Traffic / Google Maps (Playwright) | traffic index เอาไว้เทียบกับ YOLO | Playwright |

## 5. Integrate
- join ด้วย `camera_id` + `hour` (floor timestamp เป็นรายชั่วโมง)
- spatial join: กล้อง → เขต (shapefile เขต กทม.) และหาสถานีอากาศหรือ PM2.5 ที่ใกล้ที่สุด (`geopandas.sjoin_nearest`)

## 6. Warehouse (star schema)
- `fact_observation` (1 แถว = 1 ภาพ)
- `dim_camera` (id, name, road, district, lat, lon, cluster)
- `dim_time` (hour, weekday, is_holiday, is_rush_hour)
- `fact_weather_hourly`, `fact_aq_hourly`
- ใช้ DuckDB ไฟล์เดียวง่ายสุด หรือ Postgres ถ้า dashboard ต้องต่อ DB

## 7. Data Science
1. **EDA**: heatmap ชั่วโมง × วัน และ peak hour ของแต่ละกล้อง
2. **Clustering กล้อง** ด้วย hourly profile (KMeans/DTW) เช่น กลุ่มถนนออฟฟิศ / ย่านตลาด / ทางด่วน
3. **ผลของฝน**: เปรียบเทียบ congestion ตอนฝนตกกับไม่ตก (regression หรือ t-test โดยควบคุม hour และ camera)
4. **Holiday vs weekday**
5. **Anomaly detection**: ช่วงที่ congestion สูงผิดปกติ แล้วเช็คกับ Traffy หรือข่าว
6. (เสริม) **Forecast** congestion ชั่วโมงถัดไปด้วย LightGBM
7. (เสริม) congestion กับ PM2.5 สัมพันธ์กันไหม

## 8. Dashboard
- Streamlit (เขียนด้วย Python ทั้งหมด) หรือ Power BI / Looker Studio
- หน้า:
  - **Map**: จุดกล้องเป็นสีตาม congestion พร้อม slider เวลา
  - **Camera detail**: time series, ภาพตัวอย่างพร้อม bbox
  - **Patterns**: heatmap, cluster
  - **Weather impact**: ฝนกับ PM2.5 เทียบกับ traffic

## 9. Orchestration
- Prefect flow (ติดตั้งง่ายกว่า Airflow): `ingest → clean → detect → scrape → integrate → load`
- ถ้าไม่มีเวลา ใช้ `make all` หรือ `run_pipeline.py` ที่รันทุก step ต่อกันก็นับว่าเป็น end-to-end แล้ว

## โครงสร้าง repo
```
ds_project/
├── data/{raw,interim,processed}/
├── src/
│   ├── ingest.py  clean.py  detect.py  integrate.py
│   ├── scrape/{weather.py, air4thai.py, holidays.py, cameras_playwright.py}
│   └── flows/pipeline.py        # Prefect
├── notebooks/                    # EDA, modeling
├── dashboard/app.py
└── warehouse.duckdb
```

## แบ่งงาน (6 คน) และ timeline (22 พ.ย. → 6 ธ.ค.)
| คน | งาน |
|---|---|
| 1 | Ingest + Clean + data quality |
| 2 | YOLO detection + ROI + validation |
| 3 | Scraping (weather, AQ, holidays) |
| 4 | Scraping (camera geo ด้วย Playwright, Traffy) + spatial join |
| 5 | Data Science / modeling |
| 6 | Dashboard + slides + video |

| ช่วง | เป้าหมาย |
|---|---|
| 22–25 พ.ย. | โหลดข้อมูล, clean, เริ่ม YOLO, scraper ทำงานได้ |
| 26–29 พ.ย. | detection ครบ, integrate, warehouse พร้อม |
| 30 พ.ย.–2 ธ.ค. | วิเคราะห์ + dashboard |
| 3–5 ธ.ค. | insights, slides, อัดวิดีโอ 15 นาที |
| 6 ธ.ค. | ส่ง (เช็คลิงก์ YouTube/Drive ว่าเปิดได้ และโพสต์ #project-showroom) |
