# Bangkok CCTV Traffic Analysis

โปรเจกต์วิชา 2110403 Data Science and Data Engineering (2026/1)

เราแปลงภาพจากกล้อง CCTV ของ กทม. 100 ตัว ช่วง 25–31 ส.ค. 2026 (61,319 ภาพ) ให้เป็นตารางจำนวนรถรายกล้องรายชั่วโมง จากนั้นรวมกับข้อมูลสภาพอากาศ ฝุ่น เรื่องร้องเรียน Traffy Fondue และข้อมูลถนนจาก OpenStreetMap เพื่อหาว่ารถในกรุงเทพฯ เปลี่ยนไปตามเวลา สถานที่ และสภาพแวดล้อมยังไง ผลทั้งหมดดูได้ผ่าน dashboard

- ผลการวิเคราะห์และ insights: [`reports/INSIGHTS.md`](reports/INSIGHTS.md)
- ตัวเลขสรุปจาก pipeline: [`reports/analysis_summary.md`](reports/analysis_summary.md)
- รายละเอียดการออกแบบและสถานะแต่ละขั้น: [`PIPELINE.md`](PIPELINE.md)

## Architecture

ภาพสำหรับสไลด์: [`reports/figures/architecture.png`](reports/figures/architecture.png) (diagram ข้างล่างเป็นต้นฉบับ แก้แล้ว GitHub วาดให้ใหม่เอง)

```mermaid
flowchart TB
    classDef de fill:#dbeafe,stroke:#2a78d6,color:#0b2545
    classDef sc fill:#fde7d9,stroke:#eb6834,color:#4a1d06
    classDef ds fill:#d7f3e7,stroke:#1baf7a,color:#08402b
    classDef bi fill:#fdf0c7,stroke:#eda100,color:#4a3300
    classDef store fill:#f3f4f6,stroke:#6b7280,color:#111827
    classDef orc fill:#ffffff,stroke:#6b7280,color:#374151,stroke-dasharray:4 3

    subgraph SC["Web scraping — 3 extra sources (src/scrape/)"]
        direction LR
        OM["Open-Meteo API<br/>hourly weather (ERA5)<br/>+ PM2.5 / NO2 (CAMS)"]:::sc
        TR["Traffy Fondue API<br/>7,247 citizen complaints<br/>25–31 Aug"]:::sc
        OS["OSM Overpass API<br/>road class, lanes,<br/>POIs within 500 m"]:::sc
        OM ~~~ TR ~~~ OS
    end

    subgraph DE["① Data Engineering — python run_pipeline.py runs every step in order"]
        direction LR
        RAW[("CCTV images<br/>100 cameras<br/>61,319 frames")]:::store
        ING["ingest<br/>camera + time<br/>from filenames"]:::de
        CLN["clean<br/>drop blank / frozen<br/>→ 60,228 frames"]:::de
        DET["detect<br/>YOLO26m<br/>524k vehicle boxes"]:::de
        PRK["parked<br/>drop vehicles still<br/>≥ 30 min (−5%)"]:::de
        INT["integrate<br/>join on<br/>camera × hour"]:::de
        WH[("DuckDB warehouse<br/>star schema<br/>camera_hour view")]:::store
        RAW --> ING --> CLN --> DET --> PRK --> INT --> WH
    end

    subgraph DS["② Data Science (analysis.py, insights.py)"]
        direction LR
        EDA["EDA<br/>hour × day heatmaps"]:::ds
        REG["Fixed-effects regression<br/>rain, weekend"]:::ds
        KM["KMeans<br/>camera profiles"]:::ds
        ANO["Anomalies<br/>+ next-hour forecast"]:::ds
        EDA ~~~ REG ~~~ KM ~~~ ANO
    end

    BI["③ Streamlit dashboard<br/>map · camera detail · patterns · weather & air · anomalies"]:::bi
    OUT["④ Insights<br/>reports/INSIGHTS.md"]:::ds

    SC -- "joined in integrate" --> DE
    DE --> DS
    DE --> BI
    DS --> BI
    DS --> OUT
```

| องค์ประกอบตามโจทย์ | ทำอะไร | ไฟล์ |
|---|---|---|
| **1. Data Engineering** | ingest → clean → YOLO detection → ตัดรถจอด → รวมทุกแหล่งเป็น warehouse แบบ star schema, รันทั้งหมดด้วยคำสั่งเดียว | `src/ingest.py` `clean.py` `detect.py` `parked.py` `integrate.py`, `run_pipeline.py` |
| **Web scraping** | 3 แหล่ง: Open-Meteo (อากาศ + คุณภาพอากาศ), Traffy Fondue (เรื่องร้องเรียน), OpenStreetMap Overpass (ถนนและสถานที่รอบกล้อง) | `src/scrape/` |
| **2. Data Science** | EDA, regression แบบ fixed effects (ผลของฝนและเสาร์อาทิตย์), จัดกลุ่มกล้องด้วย KMeans, หาชั่วโมงผิดปกติ, พยากรณ์ชั่วโมงถัดไป | `src/analysis.py`, `src/insights.py` |
| **3. BI Dashboard** | Streamlit 5 แท็บ: แผนที่, รายกล้อง (ภาพจริงพร้อมกรอบ YOLO), รูปแบบเวลา, อากาศและฝุ่น, ค่าผิดปกติ | `dashboard/app.py` |
| **4. Insights** | 8 ข้อ พร้อมหลักฐาน ข้อจำกัด และสิ่งที่ลองแล้วไม่ได้ผล | `reports/INSIGHTS.md` |

## ผลหลัก (สรุป)

- วันเสาร์อาทิตย์มีรถน้อยกว่าวันธรรมดา **20%** (p < 0.001) ต่างกันมากสุดตอน 06:00 (−47%) แต่ช่วงเที่ยงแทบเท่ากัน รถติดจึงมาจากการเดินทางไปทำงานเป็นหลัก
- ฝน ≥ 1 มม./ชม. **ไม่ได้ทำให้จำนวนรถในภาพเปลี่ยน** (−1.2%, ไม่มีนัยสำคัญ)
- เรื่องร้องเรียนจราจรใน Traffy อยู่ใกล้กล้อง (≤ 500 ม.) แค่ **17.8%** และ 7 ใน 15 เขตที่ร้องเรียนมากที่สุดไม่มีกล้องในชุดนี้เลย
- ภาพขาวล้วน **80%** เกิดในชั่วโมง 07:00 ซึ่งเป็นช่วงที่ต้องการข้อมูลมากที่สุด

รายละเอียดและข้อจำกัดอยู่ใน [`reports/INSIGHTS.md`](reports/INSIGHTS.md)

## วิธีรัน

### 1. ติดตั้ง
ใช้ Python 3.11 ขึ้นไป

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
# ถ้ามี NVIDIA GPU ให้ลง PyTorch แบบ CUDA ก่อน (ไม่งั้น ultralytics จะลงแบบ CPU):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# ถ้าเป็น GPU ของ AMD/Intel บน Windows (ใช้ DirectML) ให้ลงเพิ่ม:
pip install onnx onnxslim onnxruntime-directml
```

### 2. รัน pipeline
ข้อมูลภาพ (~3.2 GB) ไม่ได้อยู่ใน repo นี้ คำสั่งข้างล่างจะดาวน์โหลดจาก Google Drive ของรายวิชาให้

```bash
python run_pipeline.py --download     # ครั้งแรก: โหลดข้อมูล + รันทุกขั้น
python run_pipeline.py                # รันทุกขั้น (ข้อมูลอยู่ใน data/raw แล้ว)
python run_pipeline.py --from integrate   # รันต่อจากขั้นที่กำหนด
python run_pipeline.py --only scrape_osm  # รันขั้นเดียว
```

| ขั้น | สคริปต์ | หมายเหตุ |
|---|---|---|
| `ingest`, `clean` | `src/ingest.py`, `src/clean.py` | |
| `detect` | `src/detect.py` | ~30 นาทีบน RTX 3050 ถ้าหยุดกลางทางจะรันต่อจากที่ค้างได้ / GPU ของ AMD หรือ Intel: รัน `python src/detect.py --device dml` เอง (~20 นาทีบน RX 6700 XT) แล้วต่อด้วย `python run_pipeline.py --from parked` |
| `parked` | `src/parked.py` | ~2.5 นาที |
| `scrape_weather`, `scrape_traffy`, `scrape_osm` | `src/scrape/*.py` | ต้องต่ออินเทอร์เน็ต |
| `integrate`, `analysis`, `insights` | `src/integrate.py`, `src/analysis.py`, `src/insights.py` | รวมกันไม่ถึง 1 นาที |

ทุกขั้นอ่านไฟล์ที่ขั้นก่อนหน้าเขียนไว้ และรันซ้ำได้โดยไม่ทำข้อมูลเสีย

### 3. เปิด dashboard
```bash
streamlit run dashboard/app.py
```
ต้องรัน pipeline ให้ครบก่อน เพราะ dashboard อ่านจาก `data/warehouse.duckdb`, `reports/tables/` และภาพใน `data/raw/`

### 4. ตรวจความแม่นของ YOLO ด้วยการนับมือ
กรอกจำนวนรถที่นับเองลง `data/validation/counts.csv` (กติกาอยู่ใน [`data/validation/README.md`](data/validation/README.md)) แล้วรัน

```bash
python src/validate.py
```

## โครงสร้าง repo

```
├── run_pipeline.py          รันทุกขั้นตามลำดับ
├── src/
│   ├── download.py          โหลด + แตก zip (แก้ชื่อไฟล์ภาษาไทยที่เป็น cp874)
│   ├── ingest.py            สร้าง index ภาพ อ่านกล้องและเวลาจากชื่อไฟล์
│   ├── clean.py             หาภาพเสีย ภาพขาว ภาพค้าง + ค่าความสว่าง/กลางคืน
│   ├── detect.py            YOLO26m นับรถ เก็บกรอบรถทุกคัน
│   ├── parked.py            ตัดรถที่จอดนิ่ง ≥ 30 นาที
│   ├── scrape/              Open-Meteo, Traffy Fondue, OSM Overpass
│   ├── integrate.py         สร้าง DuckDB warehouse
│   ├── analysis.py          การวิเคราะห์หลัก → reports/
│   ├── insights.py          ตารางและกราฟประกอบ INSIGHTS.md
│   ├── make_valset.py       สุ่มภาพ 50 ภาพสำหรับนับมือ
│   └── validate.py          เทียบ YOLO กับการนับมือ
├── dashboard/app.py         Streamlit dashboard
├── reports/
│   ├── INSIGHTS.md          insights 8 ข้อ
│   ├── analysis_summary.md  ตัวเลขสรุปจาก analysis.py
│   ├── figures/             กราฟ (PNG) และ architecture diagram
│   └── tables/              ตารางผล (CSV)
└── data/                    ไม่อยู่ใน git ยกเว้น data/validation/
    ├── raw/                 ภาพ CCTV + cctv_info.csv
    ├── interim/             index ภาพ, กรอบ YOLO, ผล clean
    ├── external/            ข้อมูลที่ scrape มา
    ├── processed/           detections.csv, camera_hour.csv
    ├── validation/          ภาพ 50 ภาพ + ตารางนับมือ
    └── warehouse.duckdb
```

## Warehouse schema

| ตาราง | 1 แถว = | หมายเหตุ |
|---|---|---|
| `dim_camera` | กล้อง 1 ตัว | ตำแหน่ง, เขต, ประเภทถนน, จำนวนเลน, สถานที่รอบกล้องจาก OSM |
| `dim_time` | 1 ชั่วโมง | วัน, ชั่วโมง, เสาร์อาทิตย์, ช่วงเร่งด่วน |
| `fact_image` | ภาพ 1 ภาพ | จำนวนรถแต่ละประเภท (ตัดรถจอดแล้ว), congestion index, ความสว่าง |
| `fact_weather` | กล้อง × ชั่วโมง | ฝน อุณหภูมิ ความชื้น เมฆ ลม (ERA5) |
| `fact_air` | กล้อง × ชั่วโมง | PM2.5, PM10, NO2, CO (CAMS) |
| `fact_traffy` | เรื่องร้องเรียน 1 เรื่อง | หมวด, กล้องที่ใกล้ที่สุด, ระยะทาง |
| `camera_hour` (view) | กล้อง × ชั่วโมง | ตารางพร้อมวิเคราะห์ที่ join ทุกอย่างแล้ว |

## ข้อจำกัด

- จำนวนรถยังไม่ได้เทียบกับการนับมือ และ YOLO นับมอเตอร์ไซค์กับรถตอนกลางคืนได้ต่ำกว่าจริง
- ข้อมูลแค่ 7 วัน ไม่มีวันหยุดราชการ
- ภาพนิ่งทุก 10 นาทีบอกได้แค่ว่ามีรถกี่คันในภาพ บอกความเร็วไม่ได้
- ฝนและ PM2.5 มาจากโมเดล (ERA5, CAMS) ไม่ใช่สถานีวัดตรงกล้อง
- ตัดรถจอดนาน ≥ 30 นาทีแล้ว แต่ยังไม่ได้ทำ ROI แยกถนนออกจากส่วนอื่นของภาพ

## Known bugs

บั๊กที่เจอตอนวิเคราะห์ซ้ำ ยังไม่ได้แก้ในโค้ด รายละเอียดและตัวเลขอยู่ใน [`reports/PK-INSIGHTS.md`](reports/PK-INSIGHTS.md)

| # | ไฟล์ | บั๊ก | ผลกระทบ | วิธีแก้ |
|---|---|---|---|---|
| 1 | `src/integrate.py:156` | join ฝนด้วย `hour_ts` เดียวกับภาพ แต่ Open-Meteo รายงานฝนของ **ชั่วโมงก่อนหน้า** (ค่า 14:00 = ฝน 13:00–14:00) ภาพช่วง 14:00–14:59 จึงได้ฝนที่ตกไปแล้ว | ผลของฝนใน Insight 2 และ `effects_fe_ols.csv` ใช้เวลาฝนผิดไป 1 ชั่วโมง | join `fact_weather` ที่ `hour_ts + 1 ชั่วโมง` |
| 2 | `src/integrate.py:72` | เขตของกล้องอนุมานจากเขตที่เจอบ่อยที่สุดในเรื่อง Traffy รัศมี 1 กม. ผิด **22 จาก 100 กล้อง** (เช่นห้วยขวางมีกล้องจริง 4 ตัว แต่ได้ 0) | ตาราง `insight_coverage_by_district.csv` และข้อเสนอใน Insight 3 ผิด | ใช้ขอบเขตเขตจริง (OSM admin_level 6 หรือ Nominatim) |
| 3 | `src/analysis.py:225` | standard error แบ่งกลุ่มตามกล้องอย่างเดียว แต่ "เสาร์อาทิตย์" กำหนดทั้งวัน (มีแค่เสาร์ 1 วัน อาทิตย์ 1 วัน) และฝนเหมือนกันทั้งเมือง (กล้อง 100 ตัวใช้ค่าฝนแค่ 9 ชุด) | p-value เล็กเกินจริง: เสาร์อาทิตย์ p < 0.001 ควรเป็น p = 0.048 (ใช้วันเป็นหน่วย) ช่วง CI ของฝนแคบเกินจริงราว 3 เท่า | ทดสอบเสาร์อาทิตย์โดยใช้วันเป็นหน่วย และใช้ two-way clustering (กล้อง × ชั่วโมง) สำหรับฝน |
| 4 | `src/analysis.py:263` | การหาชั่วโมงผิดปกติไม่ได้กรองชั่วโมงที่มีภาพน้อย (21:00 มีภาพเดียวทุกวัน, พฤหัส 08:00 มีภาพเดียวหลังระบบล่ม) และค่ากลางของเสาร์อาทิตย์คิดจากแค่ 2 ค่า | 17% ของชั่วโมงที่ถูก flag มาจากชั่วโมงที่มีภาพ 1–2 ภาพ (8 ใน 20 อันดับแรก) และแทบไม่ flag วันหยุดเลย | กรอง `n_images >= 4` ก่อนคำนวณ และคิดค่าปกติของวันหยุดแยกต่างหาก |
| 5 | `src/analysis.py:93` | heatmap ซ่อนช่องที่มีกล้อง < 50 ตัว แต่ไม่ได้ดูจำนวนภาพ ช่องพฤหัส 08:00 มีกล้องครบแต่มาจากภาพเดียวตอน 08:50 | ช่องพฤหัส 08:00 ดูเหมือนข้อมูลปกติ ทั้งที่ระบบล่มช่วง 06:00–08:49 | ซ่อนช่องที่เฉลี่ยน้อยกว่า 4 ภาพต่อกล้องด้วย |

นอกจากนี้ข้อความบางส่วนใน `reports/INSIGHTS.md` ไม่ตรงกับข้อมูล (สาเหตุของภาพขาว, ช่วงเวลาที่ข้อมูลพฤหัสหาย, เขตที่ไม่มีกล้อง) ดูรายละเอียดใน `PK-INSIGHTS.md` ส่วนที่ 1

## แหล่งข้อมูล

- ภาพ CCTV: BMA Traffic ผ่าน Google Drive ของรายวิชา
- [Open-Meteo](https://open-meteo.com/) Historical Weather (ERA5) และ Air Quality (CAMS)
- [Traffy Fondue](https://traffy.in.th/) public API
- [OpenStreetMap](https://www.openstreetmap.org/) ผ่าน Overpass API (© OpenStreetMap contributors, ODbL)
- โมเดล [Ultralytics YOLO26](https://docs.ultralytics.com/) pretrained บน COCO (AGPL-3.0)
