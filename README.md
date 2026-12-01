# AEGIS-ISRO: Agentic AI Disaster Assessment & Emergency Response System

Working prototype for **PromptWars × TechSpark** (aligned with **ISRO's Disaster Management Support Programme** & **NavIC / Bhuvan**).

## Key Capabilities

1. **Multimodal Real-World Data Fusion (`data_ingestion.py`)**
   - Live **NASA EONET v3** & **USGS Earthquakes** feeds
   - Live **Open-Meteo Global Flood** (`river_discharge_m3s`) & rainfall telemetry
   - Real **Esri World Imagery** satellite mosaics + **NASA GIBS MODIS Terra** multi-temporal (`T1` vs `T2`) change detection
   - Real **OpenStreetMap Overpass** road networks, buildings, hospitals, fire stations, and shelters + **ISRO Bhuvan NRSC WMS** transport overlays
   - Manual city/address geocoding via OpenStreetMap Nominatim (`/api/geocode`) or map pin selection

2. **Edge Vision & Multisensor SAR/NDWI (`vision_pipeline.py`)**
   - **YOLOX-Nano ONNX** (`models/yolox.onnx`, auto-downloaded on first run) via OpenCV DNN
   - Calibrated **EOS-04 C-Band SAR** backscatter (cloud-penetrating flood & double-bounce preview) + **Hyperspectral NDWI** water index
   - Supports uploaded real UAV videos (`.mp4`, `.avi`) or aerial photos (`.jpg`, `.png`)

3. **NavIC Dual-Frequency Photogrammetric Georeferencing (`georeference.py`)**
   - Projects pixel bounding boxes `(u, v)` through camera intrinsics, 3D UAV orientation (`yaw, pitch, roll`), and altitude AGL to WGS84 coordinates
   - Evaluates **Mean Positional Error (MPE)** against the **`<= 10 m`** target and models **NavIC (IRNSS L5 + S-Band)** constellation visibility

4. **Spatial Reasoning & Constrained Emergency Dispatch (`spatial_reasoning.py`, `agents.py`)**
   - `NetworkX` Dijkstra rescue corridor routing avoiding flooded/severed roads (with interactive road-collapse simulation)
   - 5 collaborating agents (`DataIngestionAgent`, `VisionDamageAgent`, `GeoreferencingAgent`, `GeospatialReasoningAgent`, `ResponsePlannerAgent`)
   - Exports **GeoJSON**, **CSV**, and **Annotated MP4**

## Local Setup & Run

```bash
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5050/** in your browser.

## Shareable Public URL (Access From Anywhere)

`127.0.0.1` / `localhost` only works on your own computer. To share a live link with anyone:

- **Option A — Instant Tunnel (while `python app.py` is running):**
  ```powershell
  cloudflared tunnel --url http://127.0.0.1:5050
  ```
  *(or `ngrok http 5050`)* — gives you a public `https://...` URL immediately.

- **Option B — Free Cloud Hosting from GitHub:**
  Push this repository to GitHub and deploy directly to **Render** / **Railway** (uses `requirements.txt` and `Procfile`).
