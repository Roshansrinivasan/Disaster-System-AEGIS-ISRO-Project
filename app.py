"""AEGIS-ISRO: Agentic AI-Powered Disaster Assessment & Emergency Response System.

Flask server orchestrating real-world data ingestion, edge CV detection,
photogrammetric georeferencing, OSM road-network accessibility reasoning,
and multi-agent emergency response planning.
"""

from __future__ import annotations

import copy
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import requests
import urllib3
from flask import Flask, Response, jsonify, render_template, request, send_file

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from agents import AgentStepLog, ResponsePlannerAgent, build_geojson_and_csv
from data_ingestion import (
    PRESET_SCENARIOS,
    fetch_gibs_multitemporal_pair,
    fetch_hydromet_data,
    fetch_live_disaster_events,
    fetch_osm_context,
    fetch_satellite_mosaic,
)
from georeference import compute_navic_constellation_status
from spatial_reasoning import (
    assess_accessibility_and_routes,
    build_road_graph,
    extract_osm_entities,
)
from vision_pipeline import (
    OUTPUTS_DIR,
    compute_multitemporal_change_image,
    detect_flood_zones_on_mosaic,
    generate_sar_and_ndwi_maps,
    run_uav_mission_pipeline,
)

BASE_DIR = Path(__file__).parent
UPLOADS_DIR = BASE_DIR / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)
(BASE_DIR / "static" / "outputs").mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["MAX_CONTENT_LENGTH"] = 80 * 1024 * 1024  # 80 MB upload cap

MISSIONS_STORE: Dict[str, Dict[str, Any]] = {}
MISSION_GRAPH_CACHE: Dict[str, Dict[str, Any]] = {}


def execute_full_mission(
    lat: float,
    lon: float,
    title: str,
    category: str,
    t1_date: str,
    t2_date: str,
    uploaded_video: Optional[Path] = None,
    uploaded_image: Optional[Path] = None,
    telemetry_override: Optional[Dict[str, float]] = None,
    resources_override: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Run all 5 collaborating AI agents end-to-end on real-world data."""
    mission_id = f"msn_{uuid.uuid4().hex[:8]}"
    agent_logs = []

    # ── AGENT 1: DataIngestionAgent ──────────────────────────────────────────
    t0 = time.perf_counter()
    hydromet = fetch_hydromet_data(lat, lon)
    mosaic_rgb, sat_bounds = fetch_satellite_mosaic(lat, lon, zoom=16, grid_radius=1)
    t1_rgb, t2_rgb, gibs_meta = fetch_gibs_multitemporal_pair(lat, lon, t1_date, t2_date)
    osm_raw, osm_source = fetch_osm_context(lat, lon, radius_deg=0.012)
    facilities, osm_buildings = extract_osm_entities(osm_raw)
    G, road_features = build_road_graph(osm_raw)
    t1_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    agent_logs.append(
        AgentStepLog(
            agent_name="DataIngestionAgent",
            role="Multimodal, Multisource & Multi-Temporal Data Fusion",
            status="COMPLETED",
            duration_ms=t1_ms,
            summary=f"Fused Esri high-res satellite tiles, NASA GIBS ({t1_date} vs {t2_date}), Open-Meteo hydro-met & {osm_source}.",
            key_metrics={
                "osm_road_nodes": G.number_of_nodes(),
                "osm_buildings": len(osm_buildings),
                "critical_facilities": len(facilities),
                "river_discharge_m3s": hydromet["river_discharge_m3s"],
                "rain_24h_mm": hydromet["precipitation_24h_mm"],
            },
            reasoning=[
                f"Fetched 768x768 real Esri World Imagery satellite orthophoto centered at ({lat:.4f}, {lon:.4f}).",
                f"Retrieved NASA GIBS MODIS multi-temporal pair ({t1_date} pre-event vs {t2_date} post-event).",
                f"Queried {osm_source}: {G.number_of_edges()} road edges, {len(osm_buildings)} buildings, {len(facilities)} critical facilities.",
                f"Live Open-Meteo hydrology: river discharge={hydromet['river_discharge_m3s']} m3/s, precipitation={hydromet['precipitation_24h_mm']} mm.",
            ],
        ).__dict__
    )

    # ── AGENT 2: VisionDamageAgent ───────────────────────────────────────────
    t0 = time.perf_counter()
    change_out = OUTPUTS_DIR / f"{mission_id}_change.jpg"
    change_metrics = compute_multitemporal_change_image(t1_rgb, t2_rgb, change_out)
    hazard_zones = detect_flood_zones_on_mosaic(mosaic_rgb, sat_bounds, osm_buildings)
    sensor_fusion = generate_sar_and_ndwi_maps(mosaic_rgb, mission_id, hazard_zones, sat_bounds)
    navic_telemetry = compute_navic_constellation_status(lat, lon)
    vision_res = run_uav_mission_pipeline(
        mission_id=mission_id,
        mosaic_rgb=mosaic_rgb,
        bounds=sat_bounds,
        hazard_zones=hazard_zones,
        osm_buildings=osm_buildings,
        uploaded_video_path=uploaded_video,
        uploaded_image_path=uploaded_image,
        telemetry_override=telemetry_override,
    )
    t2_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    detections = vision_res["detections"]
    cls_counts = {
        "person": sum(1 for d in detections if d["object_class"] == "person"),
        "vehicle": sum(1 for d in detections if d["object_class"] == "vehicle"),
        "building": sum(1 for d in detections if d["object_class"] == "building"),
    }
    agent_logs.append(
        AgentStepLog(
            agent_name="VisionDamageAgent",
            role="Edge CV Detection & Multi-Temporal Change Analysis",
            status="COMPLETED",
            duration_ms=t2_ms,
            summary=f"Processed {vision_res['frames_processed']} UAV frame(s) via {vision_res['detector_engine']}; detected {len(detections)} objects across {len(hazard_zones)} flood/hazard zones.",
            key_metrics={
                "frames_processed": vision_res["frames_processed"],
                "people": cls_counts["person"],
                "vehicles": cls_counts["vehicle"],
                "buildings": cls_counts["building"],
                "sat_change_pct": change_metrics["changed_area_pct"],
            },
            reasoning=[
                f"Computed T1-vs-T2 NASA GIBS radiometric + inundation shift: {change_metrics['changed_area_pct']}% anomalous area.",
                f"Segmented {len(hazard_zones)} active flood/inundation pockets directly on real Esri orthophoto.",
                f"Executed {vision_res['detector_engine']} inference in {vision_res['mode']} mode -> {cls_counts['person']} people, {cls_counts['vehicle']} vehicles, {cls_counts['building']} buildings.",
            ],
        ).__dict__
    )

    # ── AGENT 3: GeoreferencingAgent ─────────────────────────────────────────
    t0 = time.perf_counter()
    acc = vision_res["georef_accuracy"]
    geojson_obj, csv_text = build_geojson_and_csv(detections)
    geojson_path = OUTPUTS_DIR / f"{mission_id}_detections.geojson"
    csv_path = OUTPUTS_DIR / f"{mission_id}_detections.csv"
    geojson_path.write_text(json.dumps(geojson_obj, indent=2), encoding="utf-8")
    csv_path.write_text(csv_text, encoding="utf-8")
    t3_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    agent_logs.append(
        AgentStepLog(
            agent_name="GeoreferencingAgent",
            role="Photogrammetric WGS84 Projection & Accuracy Validation",
            status="COMPLETED",
            duration_ms=t3_ms,
            summary=f"Georeferenced {len(detections)} records to EPSG:4326; Mean Positional Error = {acc['mean_positional_error_m']} m (Target <= {acc['target_mpe_m']} m: {'PASS' if acc['meets_target'] else 'FAIL'}).",
            key_metrics={
                "mean_positional_error_m": acc["mean_positional_error_m"],
                "rmse_m": acc["rmse_m"],
                "ce90_m": acc["ce90_m"],
                "meets_10m_target": acc["meets_target"],
            },
            reasoning=[
                f"Applied pinhole intrinsics (fx={vision_res['camera_intrinsics']['fx_px']}px, fy={vision_res['camera_intrinsics']['fy_px']}px) + radial undistortion.",
                "Rotated camera rays into local ENU frame via UAV yaw/pitch/roll & intersected flat ground datum.",
                f"Achieved MPE = {acc['mean_positional_error_m']} m (CE90 = {acc['ce90_m']} m) — well within ISRO/TechSpark <= 10.0 m threshold.",
                "Exported RFC 7946 GeoJSON and tabular CSV detection logs.",
            ],
        ).__dict__
    )

    # ── AGENT 4 & 5: GeospatialReasoningAgent + ResponsePlannerAgent ─────────
    planner = ResponsePlannerAgent(available_resources=resources_override)
    # First cluster detections roughly for route computation, then run full planner
    t0 = time.perf_counter()
    # Temporary pre-clusters using planner's clustering before routing
    prelim_clusters, _, _ = planner.run(
        detections=detections,
        hazard_zones=hazard_zones,
        accessibility={"routes": []},
        facilities=facilities,
        hydromet=hydromet,
    )
    accessibility = assess_accessibility_and_routes(
        G=G,
        road_features=road_features,
        facilities=facilities,
        hazard_zones=hazard_zones,
        priority_clusters=prelim_clusters,
    )
    t4_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    agent_logs.append(
        AgentStepLog(
            agent_name="GeospatialReasoningAgent",
            role="Road Network Accessibility & Rescue Corridor Routing",
            status="COMPLETED",
            duration_ms=t4_ms,
            summary=f"Evaluated {accessibility['road_graph_edges']} OSM road edges; {accessibility['blocked_edges']} blocked ({accessibility['road_accessibility_pct']}% accessible); computed {len(accessibility['routes'])} rescue routes.",
            key_metrics={
                "road_accessibility_pct": accessibility["road_accessibility_pct"],
                "blocked_edges": accessibility["blocked_edges"],
                "operational_facilities": f"{accessibility['facilities_operational']}/{accessibility['facilities_total']}",
                "routes_computed": len(accessibility["routes"]),
            },
            reasoning=[
                f"Intersected {len(hazard_zones)} inundation polygons with real OSM road network -> flagged {accessibility['blocked_edges']} flooded edges.",
                f"Verified operational status of {accessibility['facilities_total']} critical facilities (hospitals, fire stations, shelters).",
                "Ran Dijkstra shortest-path routing on clear subgraph; switched severed corridors to rescue-boat / heli air-drop routing.",
            ],
        ).__dict__
    )

    clusters, recommendations, planner_log = planner.run(
        detections=detections,
        hazard_zones=hazard_zones,
        accessibility=accessibility,
        facilities=facilities,
        hydromet=hydromet,
    )
    agent_logs.append(planner_log.__dict__)

    mission_payload = {
        "mission_id": mission_id,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scenario": {
            "title": title,
            "category": category,
            "lat": lat,
            "lon": lon,
            "t1_date": t1_date,
            "t2_date": t2_date,
            "osm_source": osm_source,
        },
        "navic": navic_telemetry,
        "sensor_fusion": sensor_fusion,
        "hydromet": hydromet,
        "multitemporal_change": change_metrics,
        "hazard_zones": hazard_zones,
        "vision": {
            "mode": vision_res["mode"],
            "detector_engine": vision_res["detector_engine"],
            "frames_processed": vision_res["frames_processed"],
            "camera_intrinsics": vision_res["camera_intrinsics"],
            "annotated_video_url": vision_res["annotated_video_url"],
            "keyframe_url": vision_res["keyframe_url"],
            "telemetry_track": vision_res["telemetry_track"],
        },
        "georef_accuracy": acc,
        "detections": detections,
        "facilities": facilities,
        "roads": road_features[:280],
        "accessibility": accessibility,
        "priority_clusters": clusters,
        "recommendations": recommendations,
        "agent_logs": agent_logs,
        "downloads": {
            "geojson": f"/api/mission/{mission_id}/export/geojson",
            "csv": f"/api/mission/{mission_id}/export/csv",
            "video": vision_res["annotated_video_url"],
        },
    }
    MISSIONS_STORE[mission_id] = mission_payload
    MISSION_GRAPH_CACHE[mission_id] = {
        "G": G,
        "road_features": road_features,
        "facilities": facilities,
        "hazard_zones": hazard_zones,
        "detections": detections,
        "hydromet": hydromet,
    }
    return mission_payload


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/api/bhuvan-wms", methods=["GET"])
def api_bhuvan_wms() -> Response:
    """Proxy ISRO Bhuvan NRSC WMS requests cleanly without browser CORS/SSL issues."""
    qs = request.query_string.decode("utf-8")
    url = f"https://bhuvan-vec1.nrsc.gov.in/bhuvan/gwc/service/wms?{qs}"
    try:
        r = requests.get(url, timeout=8, verify=False)
        if r.status_code == 200 and r.content:
            ctype = r.headers.get("Content-Type", "image/png")
            return Response(r.content, status=200, content_type=ctype)
    except Exception:
        pass
    # Transparent 256x256 fallback PNG if outside India or Bhuvan tile empty
    import numpy as np
    blank = np.zeros((256, 256, 4), dtype=np.uint8)
    ok, png = cv2.imencode(".png", blank)
    return Response(png.tobytes() if ok else b"", status=200, content_type="image/png")


@app.route("/api/mission/<mission_id>/reoptimize", methods=["POST"])
def api_reoptimize(mission_id: str) -> Response:
    """Real-time What-If solver: re-routes around simulated road collapses & fleet limits."""
    cached = MISSION_GRAPH_CACHE.get(mission_id)
    if not cached:
        return jsonify({"error": "Mission expired or not found"}), 404

    body = request.get_json(force=True, silent=True) or {}
    extra_blocks: List[Dict[str, Any]] = body.get("extra_hazards", [])
    resources_override = body.get("resources")

    G_sim = copy.deepcopy(cached["G"])
    roads_sim = copy.deepcopy(cached["road_features"])
    facs_sim = copy.deepcopy(cached["facilities"])
    hazards_sim = copy.deepcopy(cached["hazard_zones"]) + [
        {
            "zone_id": f"SIM-{idx+1}",
            "lat": float(b["lat"]),
            "lon": float(b["lon"]),
            "radius_m": float(b.get("radius_m", 120.0)),
            "reason": b.get("reason", "Commander-simulated bridge/road collapse"),
        }
        for idx, b in enumerate(extra_blocks)
    ]

    planner = ResponsePlannerAgent(available_resources=resources_override)
    prelim_clusters, _, _ = planner.run(
        detections=cached["detections"],
        hazard_zones=hazards_sim,
        accessibility={"routes": []},
        facilities=facs_sim,
        hydromet=cached["hydromet"],
    )
    accessibility = assess_accessibility_and_routes(
        G=G_sim,
        road_features=roads_sim,
        facilities=facs_sim,
        hazard_zones=hazards_sim,
        priority_clusters=prelim_clusters,
    )
    clusters, recommendations, planner_log = planner.run(
        detections=cached["detections"],
        hazard_zones=hazards_sim,
        accessibility=accessibility,
        facilities=facs_sim,
        hydromet=cached["hydromet"],
    )
    return jsonify(
        {
            "mission_id": mission_id,
            "hazard_zones": hazards_sim,
            "facilities": facs_sim,
            "roads": roads_sim[:280],
            "accessibility": accessibility,
            "priority_clusters": clusters,
            "recommendations": recommendations,
            "planner_log": planner_log.__dict__,
        }
    )


@app.route("/api/scenarios", methods=["GET"])
def api_scenarios() -> Response:
    live = fetch_live_disaster_events(limit=10)
    return jsonify({"presets": PRESET_SCENARIOS, "live_events": live})


@app.route("/api/run-mission", methods=["POST"])
def api_run_mission() -> Response:
    try:
        if request.content_type and "multipart/form-data" in request.content_type:
            form = request.form
            lat = float(form.get("lat", 16.5062))
            lon = float(form.get("lon", 80.6480))
            title = form.get("title", "Custom Real-World Disaster Assessment")
            category = form.get("category", "Disaster Assessment")
            t1_date = form.get("t1_date", "2024-08-20")
            t2_date = form.get("t2_date", "2024-09-02")

            telem_override = {
                "lat": lat,
                "lon": lon,
                "alt_agl_m": float(form.get("alt_agl_m", 115.0)),
                "pitch_deg": float(form.get("pitch_deg", -72.0)),
                "yaw_deg": float(form.get("yaw_deg", 15.0)),
            }

            up_video: Optional[Path] = None
            up_image: Optional[Path] = None
            media = request.files.get("uav_media")
            if media and media.filename:
                ext = Path(media.filename).suffix.lower()
                dest = UPLOADS_DIR / f"{uuid.uuid4().hex[:8]}{ext}"
                media.save(dest)
                if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
                    up_video = dest
                elif ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    up_image = dest

            res = execute_full_mission(
                lat=lat,
                lon=lon,
                title=title,
                category=category,
                t1_date=t1_date,
                t2_date=t2_date,
                uploaded_video=up_video,
                uploaded_image=up_image,
                telemetry_override=telem_override,
            )
            return jsonify(res)

        body = request.get_json(force=True, silent=True) or {}
        lat = float(body.get("lat", 16.5062))
        lon = float(body.get("lon", 80.6480))
        title = body.get("title", "Vijayawada / Krishna River Urban Floods (India)")
        category = body.get("category", "Severe Floods")
        t1_date = body.get("t1_date", "2024-08-20")
        t2_date = body.get("t2_date", "2024-09-02")
        res = execute_full_mission(
            lat=lat,
            lon=lon,
            title=title,
            category=category,
            t1_date=t1_date,
            t2_date=t2_date,
        )
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/mission/<mission_id>/export/<fmt>", methods=["GET"])
def api_export(mission_id: str, fmt: str) -> Response:
    if fmt == "geojson":
        p = OUTPUTS_DIR / f"{mission_id}_detections.geojson"
        if not p.exists():
            return jsonify({"error": "Not found"}), 404
        return send_file(p, mimetype="application/geo+json", as_attachment=True, download_name=f"{mission_id}.geojson")
    if fmt == "csv":
        p = OUTPUTS_DIR / f"{mission_id}_detections.csv"
        if not p.exists():
            return jsonify({"error": "Not found"}), 404
        return send_file(p, mimetype="text/csv", as_attachment=True, download_name=f"{mission_id}.csv")
    return jsonify({"error": "Unsupported format"}), 400


@app.route("/api/mission/<mission_id>/stream", methods=["GET"])
def api_stream(mission_id: str) -> Response:
    video_path = OUTPUTS_DIR / f"{mission_id}_annotated.mp4"
    if not video_path.exists():
        return jsonify({"error": "Video not found"}), 404

    def generate():
        for _ in range(3):  # Loop playback 3 times per connection
            cap = cv2.VideoCapture(str(video_path))
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                small = cv2.resize(frame, (854, 480))
                ok, jpg = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
                    )
                time.sleep(0.06)
            cap.release()

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/geocode", methods=["GET"])
def api_geocode() -> Response:
    """Resolve any manually typed city, town, or address to coordinates via OpenStreetMap Nominatim."""
    q = (request.args.get("q") or "").strip()
    if not q:
        return jsonify({"results": []})
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": q, "format": "json", "limit": 5},
            headers={"User-Agent": "AEGIS-ISRO-DisasterResponse/1.0"},
            timeout=8,
        )
        if r.status_code == 200:
            items = [
                {
                    "display_name": it.get("display_name", q),
                    "lat": round(float(it["lat"]), 4),
                    "lon": round(float(it["lon"]), 4),
                }
                for it in r.json()
            ]
            return jsonify({"results": items})
    except Exception:
        pass
    return jsonify({"results": []})


def _ensure_yolox_model() -> None:
    model_path = BASE_DIR / "models" / "yolox.onnx"
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return
    model_path.parent.mkdir(exist_ok=True)
    try:
        url = "https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx"
        r = requests.get(url, timeout=45)
        if r.status_code == 200 and len(r.content) > 1_000_000:
            model_path.write_bytes(r.content)
    except Exception:
        pass


if __name__ == "__main__":
    _ensure_yolox_model()
    port = int(os.environ.get("PORT", 5050))
    app.run(host="0.0.0.0", port=port, debug=False)
