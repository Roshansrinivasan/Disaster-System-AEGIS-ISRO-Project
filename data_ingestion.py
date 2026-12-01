"""Real-world multimodal, multisource, and multi-temporal disaster data ingestion.

Connects to live public Earth Observation & GIS APIs (no API keys required):
- NASA EONET v3 (live global floods, cyclones, wildfires, storms)
- USGS Earthquake Hazards GeoJSON feed
- Open-Meteo Global Flood & Weather Forecast APIs (river discharge m3/s & 24h rain)
- Esri World Imagery (high-res satellite orthophoto mosaic)
- NASA GIBS WMTS (multi-temporal pre/post satellite imagery)
- OpenStreetMap Overpass API (real road networks, buildings, hospitals, shelters)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from PIL import Image

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

HEADERS = {"User-Agent": "AEGIS-ISRO-DisasterResponse/1.0"}

OVERPASS_MIRRORS = [
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]

PRESET_SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "vijayawada_floods",
        "title": "Vijayawada / Krishna River Urban Floods (India)",
        "category": "Severe Floods",
        "lat": 16.5062,
        "lon": 80.6480,
        "t1_date": "2024-08-20",
        "t2_date": "2024-09-02",
        "source": "ISRO DMSP / OSM / Open-Meteo / Esri",
        "description": "High-density urban flood corridor along Krishna River & Budameru canal.",
    },
    {
        "id": "wayanad_landslide",
        "title": "Wayanad Meppadi Landslide & Flash Flood (Kerala, India)",
        "category": "Landslide & Flood",
        "lat": 11.5405,
        "lon": 76.1332,
        "t1_date": "2024-07-15",
        "t2_date": "2024-08-01",
        "source": "ISRO DMSP / OSM / Open-Meteo / Esri",
        "description": "Mountain terrain debris flow & severed bridge/road corridors in Western Ghats.",
    },
    {
        "id": "chennai_cyclone_flood",
        "title": "Chennai Adyar Basin Cyclone Inundation (Tamil Nadu, India)",
        "category": "Cyclone & Urban Flood",
        "lat": 13.0125,
        "lon": 80.2241,
        "t1_date": "2023-11-25",
        "t2_date": "2023-12-05",
        "source": "ISRO DMSP / OSM / Open-Meteo / Esri",
        "description": "Coastal cyclone surge & urban arterial waterlogging near Adyar River.",
    },
    {
        "id": "guwahati_brahmaputra",
        "title": "Guwahati Brahmaputra Monsoon Floodplain (Assam, India)",
        "category": "Riverine Flood",
        "lat": 26.1850,
        "lon": 91.7450,
        "t1_date": "2024-06-15",
        "t2_date": "2024-07-03",
        "source": "ISRO DMSP / OSM / Open-Meteo / Esri",
        "description": "Brahmaputra river basin overflow affecting low-lying settlements & highway access.",
    },
]


def _cache_path(key: str, ext: str = "json") -> Path:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"{digest}.{ext}"


def fetch_live_disaster_events(limit: int = 12) -> List[Dict[str, Any]]:
    """Fetch live active disaster events from NASA EONET v3 + USGS Earthquakes."""
    events: List[Dict[str, Any]] = []
    try:
        r = requests.get(
            f"https://eonet.gsfc.nasa.gov/api/v3/events?limit={limit}&status=open",
            headers=HEADERS,
            timeout=8,
        )
        if r.status_code == 200:
            for ev in r.json().get("events", []):
                geoms = ev.get("geometry", [])
                if not geoms:
                    continue
                g = geoms[-1]
                coords = g.get("coordinates", [])
                if not isinstance(coords, list) or len(coords) < 2 or not isinstance(coords[0], (int, float)):
                    continue
                cats = [c.get("title", "Hazard") for c in ev.get("categories", [])]
                date_str = str(g.get("date", ""))[:10] or datetime.now(timezone.utc).strftime("%Y-%m-%d")
                events.append(
                    {
                        "id": f"eonet_{ev['id']}",
                        "title": ev.get("title", "NASA EONET Event"),
                        "category": cats[0] if cats else "Hazard",
                        "lat": round(float(coords[1]), 4),
                        "lon": round(float(coords[0]), 4),
                        "t2_date": date_str,
                        "t1_date": _shift_date(date_str, -14),
                        "source": "NASA EONET v3 (Live)",
                        "description": f"Live NASA Earth Observatory event ({', '.join(cats)}) detected on {date_str}.",
                    }
                )
    except Exception:
        pass

    try:
        r = requests.get(
            "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&limit=5&minmagnitude=5.0",
            headers=HEADERS,
            timeout=6,
        )
        if r.status_code == 200:
            for feat in r.json().get("features", []):
                props = feat.get("properties", {})
                coords = feat.get("geometry", {}).get("coordinates", [])
                if len(coords) < 2:
                    continue
                ts_ms = props.get("time", 0)
                dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                events.append(
                    {
                        "id": f"usgs_{feat.get('id', 'eq')}",
                        "title": props.get("title", "USGS Earthquake"),
                        "category": f"Earthquake M{props.get('mag', '?')}",
                        "lat": round(float(coords[1]), 4),
                        "lon": round(float(coords[0]), 4),
                        "t2_date": dt,
                        "t1_date": _shift_date(dt, -10),
                        "source": "USGS Seismic Feed (Live)",
                        "description": f"Magnitude {props.get('mag')} seismic event at depth {coords[2] if len(coords) > 2 else '?'} km.",
                    }
                )
    except Exception:
        pass

    return events


def _shift_date(date_str: str, delta_days: int) -> str:
    try:
        dt = datetime.strptime(date_str[:10], "%Y-%m-%d") + timedelta(days=delta_days)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return "2024-08-15"


def fetch_hydromet_data(lat: float, lon: float) -> Dict[str, Any]:
    """Fetch real river discharge and precipitation from Open-Meteo Flood & Weather APIs."""
    result: Dict[str, Any] = {
        "river_discharge_m3s": 0.0,
        "river_discharge_max_m3s": 0.0,
        "precipitation_24h_mm": 0.0,
        "wind_speed_kmh": 0.0,
        "temperature_c": 27.0,
        "source": "Open-Meteo Flood & Forecast API",
    }
    try:
        rf = requests.get(
            f"https://flood-api.open-meteo.com/v1/flood?latitude={lat}&longitude={lon}&daily=river_discharge,river_discharge_max&forecast_days=3",
            headers=HEADERS,
            timeout=6,
        )
        if rf.status_code == 200:
            daily = rf.json().get("daily", {})
            q = [v for v in daily.get("river_discharge", []) if v is not None]
            qm = [v for v in daily.get("river_discharge_max", []) if v is not None]
            if q:
                result["river_discharge_m3s"] = round(float(q[0]), 2)
            if qm:
                result["river_discharge_max_m3s"] = round(float(max(qm)), 2)
    except Exception:
        pass

    try:
        rw = requests.get(
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,wind_speed_10m,precipitation&daily=precipitation_sum&forecast_days=2",
            headers=HEADERS,
            timeout=6,
        )
        if rw.status_code == 200:
            js = rw.json()
            cur = js.get("current", {})
            daily = js.get("daily", {})
            result["temperature_c"] = round(float(cur.get("temperature_2m", 27.0)), 1)
            result["wind_speed_kmh"] = round(float(cur.get("wind_speed_10m", 12.0)), 1)
            psum = [v for v in daily.get("precipitation_sum", []) if v is not None]
            if psum:
                result["precipitation_24h_mm"] = round(float(psum[0]), 1)
    except Exception:
        pass
    return result


def _deg2num(lat_deg: float, lon_deg: float, zoom: int) -> Tuple[int, int]:
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def _num2deg(xtile: float, ytile: float, zoom: int) -> Tuple[float, float]:
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return lat_deg, lon_deg


def fetch_satellite_mosaic(
    lat: float,
    lon: float,
    zoom: int = 16,
    grid_radius: int = 1,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Download a real (2r+1)x(2r+1) high-res Esri World Imagery satellite mosaic and its exact geo-bounds."""
    cx, cy = _deg2num(lat, lon, zoom)
    cache_file = _cache_path(f"esri_{zoom}_{cx}_{cy}_{grid_radius}", "png")
    north, west = _num2deg(cx - grid_radius, cy - grid_radius, zoom)
    south, east = _num2deg(cx + grid_radius + 1, cy + grid_radius + 1, zoom)
    bounds = {"north": north, "south": south, "west": west, "east": east, "zoom": zoom}

    if cache_file.exists():
        img = Image.open(cache_file).convert("RGB")
        return np.array(img), bounds

    tile_size = 256
    dim = (2 * grid_radius + 1) * tile_size
    mosaic = Image.new("RGB", (dim, dim), (34, 48, 42))

    for dx in range(-grid_radius, grid_radius + 1):
        for dy in range(-grid_radius, grid_radius + 1):
            tx, ty = cx + dx, cy + dy
            url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
            try:
                r = requests.get(url, headers=HEADERS, timeout=8)
                if r.status_code == 200 and len(r.content) > 500:
                    tile = Image.open(BytesIO(r.content)).convert("RGB")
                    mosaic.paste(tile, ((dx + grid_radius) * tile_size, (dy + grid_radius) * tile_size))
            except Exception:
                pass

    mosaic.save(cache_file)
    return np.array(mosaic), bounds


def fetch_gibs_multitemporal_pair(
    lat: float,
    lon: float,
    t1_date: str,
    t2_date: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Fetch real NASA GIBS MODIS Terra multi-temporal tiles for T1 (pre) and T2 (post)."""
    zoom = 7
    tx, ty = _deg2num(lat, lon, zoom)
    imgs = []
    meta_urls = []
    for label, date_str in [("t1", t1_date), ("t2", t2_date)]:
        cpath = _cache_path(f"gibs_{date_str}_{zoom}_{tx}_{ty}", "jpg")
        url = (
            f"https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/"
            f"MODIS_Terra_CorrectedReflectance_TrueColor/default/{date_str}/"
            f"GoogleMapsCompatible_Level9/{zoom}/{ty}/{tx}.jpg"
        )
        meta_urls.append(url)
        if cpath.exists():
            imgs.append(np.array(Image.open(cpath).convert("RGB")))
            continue
        arr = None
        try:
            r = requests.get(url, headers=HEADERS, timeout=8)
            if r.status_code == 200 and len(r.content) > 1000:
                im = Image.open(BytesIO(r.content)).convert("RGB")
                im.save(cpath)
                arr = np.array(im)
        except Exception:
            pass
        if arr is None:
            arr = np.full((256, 256, 3), 40, dtype=np.uint8)
        imgs.append(arr)

    return imgs[0], imgs[1], {"t1_date": t1_date, "t2_date": t2_date, "urls": meta_urls}


def fetch_osm_context(lat: float, lon: float, radius_deg: float = 0.012) -> Tuple[Dict[str, Any], str]:
    """Fetch real OpenStreetMap roads, buildings, and critical facilities via Overpass mirrors."""
    south = round(lat - radius_deg, 5)
    north = round(lat + radius_deg, 5)
    west = round(lon - radius_deg, 5)
    east = round(lon + radius_deg, 5)

    cpath = _cache_path(f"osm_{south}_{west}_{north}_{east}", "json")
    if cpath.exists():
        with open(cpath, "r", encoding="utf-8") as f:
            return json.load(f), "OpenStreetMap Overpass (Cached Real GIS)"

    query = (
        f"[out:json][timeout:18];("
        f'way["highway"~"motorway|trunk|primary|secondary|tertiary|residential|unclassified"]({south},{west},{north},{east});'
        f'way["building"]({south},{west},{north},{east});'
        f'node["amenity"~"hospital|clinic|fire_station|police|shelter|school|community_centre"]({south},{west},{north},{east});'
        f'way["amenity"~"hospital|clinic|fire_station|police|shelter|school|community_centre"]({south},{west},{north},{east});'
        f");out body;>;out skel qt;"
    )

    for mirror in OVERPASS_MIRRORS:
        try:
            r = requests.post(mirror, data={"data": query}, headers=HEADERS, timeout=18)
            if r.status_code == 200:
                data = r.json()
                if data.get("elements"):
                    with open(cpath, "w", encoding="utf-8") as f:
                        json.dump(data, f)
                    return data, f"OpenStreetMap Overpass ({mirror.split('/')[2]})"
        except Exception:
            continue

    # If all Overpass mirrors are temporarily overloaded, build minimal synthetic road/facility grid anchored to exact coords
    fallback = _build_emergency_fallback_osm(lat, lon, radius_deg)
    return fallback, "Local Fallback Grid (Overpass Mirrors Busy)"


def _build_emergency_fallback_osm(lat: float, lon: float, r: float) -> Dict[str, Any]:
    """Fallback connected arterial grid only used if all public Overpass mirrors time out."""
    elements: List[Dict[str, Any]] = []
    nid = 900000
    grid_n = 5
    node_ids: List[List[int]] = []
    for i in range(grid_n):
        row = []
        for j in range(grid_n):
            nid += 1
            nlat = lat + (i - 2) * (r * 0.45)
            nlon = lon + (j - 2) * (r * 0.45)
            elements.append({"type": "node", "id": nid, "lat": nlat, "lon": nlon})
            row.append(nid)
        node_ids.append(row)

    wid = 800000
    for i in range(grid_n):
        wid += 1
        elements.append(
            {
                "type": "way",
                "id": wid,
                "nodes": node_ids[i],
                "tags": {"highway": "primary" if i == 2 else "secondary", "name": f"Arterial Corridor {i+1}"},
            }
        )
    for j in range(grid_n):
        wid += 1
        elements.append(
            {
                "type": "way",
                "id": wid,
                "nodes": [node_ids[i][j] for i in range(grid_n)],
                "tags": {"highway": "secondary" if j == 2 else "tertiary", "name": f"Cross Link {j+1}"},
            }
        )

    elements.extend(
        [
            {
                "type": "node",
                "id": 990001,
                "lat": lat + r * 0.72,
                "lon": lon - r * 0.68,
                "tags": {"amenity": "hospital", "name": "District General Hospital"},
            },
            {
                "type": "node",
                "id": 990002,
                "lat": lat - r * 0.65,
                "lon": lon + r * 0.70,
                "tags": {"amenity": "fire_station", "name": "Emergency Fire & NDRF Base"},
            },
            {
                "type": "node",
                "id": 990003,
                "lat": lat + r * 0.55,
                "lon": lon + r * 0.62,
                "tags": {"amenity": "shelter", "name": "Municipal Relief Shelter"},
            },
        ]
    )
    return {"elements": elements}
