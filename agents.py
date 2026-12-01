"""Specialised Agentic AI Coordinator for Disaster Assessment & Emergency Response.

Implements 5 collaborating domain agents with explicit reasoning traces:
  1. DataIngestionAgent       - Multimodal, multisource & multi-temporal data fusion
  2. VisionDamageAgent        - Edge CV object detection + multi-temporal flood/damage analysis
  3. GeoreferencingAgent      - Photogrammetric projection + <=10m MPE validation + GeoJSON/CSV
  4. GeospatialReasoningAgent - OSM road network accessibility & rescue route optimization
  5. ResponsePlannerAgent     - Multi-criteria prioritization & explainable resource allocation
"""

from __future__ import annotations

import csv
import io
import json
import math
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import DBSCAN

from georeference import (
    CameraIntrinsics,
    UAVTelemetry,
    evaluate_georeferencing_accuracy,
    geodesic_distance_m,
    pixel_to_wgs84,
)
from spatial_reasoning import (
    assess_accessibility_and_routes,
    build_road_graph,
    extract_osm_entities,
)


@dataclass
class AgentStepLog:
    agent_name: str
    role: str
    status: str
    duration_ms: float
    summary: str
    key_metrics: Dict[str, Any]
    reasoning: List[str]


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ResponsePlannerAgent:
    """Agent 5: Prioritizes affected clusters & generates explainable emergency deployment plans."""

    def __init__(self, available_resources: Optional[Dict[str, int]] = None) -> None:
        self.resources = available_resources or {
            "NDRF Rescue Boats": 6,
            "ALS Ambulances": 5,
            "Medical Rapid Teams": 4,
            "Heavy Debris Clearers": 3,
            "Supply Air-Drop UAVs": 4,
        }

    def run(
        self,
        detections: List[Dict[str, Any]],
        hazard_zones: List[Dict[str, Any]],
        accessibility: Dict[str, Any],
        facilities: List[Dict[str, Any]],
        hydromet: Dict[str, Any],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], AgentStepLog]:
        t0 = time.perf_counter()

        # Cluster georeferenced detections using DBSCAN in projected meter-approx space
        if not detections:
            clusters = []
        else:
            ref_lat = float(np.mean([d["lat"] for d in detections]))
            m_per_lat = 111132.0
            m_per_lon = 111320.0 * math.cos(math.radians(ref_lat))
            coords_m = np.array(
                [[(d["lat"] - ref_lat) * m_per_lat, d["lon"] * m_per_lon] for d in detections],
                dtype=np.float64,
            )
            labels = DBSCAN(eps=95.0, min_samples=1).fit_predict(coords_m)
            cluster_map: Dict[int, List[Dict[str, Any]]] = {}
            for det, lbl in zip(detections, labels):
                cluster_map.setdefault(int(lbl), []).append(det)

            clusters = []
            river_discharge = float(hydromet.get("river_discharge_m3s") or 0.0)
            precip_24h = float(hydromet.get("precipitation_24h_mm") or 0.0)
            hydro_bonus = min(15.0, river_discharge / 150.0 + precip_24h / 10.0)

            route_by_cluster = {r["cluster_id"]: r for r in accessibility.get("routes", [])}

            for idx, (cid, items) in enumerate(sorted(cluster_map.items()), start=1):
                c_lat = float(np.mean([x["lat"] for x in items]))
                c_lon = float(np.mean([x["lon"] for x in items]))
                n_people = sum(1 for x in items if x["object_class"] == "person")
                n_vehicles = sum(1 for x in items if x["object_class"] == "vehicle")
                n_buildings = sum(1 for x in items if x["object_class"] == "building")
                n_damaged = sum(
                    1 for x in items if x.get("damage_state") in {"SEVERE_FLOOD", "COLLAPSED_OR_DAMAGED", "STRANDED"}
                )
                n_affected = sum(1 for x in items if x["object_class"] == "affected_area")

                cluster_id = f"ZONE-{idx:02d}"
                route = route_by_cluster.get(cluster_id)
                road_severed = (route is not None) and (not route.get("road_accessible", True))

                # Transparent weighted risk formula (0-100)
                score = (
                    n_people * 16.0
                    + n_damaged * 10.0
                    + n_buildings * 4.5
                    + n_vehicles * 4.0
                    + n_affected * 8.0
                    + (14.0 if road_severed else 0.0)
                    + hydro_bonus
                )
                score = round(min(99.5, max(12.0, score)), 1)
                severity = (
                    "CRITICAL"
                    if score >= 70.0
                    else "HIGH"
                    if score >= 48.0
                    else "MODERATE"
                    if score >= 28.0
                    else "LOW"
                )

                nearest_fac = None
                if facilities:
                    nearest_fac = min(
                        facilities,
                        key=lambda f: geodesic_distance_m(c_lat, c_lon, f["lat"], f["lon"]),
                    )

                clusters.append(
                    {
                        "cluster_id": cluster_id,
                        "lat": round(c_lat, 6),
                        "lon": round(c_lon, 6),
                        "risk_score": score,
                        "severity": severity,
                        "people_detected": n_people,
                        "vehicles_detected": n_vehicles,
                        "buildings_detected": n_buildings,
                        "damaged_assets": n_damaged,
                        "road_severed": road_severed,
                        "nearest_facility": nearest_fac["name"] if nearest_fac else "Regional Command Staging",
                        "detections_count": len(items),
                    }
                )

            clusters.sort(key=lambda c: c["risk_score"], reverse=True)

        # Allocate available resources greedily to highest-priority zones
        remaining = dict(self.resources)
        recommendations: List[Dict[str, Any]] = []
        route_by_cluster = {r["cluster_id"]: r for r in accessibility.get("routes", [])}

        for rank, cl in enumerate(clusters, start=1):
            cid = cl["cluster_id"]
            route = route_by_cluster.get(cid)
            assigned: Dict[str, int] = {}
            reasons: List[str] = []

            if cl["people_detected"] > 0:
                reasons.append(f"{cl['people_detected']} person(s) detected in hazard footprint")
            if cl["damaged_assets"] > 0:
                reasons.append(f"{cl['damaged_assets']} severely affected/damaged asset(s)")
            if cl["road_severed"]:
                reasons.append("Primary road corridor severed by inundation/debris")

            # Boats if road severed or high flood impact
            if (cl["road_severed"] or cl["severity"] in {"CRITICAL", "HIGH"}) and remaining["NDRF Rescue Boats"] > 0:
                boats = min(remaining["NDRF Rescue Boats"], 2 if cl["people_detected"] >= 2 else 1)
                assigned["NDRF Rescue Boats"] = boats
                remaining["NDRF Rescue Boats"] -= boats

            # Ambulances & Medical teams if road accessible & people present
            if cl["people_detected"] > 0 and remaining["ALS Ambulances"] > 0:
                amb = min(remaining["ALS Ambulances"], 2 if cl["severity"] == "CRITICAL" else 1)
                assigned["ALS Ambulances"] = amb
                remaining["ALS Ambulances"] -= amb
            if cl["severity"] in {"CRITICAL", "HIGH"} and remaining["Medical Rapid Teams"] > 0:
                assigned["Medical Rapid Teams"] = 1
                remaining["Medical Rapid Teams"] -= 1

            # Supply drones for severed or high-risk clusters
            if (cl["road_severed"] or cl["severity"] == "CRITICAL") and remaining["Supply Air-Drop UAVs"] > 0:
                assigned["Supply Air-Drop UAVs"] = 1
                remaining["Supply Air-Drop UAVs"] -= 1

            # Debris clearers when roads are blocked and vehicles/buildings impacted
            if cl["road_severed"] and remaining["Heavy Debris Clearers"] > 0:
                assigned["Heavy Debris Clearers"] = 1
                remaining["Heavy Debris Clearers"] -= 1

            dispatch_origin = route["origin_facility"] if route else cl["nearest_facility"]
            eta_min = route["eta_min"] if route else 12.0
            access_mode = route["access_mode"] if route else "Direct Emergency Dispatch"

            recommendations.append(
                {
                    "priority_rank": rank,
                    "cluster_id": cid,
                    "severity": cl["severity"],
                    "risk_score": cl["risk_score"],
                    "target_coords": [cl["lat"], cl["lon"]],
                    "dispatch_from": dispatch_origin,
                    "access_mode": access_mode,
                    "eta_min": eta_min,
                    "allocated_resources": assigned,
                    "rationale": "; ".join(reasons) if reasons else "Preventive reconnaissance & relief staging",
                    "action_summary": (
                        f"Deploy {', '.join(f'{v}x {k}' for k, v in assigned.items()) or 'Recon UAV patrol'} "
                        f"from {dispatch_origin} via {access_mode} (ETA {eta_min} min)."
                    ),
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        log = AgentStepLog(
            agent_name="ResponsePlannerAgent",
            role="Multi-Criteria Prioritization & Resource Deployment",
            status="COMPLETED",
            duration_ms=elapsed_ms,
            summary=f"Prioritized {len(clusters)} incident zones and allocated emergency assets across {len(recommendations)} dispatch plans.",
            key_metrics={
                "priority_zones": len(clusters),
                "critical_zones": sum(1 for c in clusters if c["severity"] == "CRITICAL"),
                "resources_deployed": sum(sum(r["allocated_resources"].values()) for r in recommendations),
                "resources_reserve": sum(remaining.values()),
            },
            reasoning=[
                f"Clustered {len(detections)} georeferenced detections via 95m spatial DBSCAN.",
                f"Fused real hydrometeorological pressure (discharge={hydromet.get('river_discharge_m3s', 0)} m³/s, 24h rain={hydromet.get('precipitation_24h_mm', 0)} mm) into urgency scoring.",
                "Assigned rescue boats + supply UAVs first to road-severed zones; routed ALS ambulances from nearest operational OSM hospital.",
            ],
        )
        return clusters, recommendations, log


def build_geojson_and_csv(detections: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
    """Serialize georeferenced detection records into RFC 7946 GeoJSON and CSV."""
    features = []
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "detection_id",
            "frame_id",
            "timestamp",
            "object_class",
            "confidence",
            "damage_state",
            "bbox_x1",
            "bbox_y1",
            "bbox_x2",
            "bbox_y2",
            "latitude",
            "longitude",
            "altitude_m",
            "positional_error_m",
            "detector_source",
        ]
    )

    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [d["lon"], d["lat"], d.get("alt_m", 0.0)],
                },
                "properties": {
                    "detection_id": d["id"],
                    "frame_id": d["frame_id"],
                    "timestamp": d["timestamp"],
                    "object_class": d["object_class"],
                    "confidence": d["confidence"],
                    "damage_state": d.get("damage_state", "ASSESSED"),
                    "bbox": d["bbox"],
                    "positional_error_m": d.get("positional_error_m"),
                    "detector_source": d.get("detector_source", "yolov8n-onnx"),
                },
            }
        )
        writer.writerow(
            [
                d["id"],
                d["frame_id"],
                d["timestamp"],
                d["object_class"],
                d["confidence"],
                d.get("damage_state", "ASSESSED"),
                x1,
                y1,
                x2,
                y2,
                d["lat"],
                d["lon"],
                d.get("alt_m", 0.0),
                d.get("positional_error_m", ""),
                d.get("detector_source", "yolov8n-onnx"),
            ]
        )

    geojson = {
        "type": "FeatureCollection",
        "metadata": {
            "generated_at": _now_iso(),
            "crs": "EPSG:4326",
            "total_detections": len(features),
        },
        "features": features,
    }
    return geojson, buf.getvalue()
