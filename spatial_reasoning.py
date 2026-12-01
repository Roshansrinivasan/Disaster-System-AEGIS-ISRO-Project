"""Geospatial reasoning, OSM road network graph, accessibility & rescue routing module."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
from shapely.geometry import LineString, Point, Polygon

from georeference import geodesic_distance_m


ROAD_SPEED_KMH = {
    "motorway": 70.0,
    "trunk": 55.0,
    "primary": 45.0,
    "secondary": 35.0,
    "tertiary": 30.0,
    "residential": 22.0,
    "unclassified": 20.0,
    "service": 15.0,
    "track": 12.0,
}


def build_road_graph(osm_data: Dict[str, Any]) -> Tuple[nx.Graph, List[Dict[str, Any]]]:
    """Build a NetworkX road graph from real OpenStreetMap Overpass JSON."""
    G = nx.Graph()
    nodes: Dict[int, Tuple[float, float]] = {}
    road_features: List[Dict[str, Any]] = []

    for el in osm_data.get("elements", []):
        if el.get("type") == "node":
            nodes[el["id"]] = (float(el["lat"]), float(el["lon"]))

    for el in osm_data.get("elements", []):
        if el.get("type") != "way":
            continue
        tags = el.get("tags", {})
        hw = tags.get("highway")
        if not hw or hw in {"footway", "path", "steps", "cycleway", "pedestrian"}:
            continue
        nds = el.get("nodes", [])
        coords = [nodes[nid] for nid in nds if nid in nodes]
        if len(coords) < 2:
            continue

        speed_kmh = ROAD_SPEED_KMH.get(hw, 25.0)
        name = tags.get("name", f"{hw.title()} Road #{el['id']}")

        for i in range(len(nds) - 1):
            u, v = nds[i], nds[i + 1]
            if u not in nodes or v not in nodes:
                continue
            lat1, lon1 = nodes[u]
            lat2, lon2 = nodes[v]
            dist_m = max(1.0, geodesic_distance_m(lat1, lon1, lat2, lon2))
            G.add_node(u, lat=lat1, lon=lon1)
            G.add_node(v, lat=lat2, lon=lon2)
            G.add_edge(
                u,
                v,
                way_id=el["id"],
                name=name,
                highway=hw,
                length_m=dist_m,
                speed_kmh=speed_kmh,
                travel_min=(dist_m / 1000.0) / speed_kmh * 60.0,
                blocked=False,
                block_reason="",
            )

        road_features.append(
            {
                "way_id": el["id"],
                "name": name,
                "highway": hw,
                "coords": [[round(c[0], 6), round(c[1], 6)] for c in coords],
                "blocked": False,
            }
        )

    return G, road_features


def extract_osm_entities(osm_data: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract critical facilities (hospitals, fire stations, shelters, police) and buildings from OSM."""
    nodes: Dict[int, Tuple[float, float]] = {}
    for el in osm_data.get("elements", []):
        if el.get("type") == "node":
            nodes[el["id"]] = (float(el["lat"]), float(el["lon"]))

    facilities: List[Dict[str, Any]] = []
    buildings: List[Dict[str, Any]] = []

    facility_amenities = {
        "hospital": "Hospital",
        "clinic": "Medical Clinic",
        "fire_station": "Fire Station",
        "police": "Police Station",
        "shelter": "Emergency Shelter",
        "school": "School (Relief Camp Candidate)",
        "community_centre": "Community Relief Center",
        "place_of_worship": "Relief Staging Point",
    }

    for el in osm_data.get("elements", []):
        tags = el.get("tags", {})
        if el.get("type") == "node":
            lat, lon = float(el["lat"]), float(el["lon"])
        elif el.get("type") == "way":
            pts = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
            if not pts:
                continue
            lat = sum(p[0] for p in pts) / len(pts)
            lon = sum(p[1] for p in pts) / len(pts)
        else:
            continue

        amenity = tags.get("amenity", "")
        emergency = tags.get("emergency", "")
        if amenity in facility_amenities or emergency in {"hospital", "fire_station", "shelter"}:
            ftype = facility_amenities.get(amenity, emergency.replace("_", " ").title())
            facilities.append(
                {
                    "id": f"osm-{el['type']}-{el['id']}",
                    "name": tags.get("name") or f"{ftype} ({el['id'] % 1000})",
                    "type": ftype,
                    "amenity": amenity or emergency,
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "operational": True,
                }
            )
        elif "building" in tags:
            buildings.append(
                {
                    "id": f"bldg-{el['id']}",
                    "name": tags.get("name", f"Building #{el['id'] % 10000}"),
                    "building_type": tags.get("building", "yes"),
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                }
            )

    return facilities, buildings


def _nearest_graph_node(G: nx.Graph, lat: float, lon: float) -> Optional[Tuple[int, float]]:
    best_node = None
    best_dist = float("inf")
    for nid, data in G.nodes(data=True):
        d = geodesic_distance_m(lat, lon, data["lat"], data["lon"])
        if d < best_dist:
            best_dist = d
            best_node = nid
    if best_node is None:
        return None
    return best_node, best_dist


def assess_accessibility_and_routes(
    G: nx.Graph,
    road_features: List[Dict[str, Any]],
    facilities: List[Dict[str, Any]],
    hazard_zones: List[Dict[str, Any]],
    priority_clusters: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Mark flooded/blocked road edges, evaluate facility isolation, and compute rescue routes."""
    blocked_way_ids = set()
    blocked_segments: List[Dict[str, Any]] = []

    # Approximate meters-per-degree around hazard centroids for fast edge intersection
    for u, v, data in G.edges(data=True):
        u_lat, u_lon = G.nodes[u]["lat"], G.nodes[u]["lon"]
        v_lat, v_lon = G.nodes[v]["lat"], G.nodes[v]["lon"]
        mid_lat = 0.5 * (u_lat + v_lat)
        mid_lon = 0.5 * (u_lon + v_lon)

        for hz in hazard_zones:
            dist_m = geodesic_distance_m(mid_lat, mid_lon, hz["lat"], hz["lon"])
            if dist_m <= hz.get("radius_m", 90.0):
                data["blocked"] = True
                data["block_reason"] = hz.get("reason", "Flood inundation / debris")
                blocked_way_ids.add(data["way_id"])
                blocked_segments.append(
                    {
                        "name": data["name"],
                        "highway": data["highway"],
                        "coords": [[round(u_lat, 6), round(u_lon, 6)], [round(v_lat, 6), round(v_lon, 6)]],
                        "reason": data["block_reason"],
                    }
                )
                break

    for rf in road_features:
        if rf["way_id"] in blocked_way_ids:
            rf["blocked"] = True

    # Mark facilities inside severe hazard radius as degraded/compromised
    for fac in facilities:
        for hz in hazard_zones:
            if geodesic_distance_m(fac["lat"], fac["lon"], hz["lat"], hz["lon"]) <= hz.get("radius_m", 90.0) * 0.75:
                fac["operational"] = False
                fac["status_note"] = f"Impacted by {hz.get('reason', 'flooding')}"
                break
        if fac["operational"]:
            fac["status_note"] = "Operational & accessible"

    # Build unblocked subgraph for emergency vehicle routing
    G_open = nx.Graph()
    for nid, ndata in G.nodes(data=True):
        G_open.add_node(nid, **ndata)
    for u, v, edata in G.edges(data=True):
        if not edata.get("blocked", False):
            G_open.add_edge(u, v, **edata)

    operational_facilities = [f for f in facilities if f["operational"]]
    if not operational_facilities:
        operational_facilities = facilities

    routes: List[Dict[str, Any]] = []
    for cluster in priority_clusters:
        c_lat, c_lon = cluster["lat"], cluster["lon"]
        target_snap = _nearest_graph_node(G_open, c_lat, c_lon) if G_open.number_of_nodes() > 0 else None

        best_route: Optional[Dict[str, Any]] = None
        for fac in operational_facilities:
            # Prefer medical/fire facilities for critical clusters
            if G_open.number_of_nodes() > 0 and target_snap is not None:
                src_snap = _nearest_graph_node(G_open, fac["lat"], fac["lon"])
                if src_snap is not None:
                    src_node, _ = src_snap
                    dst_node, _ = target_snap
                    try:
                        path_nodes = nx.shortest_path(G_open, src_node, dst_node, weight="length_m")
                        path_len_m = sum(
                            G_open[path_nodes[i]][path_nodes[i + 1]]["length_m"]
                            for i in range(len(path_nodes) - 1)
                        )
                        travel_min = sum(
                            G_open[path_nodes[i]][path_nodes[i + 1]]["travel_min"]
                            for i in range(len(path_nodes) - 1)
                        )
                        # Add preference weight for hospitals / fire stations
                        score_penalty = 0.0 if fac["amenity"] in {"hospital", "fire_station", "clinic"} else 350.0
                        effective = path_len_m + score_penalty
                        if best_route is None or effective < best_route["_effective"]:
                            coords = [[round(fac["lat"], 6), round(fac["lon"], 6)]] + [
                                [round(G_open.nodes[n]["lat"], 6), round(G_open.nodes[n]["lon"], 6)]
                                for n in path_nodes
                            ] + [[round(c_lat, 6), round(c_lon, 6)]]
                            best_route = {
                                "_effective": effective,
                                "cluster_id": cluster["cluster_id"],
                                "origin_facility": fac["name"],
                                "origin_type": fac["type"],
                                "origin_coords": [fac["lat"], fac["lon"]],
                                "destination_coords": [c_lat, c_lon],
                                "access_mode": "Road Rescue Corridor (Clear)",
                                "road_accessible": True,
                                "distance_km": round(path_len_m / 1000.0, 2),
                                "eta_min": round(max(2.0, travel_min), 1),
                                "waypoints": coords,
                            }
                    except nx.NetworkXNoPath:
                        pass

        if best_route is None and operational_facilities:
            # Fallback: road network severed -> boat / helicopter / UAV air-drop corridor
            nearest_fac = min(
                operational_facilities,
                key=lambda f: geodesic_distance_m(f["lat"], f["lon"], c_lat, c_lon),
            )
            direct_m = geodesic_distance_m(nearest_fac["lat"], nearest_fac["lon"], c_lat, c_lon)
            best_route = {
                "_effective": direct_m,
                "cluster_id": cluster["cluster_id"],
                "origin_facility": nearest_fac["name"],
                "origin_type": nearest_fac["type"],
                "origin_coords": [nearest_fac["lat"], nearest_fac["lon"]],
                "destination_coords": [c_lat, c_lon],
                "access_mode": "Road Severed -> Rescue Boat / Heli / UAV Drop",
                "road_accessible": False,
                "distance_km": round(direct_m / 1000.0, 2),
                "eta_min": round(max(3.0, (direct_m / 1000.0) / 18.0 * 60.0), 1),
                "waypoints": [
                    [nearest_fac["lat"], nearest_fac["lon"]],
                    [c_lat, c_lon],
                ],
            }

        if best_route is not None:
            best_route.pop("_effective", None)
            routes.append(best_route)

    total_edges = G.number_of_edges()
    blocked_count = sum(1 for _, _, d in G.edges(data=True) if d.get("blocked", False))
    return {
        "road_graph_nodes": G.number_of_nodes(),
        "road_graph_edges": total_edges,
        "blocked_edges": blocked_count,
        "road_accessibility_pct": round(100.0 * (1.0 - blocked_count / max(1, total_edges)), 1),
        "blocked_segments": blocked_segments[:150],
        "routes": routes,
        "facilities_total": len(facilities),
        "facilities_operational": sum(1 for f in facilities if f["operational"]),
    }
