"""
Routes for the units the Brain dispatches, with the pollution engine's A* (brain/axes/pollution/engine/brain/src/
pathfinding.py, its Graph from graph.py), over the street grid of the control center's city map.

The city map is a 10 x 10 block grid (rows A-J, columns 1-10). Streets run between blocks; a crossing is (c, r),
c and r in 0..10 (crossing "+F4" = the top-left corner of block F4 = (3, 5)). Main streets (North Road, Central
Avenue, South Road; West, Market and East Street) are 50 km/h, the others 30 km/h. The harbour (east of zone-2) has
no street. Blocks are 100 m.

What a route avoids (it is removed from the graph, except where the unit has to go):
  * a junction whose traffic controller is on all_red or red_restriction (closed by the Brain, e.g. a crash or a flood)
  * the crossings around a water sensor of a zone with an open flood situation
  * the crossings of an open accident

The units start at the station the map shows for them (fire crews and rescue teams at the fire stations, ambulances
at the hospitals, police, the waste depot, the substations), the nearest one by A* cost. Advisory and visual only:
the Twin decides where its units go; this shows the way the Brain would send them and why.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set, Tuple

from .engines_inproc import load

ROWS = "ABCDEFGHIJ"
MAIN_H = {3: "North Road", 5: "Central Avenue", 7: "South Road"}
MAIN_V = {2: "West Street", 5: "Market Street", 8: "East Street"}
BLOCK_M = 100.0
# Same spots as GM_DEV / GM_MARKS in control_center/static/app.js ("+F4" = crossing, "E4" = block)
DEV_SPOT = {
    "zone-1": {"tc1": "+F4", "tc2": "+F6", "aq1": "D4", "ec1": "E4", "pl1": "D6", "ss1": "G3", "wl1": "G5", "wl2": "G6", "bn1": "F5", "bn2": "E6"},
    "zone-2": {"tc1": "+E9", "tc2": "+H9", "aq1": "D8", "ec1": "G8", "pl1": "E8", "ss1": "I8", "wl1": "H9", "wl2": "J9", "bn1": "F8", "bn2": "J8"},
    "zone-3": {"tc1": "+B9", "tc2": "+C10", "aq1": "A9", "ec1": "C9", "pl1": "A8", "ss1": "B10", "wl1": "C8", "wl2": "C10", "bn1": "A10", "bn2": "B8"},
    "zone-4": {"tc1": "+D2", "tc2": "+F2", "aq1": "A1", "ec1": "C2", "pl1": "E1", "ss1": "E2", "wl1": "G1", "wl2": "B1", "bn1": "D1", "bn2": "F2"},
    "zone-5": {"tc1": "+B5", "tc2": "+C7", "aq1": "A4", "ec1": "C6", "pl1": "A7", "ss1": "B3", "wl1": "C3", "wl2": "A6", "bn1": "B4", "bn2": "C5"},
    "zone-6": {"tc1": "+I3", "tc2": "+I6", "aq1": "H3", "ec1": "H5", "pl1": "H2", "ss1": "J1", "wl1": "I1", "wl2": "I7", "bn1": "J4", "bn2": "J6"},
}
STATIONS = {
    "fire": {"B6": "Fire St. 1", "F9": "Fire St. 2"},
    "hospital": {"C6": "Central Hospital", "H5": "South Medical"},
    "police": {"C2": "North Police", "G8": "South Police"},
    "depot": {"J4": "Waste Depot"},
    "power": {"A8": "N. Substation", "H2": "S. Substation"},
}
LANDMARKS = {b for v in STATIONS.values() for b in v} | {"A3", "B4", "E5", "E7", "I9", "J9"}
UNIT = {   # incident type -> (station kind, unit name)
    "fire": ("fire", "fire crew"), "flood": ("fire", "rescue team"), "earthquake": ("fire", "rescue team"),
    "medical_emergency": ("hospital", "ambulance"), "medical_surge": ("hospital", "ambulance"),
    "traffic_accident": ("hospital", "ambulance"), "air_hazard": ("fire", "hazmat crew"),
    "blackout": ("power", "grid repair crew"), "waste_collection": ("depot", "garbage truck"),
}
SPOT_FOR = {"flood": "wl1", "fire": "aq1", "earthquake": "ss1", "waste_collection": "bn1", "traffic_accident": "tc1",
            "blackout": "pl1", "air_hazard": "aq1"}
CLOSED_PLANS = {"all_red", "red_restriction"}


def cell(block: str) -> Tuple[int, int]:
    return int(block[1:]) - 1, ROWS.index(block[0])


def name(n: Tuple[int, int]) -> str:
    """Crossing (c, r) as the map names it: "+F4" (top-left corner of block F4); edges of the city get "+K".. / 11."""
    c, r = n
    return f"+{ROWS[r] if r < 10 else 'K'}{c + 1}"


def spot_crossing(zone: str, key: str) -> Optional[Tuple[int, int]]:
    """The crossing where a unit stops for a device (the same rounding the map does)."""
    s = DEV_SPOT.get(zone, {}).get(key)
    if not s:
        return None
    if s[0] == "+":
        return cell(s[1:])
    c, r = cell(s)
    if s in LANDMARKS:
        return c, r
    ox = 0.2 if key[:2] in ("aq", "ec", "pl") else 0.8
    return (c + (1 if ox > 0.5 else 0)), r + 1


def station_start(block: str) -> Tuple[int, int]:
    c, r = cell(block)
    return c, r + 1                      # the unit leaves by the street under its block


class CityRouter:
    def __init__(self):
        self.astar = load("astar").astar
        self.Graph = load("graph").Graph

    def _graph(self, closed: Set[Tuple[int, int]]):
        g = self.Graph()
        for c in range(11):
            for r in range(11):
                if (c, r) not in closed:
                    g.add_node(name((c, r)), lat=r * 0.0009, lon=c * 0.0009)   # ~100 m per block, for the heuristic
        for c in range(11):
            for r in range(11):
                for dc, dr in ((1, 0), (0, 1)):
                    a, b = (c, r), (c + dc, r + dr)
                    if b[0] > 10 or b[1] > 10 or a in closed or b in closed:
                        continue
                    if dc == 0 and c == 10 and r >= 3:             # the harbour: no street east of zone-2
                        continue
                    main = (dr == 0 and r in MAIN_H) or (dc == 0 and c in MAIN_V)
                    g.add_road(name(a), name(b), speed_kmh=50 if main else 30, length_m=BLOCK_M)
        return g

    def closures(self, devices: Iterable[dict], situations: Iterable[dict]) -> Dict[Tuple[int, int], str]:
        out: Dict[Tuple[int, int], str] = {}
        for d in devices:
            st = d.get("actuator_state") or {}
            plan = next((v for v in st.values() if v in CLOSED_PLANS), None)
            if plan and "-tc" in d.get("id", ""):
                zone, key = d.get("zone"), d["id"].split("-", 1)[1]
                n = spot_crossing(zone, key)
                if n:
                    out[n] = f"junction {d['id']} {plan}"
        for s in situations:
            if s.get("status") == "resolved":
                continue
            zone, kind = s.get("zone"), s.get("kind")
            if kind == "flood" and zone in DEV_SPOT:
                for key in ("wl1", "wl2"):
                    c, r = cell(DEV_SPOT[zone][key])
                    for n in ((c, r), (c + 1, r), (c, r + 1), (c + 1, r + 1)):
                        out.setdefault(n, f"flooded street ({zone} {key})")
            if kind in ("accident", "crash") and zone in DEV_SPOT:
                n = spot_crossing(zone, "tc1")
                if n:
                    out.setdefault(n, f"accident ({zone})")
        return out

    def route(self, zone: str, incident: str, device: Optional[str] = None, devices: Iterable[dict] = (),
              situations: Iterable[dict] = ()) -> Optional[dict]:
        kind, unit = UNIT.get(incident, ("fire", "response unit"))
        key = device.split("-", 1)[1] if device and device.startswith(f"z{zone[-1]}-") else SPOT_FOR.get(incident, "ec1")
        goal = spot_crossing(zone, key) or spot_crossing(zone, "ec1")
        if goal is None:
            return None
        closed = self.closures(devices, situations)
        edge, goals = None, [goal]
        if goal in closed and closed[goal].startswith("flooded"):      # stop at the edge of the water
            edge = goal
            goals = [n for _, n in sorted((abs(c - goal[0]) + abs(r - goal[1]), (c, r)) for c in range(11)
                                          for r in range(11) if (c, r) not in closed)][:8]
        best = None
        for gl in goals:
            why = {n: w for n, w in closed.items() if n != gl}
            for block, sname in STATIONS[kind].items():
                start = station_start(block)
                g = self._graph(set(why) - {start})
                res = self.astar(g, name(start), name(gl))
                if res is None or not res.nodes:
                    continue
                if best is None or res.cost_s < best[0].cost_s:
                    best = (res, block, sname)
            if best is not None:
                goal = gl
                break
        if best is None:
            return {"zone": zone, "incident": incident, "unit": unit, "ok": False, "goal": list(goal),
                    "reason": f"no open street to {name(goal)}", "avoided": [f"{name(n)} {w}" for n, w in closed.items()]}
        res, block, sname = best
        nodes = [[int(n[2:]) - 1, ROWS.index(n[1]) if n[1] != "K" else 10] for n in res.nodes]
        # which closures were next to the straight way (so the story can say what the route went around)
        near = [f"{name(n)} {w}" for n, w in why.items() if min(abs(n[0] - a) + abs(n[1] - b) for a, b in nodes) <= 1]
        return {"zone": zone, "incident": incident, "unit": unit, "ok": True, "station": sname, "station_block": block,
                "nodes": nodes, "goal": list(goal), "cost_s": round(res.cost_s, 1), "expanded": res.expanded,
                "length_m": round((len(nodes) - 1) * BLOCK_M), "avoided": near,
                "stops_at_edge_of": name(edge) if edge else None, "algorithm": "A* (pollution engine)"}
