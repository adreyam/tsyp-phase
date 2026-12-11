"""
The axis engines run inside the Brain (engines.mode: inprocess, the default). No extra service, no port.

The algorithms are the engine teams' own code, loaded from brain/axes/<axis>/engine (the same files that ship in
brain-engines.zip), each under a private package name so that two folders both called "src" do not clash:

    energy     axes/energy/engine/brain/src/energy_brain/triplet_c.py   TripletCAdvisor
               AdaptiveForecaster (45 s ahead) + P(overload) / expected exposure per grid state
    emergency  axes/emergency/engine/src/modules/triplet_c_flood.py     TripletCFloodFeed
               FloodEngine composite risk index (water level + rain + soil), level low/watch/warning/critical
    pollution  axes/pollution/engine/brain/src/triplet_c_air.py        TripletCAirFeed
               inverse EPA AQI -> PM2.5 / O3 / NO2 -> air risk score with smoothing, level normal..critical
    routing    axes/pollution/engine/brain/src/pathfinding.py           A* over the street grid (citybrain/routing.py)

Same answers and the same shapes as the HTTP engines (citybrain/engines.py), so the agents do not know which one
they talk to. Each trusted reading is fed to its engine at once (no batching needed in-process). An engine that
fails to load or raises is switched off and reported in status(); the agents then decide on their rules alone.
Advisory only: nothing here can call the Twin.
"""
from __future__ import annotations

import importlib
import sys
import threading
import types
from pathlib import Path
from typing import Dict, Optional

from .contracts import Event

AXES_DIR = Path(__file__).resolve().parents[2] / "axes"
PKGS = {
    "cb_engine_energy": "energy/engine/brain/src/energy_brain",
    "cb_engine_energy.adapters": "energy/engine/brain/src/energy_brain/adapters",
    "cb_engine_emergency": "emergency/engine/src",
    "cb_engine_emergency.modules": "emergency/engine/src/modules",
    "cb_engine_pollution": "pollution/engine/brain/src",
}
FEEDS = {"energy": "power_load", "emergency": "water_level", "pollution": "air_quality"}


def _packages() -> None:
    """Register each engine folder as a package without running its __init__ (the energy adapters' __init__ pulls in
    httpx for the engine's own REST client, which the Brain does not need)."""
    for alias, rel in PKGS.items():
        if alias not in sys.modules:
            m = types.ModuleType(alias)
            m.__path__ = [str(AXES_DIR / rel)]
            m.__package__ = alias
            sys.modules[alias] = m


def load(name: str):
    """Import one engine module: load('energy') -> the energy engine's triplet_c module, etc."""
    _packages()
    return importlib.import_module({
        "energy": "cb_engine_energy.triplet_c",
        "emergency": "cb_engine_emergency.modules.triplet_c_flood",
        "pollution": "cb_engine_pollution.triplet_c_air",
        "astar": "cb_engine_pollution.pathfinding",
        "graph": "cb_engine_pollution.graph",
    }[name])


class InProcessEngines:
    name = "inprocess"

    def __init__(self, cfg=None):
        self._lock = threading.RLock()
        self.errors: Dict[str, str] = {}
        self.fed: Dict[str, int] = {k: 0 for k in FEEDS}
        self.asked: Dict[str, int] = {k: 0 for k in FEEDS}
        self.last: Dict[str, dict] = {}          # (engine:zone) -> last advice, for the dashboard
        self.mods: Dict[str, object] = {}
        for k in FEEDS:
            try:
                self.mods[k] = load(k)
            except Exception as e:               # a missing dependency only switches that engine off
                self.errors[k] = f"not loaded: {type(e).__name__}: {e}"
        self.reset()

    def reset(self) -> None:
        """New engine state (a Test Book run starts from a clean Brain, and its clock starts again)."""
        with self._lock:
            self.eng: Dict[str, object] = {}
            if "energy" in self.mods:
                self.eng["energy"] = self.mods["energy"].TripletCAdvisor()
            if "emergency" in self.mods:
                self.eng["emergency"] = self.mods["emergency"].TripletCFloodFeed()
            if "pollution" in self.mods:
                self.eng["pollution"] = self.mods["pollution"].TripletCAirFeed()
            self.now: Dict[str, object] = {}     # latest reading time per engine (the Twin's clock, not wall time)
            self.last.clear()

    # ------------------------------------------------------------------ feed
    def observe(self, ev: Event) -> None:
        if ev.type != "reading":
            return
        for engine, fam in FEEDS.items():
            if ev.origin.family != fam or engine not in self.eng:
                continue
            r = {"reading_id": ev.reading_id, "device_id": ev.origin.device_id, "device_type": fam, "ts": ev.ts,
                 "seq": ev.seq, "value": ev.value(), "unit": next(iter(ev.readings.values())).unit,
                 "location": ev.zone, "status": "ok"}
            try:
                with self._lock:
                    if engine == "energy":
                        self.eng[engine].ingest([r])
                    elif engine == "emergency":
                        self.now[engine] = ev.ts.timestamp()
                        self.eng[engine].ingest([{**r, "ts": ev.ts.isoformat()}], now=self.now[engine])
                    else:
                        self.now[engine] = ev.ts
                        self.eng[engine].ingest([{**r, "ts": ev.ts.isoformat()}], now=ev.ts)
                self.fed[engine] += 1
            except Exception as e:
                self.errors[engine] = f"{type(e).__name__}: {e}"

    def flush(self) -> None:                     # nothing queued: readings go in as they come
        pass

    # ------------------------------------------------------------------ advice
    def _ask(self, engine: str, zone: str) -> Optional[dict]:
        eng = self.eng.get(engine)
        if eng is None:
            return None
        try:
            with self._lock:
                if engine == "energy":
                    a = eng.advice(zone)
                    if a.get("reason") == "no readings yet":
                        return None
                    a["ready"] = bool(eng.options(zone).get("forecast_ready"))
                elif engine == "emergency":
                    a = eng.assess(zone, now=self.now.get(engine))
                else:
                    a = eng.assess(zone)
            self.asked[engine] += 1
            self.last[f"{engine}:{zone}"] = a
            return a
        except Exception as e:
            self.errors[engine] = f"{type(e).__name__}: {e}"
            return None

    def energy(self, zone: str) -> Optional[dict]:
        return self._ask("energy", zone)

    def flood(self, zone: str) -> Optional[dict]:
        return self._ask("emergency", zone)

    def air(self, zone: str) -> Optional[dict]:
        return self._ask("pollution", zone)

    def grid_state(self, device_id: str, state: str) -> None:
        eng = self.eng.get("energy")
        if eng is None:
            return
        try:
            with self._lock:
                eng.set_grid_state(device_id, self.mods["energy"].GridState(state))
        except Exception as e:
            self.errors["energy"] = f"{type(e).__name__}: {e}"

    def status(self) -> dict:
        algo = {"energy": "AdaptiveForecaster 45 s + P(overload)", "emergency": "FloodEngine risk index",
                "pollution": "inverse AQI -> PM2.5/O3/NO2 air risk"}
        return {k: {"mode": "inprocess", "algorithm": algo[k], "up": k in self.eng and k not in self.errors,
                    "readings": self.fed[k], "asked": self.asked[k], "last_error": self.errors.get(k)} for k in FEEDS}

    def snapshot(self) -> dict:
        """Last advice per engine and zone (dashboard)."""
        return dict(self.last)
