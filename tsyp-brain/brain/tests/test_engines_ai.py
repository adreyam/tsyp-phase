"""
The engines' techs inside the Brain: in-process engine advisors, the AI layer (System 1 router + Gemini System 2,
here with a fake client, no network), A* routes for dispatched units, Q-learning advice for signal plans.
Run: python -m pytest brain/tests -q
"""
import os
import sys
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..")]

from citybrain.ai import AIAdvisor, SimilarityRouter  # noqa: E402
from citybrain.brain import Brain  # noqa: E402
from citybrain.config import load_config  # noqa: E402
from citybrain.contracts import set_mock_extensions  # noqa: E402
from citybrain.engines_inproc import InProcessEngines  # noqa: E402
from citybrain.qlearning import SignalLearner  # noqa: E402
from citybrain.routing import CityRouter  # noqa: E402
from citybrain.scenario import ScenarioRunner, load_scenarios  # noqa: E402


def _cfg(tmp_path, **over):
    return load_config(None, {"source": "mock", "guardian": {"mode": "mock"}, "logs": {"dir": str(tmp_path)}, **over})


class _Ev:
    """The few Event fields the in-process engines read."""
    def __init__(self, dev, fam, zone, value, unit, ts, seq):
        from types import SimpleNamespace as NS
        self.type, self.reading_id, self.ts, self.seq, self.zone = "reading", f"r-{dev}-{seq}", ts, seq, zone
        self.origin = NS(device_id=dev, family=fam)
        self.readings = {"v": NS(unit=unit)}
        self._v = value

    def value(self):
        return self._v


def test_inprocess_engines_answer_like_the_services(tmp_path):
    eng = InProcessEngines(_cfg(tmp_path))
    assert all(v["up"] for v in eng.status().values()), eng.status()
    t0 = datetime(2026, 10, 17, tzinfo=timezone.utc)
    for i in range(40):                                   # a zone-3 load climbing towards the 114 MW limit
        eng.observe(_Ev("z3-pl1", "power_load", "zone-3", 80 + i * 0.9, "MW", t0 + timedelta(seconds=2 * i), i + 1))
        eng.observe(_Ev("z2-wl1", "water_level", "zone-2", 8.6, "m", t0 + timedelta(seconds=2 * i), i + 1))
        eng.observe(_Ev("z1-aq1", "air_quality", "zone-1", 240, "AQI", t0 + timedelta(seconds=2 * i), i + 1))
    e = eng.energy("zone-3")
    assert e["ready"] and e["forecast_mw"] > e["load_mw"] and 0 <= e["p_overload"] <= 1
    f = eng.flood("zone-2")
    assert f["level"] in ("alert", "critical") and "above the danger mark" in f["reason"]
    a = eng.air("zone-1")
    assert a["level"] in ("high", "critical")
    eng.reset()
    assert eng.energy("zone-3") is None                   # a new run starts from nothing


def test_system1_router_sends_each_situation_to_its_axis():
    r = SimilarityRouter()
    assert r.route("Flood in zone-2. flood. both water sensors above 7 m and rising")[0] == "emergency"
    assert r.route("Traffic jam at z1-tc1. jam. above 140 veh/min")[0] == "transportation"
    assert r.route("Substation overload in zone-3. overload. 112 MW")[0] == "energy"
    assert r.route("Bins full in zone-6. bins. garbage bin fill 95%")[0] == "pollution"


def test_gemini_may_raise_severity_but_never_lower_it_nor_command(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "off")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    asked = []

    def fake_gemini(prompt):
        asked.append(prompt)
        sev = "critical" if "Flood" in prompt else "info"
        return {"summary": "test summary", "severity": sev, "advice": "keep the hospital road open",
                "also_involve": [{"axis": "transportation", "score": 0.8, "reason": "roads"}]}

    cfg = _cfg(tmp_path)
    b = Brain(cfg)
    try:
        b.orch.ai = AIAdvisor(cfg, client=fake_gemini)
        r = ScenarioRunner(b, load_scenarios()["CF01"], drive=True)
        res = r.run(timeout_s=180)
        assert res["verdict"] == "PASS", res["checks"]
        b.orch.ai.wait_idle()
        b.step()
        recs = [x for x in b.audit.since(0, 5000) if x["kind"] == "ai"]
        assert recs and asked and "engines" in asked[0]
        flood = [x for x in recs if "Flood" in x["summary"]]
        assert flood and flood[0]["payload"]["system2"]["summary"] == "test summary"
        for x in recs:                                     # info asked for the others: never lowered
            raised = x["payload"]["raised"]
            assert raised is None or ["info", "watch", "alert", "critical"].index(raised[1]) > \
                ["info", "watch", "alert", "critical"].index(raised[0])
        twin = [x for x in b.audit.since(0, 5000) if x["kind"] == "action" and x.get("source") == "ai"]
        assert not twin                                    # the AI never sends a command
    finally:
        b.stop()
        b.audit.close()
        set_mock_extensions(False)


def test_astar_routes_go_around_closed_junctions_and_floods():
    r = CityRouter()
    free = r.route("zone-1", "traffic_accident", "z1-tc1")
    assert free["ok"] and free["station"] == "Central Hospital" and free["nodes"][-1] == [3, 5]
    closed = r.route("zone-1", "fire", "z1-aq1", devices=[{"id": "z1-tc2", "zone": "zone-1",
                                                            "actuator_state": {"signal_plan": "all_red"}}])
    assert closed["ok"] and [5, 5] not in closed["nodes"]
    flood = r.route("zone-2", "flood", None, situations=[{"zone": "zone-2", "kind": "flood", "status": "active"}])
    assert flood["ok"] and flood["stops_at_edge_of"] and flood["avoided"]


def test_q_learning_prefers_a_green_wave_in_a_jam_and_normal_when_free():
    q = SignalLearner(source="model")                     # the queue model (no SUMO table)
    assert q.advise("z1-tc1", 160, "normal")["best"] == "green_wave"
    assert q.advise("z1-tc1", 70, "normal")["best"] == "normal"
    before = q.j["z1-tc1"].updates
    for f in (150, 145, 140, 120, 100):
        q.observe("z1-tc1", f, "green_wave")
    assert q.j["z1-tc1"].updates == before + 4             # it keeps learning from real readings (4 transitions)


def test_q_learning_starts_from_the_sumo_trained_table():
    q = SignalLearner()
    a = q.advise("z1-tc1", 160, "normal")
    jl = q.j["z1-tc1"]
    assert a["trained_in"] == "SUMO" and a["pretrained_episodes"] >= 100 and a["best"] in ("normal", "green_wave", "adaptive")
    ev = jl.sumo_eval                                      # measured in SUMO after training, on new episodes
    assert ev["learnt"] < ev["normal"]                     # fewer cars waiting than the fixed program


def test_yolo_sees_fire_and_smoke_on_the_mock_cameras_and_nothing_on_clear_frames():
    import pytest
    from citybrain.vision import CameraVision
    v = CameraVision()
    if not v.on:
        pytest.skip(f"camera vision off here: {v.error}")
    for scene, label in (("fire", "Fire"), ("smoke", "smoke")):
        for path in v.frames[scene]:
            assert any(d["label"] == label and d["conf"] >= 0.45 for d in v.detect(path)), path
    for path in v.frames["clear"]:
        assert not [d for d in v.detect(path) if d["conf"] >= 0.45], path
    v.set_scene("zone-4", "fire", 0.0)
    r = v.scan("zone-4", 25.0)
    assert r["camera"] == "z4-cam1" and r["fire"] >= 0.45 and r["frame"].startswith("fire-")
