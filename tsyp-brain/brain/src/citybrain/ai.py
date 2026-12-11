"""
The Brain's AI layer: a second look at every new situation, in two systems (the design of the emergency engine's
LangGraph orchestrator, brain/axes/emergency/engine/src/orchestrator.py, brought into the running Brain).

    System 1 (fast, always on)  Laya's LayaRouter when the `laya` package is installed; otherwise a built-in
                                similarity router over the same axis descriptions (LAYA_CRITERIA). It answers in
                                well under a millisecond: which axes does this situation concern, and how sure.
    System 2 (deliberate)       Gemini (Google AI, REST generateContent with function calling), only when
                                GEMINI_API_KEY is set (in .env, never in the repo). It reads the situation with the
                                engines' advice and the other open situations and calls assess_situation():
                                a plain-words summary, a severity, which other axes should be involved and why.

What the AI may do, and what it may not:
  * it explains (an "ai" record in the audit log, the story, the timeline);
  * it may RAISE a situation's severity (watch -> alert -> critical), never lower it (the safety floor of the
    engine design: a rule's verdict can never be downgraded by a model);
  * it never sends a command to the Twin and never changes a plan. The rule agents decide; arbitration and the
    Guardian's trust gate are unchanged.

Gemini runs in a background worker (rate-limited, with a timeout), so a slow or missing network never slows the
Brain's loop; the result is applied at the next pass (Orchestrator.tick). Without a key the Brain runs System 1 only.
"""
from __future__ import annotations

import json
import math
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from typing import Callable, Dict, List, Optional, Tuple

AXES = ("emergency", "transportation", "pollution", "energy")
SEVERITIES = ("info", "watch", "alert", "critical")

# The engine's Laya criteria, with its axis names mapped to the Brain's (mobility -> transportation,
# environment -> pollution) and the words the Triplet C Twin uses added.
LAYA_CRITERIA = {
    "emergency": ("seismic earthquake waveform motion, fire and dense smoke detection, hydrology flood sensors, rising "
                  "water levels, flood, valve, gas leaks, gunshot, structural collapse, accident, crash, injured, "
                  "ambulance, emergency calls, medical, life safety, rescue, dispatch unit"),
    "transportation": ("traffic congestion index, jam, queue, flow, road closures, junction, signal plan, green wave, "
                       "all red, parking full occupancy, street queue spillover, transit delays, emergency responder "
                       "route clearance, vehicles"),
    "pollution": ("air pollution, PM2.5, PM10, ozone O3, NO2, hazardous AQI, air quality, smog, smoke plume, garbage "
                  "bin full, collection overflow, waste, odor VOC spikes, toxic gas, noise"),
    "energy": ("power grid load, MW, substation overload, outages, blackout, feeder overloads, shed load, grid transfer, "
               "grid_a grid_b, electricity, street light circuit faults"),
}

ROUTER_SYSTEM = """You are the deliberative AI of a smart city's City Brain (Triplet C city, zones zone-1..zone-6;
zone-5 is the University & Hospital). Four rule-based agents (emergency, transportation, pollution, energy) have
just opened a situation from trusted sensor readings. You do not command anything: the agents and the arbitration
keep the decisions. You give a second opinion by calling assess_situation exactly once:
- summary: one or two plain sentences an operator understands (what is happening, why it matters).
- severity: info, watch, alert or critical. Raise it only with a concrete reason (people at risk, the hospital zone,
  a chain of effects such as a flood closing roads or a blackout stopping pumps).
- also_involve: every OTHER axis that should act or watch, with a score 0..1 and a short reason. Omit irrelevant ones.
- advice: one short sentence for the operator."""

ASSESS_DECL = {
    "name": "assess_situation",
    "description": "Second opinion on one City Brain situation.",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "summary": {"type": "STRING", "description": "Plain-words summary for an operator."},
            "severity": {"type": "STRING", "enum": list(SEVERITIES)},
            "also_involve": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
                "axis": {"type": "STRING", "enum": list(AXES)},
                "score": {"type": "NUMBER"},
                "reason": {"type": "STRING"}}, "required": ["axis", "score", "reason"]}},
            "advice": {"type": "STRING"},
        },
        "required": ["summary", "severity", "also_involve"],
    },
}

_WORD = re.compile(r"[a-z0-9.]+")


def _tokens(text: str) -> List[str]:
    out = []
    for w in _WORD.findall(text.lower().replace("_", " ")):
        w = w.strip(".")
        if len(w) < 2:
            continue
        for suf in ("ing", "ed", "es", "s"):         # a light stemmer: floods/flooded -> flood
            if len(w) > 4 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


class SimilarityRouter:
    """Built-in System 1 when Laya is not installed: TF-IDF cosine between the situation and each axis description,
    turned into probabilities with a softmax. Same inputs and outputs as the engine's LayaRouter."""
    name = "similarity router"

    def __init__(self, criteria: Dict[str, str] = LAYA_CRITERIA, temperature: float = 0.08):
        self.temp = temperature
        docs = {a: Counter(_tokens(t)) for a, t in criteria.items()}
        df = Counter(w for c in docs.values() for w in c)
        n = len(docs)
        self.idf = {w: math.log((1 + n) / (1 + d)) + 1 for w, d in df.items()}
        self.vec = {a: self._norm({w: c * self.idf[w] for w, c in doc.items()}) for a, doc in docs.items()}

    @staticmethod
    def _norm(v: Dict[str, float]) -> Dict[str, float]:
        s = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {k: x / s for k, x in v.items()}

    def route(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        q = self._norm({w: c * self.idf.get(w, 0.0) for w, c in Counter(_tokens(text)).items()})
        sims = {a: sum(q.get(w, 0.0) * x for w, x in v.items()) for a, v in self.vec.items()}
        if not any(sims.values()):
            return "deliberate", 0.0, {a: 0.25 for a in sims}
        m = max(sims.values())
        ex = {a: math.exp((s - m) / self.temp) for a, s in sims.items()}
        tot = sum(ex.values())
        probs = {a: round(e / tot, 3) for a, e in ex.items()}
        best = max(probs, key=probs.get)
        return best, probs[best], probs


class LayaSystem1:
    """The real Laya router (pip install laya), with the same criteria as the engine. Used when importable."""
    name = "Laya"

    def __init__(self, threshold: float = 0.60):
        from laya.integrations.langchain import LayaRouter          # optional dependency
        self.r = LayaRouter(criteria=LAYA_CRITERIA, instructions="Which urban specialist axis must handle this situation?",
                            confidence_threshold=threshold, fallback="deliberate")

    def route(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        route = self.r.invoke(text)
        ans = (self.r.last_decision or {}).get("answers", {}).get("route", {})
        probs = {a: float(p) for a, p in ans.get("probabilities", {}).items() if a in AXES}
        return route, float(ans.get("answer_confidence", ans.get("confidence", 0.0))), probs


def make_system1(threshold: float = 0.60):
    try:
        return LayaSystem1(threshold)
    except Exception:
        return SimilarityRouter()


class GeminiClient:
    """Gemini over plain HTTPS (no SDK needed): models/{model}:generateContent with a forced function call."""
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, key: str, model: str, timeout_s: float = 12.0):
        self.key, self.model, self.timeout = key, model, timeout_s

    def __call__(self, prompt: str) -> dict:
        body = {
            "systemInstruction": {"parts": [{"text": ROUTER_SYSTEM}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "tools": [{"functionDeclarations": [ASSESS_DECL]}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["assess_situation"]}},
            "generationConfig": {"temperature": 0.1},
        }
        req = urllib.request.Request(self.URL.format(model=self.model), data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": self.key})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:              # keep Google's own message (bad key, unknown model, quota)
            try:
                msg = json.loads(e.read().decode()).get("error", {}).get("message", "")
            except Exception:
                msg = ""
            raise RuntimeError(f"Gemini HTTP {e.code}: {msg[:160]}") from None
        for cand in data.get("candidates", []):
            for part in (cand.get("content") or {}).get("parts", []):
                fc = part.get("functionCall")
                if fc and fc.get("name") == "assess_situation":
                    return dict(fc.get("args") or {})
        raise RuntimeError("Gemini returned no assess_situation call")


def _key() -> Optional[str]:
    """GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment; start_brain loads .env. Never from the repo."""
    k = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    return None if k.strip().lower() in ("", "off", "none") else k


class AIAdvisor:
    def __init__(self, cfg, client: Optional[Callable[[str], dict]] = None):
        a = cfg.ai
        self.cfg = a
        self.system1 = make_system1(a.system1_threshold)
        key = _key()
        model = os.getenv("GEMINI_MODEL") or os.getenv("CITY_BRAIN_MODEL") or a.model
        self.client = client or (GeminiClient(key, model, a.timeout_s) if key and a.system2 else None)
        self.model = model if self.client is not None and client is None else ("test client" if client else None)
        self.jobs: "queue.Queue[dict]" = queue.Queue(maxsize=a.queue)
        self.done: deque = deque()
        self.seen: Dict[str, float] = {}
        self.stats = {"system1": 0, "system2": 0, "raised": 0, "errors": 0, "skipped": 0}
        self.last_error: Optional[str] = None
        self.last: deque = deque(maxlen=20)
        self._next = 0.0
        self._worker: Optional[threading.Thread] = None
        if self.client is not None:
            self._worker = threading.Thread(target=self._run, name="brain-ai", daemon=True)
            self._worker.start()

    # ------------------------------------------------------------------ input
    def consider(self, situation: dict, context: dict) -> dict:
        """A new situation: System 1 now (returned, and queued for the audit), System 2 in the background."""
        text = f"{situation.get('title')}. {situation.get('kind')}. {situation.get('reason')}"
        try:
            route, conf, probs = self.system1.route(text)
        except Exception as e:
            route, conf, probs = "deliberate", 0.0, {}
            self.last_error = f"system 1: {type(e).__name__}: {e}"
        self.stats["system1"] += 1
        s1 = {"router": self.system1.name, "route": route, "confidence": round(conf, 3), "probabilities": probs}
        job = {"situation": situation, "context": context, "system1": s1, "t": time.time()}
        key = situation.get("id")
        if self.client is not None and key and time.time() - self.seen.get(key, 0) > self.cfg.repeat_after_s:
            self.seen[key] = time.time()
            try:
                self.jobs.put_nowait(job)
            except queue.Full:
                self.stats["skipped"] += 1
                self.done.append({**job, "system2": None})
        else:
            self.done.append({**job, "system2": None})
        return s1

    # ------------------------------------------------------------------ worker
    def _prompt(self, job: dict) -> str:
        return ("Situation just opened by the rule agents:\n" + json.dumps(job["situation"], default=str) +
                "\nContext (engine advice, other open situations, System 1 routing):\n" +
                json.dumps({**job["context"], "system1": job["system1"]}, default=str))

    def _run(self) -> None:
        while True:
            job = self.jobs.get()
            wait = self._next - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._next = time.monotonic() + self.cfg.min_interval_s
            t0 = time.monotonic()
            try:
                out = self.client(self._prompt(job))
                job["system2"] = {"model": self.model, "latency_ms": round((time.monotonic() - t0) * 1000),
                                  "summary": str(out.get("summary", ""))[:400],
                                  "severity": out.get("severity") if out.get("severity") in SEVERITIES else None,
                                  "advice": str(out.get("advice", ""))[:300],
                                  "also_involve": [r for r in (out.get("also_involve") or [])
                                                   if isinstance(r, dict) and r.get("axis") in AXES][:4]}
                self.stats["system2"] += 1
            except Exception as e:
                self.stats["errors"] += 1
                self.last_error = f"{type(e).__name__}: {e}"[:240]
                if "HTTP 429" in str(e) or "HTTP 503" in str(e):       # quota or overload: pause, do not hammer the API
                    self._next = time.monotonic() + self.cfg.backoff_s
                job["system2"] = {"model": self.model, "error": self.last_error}
            self.done.append(job)
            self.jobs.task_done()

    # ------------------------------------------------------------------ output (called by the orchestrator's pass)
    def drain(self) -> List[dict]:
        out = []
        while self.done:
            out.append(self.done.popleft())
        for j in out:
            self.last.append({"situation": j["situation"].get("title"), "system1": j["system1"], "system2": j["system2"]})
        return out

    def wait_idle(self, timeout: float = 5.0) -> None:
        """Tests: wait until the worker has answered every queued situation."""
        end = time.monotonic() + timeout
        while self.jobs.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.02)

    def status(self) -> dict:
        if self.client is None:
            s2 = "off (no GEMINI_API_KEY)"
        else:
            s2 = "test client" if self.model == "test client" else f"Gemini {self.model}"
        return {"system1": self.system1.name, "system2": s2, "may_raise_severity": self.cfg.may_raise_severity,
                "commands_twin": False, "situations_read": self.stats["system1"], "gemini_answers": self.stats["system2"],
                "raised": self.stats["raised"], "errors": self.stats["errors"], "skipped": self.stats["skipped"],
                "last_error": self.last_error, "recent": list(self.last)[-5:]}
