"""
Online tabular Q-learning for the signal plans, the method of the transportation engine (brain/axes/transportation/
engine/brain/sumo_rl/agents/ql_agent.py, QLAgent: Q[s][a] += alpha * (r + gamma * max Q[s'] - Q[s][a])), in plain
Python (the engine's version needs numpy and SUMO; the Brain needs neither).

One learner per camera junction:
    state   (flow band, trend, plan in effect)    flow band: free < 60 <= light < 110 <= busy < 140 <= jam < 180 <= gridlock
                                                  trend: the flow went up, down or stayed (+-5 veh/min) since the last reading
    actions the plans the transportation agent may set for traffic: normal, green_wave, adaptive
    reward  minus the congestion: -(flow - clear level) / 20 while the camera is above its clear level (110 veh/min),
            +0.2 under it, minus 0.2 for a plan change (drivers pay for each switch), minus 0.15 per reading on
            green_wave and 0.05 on adaptive (the side streets wait longer)

Before the first reading it starts from the Q-table trained in SUMO (brain/tools/train_signals_sumo.py: the
transportation engine's SUMO intersection, 400 episodes, saved in brain/mocks/qlearning_sumo.json). Without that file
it is pre-trained on a small
queue model of the Twin's own rule (pretrain(): a demand peak arrives, the camera flow follows it; green_wave lets
about 15 % more vehicles through, adaptive about 8 %), with epsilon-greedy exploration (the engine's EpsilonGreedy:
epsilon 1.0 decaying to 0.05). Then it learns from what really happens on the Twin (off-policy, like Q-learning: the action is the plan that was in
effect, whoever set it). It never sets a plan: the transportation agent's rules decide, and the learner's advice
(the best plan for the state, with its Q values and how many updates it has seen) goes into the jam finding and the
log, so one can see whether it agrees with the rules. It explores nothing on the real city.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Optional, Tuple

SUMO_TABLE = Path(__file__).resolve().parents[2] / "mocks" / "qlearning_sumo.json"

ACTIONS = ("normal", "green_wave", "adaptive")
SIDE_COST = {"green_wave": 0.15, "adaptive": 0.05}     # the side streets wait longer on a green wave
BANDS = ((60, "free"), (110, "light"), (140, "busy"), (180, "jam"))


def band(flow: float) -> str:
    for top, name in BANDS:
        if flow < top:
            return name
    return "gridlock"


class JunctionLearner:
    def __init__(self, alpha: float = 0.3, gamma: float = 0.8, clear_flow: float = 110.0):
        self.alpha, self.gamma, self.clear = alpha, gamma, clear_flow
        self.q: Dict[tuple, list] = {}
        self.prev: Optional[Tuple[tuple, Optional[int], float]] = None     # (state, action index, flow)
        self.n: Dict[tuple, list] = {}     # visits per state and action
        self.updates = 0
        self.reward_sum = 0.0
        self.pretrained = 0
        self.source = "none"

    def _row(self, s) -> list:
        return self.q.setdefault(s, [0.0] * len(ACTIONS))

    def observe(self, flow: float, plan: str) -> None:
        a = ACTIONS.index(plan) if plan in ACTIONS else None
        trend = "flat"
        if self.prev is not None:
            d = flow - self.prev[2]
            trend = "up" if d > 5 else "down" if d < -5 else "flat"
        s1 = (band(flow), trend, plan)
        if self.prev is not None and a is not None:
            s0 = self.prev[0]                  # the plan in effect now is the action taken after s0
            r = -max(0.0, flow - self.clear) / 20.0 + (0.2 if flow < self.clear else 0.0)
            if plan != s0[2]:
                r -= 0.2
            r -= SIDE_COST.get(plan, 0.0)
            row = self._row(s0)
            self.n.setdefault(s0, [0] * len(ACTIONS))[a] += 1
            row[a] += self.alpha * (r + self.gamma * max(self._row(s1)) - row[a])
            self.updates += 1
            self.reward_sum += r
        self.prev = (s1, a, flow)

    def advise(self, flow: float, plan: str) -> dict:
        """Best plan for a junction at this flow, from what it learnt (ties go to the rules)."""
        trend = "flat"
        if self.prev is not None:
            d = flow - self.prev[2]
            trend = "up" if d > 5 else "down" if d < -5 else "flat"
        row = self.q.get((band(flow), trend, plan))
        if row is None or not any(row):               # not seen with this trend yet: what it learnt in this flow band
            rows = [r for (b, _, p), r in self.q.items() if b == band(flow) and p == plan]
            row = [sum(r[i] for r in rows) / len(rows) for i in range(len(ACTIONS))] if rows else [0.0] * len(ACTIONS)
        vals = {p: round(row[i], 3) for i, p in enumerate(ACTIONS)}
        seen = self.n.get((band(flow), trend, plan)) or [sum(v[i] for (b, _, p), v in self.n.items() if b == band(flow) and p == plan)
                                                    for i in range(len(ACTIONS))]
        vals = {p: v for p, v in vals.items() if seen[ACTIONS.index(p)] >= 3}
        known = bool(vals)
        best = max(vals, key=vals.get) if known else None
        return {"best": best, "q": vals, "visits": dict(zip(ACTIONS, seen)), "pretrained_episodes": self.pretrained, "trained_in": self.source, "state": [band(flow), trend, plan], "updates": self.updates,
                "avg_reward": round(self.reward_sum / self.updates, 3) if self.updates else None}


    def load_table(self, path: Path = SUMO_TABLE) -> bool:
        """Start from the Q-table trained in SUMO. False if the file is missing or unreadable."""
        try:
            d = json.loads(Path(path).read_text())
            for k, v in d["states"].items():
                st = tuple(k.split("|"))
                self.q[st] = [float(x) for x in v["q"]]
                self.n[st] = [int(x) for x in v.get("n", [0] * len(ACTIONS))]
            self.pretrained, self.source = int(d.get("episodes", 0)), "SUMO"
            self.sumo_eval = (d.get("evaluation") or {}).get("mean_halted_main_road")
            return True
        except (OSError, ValueError, KeyError):
            return False

    def pretrain(self, episodes: int = 800, steps: int = 60, seed: int = 14) -> None:
        """Train on a queue model of the Twin before any real reading (see the module docstring)."""
        rnd = random.Random(seed)
        alpha, self.alpha = self.alpha, 0.1          # slow and steady on the model; faster on the real city
        through = {"normal": 1.0, "green_wave": 0.85, "adaptive": 0.92}
        eps = 1.0
        for _ in range(episodes):
            peak, start, length = rnd.uniform(120, 210), rnd.randint(5, 20), rnd.randint(15, 35)
            flow, plan = rnd.uniform(60, 100), "normal"
            self.prev = None
            for t in range(steps):
                demand = peak if start <= t < start + length else rnd.uniform(60, 100)
                self.observe(flow, plan)
                s = self.prev[0]
                if rnd.random() < eps:
                    plan = rnd.choice(ACTIONS)
                else:
                    row = self._row(s)
                    plan = ACTIONS[max(range(len(ACTIONS)), key=lambda i: row[i])]
                eps = max(0.05, eps * 0.9998)
                flow = flow + 0.35 * (demand * through[plan] - flow) + rnd.gauss(0, 3)
            self.pretrained += 1
        self.prev, self.alpha = None, alpha
        self.source = "queue model"
        self.updates, self.reward_sum = 0, 0.0           # from here on: what it learns on the city


class SignalLearner:
    """The learners of all junctions (one transportation agent owns it)."""

    def __init__(self, clear_flow: float = 110.0, source: str = "sumo"):
        self.clear = clear_flow
        self.source = source                   # "sumo": the SUMO-trained table if present; "model": the queue model
        self.j: Dict[str, JunctionLearner] = {}

    def _get(self, dev: str) -> JunctionLearner:
        if dev not in self.j:
            jl = JunctionLearner(clear_flow=self.clear)
            if self.source != "sumo" or not jl.load_table():
                jl.pretrain()
            self.j[dev] = jl
        return self.j[dev]

    def observe(self, dev: str, flow: float, plan: str) -> None:
        self._get(dev).observe(flow, plan)

    def advise(self, dev: str, flow: float, plan: str) -> dict:
        return self._get(dev).advise(flow, plan)

    def text(self, dev: str, flow: float, plan: str) -> str:
        if plan not in ACTIONS:
            return f"Q-learning: no advice, {dev} is on {plan} (closed by the Brain for another situation)"
        a = self.advise(dev, flow, plan)
        if a["best"] is None:
            return f"Q-learning: not enough experience at {dev} in this traffic yet ({a['updates']} updates)"
        q = ", ".join(f"{p} {v:+.2f}" for p, v in a["q"].items())
        live = self.j[dev].updates
        return (f"Q-learning suggests {a['best']} at {dev} (Q: {q}; trained {a['pretrained_episodes']} episodes in "
                f"{a['trained_in']}, then {live} readings learnt here)")
