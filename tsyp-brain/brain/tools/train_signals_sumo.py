"""
Pre-train the Brain's signal-plan Q-learning (citybrain/qlearning.py) in SUMO, the way the transportation engine
trains its agents (brain/axes/transportation/engine/brain: sumo_rl, QLAgent), then save the Q-table the Brain loads
at start (brain/mocks/qlearning_sumo.json). The Brain itself never needs SUMO.

    pip install eclipse-sumo traci sumolib            (SUMO from PyPI, no system install)
    python brain/tools/train_signals_sumo.py --episodes 400

Simulation: the engine's 2way-single-intersection network (sumo_rl/nets), north-south the main road. Each episode
is 30 simulated minutes: a calm demand, then a rush-hour peak of random height and length (traci setScale), then calm
again. Every 30 s the learner sees what a Brain camera sees, a flow index from the queue of halted vehicles on the
main approaches (70 + 4 per halted vehicle: 110 = the agent's clear level, 140+ = a jam), and picks the plan for the next
30 s, epsilon-greedy (the engine's EpsilonGreedy: 1.0 decaying to 0.05):
    normal      the junction's own fixed program (33 s green each way)
    green_wave  the main road's green held 50 s, the cross street's 15 s
    adaptive    the main road's green extended while its queue is longer than the cross street's (up to 60 s)
The reward is the Brain's: minus the congestion over the clear level, a cost per plan change and for the side
streets on green_wave (qlearning.JunctionLearner.observe). Same states and actions as in the Brain, so the table
is used as it is.

After training, the greedy policy is measured against the fixed plans on 10 new episodes (another seed): the mean
queue of halted vehicles on the main road is saved with the table ("evaluation").
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
BRAIN = HERE.parents[1]
sys.path.insert(0, str(BRAIN / "src"))
from citybrain.qlearning import ACTIONS, JunctionLearner  # noqa: E402

NET = BRAIN / "axes/transportation/engine/brain/sumo_rl/nets/2way-single-intersection"
OUT = BRAIN / "mocks/qlearning_sumo.json"
MAIN_IN = ("n_t", "s_t")
CROSS_IN = ("e_t", "w_t")


def sumo_binary() -> str:
    try:
        import sumo                                      # eclipse-sumo wheel
        os.environ.setdefault("SUMO_HOME", sumo.SUMO_HOME)
        return os.path.join(sumo.SUMO_HOME, "bin", "sumo")
    except ImportError:
        return "sumo"


def main_phase(traci, tls: str) -> int:
    """The phase index whose green serves the main (north-south) approaches."""
    links = traci.trafficlight.getControlledLinks(tls)
    prog = traci.trafficlight.getAllProgramLogics(tls)[0]
    best, score = 0, -1
    for i, ph in enumerate(prog.phases):
        s = sum(1 for j, l in enumerate(links) if l and ph.state[j] == "G" and l[0][0].rsplit("_", 1)[0] in MAIN_IN)
        if s > score:
            best, score = i, s
    return best


# QUEUE_DOC: what a Brain camera reads, from the halted vehicles on the main approaches: 70 + 4 per halted vehicle, so
# a queue of 10 reads 110 (the agent's clear level), 18 reads 142 (jam), 28 reads 182 (gridlock).
FLOW0, FLOW_K = 70.0, 4.0
DECIDE_S = 30                 # one plan choice per 30 s (about a third of the junction cycle)


def queue(traci, edges) -> int:
    return sum(traci.edge.getLastStepHaltingNumber(e) for e in edges)


def count(traci, edges) -> int:
    return sum(traci.edge.getLastStepVehicleNumber(e) for e in edges)


def run(episodes: int, seed: int, length_s: int = 1800) -> dict:
    import traci
    rnd = random.Random(seed)
    jl = JunctionLearner()
    cfg = [sumo_binary(), "-n", str(NET / "single-intersection.net.xml"), "-r", str(NET / "single-intersection-vertical.rou.xml"),
           "--no-step-log", "true", "--no-warnings", "true", "--time-to-teleport", "300", "--seed", str(seed)]
    traci.start(cfg)
    tls = traci.trafficlight.getIDList()[0]
    mp = main_phase(traci, tls)
    nph = len(traci.trafficlight.getAllProgramLogics(tls)[0].phases)
    cross = (mp + nph // 2) % nph
    eps, history = 1.0, []
    t0 = time.time()
    for ep in range(episodes):
        if ep:
            traci.load(cfg[1:])
        peak_at, peak_len, peak = rnd.randint(300, 700), rnd.randint(400, 900), rnd.uniform(0.9, 1.4)
        plan, start_sum, jl.prev = "normal", jl.reward_sum, None
        last_phase, phase_start = -1, 0
        for t in range(length_s):
            scale = peak if peak_at <= t < peak_at + peak_len else rnd.uniform(0.35, 0.5) if t % 60 == 0 else None
            if scale is not None:
                traci.simulation.setScale(scale)
            ph = traci.trafficlight.getPhase(tls)
            if ph != last_phase:
                last_phase, phase_start = ph, t
                if plan == "green_wave":
                    if ph == mp:
                        traci.trafficlight.setPhaseDuration(tls, 50)
                    elif ph == cross:
                        traci.trafficlight.setPhaseDuration(tls, 15)
            if plan == "adaptive" and ph == mp and t - phase_start >= 30:
                if count(traci, MAIN_IN) > count(traci, CROSS_IN) and t - phase_start < 60:
                    traci.trafficlight.setPhaseDuration(tls, 2)          # keep the main green a little longer
            traci.simulationStep()
            if t % DECIDE_S == DECIDE_S - 1:
                q = queue(traci, MAIN_IN)
                flow = FLOW0 + FLOW_K * q                                 # the camera's flow index (see QUEUE_DOC)
                jl.observe(flow, plan)
                s = jl.prev[0]
                if rnd.random() < eps:
                    plan = rnd.choice(ACTIONS)
                else:
                    row = jl._row(s)
                    plan = ACTIONS[max(range(len(ACTIONS)), key=lambda i: row[i])]
                eps = max(0.05, eps * 0.998)
        total = jl.reward_sum - start_sum
        history.append(round(total, 2))
        print(f"episode {ep + 1}/{episodes}: reward {total:.1f}, epsilon {eps:.2f}, {time.time() - t0:.0f} s", flush=True)
    traci.close()
    return {"source": "SUMO", "net": "sumo_rl/nets/2way-single-intersection (vertical demand)", "episodes": episodes,
            "seed": seed, "flow_index": f"{FLOW0:g} + {FLOW_K:g} x halted vehicles on the main approaches", "epsilon_end": eps, "reward_per_episode": history,
            "states": {"|".join(s): {"q": [round(x, 4) for x in q], "n": jl.n.get(s, [0] * len(ACTIONS))}
                       for s, q in jl.q.items()}}


def evaluate(states: dict, episodes: int = 10, seed: int = 77) -> dict:
    """Mean halted vehicles on the main road: always normal, always green_wave, and the learnt policy."""
    import traci
    q = {tuple(k.split("|")): v["q"] for k, v in states.items()}
    cfg = [sumo_binary(), "-n", str(NET / "single-intersection.net.xml"), "-r", str(NET / "single-intersection-vertical.rou.xml"),
           "--no-step-log", "true", "--no-warnings", "true", "--time-to-teleport", "300", "--seed", str(seed + 22)]
    out = {}
    for pol in ("normal", "green_wave", "learnt"):
        traci.start(cfg)
        tls = traci.trafficlight.getIDList()[0]
        mp = main_phase(traci, tls)
        nph = len(traci.trafficlight.getAllProgramLogics(tls)[0].phases)
        cross = (mp + nph // 2) % nph
        rnd, res = random.Random(seed), []
        for ep in range(episodes):
            if ep:
                traci.load(cfg[1:])
            peak_at, peak_len, peak = rnd.randint(300, 700), rnd.randint(400, 900), rnd.uniform(0.9, 1.4)
            last, start, plan, jl = -1, 0, "normal", JunctionLearner()
            for t in range(1800):
                sc = peak if peak_at <= t < peak_at + peak_len else rnd.uniform(0.35, 0.5) if t % 60 == 0 else None
                if sc is not None:
                    traci.simulation.setScale(sc)
                ph = traci.trafficlight.getPhase(tls)
                p = plan if pol == "learnt" else pol
                if ph != last:
                    last, start = ph, t
                    if p == "green_wave":
                        traci.trafficlight.setPhaseDuration(tls, 50 if ph == mp else 15 if ph == cross else traci.trafficlight.getPhaseDuration(tls))
                if p == "adaptive" and ph == mp and 30 <= t - start < 60 and count(traci, MAIN_IN) > count(traci, CROSS_IN):
                    traci.trafficlight.setPhaseDuration(tls, 2)
                traci.simulationStep()
                if t % DECIDE_S == DECIDE_S - 1:
                    h = queue(traci, MAIN_IN)
                    res.append(h)
                    jl.observe(FLOW0 + FLOW_K * h, plan)
                    row = q.get(jl.prev[0])
                    if row:
                        plan = ACTIONS[max(range(len(ACTIONS)), key=lambda i: row[i])]
        traci.close()
        out[pol] = round(sum(res) / len(res), 2)
    return {"mean_halted_main_road": out, "episodes": episodes, "seed": seed}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--seed", type=int, default=14)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    res = run(a.episodes, a.seed)
    res["evaluation"] = evaluate(res["states"])
    print("evaluation:", res["evaluation"]["mean_halted_main_road"])
    Path(a.out).write_text(json.dumps(res, indent=1))
    first, last = res["reward_per_episode"][:5], res["reward_per_episode"][-5:]
    print(f"saved {a.out}: {len(res['states'])} states; reward first 5 episodes {sum(first) / len(first):.1f}, "
          f"last 5 {sum(last) / len(last):.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
