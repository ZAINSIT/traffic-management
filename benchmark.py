"""
Headless benchmark: fixed-timer vs random vs longest-queue vs Q-learning (RL).

All controllers run on the same simplified queueing model used to train the RL
agent (reinforcement-learning/train_agent.py), extended with:
  - per-vehicle arrival timestamps, so waiting time can be measured
  - a yellow phase after every green (lost time: nobody crosses)

Every controller sees the identical traffic for a given (density, seed) pair,
because arrivals come from a dedicated RNG seeded per run.

IMPORTANT CAVEAT: this is the RL agent's *training* environment, so it has a
home advantage here. Results describe the queue model, not the Pygame
simulation and not real-world traffic.

Usage:  python benchmark.py            (writes results/benchmark.md + .csv)
"""
import csv
import os
import pickle
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "reinforcement-learning"))
from train_agent import (  # noqa: E402  (reuse the training model's constants)
    directionNumbers, vehicleTypes, noOfSignals, SECONDS_PER_VEHICLE, YELLOW_TIME,
    bucket_state,
)

SIM_SECONDS = 3600              # one simulated hour per run
SEEDS = list(range(20))         # 20 runs per (controller, density)
# Vehicle arrival probability per second. Capacity is roughly 0.39 veh/s
# (~1,390 veh/h measured), so 0.5 is included as one oversaturated case.
DENSITIES = [0.1, 0.2, 0.3, 0.35, 0.5]
FIXED_GREEN = 15                # midpoint of the 10-20 s range used in the sims
STATE_CAP = 30                  # same cap as train_agent.get_state()


class TimedQueueEnv:
    """train_agent.QueueEnv + arrival times + yellow lost time + a clock."""

    def __init__(self, arrival_prob, seed):
        self.p = arrival_prob
        self.rng = random.Random(seed)          # traffic RNG, independent of controllers
        self.t = 0
        self.queues = {d: {1: [], 2: []} for d in directionNumbers.values()}
        self.waits = []                          # wait time of every vehicle that crossed
        self.queue_samples = []                  # total waiting vehicles, sampled each second

    def _arrive(self):
        if self.rng.random() > self.p:
            return
        vtype = vehicleTypes[self.rng.choice([0, 1, 2, 3])]
        lane = self.rng.randint(1, 2)
        direction = directionNumbers[self.rng.randint(0, 3)]
        self.queues[direction][lane].append((vtype, self.t))

    def waiting(self, i):
        d = directionNumbers[i]
        return len(self.queues[d][1]) + len(self.queues[d][2])

    def counts(self):
        return [self.waiting(i) for i in range(noOfSignals)]

    def _tick(self):
        self._arrive()
        self.queue_samples.append(sum(self.waiting(i) for i in range(noOfSignals)))
        self.t += 1

    def run_phase(self, direction_index, green_seconds):
        """Green for green_seconds (vehicles clear), then YELLOW_TIME of lost time."""
        d = directionNumbers[direction_index]
        budget = 0.0
        for _ in range(green_seconds):
            if self.t >= SIM_SECONDS:
                return
            budget += 1.0
            for lane in (1, 2):
                while self.queues[d][lane]:
                    vtype, arrived = self.queues[d][lane][0]
                    cost = SECONDS_PER_VEHICLE[vtype]
                    if cost > budget:
                        break
                    self.queues[d][lane].pop(0)
                    budget -= cost
                    self.waits.append(self.t - arrived)
            self._tick()
        for _ in range(YELLOW_TIME):
            if self.t >= SIM_SECONDS:
                return
            self._tick()

    def leftover_waits(self):
        """Ages of vehicles still queued at the end (they never got through)."""
        return [self.t - arrived
                for d in self.queues.values() for lane in d.values() for _, arrived in lane]


# ---------------------------------------------------------------- controllers
class Fixed:
    name = "fixed"
    def __init__(self): self.next = 0
    def decide(self, env):
        a = self.next
        self.next = (self.next + 1) % noOfSignals
        return a, FIXED_GREEN


class RandomChoice:
    name = "random"
    def __init__(self, seed): self.rng = random.Random(10_000 + seed)
    def decide(self, env):
        return self.rng.randrange(noOfSignals), FIXED_GREEN


class LongestQueue:
    """Serve the longest queue; green scales with its length (10-20 s)."""
    name = "longest-queue"
    def decide(self, env):
        counts = [env.waiting(i) for i in range(noOfSignals)]
        a = max(range(noOfSignals), key=lambda i: counts[i])
        green = max(10, min(20, 2 * counts[a]))  # ~2 s per vehicle
        return a, green


def raw_state(counts):
    """v1 state: raw queue length per direction, capped at 30."""
    return tuple(min(c, STATE_CAP) for c in counts)


class RL:
    """Greedy policy from a trained Q-table (epsilon = 0)."""
    def __init__(self, q_table, seed, state_fn, name):
        self.q = q_table
        self.state_fn = state_fn
        self.name = name
        self.rng = random.Random(20_000 + seed)
        self.seen = self.unseen = 0
    def decide(self, env):
        s = self.state_fn(env.counts())
        qs = [self.q.get((s, a)) for a in range(noOfSignals)]
        if all(v is None for v in qs):
            self.unseen += 1                     # state never visited in training
        else:
            self.seen += 1
        qs = [0.0 if v is None else v for v in qs]
        best = max(qs)
        a = self.rng.choice([i for i, v in enumerate(qs) if v == best])
        return a, FIXED_GREEN


def run(controller, density, seed):
    env = TimedQueueEnv(density, seed)
    while env.t < SIM_SECONDS:
        a, g = controller.decide(env)
        env.run_phase(a, g)
    all_waits = env.waits + env.leftover_waits()
    return {
        "throughput": len(env.waits),
        "avg_wait_crossed": statistics.mean(env.waits) if env.waits else 0.0,
        "avg_wait_all": statistics.mean(all_waits) if all_waits else 0.0,
        "max_wait": max(all_waits) if all_waits else 0,
        "avg_queue": statistics.mean(env.queue_samples),
        "left_waiting": len(env.leftover_waits()),
    }


def main():
    def load(*parts):
        with open(os.path.join(HERE, *parts), "rb") as f:
            return pickle.load(f)
    q_v1 = load("results", "q_table_v1_original.pkl")       # original table
    q_v2 = load("reinforcement-learning", "q_table.pkl")    # current table

    rows, coverage = [], {}
    for density in DENSITIES:
        for make in (lambda s: Fixed(), lambda s: RandomChoice(s),
                     lambda s: LongestQueue(),
                     lambda s: RL(q_v1, s, raw_state, "rl v1 (original)"),
                     lambda s: RL(q_v2, s, bucket_state, "rl v2 (bucketed)")):
            results, name, seen, unseen = [], None, 0, 0
            for seed in SEEDS:
                c = make(seed)
                name = c.name
                results.append(run(c, density, seed))
                if isinstance(c, RL):
                    seen += c.seen
                    unseen += c.unseen
            if name.startswith("rl"):
                coverage[(name, density)] = seen / max(1, seen + unseen)
            row = {"density": density, "controller": name}
            for k in results[0]:
                vals = [r[k] for r in results]
                row[k] = statistics.mean(vals)
                row[k + "_sd"] = statistics.stdev(vals)
            rows.append(row)

    out = os.path.join(HERE, "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "benchmark.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = [
        "# Benchmark results (queue model)",
        "",
        f"{len(SEEDS)} runs x {SIM_SECONDS} simulated seconds per cell; mean ± std dev.",
        "Same traffic (seeded) for every controller. Waits in seconds.",
        "`avg wait (all)` also counts vehicles still queued at the end.",
        "",
        "| arrival rate | controller | vehicles through | avg wait (crossed) | avg wait (all) | max wait | avg queue | left waiting |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['density']:.2f}/s | {r['controller']} "
            f"| {r['throughput']:.0f} ± {r['throughput_sd']:.0f} "
            f"| {r['avg_wait_crossed']:.1f} ± {r['avg_wait_crossed_sd']:.1f} "
            f"| {r['avg_wait_all']:.1f} ± {r['avg_wait_all_sd']:.1f} "
            f"| {r['max_wait']:.0f} "
            f"| {r['avg_queue']:.1f} ± {r['avg_queue_sd']:.1f} "
            f"| {r['left_waiting']:.0f} |")
    lines += ["", "RL decisions made in states seen during training:"]
    lines += [f"- {n} @ {d:.2f}/s: {c:.0%}" for (n, d), c in coverage.items()]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "benchmark.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
