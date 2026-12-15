# Traffic Management Simulation

Adaptive traffic-signal control for a four-way intersection: a fixed timer, a
simple rule-based controller and a Q-learning agent, compared on the same
traffic with a reproducible benchmark.

Write-up: [My Q-learning agent was no better than random](https://zainsit.github.io/blog/my-q-learning-agent-was-no-better-than-random/)

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/wait_vs_load_dark.svg">
  <img src="results/wait_vs_load_light.svg" width="760" alt="Line chart of average wait per vehicle against arrival rate from 0.10 to 0.35 vehicles per second. At 0.35/s: longest-queue rule 48 s, Q-learning v2 73 s, fixed timer 97 s, Q-learning v1 and random choice about 201 s. Intersection capacity is about 0.39/s.">
</picture>

Average wait per vehicle in seconds (mean ± std dev over 20 one-hour runs; every
controller sees identical seeded traffic). Lower is better.

| Arrival rate | Fixed timer | Random | Longest queue (rule) | Q-learning v1 | Q-learning v2 |
|---|---|---|---|---|---|
| 0.10 veh/s | 30.6 ± 1.6 | 64.8 ± 8.2 | **15.8 ± 0.7** | 55.5 ± 6.3 | 25.6 ± 1.9 |
| 0.20 veh/s | 33.4 ± 0.9 | 86.2 ± 18.0 | **22.6 ± 1.0** | 81.1 ± 10.0 | 31.0 ± 0.8 |
| 0.30 veh/s | 48.6 ± 4.5 | 147.9 ± 35.0 | **34.6 ± 1.9** | 140.3 ± 22.2 | 40.0 ± 2.2 |
| 0.35 veh/s | 97.1 ± 17.0 | 201.6 ± 31.3 | **48.1 ± 3.4** | 201.3 ± 33.5 | 73.3 ± 15.2 |

Worst-case wait at 0.10 veh/s: fixed 72 s, longest queue 124 s, Q-learning v2 166 s.

Full table (throughput, worst-case wait, queue length, an oversaturated 0.5 veh/s
case): [results/benchmark.md](results/benchmark.md).

**What this shows**

- A three-line rule (serve the longest queue, ~2 s of green per waiting
  vehicle) cuts waits by 30-50% against a fixed timer, and is the best
  controller tested.
- The original Q-learning agent (v1) performed no better than choosing a
  direction at random: its state space (923,521 states) was far too large for
  8,000 training steps, so almost every decision fell in an unseen state.
  The original results are kept in
  [results/benchmark_v1_original_qtable.md](results/benchmark_v1_original_qtable.md).
- The revised agent (v2: 256 bucketed states, 200,000 training steps,
  visit-averaged learning rate) beats the fixed timer by 7-25% at every load
  the intersection can carry, but still loses to the simple rule, and is less
  fair than the fixed timer in light traffic (higher worst-case wait).
- The intersection's capacity is about 0.39 veh/s (~1,390 veh/h). Above that,
  every controller's queues grow without limit.

## Limitations

- The benchmark runs on a simplified queueing model (the same one the agent
  is trained on), not on the Pygame pixel simulation and not on real traffic.
  The agent has a home advantage there and still loses to the rule.
- The Q-learning v2 settings were chosen after comparing three configurations
  on this benchmark (different random traffic from training, same model).
- Vehicle counts come from the simulation itself; there is no camera or
  computer-vision input.
- One intersection only; no coordination between intersections.

## Repository layout

| Path | What it is |
|---|---|
| [benchmark.py](benchmark.py) | Headless benchmark of all controllers (runs in ~5 s) |
| [rule-based/](rule-based/) | Pygame demo with the longest-queue rule |
| [reinforcement-learning/](reinforcement-learning/) | Q-learning trainer and Pygame demo using the trained table |
| [results/](results/) | Benchmark output (Markdown and CSV) and the original v1 Q-table |

## Running it

```bash
pip install pygame                      # only needed for the visual demos

python benchmark.py                     # writes results/benchmark.md and .csv
python scripts/make_chart.py            # redraws the README chart from the CSV

cd reinforcement-learning
python train_agent.py                   # retrains q_table.pkl (~3 s)
python simulation.py                    # visual demo, RL controller

cd ../rule-based
python simulation.py                    # visual demo, rule-based controller
```

The visual demos spawn one vehicle per second, which is above the
intersection's capacity, so queues build up whichever controller runs.

## Related publication

This code accompanies an undergraduate project paper: K. Sp, M. Zain P M,
M. Irfan, V. Krishnan T and S. M., *"AI Powered Traffic Management System Using
Simulation: A Survey"*, JETIR, Vol. 12, Issue 7, July 2025, pp. 549-552
([PDF](https://www.jetir.org/papers/JETIRGX06106.pdf)).

The paper describes SUMO and camera-based vehicle detection; this repository
uses a Pygame simulation without computer vision. The benchmark results above
were produced after publication and are not in the paper.

## License

[MIT](LICENSE)
