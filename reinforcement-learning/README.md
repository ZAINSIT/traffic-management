# Reinforcement Learning Approach

A tabular Q-learning agent that chooses which signal turns green next, based on
how many vehicles are waiting in each direction.

## How it works (v2)

- **State:** vehicles waiting per direction, bucketed into 4 levels
  (empty, 1-3, 4-8, 9+), giving 4^4 = 256 states
- **Action:** which of the 4 signals goes green (for 10-20 s, then 5 s yellow)
- **Reward:** vehicles cleared during the phase, minus 0.1 × vehicles left
  waiting in the other directions
- **Learning:** learning rate = 1 / (visits to that state-action), floored at
  0.01; discount γ = 0.5; exploration ε decays linearly from 1.0 to 0.05 over
  the first half of training

## Training

`train_agent.py` trains on a simplified queueing model of the intersection
(not the pixel simulation), so 200,000 decisions take about 3 seconds. Traffic
density is drawn per episode from 0.05-0.45 vehicles/s. The learned table is
saved to `q_table.pkl`, which `simulation.py` loads for the visual demo.

## What changed from v1, and why

v1 performed no better than random choice in the benchmark
(see [../results/](../results/)). The causes, and the fixes:

| v1 | Problem | v2 |
|---|---|---|
| Raw counts 0-30 per direction (923,521 states) | 8,000 training steps visited ~0.7% of states, about once each | 256 bucketed states, all visited many times |
| 8,000 training phases | Far too few | 200,000 phases |
| Density 0.25-1.0 veh/s | Capacity is ~0.39 veh/s, so most training was in hopeless gridlock | 0.05-0.45 veh/s |
| Constant learning rate 0.1, γ = 0.9 | Action values ended up nearly equal (e.g. 26.9 vs 27.3); greedy choice ≈ random | Visit-averaged learning rate, γ = 0.5 |
| Demo state counted every vehicle ever spawned (crossed vehicles stay in the list) | State hit the cap within a minute | Counts only vehicles still waiting |
| Separate agent copies in demo and trainer | They had drifted apart | Demo imports the trainer's agent |

## Known limitations

- The queueing model approximates crossing times from vehicle speeds; it is
  not pixel-exact, so there is a gap between training and the visual demo.
- v2 still loses to the simple longest-queue rule, and has a higher
  worst-case wait than the fixed timer in light traffic.
- v2's settings were chosen after comparing three configurations on the
  benchmark.

## Running it

1. `python train_agent.py` (regenerates `q_table.pkl` and `q_table.json`)
2. `python simulation.py` (needs `pygame`)
