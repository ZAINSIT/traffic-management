# Reinforcement Learning Approach

A Q-learning agent that selects which signal should go green next, based on
real-time vehicle counts per direction, as an alternative to the rule-based
approach in this repo.

## How it works
- State: vehicle counts waiting in each of the 4 directions (capped at 30)
- Action: which of the 4 signals to turn green next
- Reward: vehicles cleared during the phase, minus a penalty for queue
  buildup in the unserved directions (encourages fairness)

## Training
Training happens offline, using `train_agent.py` — a simplified queueing
model of the intersection (not the full pixel simulation), so thousands of
training phases can run in seconds instead of hours. The learned Q-table
(`q_table.pkl`) is then loaded by `simulation.py` for the full-fidelity demo.

## Known limitations
- The training environment is a simplified approximation of vehicle
  crossing times, not pixel-exact — there's a known gap between the
  training environment and the real simulation.
- At full traffic volume, the intersection is structurally oversaturated
  (demand exceeds what a single-green intersection can process), so
  training covers a range of traffic densities, not just the saturated case.
- A formal before/after performance comparison against the rule-based
  approach has not yet been completed.

## Running it
1. `python train_agent.py` (regenerates `q_table.pkl`)
2. `python simulation.py`