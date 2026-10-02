# Traffic Management Simulation

Two approaches to adaptive traffic signal control, built around a Pygame-based
four-way intersection simulation.

## Approaches

- **[rule-based/](rule-based/)** — signal green time calculated per lane from
  vehicle counts weighted by type, with a fairness rule and emergency vehicle
  preemption. Benchmarked against fixed-timing control.
- **[reinforcement-learning/](reinforcement-learning/)** — a Q-learning agent
  that learns which signal to prioritize from traffic data, trained offline
  on a simplified queueing model. See that folder's README for details and
  known limitations.

Related publication: *"AI Powered Traffic Management System Using Simulation:
A Survey"*, JETIR, Vol. 12, Issue 7 — covers both approaches.