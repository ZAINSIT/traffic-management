"""
Headless, fast trainer for the traffic-signal Q-learning agent.

WHY THIS EXISTS:
The real simulation.py uses pixel-accurate vehicle movement with Pygame, which
only advances in real time (one second of sim time = ~one second of wall time).
A 300-second demo run only gives the Q-learning agent ~10-12 decision phases,
nowhere near enough to learn anything (reaching a low-exploration policy needs
roughly 50-60 phases at the epsilon_decay rate used in simulation.py).

APPROACH:
Train on a SIMPLIFIED QUEUEING MODEL instead of the full pixel simulation:
  - Each second, exactly one vehicle arrives, assigned to a random direction/lane/type
    using the SAME probabilities as generateVehicles() in simulation.py.
  - Each direction keeps a simple waiting COUNT per lane (not pixel positions).
  - When a direction is green for g seconds, vehicles clear from its queue at a rate
    based on an estimated per-vehicle crossing time derived from the `speeds` dict
    in simulation.py (NOT pixel-exact - this is the known approximation / "reality
    gap" between this trainer and the real simulation).

This lets us run thousands of phases in seconds of wall-clock time, train a real
Q-table, then load that pretrained table into the actual Pygame simulation so the
300-second demo runs with an already-trained policy instead of learning from scratch.

LIMITATION TO STATE HONESTLY: the crossing-rate approximation here is estimated,
not derived from the real pixel physics. After training, validate by running the
real simulation with the pretrained table and watching whether behavior looks
sensible - adjust SECONDS_PER_VEHICLE below if the agent seems to over- or
under-estimate how much a lane can clear per green phase.
"""
import random
import pickle
import json

# ---- Mirror the real simulation's constants (kept in sync with simulation.py) ----
noOfSignals = 4
directionNumbers = {0: 'right', 1: 'down', 2: 'left', 3: 'up'}
vehicleTypes = {0: 'car', 1: 'bus', 2: 'truck', 3: 'bike'}
speeds = {'car': 2.25, 'bus': 1.8, 'truck': 1.8, 'bike': 2.5}  # same as simulation.py

# Approximate seconds for one vehicle to clear the stop line, derived from relative
# speed (slower vehicle types take proportionally longer). Calibrated so an average
# mixed-traffic lane clears roughly 1 vehicle every ~2 seconds of green - ADJUST this
# after validating against the real simulation if it behaves differently.
BASE_SECONDS_PER_VEHICLE = 2.0
SECONDS_PER_VEHICLE = {
    'car':   BASE_SECONDS_PER_VEHICLE / (speeds['car'] / 2.0),
    'bus':   BASE_SECONDS_PER_VEHICLE / (speeds['bus'] / 2.0),
    'truck': BASE_SECONDS_PER_VEHICLE / (speeds['truck'] / 2.0),
    'bike':  BASE_SECONDS_PER_VEHICLE / (speeds['bike'] / 2.0),
}

GREEN_MIN, GREEN_MAX = 10, 20   # matches randomGreenSignalTimerRange in simulation.py
YELLOW_TIME = 5                 # matches defaultYellow


class QLearningAgent:
    """Identical logic to the QLearningAgent in simulation.py."""
    def __init__(self, actions):
        self.q_table = {}
        self.actions = actions
        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 1.0
        self.epsilon_decay = 0.95
        self.epsilon_min = 0.05

    def get_q(self, state, action):
        return self.q_table.get((state, action), 0.0)

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        q_values = [self.get_q(state, a) for a in self.actions]
        max_q = max(q_values)
        # Break ties randomly instead of always taking the first action -
        # see the matching fix/comment in simulation.py's QLearningAgent.
        best_actions = [a for a, q in zip(self.actions, q_values) if q == max_q]
        return random.choice(best_actions)

    def learn(self, state, action, reward, next_state):
        current_q = self.get_q(state, action)
        max_future_q = max([self.get_q(next_state, a) for a in self.actions])
        new_q = current_q + self.alpha * (reward + self.gamma * max_future_q - current_q)
        self.q_table[(state, action)] = new_q
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class QueueEnv:
    """Simplified queueing model of the intersection for fast offline training."""

    def __init__(self):
        # queues[direction][lane] = list of vehicle-type strings waiting
        self.queues = {d: {1: [], 2: []} for d in directionNumbers.values()}

    def arrive_one_vehicle(self, arrival_prob=1.0):
        """Same assignment logic as generateVehicles() (random direction/lane/type),
        but now with a configurable per-second arrival PROBABILITY instead of a
        guaranteed arrival every second. arrival_prob=1.0 matches the real sim's
        generateVehicles() exactly (one vehicle/sec, which we found saturates the
        intersection); lower values simulate lighter traffic."""
        if random.random() > arrival_prob:
            return  # no vehicle arrives this second
        vehicle_type = vehicleTypes[random.choice([0, 1, 2, 3])]
        lane_number = random.randint(1, 2)
        temp = random.randint(0, 99)
        dist = [25, 50, 75, 100]
        if temp < dist[0]:
            direction_number = 0
        elif temp < dist[1]:
            direction_number = 1
        elif temp < dist[2]:
            direction_number = 2
        else:
            direction_number = 3
        direction = directionNumbers[direction_number]
        self.queues[direction][lane_number].append(vehicle_type)

    def reset(self):
        self.queues = {d: {1: [], 2: []} for d in directionNumbers.values()}

    def get_state(self):
        state = []
        for i in range(noOfSignals):
            d = directionNumbers[i]
            count = len(self.queues[d][1]) + len(self.queues[d][2])
            state.append(min(count, 30))
        return tuple(state)

    def waiting_count(self, direction_index):
        d = directionNumbers[direction_index]
        return len(self.queues[d][1]) + len(self.queues[d][2])

    def run_green_phase(self, direction_index, green_seconds, arrival_prob=1.0):
        """Clear vehicles from the given direction's queue for green_seconds,
        while vehicles keep arriving (across all directions) each second.
        Returns how many vehicles crossed during this phase."""
        d = directionNumbers[direction_index]
        time_budget = float(green_seconds)
        crossed = 0

        for _ in range(green_seconds):
            self.arrive_one_vehicle(arrival_prob)

            # clear as many vehicles as this one second of green allows,
            # alternating lane 1 / lane 2 to mirror two lanes feeding the signal
            for lane in (1, 2):
                while self.queues[d][lane] and time_budget > 0:
                    vtype = self.queues[d][lane][0]
                    cost = SECONDS_PER_VEHICLE[vtype]
                    if cost <= time_budget:
                        self.queues[d][lane].pop(0)
                        time_budget -= cost
                        crossed += 1
                    else:
                        break
            time_budget += 1.0  # replenish budget for the next second of green

        return crossed


def train(num_episodes=400, phases_per_episode=20, seed=42):
    """Train across many short episodes, each with a randomly chosen traffic
    density (arrival_prob), and the queue reset to empty at the start of each
    episode. This exposes the agent to both light traffic (where differentiated,
    demand-responsive behavior matters) and heavy traffic (where it previously
    learned the intersection saturates no matter what). Total phases =
    num_episodes * phases_per_episode (default: 400*20 = 8000)."""
    random.seed(seed)
    agent = QLearningAgent(actions=[0, 1, 2, 3])
    phase_count = 0

    for episode in range(num_episodes):
        env = QueueEnv()
        # Randomly pick this episode's traffic density: light (0.25) to the
        # real simulation's full rate (1.0, which we found saturates the
        # intersection) - trains the agent to see both regimes.
        arrival_prob = random.uniform(0.25, 1.0)

        for _ in range(phases_per_episode):
            state = env.get_state()
            action = agent.choose_action(state)

            green_seconds = random.randint(GREEN_MIN, GREEN_MAX)
            crossed = env.run_green_phase(action, green_seconds, arrival_prob)

            other_waiting = sum(env.waiting_count(i) for i in range(noOfSignals) if i != action)
            reward = crossed - 0.1 * other_waiting

            next_state = env.get_state()
            agent.learn(state, action, reward, next_state)
            phase_count += 1

        if episode % 25 == 0:
            print(f"episode={episode} arrival_prob={arrival_prob:.2f} "
                  f"epsilon={agent.epsilon:.3f} q_table_size={len(agent.q_table)} "
                  f"last_state={state} last_action={action+1} last_reward={reward:.2f}")

    print(f"\nTotal phases trained: {phase_count}")
    return agent


if __name__ == "__main__":
    agent = train(num_episodes=400, phases_per_episode=20)

    # Save as a plain dict keyed by a string (state,action) so it's portable/picklable
    q_table_serializable = {f"{state}|{action}": q for (state, action), q in agent.q_table.items()}
    with open("q_table.pkl", "wb") as f:
        pickle.dump(agent.q_table, f)
    with open("q_table.json", "w") as f:
        json.dump(q_table_serializable, f, indent=2)

    print(f"\nTraining complete. {len(agent.q_table)} (state, action) entries learned.")
    print(f"Final epsilon: {agent.epsilon:.3f}")
    print("Saved to q_table.pkl (for simulation.py to load) and q_table.json (for inspection).")