import numpy as np


class HeartTreatmentEnv:
    """
    Contextual bandit-style environment for heart treatment.

    At each step:
      - sample a random patient i
      - observe its discretized state s
      - choose action a in {0, 1} (no treat / treat)
      - observe reward r = 1 - event, where event ~ Bernoulli(p_y0 or p_y1)
    """

    def __init__(self, states, p_y0, p_y1, age=None, chol=None, seed: int = 0):
        self.states = states
        self.p_y0 = p_y0
        self.p_y1 = p_y1
        self.age = age
        self.chol = chol
        self.n = len(states)
        self.rng = np.random.default_rng(seed)

    def reset(self):
        idx = self.rng.integers(0, self.n)
        return self.states[idx], idx

    def step(self, idx: int, action: int):
        if action == 0:
            p = self.p_y0[idx]
        else:
            p = self.p_y1[idx]

        event = self.rng.binomial(1, p)
        reward = 1.0 - event

        next_idx = self.rng.integers(0, self.n)
        next_state = self.states[next_idx]
        done = False
        return next_state, next_idx, reward, done
