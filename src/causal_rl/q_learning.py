import numpy as np


def train_q_learning(
    env,
    n_states: int,
    n_actions: int,
    episodes: int = 30000,
    gamma: float = 0.95,
    alpha: float = 0.1,
    epsilon_start: float = 0.3,
    epsilon_end: float = 0.05,
    seed: int = 0,
):
    
    rng = np.random.default_rng(seed)
    Q = np.zeros((n_states, n_actions))

    state, idx = env.reset()

    for t in range(episodes):
        epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(
            -t / (episodes / 3.0)
        )

        if rng.random() < epsilon:
            action = rng.integers(0, n_actions)
        else:
            action = int(np.argmax(Q[state]))

        next_state, next_idx, reward, done = env.step(idx, action)

        td_target = reward + gamma * np.max(Q[next_state])
        Q[state, action] += alpha * (td_target - Q[state, action])

        state, idx = next_state, next_idx

    return Q


def evaluate_policy(Q, states, p_y0, p_y1, rew_no_treat, rew_treat):
    """
    Evaluate the greedy policy implied by Q against the ground-truth best action.

    Returns a dict with:
        policy_accuracy,
        event_rate_no_treat,
        event_rate_treat,
        event_rate_policy
    """
    # True best action: choose treatment if reward with treatment is higher
    best_action_true = (rew_treat > rew_no_treat).astype(int)

    policy_action = np.zeros_like(best_action_true)
    for i, s in enumerate(states):
        policy_action[i] = int(np.argmax(Q[s]))

    policy_accuracy = float(np.mean(policy_action == best_action_true))

    event_rate_no_treat = float(np.mean(p_y0))
    event_rate_treat = float(np.mean(p_y1))
    p_event_policy = np.where(policy_action == 1, p_y1, p_y0)
    event_rate_policy = float(np.mean(p_event_policy))

    return {
        "policy_accuracy": policy_accuracy,
        "event_rate_no_treat": event_rate_no_treat,
        "event_rate_treat": event_rate_treat,
        "event_rate_policy": event_rate_policy,
    }
