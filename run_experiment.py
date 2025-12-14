import os
import sys

# Ensure src is on the path
ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_PATH = os.path.join(ROOT, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from causal_rl import build_causal_model, HeartTreatmentEnv, train_q_learning, evaluate_policy


def main():
    # 1) Build causal model
    cm = build_causal_model(seed=0)

    states = cm["states"]
    p_y0 = cm["p_y0"]
    p_y1 = cm["p_y1"]
    ite = cm["ite"]
    ate = cm["ate"]
    rew_no_treat = cm["rew_no_treat"]
    rew_treat = cm["rew_treat"]
    age = cm["age"]
    chol = cm["chol"]
    n_states = cm["n_states"]
    n_actions = cm["n_actions"]

    # 2) Environment and Q-learning
    env = HeartTreatmentEnv(states, p_y0, p_y1, age=age, chol=chol, seed=0)

    Q = train_q_learning(
        env,
        n_states=n_states,
        n_actions=n_actions,
        episodes=30000,
        gamma=0.95,
        alpha=0.1,
        epsilon_start=0.3,
        epsilon_end=0.05,
        seed=0,
    )

    # 3) Evaluation
    results = evaluate_policy(Q, states, p_y0, p_y1, rew_no_treat, rew_treat)

    print("=== Causal model summary ===")
    print(f"Number of states: {n_states}")
    print(f"Average treatment effect E[Y1 - Y0]: {ate:.3f}")
    print("ITE (mean, std): {:.3f}, {:.3f}".format(ite.mean(), ite.std()))

    print("\n=== Policy evaluation ===")
    print("Policy accuracy vs ground-truth best action: {policy_accuracy:.3f}".format(
        policy_accuracy=results["policy_accuracy"]
    ))
    print("Expected event rate if we never treat: {r:.3f}".format(
        r=results["event_rate_no_treat"]
    ))
    print("Expected event rate if we always treat: {r:.3f}".format(
        r=results["event_rate_treat"]
    ))
    print("Expected event rate under learned Q-policy: {r:.3f}".format(
        r=results["event_rate_policy"]
    ))

    # 4) Optional: simple per-state summary for explainability
    #    (averaged over patients per bucket)
    try:
        import numpy as np
        print("\n=== Simple state summary (first 8 states) ===")
        for s in range(min(8, n_states)):
            mask = (states == s)
            if mask.sum() == 0:
                continue
            avg_age = age[mask].mean()
            avg_chol = chol[mask].mean()
            avg_ite = ite[mask].mean()
            q0, q1 = Q[s, 0], Q[s, 1]
            print(
                f"State {s:2d} | N={mask.sum():3d} | age~{avg_age:5.1f} | chol~{avg_chol:6.1f} | "
                f"ITE~{avg_ite:+.3f} | Q(no_treat)={q0:.3f}, Q(treat)={q1:.3f}"
            )
    except ImportError:
        pass


if __name__ == "__main__":
    main()
