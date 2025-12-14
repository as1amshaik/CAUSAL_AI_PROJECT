import numpy as np
from datasets import load_dataset


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def build_causal_model(seed: int = 0):
    """
    Load the heart disease dataset and build a semi-synthetic causal model.

    Returns a dict with:
        X, states, p_y0, p_y1, ite, ate,
        rew_no_treat, rew_treat,
        age, chol, n_states, n_actions
    """
    rng = np.random.default_rng(seed)

    ds = load_dataset("buio/heart-disease")["train"]

    # Basic numeric features
    features = ["age", "sex", "trestbps", "chol", "thalach", "exang"]
    X = np.stack([np.array(ds[f], dtype=float) for f in features], axis=1)

    age = X[:, 0]
    sex = X[:, 1]
    trestbps = X[:, 2]
    chol = X[:, 3]
    thalach = X[:, 4]
    exang = X[:, 5]

    # Hidden structural risk function
    risk_linear = (
        0.04 * (age - 50)
        + 0.015 * (chol - 220) / 10.0
        + 0.5 * sex
        + 0.6 * exang
        - 0.01 * (thalach - 150)
    )
    risk = sigmoid(risk_linear)

    # Potential outcome probabilities
    p_y0 = sigmoid(-2.0 + 4.0 * risk)  # bad event without treatment

    treatment_log_odds_reduction = 0.5 + 1.0 * risk
    p_y1 = sigmoid(logit(p_y0) - treatment_log_odds_reduction)  # with treatment

    ite = p_y1 - p_y0
    ate = float(np.mean(ite))

    # Rewards = 1 - event
    rew_no_treat = 1.0 - p_y0
    rew_treat = 1.0 - p_y1

    # Discretize into states (age x cholesterol bins)
    age_bins = np.percentile(age, [25, 50, 75])
    chol_bins = np.percentile(chol, [25, 50, 75])

    age_bin_idx = np.digitize(age, age_bins)  # 0..3
    chol_bin_idx = np.digitize(chol, chol_bins)  # 0..3

    n_age_bins = len(age_bins) + 1  # 4
    n_chol_bins = len(chol_bins) + 1  # 4
    n_states = n_age_bins * n_chol_bins
    n_actions = 2  # 0 = no treatment, 1 = treatment

    def state_index(a_bin, c_bin):
        return a_bin * n_chol_bins + c_bin

    states = np.array(
        [state_index(a, c) for a, c in zip(age_bin_idx, chol_bin_idx)]
    )

    return {
        "X": X,
        "states": states,
        "p_y0": p_y0,
        "p_y1": p_y1,
        "ite": ite,
        "ate": ate,
        "rew_no_treat": rew_no_treat,
        "rew_treat": rew_treat,
        "age": age,
        "chol": chol,
        "n_states": n_states,
        "n_actions": n_actions,
    }
