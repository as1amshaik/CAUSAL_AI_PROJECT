# Causal Reinforcement Learning for Treatment Policies (Semi-Synthetic Healthcare Project)

This is my one-person university project where I combine **causal inference** and **reinforcement learning** to learn a **treatment policy** in a controlled setting.

The key idea is: **an RL action can be viewed as a causal intervention** (`do(A=0/1)`).  
To evaluate the learned policy in a trustworthy way, I build a **semi-synthetic causal environment** where outcomes are generated from an explicit **Structural Causal Model (SCM)**. This gives access to **ground-truth counterfactuals** (potential outcomes) and allows me to compute an **oracle best policy** for direct comparison.

---

## What this project does

### 1) Data (real covariates)
- Uses **UCI Heart Disease** data only for *patient covariates/features* (context).
- I do **not** use the dataset’s original labels as the outcome.
- I preprocess/clean needed columns and build a feature vector `X`.

### 2) Causal model (SCM + potential outcomes)
For each patient context `X`, the SCM defines:
- `p(Y0=1 | X)` = probability of adverse event **without** treatment
- `p(Y1=1 | X)` = probability of adverse event **with** treatment

Binary outcomes are sampled as:
- `Ya ~ Bernoulli(p(Ya=1 | X))`

This lets me compute:
- **ITE (Individual Treatment Effect)**: `τ(X) = p(Y1=1|X) - p(Y0=1|X)`
- **ATE (Average Treatment Effect)**: average of `τ(X)` across patients
- **Oracle action**: choose the action with lower event probability (higher expected reward)

### 3) RL environment (contextual bandit)
- Each step samples a patient context (no long patient trajectory).
- **Actions:** `0 = no treatment`, `1 = treatment`
- **Reward:** `r = 1 - Ya`  
  (reward is 1 if no adverse event happens, else 0)

### 4) Learning algorithm (tabular Q-learning)
To keep things interpretable, I discretize:
- **age** into quartiles (4 bins)
- **cholesterol** into quartiles (4 bins)
→ total **16 states** (4×4)

I train a **Q-table** with ε-greedy exploration using the standard update:
`Q(s,a) ← Q(s,a) + α [ r + γ max_a' Q(s',a') − Q(s,a) ]`

### 5) Evaluation (trustworthy check vs oracle)
Because the SCM provides both potential outcomes, I can evaluate the learned policy against:
- **Oracle best action** (ground truth)
- **Expected event rates** under:
  - no treatment
  - always treat
  - learned RL policy
- **Interpretability plots**:
  - ITE histogram
  - event-rate comparison
  - Q-value heatmap over the 16 states

---

## How to use this repo (high level)
1. Install dependencies (`requirements.txt` if included).
2. Run training (Q-learning).
3. Run evaluation (compare policy to oracle).
4. Generate plots and/or compile the LaTeX report (if included).

---

## Notes / Limitations
- This is a **semi-synthetic** experiment used for verification and learning.
- It’s a **one-step contextual bandit**, not a full multi-step clinical trajectory.
- The causal assumptions are controlled by construction (real healthcare data is harder due to confounding).

---

## References (high level)
- Pearl — *Causality*
- Hernán & Robins — *Causal Inference: What If*
- Sutton & Barto — *Reinforcement Learning*
- Gottesman et al. — RL in healthcare guidelines