# Policy Gradients in Lean 4

Companion Lean 4 formalizations for the [*Policy Gradients* blog series](https://fa.bianp.net/blog/2026/policy-gradient/) by [Fabian Pedregosa](https://fa.bianp.net).

## Contents

- **[`PolicyGradientVariance.lean`](PolicyGradientVariance.lean)** — Companion to [Policy Gradients Part 1: The REINFORCE Estimator](https://fa.bianp.net/blog/2026/policy-gradient/). Formalizes the $\mathcal{O}(T^3)$ variance upper bound (`PolicyGradient.reinforce_variance_bound_of_rewards`) for the REINFORCE score-function gradient estimator $\hat{g}(\tau) = \sum_{t=0}^{T-1} R(\tau)\, X_t$ (`reinforceEstimator X r`) in arbitrary real Hilbert spaces:

  $$\mathrm{Var}(\hat{g}) \le T^3 r_{\max}^2 C$$

  under square-integrable scores $X_t$ with second moment bounded by $C$, zero expected cross inner products ($\mathbb{E}[\langle X_i, X_j \rangle] = 0$ for $i \ne j$), and almost-surely bounded per-step rewards $|r_t| \le r_{\max}$.

### Correspondence with Part 1

| Blog Post Step | Equation | Lean Declaration |
| :--- | :--- | :--- |
| **Definitions**: Return, score sum, & REINFORCE estimator | $R(\tau) = \sum_t r_t$, $S(\tau) = \sum_t X_t$, $\hat{g}(\tau) = \sum_t R(\tau)\, X_t = R(\tau)\, S(\tau)$ | `trajectoryReturn`, `scoreSum`, `policyScore`, `reinforceEstimator`, `reinforceEstimator_eq_smul_scoreSum` |
| **Preamble**: Variance decomposition | $\mathrm{Var}(\hat{g}) = \mathbb{E}[\|\hat{g}\|^2] - \|\mathbb{E}[\hat{g}]\|^2 \le \mathbb{E}[\|\hat{g}\|^2]$ | `totalVariance_eq`, `totalVariance_le_secondMoment` |
| **Step 1️⃣**: Log-derivative trick & zero conditional score mean | $\nabla_\theta \log \pi_\theta(a \mid s_t) = \pi_\theta(a \mid s_t)^{-1} \nabla_\theta \pi_\theta(a \mid s_t)$, $\sum_a \pi_\theta(a \mid s_t) \nabla_\theta \log \pi_\theta(a \mid s_t) = 0$ | `hasGradientAt_log_comp`, `log_derivative_trick`, `policy_grad_sum_eq_zero`, `finite_policy_score_zero_mean` |
| **Step 1️⃣**: Tower property $\implies$ uncorrelated scores | $\mathbb{E}[X_t^\top X_{t'}] = \mathbb{E}[X_t^\top \mathbb{E}[X_{t'} \mid s_{t'}]] = 0$ | `tower_property`, `orthogonal_of_lt`, `orthogonal_scores_of_finite_policy` |
| **Step 1️⃣**: Pythagorean identity for the score sum | $\mathbb{E}\!\left[\left\|S(\tau)\right\|^2\right] = \sum_t \mathbb{E}[\|X_t\|^2]$ | `score_sum_secondMoment` |
| **Step 2️⃣**: Return bound $\mathcal{O}(T^2)$ | $\lvert R(\tau) \rvert \le T r_{\max}$, $R(\tau)^2 \le T^2 r_{\max}^2$ | `return_abs_bound`, `return_sq_bound` |
| **Step 3️⃣**: Summing over all time steps | $\mathrm{Var}(\hat{g}) \le T^3 r_{\max}^2 C$ | `reinforce_variance_bound`, `reinforce_variance_bound_of_rewards` |

- **[`PolicyGradientBaselines.lean`](PolicyGradientBaselines.lean)** — Companion to [Policy Gradients Part 2: Baselines](https://fa.bianp.net/blog/2026/policy-gradient-baselines/). Imports `PolicyGradientVariance` and formalizes control variates, unbiasedness of state/history-dependent baselines (`PolicyRollout.baselineEstimator_unbiased`), optimality of the state value baseline (`expected_return_minimizes_state_mse`), and the $\mathcal{O}(T^2)$ variance upper bound (`PolicyGradient.baseline_variance_bound_of_cond_mixing`) for the baseline policy gradient estimator $\hat{g}_b(\tau) = \sum_{t=0}^{T-1} (G_t - b(s_t))\, X_t$ (`baselineEstimator X G b`) on any probability space, finite state space, and real Hilbert space:

  $$\mathrm{Var}(\hat{g}_b) \le \frac{1 + \rho}{1 - \rho}\, T^2 K_r C, \quad K_r = r_{\max}^2 + \frac{2 M \rho}{1 - \rho}$$

### Correspondence with Part 2

| Blog Post Step | Equation | Lean Declaration |
| :--- | :--- | :--- |
| **Control Variates**: Unbiasedness & variance identity | $\mathbb{E}[Y - Z] = \mathbb{E}[Y]$, $\mathrm{Var}(Y - Z) = \mathrm{Var}(Y) + \mathrm{Var}(Z) - 2\,\mathrm{Cov}(Y, Z)$ | `totalCovariance`, `controlVariate_unbiased`, `totalVariance_sub` |
| **Baselines**: Reward-to-go, baseline estimator, & unbiasedness | $G_t = \sum_{k \ge t} r_k$, $\hat{g}_b(\tau) = \sum_t (G_t - b_t)\, X_t$, $\mathbb{E}[\hat{g}_b] = \mathbb{E}[\hat{g}_{\text{RTG}}]$ | `rewardToGo`, `baselineStep`, `baselineEstimator`, `baseline_cond_zero_mean`, `PolicyRollout.baseline_term_zero_mean`, `PolicyRollout.baselineEstimator_unbiased` |
| **Expected Return Baseline**: Conditional measures & optimal state baseline | $b(s_t) = \mathbb{E}[G_t \mid s_t]$, $\mathbb{E}[\|G - \mathbb{E}[G \mid s]\|^2] \le \mathbb{E}[\|G - b(s)\|^2]$ | `condMeasure`, `integral_eq_sum_condMeasure`, `stateValueBaseline`, `mse_eq_variance_add_sq`, `expected_return_minimizes_mse`, `expected_return_minimizes_state_mse` |
| **Step 1️⃣**: Bounded centered return variance | $\sum_{d=1}^n \rho^d \le \frac{\rho}{1 - \rho}$, $\mathrm{Var}(G_t \mid s_t) \le (T - t) K_r$, $\mathbb{E}[(G_t - b(s_t))^2] \le (T - t) K_r$ | `rewardVarianceConst`, `geom_sum_Ico_le`, `totalVariance_finsetSum`, `sum_erase_geom_le`, `rewardToGo_variance_bound_of_mixing`, `stateValueBaseline_mse_bound_of_cond_mixing` |
| **Step 2️⃣**: Per-step second moment bound | $\mathbb{E}[\|Y_t\|^2] \le (T - t) K_r C$ | `memLp_baselineStep`, `baselineStep_secondMoment_bound` |
| **Step 3️⃣**: Correlation decay & summing over all time steps | $\mathrm{Var}(\sum_t Y_t) \le \frac{1 + \rho}{1 - \rho} \sum_t \mathrm{Var}(Y_t)$, $\sum_{t=0}^{T-1} (T - t) = \frac{T(T+1)}{2} \le T^2$, $\mathrm{Var}(\hat{g}_b) \le \frac{1 + \rho}{1 - \rho} T^2 K_r C$ | `totalVariance_finsetSum_of_corr_decay`, `sum_range_sub_eq`, `sum_horizon_remaining_eq`, `sum_horizon_remaining_le_sq`, `baseline_variance_bound`, `baseline_variance_bound_of_return_variance`, `baseline_variance_bound_of_cond_mixing`, `baseline_variance_bound_of_mixing` |

## Reproducing & Checking the Proofs

With [Elan](https://github.com/leanprover/elan) installed, clone the repository, fetch the precompiled Mathlib cache, and build:

```bash
git clone https://github.com/fabianp/policy-gradient-lean.git
cd policy-gradient-lean
lake exe cache get Mathlib.MeasureTheory.Function.L2Space Mathlib.Tactic
lake build
```

To step through the tactic states interactively, open this repository's root directory in VS Code with the [Lean 4 extension](https://marketplace.visualstudio.com/items?itemName=leanprover.lean4).
