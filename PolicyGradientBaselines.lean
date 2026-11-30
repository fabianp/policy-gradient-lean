import PolicyGradientVariance

/-!
# Policy Gradients Part 2: Baselines ($O(T^2)$ Variance Bound)

Companion to [Policy Gradients Part 2: Baselines](https://fa.bianp.net/blog/2026/policy-gradient-baselines/).

This file imports `PolicyGradientVariance` (Part 1), reusing its `𝔼[...]` notations,
`totalVariance`, `scoreSum`, `totalVariance_eq`, `totalVariance_le_secondMoment`,
`integrable_inner_of_memLp`, `PolicyRollout`, and `finite_policy_score_zero_mean`.

The structure mirrors the definitions and derivations in Part 2 step by step:

* **Control Variates (`eq:generic_cv` – `eq:cv_variance`)**:
  - `totalCovariance μ Y Z` defines the inner-product covariance `𝔼[⟪Y - 𝔼[Y], Z - 𝔼[Z]⟫]`.
  - `controlVariate_unbiased` proves that subtracting a zero-mean control variate `Z` preserves
    the expected value: `𝔼[Y - Z] = 𝔼[Y]`.
  - `totalVariance_sub` proves the control-variate variance identity (`eq:cv_variance`):
    `Var(Y - Z) = Var(Y) + Var(Z) - 2 Cov(Y, Z)`.
* **Baselines as Control Variates & Unbiasedness (`eq:pg_raw_estimator` – `eq:baseline_estimator`)**:
  - `rewardToGo r t τ = ∑ k ∈ Finset.Ici t, r k τ` is the reward-to-go `G_t`.
  - `baselineStep X G b t τ = (G_t(τ) - b_t(τ)) • X_t(τ)` is the centered per-step gradient
    contribution `Y_t`, and `baselineEstimator X G b = scoreSum (baselineStep X G b)` is `ĝ_b(τ)`
    (`eq:baseline_estimator`).
  - `baseline_cond_zero_mean`, `PolicyRollout.baseline_term_zero_mean`, and
    `PolicyRollout.baselineEstimator_unbiased` prove that scaling a zero-mean score by any
    state/history-dependent baseline `b_t(h_t)` has zero expectation and preserves the expected
    policy gradient (`eq:score_zero_mean_conditional`).
* **Conditional Measures & Expected Return Baselines (`eq:expected_return_baseline`)**:
  - `condMeasure μ s x` defines the conditional probability measure given `s τ = x`, and
    `integral_eq_sum_condMeasure` proves the law of total expectation over a finite state space `S`
    on any probability space `(Ω, μ)`.
  - `stateValueBaseline μ state G t τ = 𝔼[G_t | s_t]` is the state-dependent value baseline `b(s_t)`.
  - `mse_eq_variance_add_sq`, `expected_return_minimizes_mse`, and
    `expected_return_minimizes_state_mse` prove that `b(s_t) = 𝔼[G_t | s_t]` minimizes the mean
    squared deviation `𝔼[‖G - b(s)‖²]` over all state-dependent baselines `b : S → E`
    (`eq:expected_return_baseline`).
* **Quadratic $O(T^2)$ Variance Bound (`eq:bounded_rewards` – `eq:baseline_second_moment`)**:
  - **Step 1️⃣ (`eq:return_variance_bound`)**: `totalVariance_finsetSum`, `geom_sum_Ico_le`,
    `sum_erase_geom_le`, `rewardToGo_variance_bound_of_mixing`, and
    `stateValueBaseline_mse_bound_of_cond_mixing` prove directly on `rewardToGo r t` that under
    almost-surely bounded rewards `|r_k| ≤ rmax` (`eq:bounded_rewards`) and conditional geometric
    covariance decay `|Cov(r_i, r_j | s_t)| ≤ M ρ^{|i-j|}` almost surely in `s_t`
    (`eq:mixing_assumption`), `𝔼[(G_t - b(s_t))²] ≤ (T - t) K_r`, where
    `K_r = rmax² + 2 M ρ / (1 - ρ)` (`rewardVarianceConst`).
  - **Step 2️⃣ (`eq:per_step_moment_bound`)**: `baselineStep_secondMoment_bound` combines the
    almost-sure score bound `‖X_t‖² ≤ C` (`eq:bounded_scores`) with `𝔼[(G_t - b_t)²] ≤ (T - t) K_r`
    to obtain `𝔼[‖Y_t‖²] ≤ (T - t) K_r C`.
  - **Step 3️⃣ (`eq:grad_mixing_assumption`, `eq:baseline_second_moment`, `eq:baseline_variance_bound`)**:
    `totalVariance_finsetSum_of_corr_decay`, `sum_range_sub_eq`, `sum_horizon_remaining_eq`, and
    `baseline_variance_bound` combine Steps 1️⃣–3️⃣ under geometric correlation decay
    `|Cov(Y_i, Y_j)| ≤ ρ^{|i-j|} √(Var(Y_i) Var(Y_j))` (`eq:grad_mixing_assumption`) to prove:

        totalVariance μ (baselineEstimator X G b) ≤ ((1 + ρ) / (1 - ρ)) T² K_r C,

    both for the state-dependent value baseline under conditional reward mixing
    (`baseline_variance_bound_of_cond_mixing`) and for the state-independent expected-return
    baseline under unconditional reward mixing (`baseline_variance_bound_of_mixing`).
-/

open MeasureTheory Filter
open scoped BigOperators ENNReal InnerProductSpace

noncomputable section
namespace PolicyGradient

variable {Ω E : Type*} [MeasurableSpace Ω]
  [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  {μ : Measure Ω} [IsProbabilityMeasure μ]

/-! ### Interlude: Control Variates (`eq:generic_cv` – `eq:cv_variance`) -/

/-- Total (inner-product) covariance between two vector-valued random variables:
`Cov(Y, Z) = 𝔼[⟪Y - 𝔼[Y], Z - 𝔼[Z]⟫]`. -/
def totalCovariance (μ : Measure Ω) (Y Z : Ω → E) : ℝ :=
  𝔼[τ ∂μ, ⟪Y τ - 𝔼[μ; Y], Z τ - 𝔼[μ; Z]⟫_ℝ]

omit [CompleteSpace E] [IsProbabilityMeasure μ] in
/-- Subtracting a zero-mean control variate `Z` leaves the expected value unchanged (`eq:generic_cv`):
`𝔼[Y - Z] = 𝔼[Y]`. -/
lemma controlVariate_unbiased {Y Z : Ω → E} (hY : Integrable Y μ) (hZ : Integrable Z μ)
    (hZ0 : 𝔼[μ; Z] = 0) :
    𝔼[τ ∂μ, Y τ - Z τ] = 𝔼[μ; Y] := by
  rw [integral_sub hY hZ, hZ0, sub_zero]

omit [CompleteSpace E] in
/-- Control-variate variance decomposition (`eq:cv_variance`):
`Var(Y - Z) = Var(Y) + Var(Z) - 2 Cov(Y, Z)`. -/
lemma totalVariance_sub {Y Z : Ω → E} (hY : MemLp Y 2 μ) (hZ : MemLp Z 2 μ) :
    totalVariance μ (fun τ => Y τ - Z τ) =
      totalVariance μ Y + totalVariance μ Z - 2 * totalCovariance μ Y Z := by
  have hiY : Integrable Y μ := hY.integrable (by norm_num)
  have hiZ : Integrable Z μ := hZ.integrable (by norm_num)
  let Yc : Ω → E := fun τ => Y τ - 𝔼[μ; Y]
  let Zc : Ω → E := fun τ => Z τ - 𝔼[μ; Z]
  have hYc : MemLp Yc 2 μ := hY.sub (memLp_const _)
  have hZc : MemLp Zc 2 μ := hZ.sub (memLp_const _)
  have hYc_sq : Integrable (fun τ => ‖Yc τ‖ ^ 2) μ := hYc.norm.integrable_sq
  have hZc_sq : Integrable (fun τ => ‖Zc τ‖ ^ 2) μ := hZc.norm.integrable_sq
  have hYZ : Integrable (fun τ => ⟪Yc τ, Zc τ⟫_ℝ) μ := integrable_inner_of_memLp hYc hZc
  have h2YZ : Integrable (fun τ => 2 * ⟪Yc τ, Zc τ⟫_ℝ) μ := hYZ.const_mul 2
  unfold totalVariance totalCovariance
  have hmean : 𝔼[τ ∂μ, Y τ - Z τ] = 𝔼[μ; Y] - 𝔼[μ; Z] := integral_sub hiY hiZ
  have hpoint : ∀ τ, ‖(Y τ - Z τ) - 𝔼[z ∂μ, Y z - Z z]‖ ^ 2 =
      ‖Yc τ‖ ^ 2 - 2 * ⟪Yc τ, Zc τ⟫_ℝ + ‖Zc τ‖ ^ 2 := by
    intro τ
    rw [hmean, sub_sub_sub_comm]
    exact norm_sub_sq_real (Yc τ) (Zc τ)
  simp_rw [hpoint]
  rw [integral_add (hYc_sq.sub' h2YZ) hZc_sq, integral_sub hYc_sq h2YZ, integral_const_mul]
  ring

/-! ### Baselines as Control Variates & Unbiasedness (`eq:pg_raw_estimator` – `eq:baseline_estimator`) -/

/-- Reward-to-go from step `t` onwards (`eq:pg_raw_estimator`): `G_t(τ) = ∑_{k ≥ t} r_k(τ)`. -/
def rewardToGo {T : ℕ} (r : Fin T → Ω → ℝ) (t : Fin T) (τ : Ω) : ℝ :=
  ∑ k ∈ Finset.Ici t, r k τ

/-- Centered per-step policy gradient contribution `Y_t(τ) = (G_t(τ) - b_t(τ)) • X_t(τ)`. -/
def baselineStep {T : ℕ} (X : Fin T → Ω → E) (G b : Fin T → Ω → ℝ) (t : Fin T) (τ : Ω) : E :=
  (G t τ - b t τ) • X t τ

/-- The policy gradient baseline estimator (`eq:baseline_estimator`):
`ĝ_b(τ) = ∑ t, (G_t(τ) - b_t(τ)) • X_t(τ)`, defined via `scoreSum` from Part 1. -/
def baselineEstimator {T : ℕ} (X : Fin T → Ω → E) (G b : Fin T → Ω → ℝ) (τ : Ω) : E :=
  scoreSum (baselineStep X G b) τ

omit [MeasurableSpace Ω] [CompleteSpace E] [IsProbabilityMeasure μ] in
/-- Because the score `X` has zero conditional expectation given `s_t` (`eq:score_zero_mean_conditional`),
multiplying by any state-dependent scalar baseline `b` (constant with respect to the action `a`)
still has zero conditional expectation. -/
lemma baseline_cond_zero_mean {A : Type*} [MeasurableSpace A] (π : Measure A)
    (b : ℝ) {X : A → E} (hzero : 𝔼[π; X] = 0) :
    𝔼[a ∂π, b • X a] = 0 := by
  rw [integral_smul, hzero, smul_zero]

/-- On a finite differentiable policy rollout `P` (from Part 1), scaling step `t`'s score
`P.score t` by any state/history-dependent baseline `b t (P.hist t τ)` has zero unconditional
expectation by conditioning on `P.hist t` and applying `finite_policy_score_zero_mean`. -/
lemma PolicyRollout.baseline_term_zero_mean [Fintype Ω] [DiscreteMeasurableSpace Ω]
    {T : ℕ} {H A : Type*} [Fintype H] [DecidableEq H] [Fintype A] [DecidableEq A]
    (P : PolicyRollout E μ T H A) (b : Fin T → H → ℝ) (t : Fin T) :
    𝔼[τ ∂μ, b t (P.hist t τ) • P.score t τ] = 0 := by
  rw [integral_fintype .of_finite]
  rw [← Finset.sum_fiberwise Finset.univ (fun τ : Ω => (P.hist t τ, P.act t τ))]
  rw [Fintype.sum_prod_type]
  refine Finset.sum_eq_zero fun h _ => ?_
  have hfib : ∀ a : A,
      (∑ τ ∈ Finset.univ.filter (fun τ : Ω => (P.hist t τ, P.act t τ) = (h, a)),
          μ.real {τ} • (b t (P.hist t τ) • P.score t τ)) =
        ((∑ τ ∈ Finset.univ.filter (fun τ : Ω => P.hist t τ = h), μ.real {τ}) * b t h) •
          (P.π P.θ t h a • gradient (fun θ' => Real.log (P.π θ' t h a)) P.θ) := by
    intro a
    have hcongr :
        (∑ τ ∈ Finset.univ.filter (fun τ : Ω => (P.hist t τ, P.act t τ) = (h, a)),
            μ.real {τ} • (b t (P.hist t τ) • P.score t τ)) =
          ∑ τ ∈ Finset.univ.filter (fun τ : Ω => P.hist t τ = h ∧ P.act t τ = a),
            μ.real {τ} • (b t h • gradient (fun θ' => Real.log (P.π θ' t h a)) P.θ) := by
      refine Finset.sum_congr ?_ fun τ hτ => ?_
      · ext τ
        simp [Prod.ext_iff]
      · simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hτ
        simp only [PolicyRollout.score, policyScore, hτ.1, hτ.2]
    rw [hcongr, ← Finset.sum_smul, P.hpolicy t h a]
    simp only [smul_smul]
    congr 1
    ring
  simp_rw [hfib, ← Finset.smul_sum]
  rw [finite_policy_score_zero_mean (fun θ' a => P.π θ' t h a) (P.grad_π t h) P.θ
    (P.hpos t h) (P.hnorm t h) (P.hgrad t h), smul_zero]

/-- Subtracting any state/history-dependent baseline `b t (P.hist t τ)` leaves the expected policy
gradient unchanged (`eq:baseline_estimator`):
`𝔼[ĝ_b] = 𝔼[ĝ_RTG]`, proved by combining `PolicyRollout.baseline_term_zero_mean` with
`controlVariate_unbiased`. -/
theorem PolicyRollout.baselineEstimator_unbiased [Fintype Ω] [DiscreteMeasurableSpace Ω]
    {T : ℕ} {H A : Type*} [Fintype H] [DecidableEq H] [Fintype A] [DecidableEq A]
    (P : PolicyRollout E μ T H A) (G : Fin T → Ω → ℝ) (b : Fin T → H → ℝ) :
    𝔼[μ; baselineEstimator P.score G (fun t τ => b t (P.hist t τ))] =
      𝔼[μ; baselineEstimator P.score G (fun _ _ => 0)] := by
  let Z : Ω → E := fun τ => ∑ t : Fin T, b t (P.hist t τ) • P.score t τ
  have hsub : baselineEstimator P.score G (fun t τ => b t (P.hist t τ)) =
      fun τ => baselineEstimator P.score G (fun _ _ => 0) τ - Z τ := by
    ext τ
    simp only [baselineEstimator, scoreSum, baselineStep, Z, sub_zero, sub_smul,
      Finset.sum_sub_distrib]
  have hZ0 : 𝔼[μ; Z] = 0 := by
    simp only [Z]
    rw [integral_finsetSum Finset.univ fun _ _ => .of_finite]
    exact Finset.sum_eq_zero fun t _ => P.baseline_term_zero_mean b t
  rw [hsub]
  exact controlVariate_unbiased .of_finite .of_finite hZ0

/-! ### Conditional Measures & Expected Return Baselines (`eq:expected_return_baseline`) -/

/-- Bias-variance decomposition of the mean squared error around an arbitrary constant `c`:
`𝔼[‖G - c‖²] = Var(G) + ‖𝔼[G] - c‖²`. Reuses `totalVariance_eq` from Part 1. -/
lemma mse_eq_variance_add_sq {G : Ω → E} (hG : MemLp G 2 μ) (c : E) :
    𝔼[τ ∂μ, ‖G τ - c‖ ^ 2] = totalVariance μ G + ‖𝔼[μ; G] - c‖ ^ 2 := by
  have hGc : MemLp (fun τ => G τ - c) 2 μ := hG.sub (memLp_const c)
  have h1 := totalVariance_eq hGc
  have hmean : 𝔼[τ ∂μ, G τ - c] = 𝔼[μ; G] - c := by
    rw [integral_sub (hG.integrable (by norm_num)) (integrable_const c), integral_const]
    simp
  have hvar : totalVariance μ (fun τ => G τ - c) = totalVariance μ G := by
    unfold totalVariance
    simp_rw [hmean, sub_sub_sub_cancel_right]
  rw [hmean, hvar] at h1
  linarith

/-- Setting the baseline to the expected return `b = 𝔼[G]` (`eq:expected_return_baseline`)
minimizes the mean squared deviation `𝔼[‖G - c‖²]` over all constants `c`. -/
lemma expected_return_minimizes_mse {G : Ω → E} (hG : MemLp G 2 μ) (c : E) :
    𝔼[τ ∂μ, ‖G τ - 𝔼[μ; G]‖ ^ 2] ≤ 𝔼[τ ∂μ, ‖G τ - c‖ ^ 2] := by
  change totalVariance μ G ≤ 𝔼[τ ∂μ, ‖G τ - c‖ ^ 2]
  rw [mse_eq_variance_add_sq hG c]
  linarith [sq_nonneg ‖𝔼[μ; G] - c‖]

/-- Conditional measure `μ(· | s = x) = μ({s = x})⁻¹ • μ.restrict {s = x}` given state `s τ = x`,
defined on any measurable space `(Ω, μ)` for any state space `S`. -/
def condMeasure {S : Type*} (μ : Measure Ω) (s : Ω → S) (x : S) : Measure Ω :=
  (μ {τ | s τ = x})⁻¹ • μ.restrict {τ | s τ = x}

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] in
/-- On every reachable state (`μ {s = x} ≠ 0`), `condMeasure μ s x` is a probability measure. -/
lemma isProbabilityMeasure_condMeasure {S : Type*} (s : Ω → S) (x : S)
    (hpos : μ {τ | s τ = x} ≠ 0) :
    IsProbabilityMeasure (condMeasure μ s x) := by
  constructor
  simp only [condMeasure, Measure.smul_apply, smul_eq_mul, Measure.restrict_apply_univ]
  exact ENNReal.inv_mul_cancel hpos (measure_ne_top μ _)

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] [IsProbabilityMeasure μ] in
/-- `condMeasure μ s x` is absolutely continuous with respect to `μ`. -/
lemma condMeasure_absolutelyContinuous {S : Type*} (s : Ω → S) (x : S) :
    condMeasure μ s x ≪ μ := by
  intro B hB
  simp only [condMeasure, Measure.smul_apply, smul_eq_mul]
  have h0 : μ.restrict {τ | s τ = x} B = 0 :=
    nonpos_iff_eq_zero.mp ((Measure.restrict_le_self B).trans hB.le)
  rw [h0, mul_zero]

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] [IsProbabilityMeasure μ] in
/-- Almost-everywhere properties under `μ` hold almost everywhere under `condMeasure μ s x`. -/
lemma condMeasure_ae {S : Type*} (s : Ω → S) (x : S) {p : Ω → Prop}
    (hp : ∀ᵐ τ ∂μ, p τ) : ∀ᵐ τ ∂(condMeasure μ s x), p τ :=
  (condMeasure_absolutelyContinuous s x).ae_le hp

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] [IsProbabilityMeasure μ] in
/-- Under `condMeasure μ s x`, the state `s τ` equals `x` almost everywhere. -/
lemma condMeasure_ae_eq {S : Type*} (s : Ω → S) (x : S)
    (hs : MeasurableSet {τ | s τ = x}) :
    ∀ᵐ τ ∂(condMeasure μ s x), s τ = x := by
  rw [ae_iff, condMeasure, Measure.smul_apply, smul_eq_mul]
  have h0 : μ.restrict {τ | s τ = x} {τ | ¬ s τ = x} = 0 := by
    rw [Measure.restrict_apply' hs]
    have hempty : {τ | ¬ s τ = x} ∩ {τ | s τ = x} = ∅ := by
      ext τ
      simp
    rw [hempty, measure_empty]
  rw [h0, mul_zero]

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] [IsProbabilityMeasure μ] in
/-- Scaling by a finite inverse probability preserves `L²` membership on every reachable fiber. -/
lemma memLp_condMeasure {S F : Type*} [NormedAddCommGroup F]
    (s : Ω → S) (x : S) (hpos : μ {τ | s τ = x} ≠ 0)
    {f : Ω → F} (hf : MemLp f 2 μ) :
    MemLp f 2 (condMeasure μ s x) :=
  (hf.restrict {τ | s τ = x}).smul_measure (ENNReal.inv_ne_top.mpr hpos)

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] in
/-- The probabilities of all state fibers in a finite state space `S` sum to `1`. -/
lemma sum_measureReal_fiber_eq_one {S : Type*} [Fintype S] [DecidableEq S]
    (s : Ω → S) (hs : ∀ x, MeasurableSet {τ | s τ = x}) :
    ∑ x : S, μ.real {τ | s τ = x} = 1 := by
  have hunion : (⋃ x ∈ (Finset.univ : Finset S), {τ : Ω | s τ = x}) = Set.univ := by
    ext τ
    simp
  have hdisj : Set.PairwiseDisjoint (↑(Finset.univ : Finset S) : Set S)
      (fun x => {τ : Ω | s τ = x}) := by
    intro x _ y _ hxy
    refine Set.disjoint_left.mpr fun τ hx hy => hxy ?_
    exact hx.symm.trans hy
  have hsum_enn : ∑ x : S, μ {τ | s τ = x} = 1 := by
    rw [← measure_biUnion_finset hdisj (fun x _ => hs x), hunion, measure_univ]
  have hsum_real : ∑ x : S, μ.real {τ | s τ = x} = (∑ x : S, μ {τ | s τ = x}).toReal := by
    simp only [Measure.real]
    rw [ENNReal.toReal_sum fun x _ => measure_ne_top μ _]
  rw [hsum_real, hsum_enn, ENNReal.toReal_one]

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] in
/-- Law of total expectation (tower property) over a finite state space `S` on any probability space
`(Ω, μ)`: `𝔼[f] = ∑ x, ℙ(s = x) • 𝔼[f | s = x]`. -/
lemma integral_eq_sum_condMeasure {S F : Type*} [Fintype S] [DecidableEq S]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (s : Ω → S) (hs : ∀ x, MeasurableSet {τ | s τ = x})
    {f : Ω → F} (hf : Integrable f μ) :
    𝔼[μ; f] = ∑ x : S, μ.real {τ | s τ = x} • 𝔼[condMeasure μ s x; f] := by
  have hunion : (⋃ x ∈ (Finset.univ : Finset S), {τ : Ω | s τ = x}) = Set.univ := by
    ext τ
    simp
  have hdisj : Set.PairwiseDisjoint (↑(Finset.univ : Finset S) : Set S)
      (fun x => {τ : Ω | s τ = x}) := by
    intro x _ y _ hxy
    refine Set.disjoint_left.mpr fun τ hx hy => hxy ?_
    exact hx.symm.trans hy
  calc
    𝔼[μ; f] = ∫ τ in Set.univ, f τ ∂μ := setIntegral_univ.symm
    _ = ∫ τ in ⋃ x ∈ (Finset.univ : Finset S), {τ : Ω | s τ = x}, f τ ∂μ := by rw [hunion]
    _ = ∑ x : S, ∫ τ in {τ | s τ = x}, f τ ∂μ :=
          integral_biUnion_finset Finset.univ (fun x _ => hs x) hdisj (fun x _ => hf.integrableOn)
    _ = ∑ x : S, μ.real {τ | s τ = x} • 𝔼[condMeasure μ s x; f] := by
          refine Finset.sum_congr rfl fun x _ => ?_
          by_cases h0 : μ {τ | s τ = x} = 0
          · simp [Measure.real, h0, Measure.restrict_eq_zero.mpr h0]
          · simp only [condMeasure, integral_smul_measure, Measure.real, smul_smul, ENNReal.toReal_inv]
            have hne : (μ {τ | s τ = x}).toReal ≠ 0 :=
              ENNReal.toReal_ne_zero.mpr ⟨h0, measure_ne_top μ _⟩
            rw [mul_inv_cancel₀ hne, one_smul]

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] [IsProbabilityMeasure μ] in
/-- State-dependent expected return baseline (`eq:expected_return_baseline`):
`b(s_t) = 𝔼[G_t | s_t]`, defined via `condMeasure` given `state t τ`. -/
def stateValueBaseline {T : ℕ} {S : Type*} (μ : Measure Ω)
    (state : Fin T → Ω → S) (G : Fin T → Ω → ℝ) (t : Fin T) (τ : Ω) : ℝ :=
  𝔼[condMeasure μ (state t) (state t τ); G t]

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] in
/-- Any function of a finite measurable state `s : Ω → S` is bounded and strongly measurable,
hence belongs to `L²(μ)`. -/
lemma memLp_comp_finiteState {S F : Type*} [Fintype S] [DecidableEq S]
    [NormedAddCommGroup F]
    (s : Ω → S) (hs : ∀ x, MeasurableSet {τ | s τ = x}) (g : S → F) :
    MemLp (fun τ => g (s τ)) 2 μ := by
  have hmeas : AEStronglyMeasurable (fun τ => g (s τ)) μ := by
    refine StronglyMeasurable.aestronglyMeasurable ?_
    rw [show (fun τ => g (s τ)) = ∑ x : S, Set.indicator {τ | s τ = x} (fun _ => g x) by
      ext τ
      simp [Set.indicator, Finset.sum_apply]]
    exact Finset.stronglyMeasurable_sum Finset.univ fun x _ =>
      (stronglyMeasurable_const (b := g x)).indicator (hs x)
  refine MemLp.of_bound hmeas (∑ x : S, ‖g x‖) (Eventually.of_forall fun τ => ?_)
  exact Finset.single_le_sum (fun x _ => norm_nonneg (g x)) (Finset.mem_univ (s τ))

/-- Conditional optimality (`eq:expected_return_baseline`): on any probability space `(Ω, μ)` with a
finite state space `S`, the conditional expectation baseline `s τ ↦ 𝔼[G | s = s τ]` minimizes the
mean squared error `𝔼[‖G - b(s)‖²]` over all state-dependent functions `b : S → E`. -/
lemma expected_return_minimizes_state_mse {S : Type*} [Fintype S] [DecidableEq S]
    (s : Ω → S) (hs : ∀ x, MeasurableSet {τ | s τ = x})
    {G : Ω → E} (hG : MemLp G 2 μ) (b : S → E) :
    𝔼[τ ∂μ, ‖G τ - 𝔼[condMeasure μ s (s τ); G]‖ ^ 2] ≤
      𝔼[τ ∂μ, ‖G τ - b (s τ)‖ ^ 2] := by
  have hL : Integrable (fun τ => ‖G τ - 𝔼[condMeasure μ s (s τ); G]‖ ^ 2) μ :=
    (hG.sub (memLp_comp_finiteState s hs fun x => 𝔼[condMeasure μ s x; G])).norm.integrable_sq
  have hR : Integrable (fun τ => ‖G τ - b (s τ)‖ ^ 2) μ :=
    (hG.sub (memLp_comp_finiteState s hs b)).norm.integrable_sq
  rw [integral_eq_sum_condMeasure s hs hL, integral_eq_sum_condMeasure s hs hR]
  refine Finset.sum_le_sum fun x _ => ?_
  by_cases h0 : μ {τ | s τ = x} = 0
  · simp [Measure.real, h0]
  · have : IsProbabilityMeasure (condMeasure μ s x) := isProbabilityMeasure_condMeasure s x h0
    have hGx : MemLp G 2 (condMeasure μ s x) := memLp_condMeasure s x h0 hG
    have hae : ∀ᵐ τ ∂(condMeasure μ s x), s τ = x := condMeasure_ae_eq s x (hs x)
    have hEqL : 𝔼[τ ∂(condMeasure μ s x), ‖G τ - 𝔼[condMeasure μ s (s τ); G]‖ ^ 2] =
        𝔼[τ ∂(condMeasure μ s x), ‖G τ - 𝔼[condMeasure μ s x; G]‖ ^ 2] := by
      refine integral_congr_ae ?_
      filter_upwards [hae] with τ hτ
      rw [hτ]
    have hEqR : 𝔼[τ ∂(condMeasure μ s x), ‖G τ - b (s τ)‖ ^ 2] =
        𝔼[τ ∂(condMeasure μ s x), ‖G τ - b x‖ ^ 2] := by
      refine integral_congr_ae ?_
      filter_upwards [hae] with τ hτ
      rw [hτ]
    simp only [smul_eq_mul, hEqL, hEqR]
    exact mul_le_mul_of_nonneg_left (expected_return_minimizes_mse hGx (b x)) ENNReal.toReal_nonneg

/-! ### Step 1️⃣: Bounded centered return variance (`eq:return_variance_bound`) -/

/-- The return variance constant `K_r = rmax² + 2 M ρ / (1 - ρ)` from the main lemma. -/
def rewardVarianceConst (rmax M ρ : ℝ) : ℝ :=
  rmax ^ 2 + 2 * M * ρ / (1 - ρ)

/-- Finite geometric series bound: for `ρ ∈ [0, 1)`, `∑_{d=1}^n ρ^d ≤ ρ / (1 - ρ)`.
Proved using Mathlib's `geom_sum_Ico_mul_neg`. -/
lemma geom_sum_Ico_le {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (n : ℕ) :
    (∑ d ∈ Finset.Ico 1 (n + 1), ρ ^ d) ≤ ρ / (1 - ρ) := by
  rw [le_div_iff₀ (sub_pos.mpr hρ1), geom_sum_Ico_mul_neg ρ (Nat.le_add_left 1 n), pow_one]
  linarith [pow_nonneg hρ0 (n + 1)]

omit [CompleteSpace E] in
/-- Variance of a finite sum of `L²(μ)` random vectors expands into the sum of individual
variances plus all off-diagonal covariances:
`Var(∑_{i ∈ s} f_i) = ∑_{i ∈ s} Var(f_i) + ∑_{i ∈ s} ∑_{j ∈ s \ {i}} Cov(f_i, f_j)`. -/
lemma totalVariance_finsetSum {ι : Type*} [DecidableEq ι] (s : Finset ι) (f : ι → Ω → E)
    (hf : ∀ i ∈ s, MemLp (f i) 2 μ) :
    totalVariance μ (fun τ => ∑ i ∈ s, f i τ) =
      ∑ i ∈ s, totalVariance μ (f i) +
        ∑ i ∈ s, ∑ j ∈ s.erase i, totalCovariance μ (f i) (f j) := by
  let fc : ι → Ω → E := fun i τ => f i τ - 𝔼[μ; f i]
  have hfc : ∀ i ∈ s, MemLp (fc i) 2 μ := fun i hi => (hf i hi).sub (memLp_const _)
  have hint : ∀ i ∈ s, ∀ j ∈ s, Integrable (fun τ => ⟪fc i τ, fc j τ⟫_ℝ) μ :=
    fun i hi j hj => integrable_inner_of_memLp (hfc i hi) (hfc j hj)
  have hmean : 𝔼[μ; fun τ => ∑ i ∈ s, f i τ] = ∑ i ∈ s, 𝔼[μ; f i] :=
    integral_finsetSum s fun i hi => (hf i hi).integrable (by norm_num)
  have hpoint : ∀ τ, ‖(∑ i ∈ s, f i τ) - 𝔼[μ; fun τ => ∑ i ∈ s, f i τ]‖ ^ 2 =
      ∑ i ∈ s, ∑ j ∈ s, ⟪fc i τ, fc j τ⟫_ℝ := by
    intro τ
    rw [hmean, ← Finset.sum_sub_distrib, ← real_inner_self_eq_norm_sq, sum_inner]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [inner_sum]
  unfold totalVariance totalCovariance
  simp_rw [hpoint]
  rw [integral_finsetSum s fun i hi =>
    integrable_finsetSum s fun j hj => hint i hi j hj]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [integral_finsetSum s fun j hj => hint i hi j hj, ← Finset.add_sum_erase _ _ hi]
  congr 1
  simp_rw [fc, real_inner_self_eq_norm_sq]

/-- Reusable geometric off-diagonal sum bound on any subset `S ⊆ Fin T`:
for `ρ ∈ [0, 1)` and any index `i : Fin T`,
`∑_{j ∈ S \ {i}} ρ^{|i - j|} ≤ 2 ρ / (1 - ρ)`. -/
lemma sum_erase_geom_le {T : ℕ} {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (S : Finset (Fin T)) (i : Fin T) :
    (∑ j ∈ S.erase i, ρ ^ Int.natAbs ((i.val : ℤ) - j.val)) ≤ 2 * ρ / (1 - ρ) := by
  have hgeom : (∑ d ∈ Finset.Ico 1 (T + 1), ρ ^ d) ≤ ρ / (1 - ρ) :=
    geom_sum_Ico_le hρ0 hρ1 T
  have hhalf : ∀ (A : Finset (Fin T)) (g : Fin T → ℕ),
      (∀ j ∈ A, Int.natAbs ((i.val : ℤ) - j.val) = g j) →
      (∀ j ∈ A, 1 ≤ g j ∧ g j < T + 1) →
      Set.InjOn g ↑A →
      (∑ j ∈ A, ρ ^ Int.natAbs ((i.val : ℤ) - j.val)) ≤ ρ / (1 - ρ) := by
    intro A g hdist hrange hinj
    have hsub : Finset.image g A ⊆ Finset.Ico 1 (T + 1) := by
      intro d hd
      rcases Finset.mem_image.mp hd with ⟨j, hj, rfl⟩
      exact Finset.mem_Ico.mpr (hrange j hj)
    calc
      ∑ j ∈ A, ρ ^ Int.natAbs ((i.val : ℤ) - j.val)
          = ∑ j ∈ A, ρ ^ g j := Finset.sum_congr rfl fun j hj => by rw [hdist j hj]
      _ = ∑ d ∈ Finset.image g A, ρ ^ d := (Finset.sum_image fun a ha b hb h => hinj ha hb h).symm
      _ ≤ ∑ d ∈ Finset.Ico 1 (T + 1), ρ ^ d :=
            Finset.sum_le_sum_of_subset_of_nonneg hsub fun d _ _ => pow_nonneg hρ0 d
      _ ≤ ρ / (1 - ρ) := hgeom
  have hhi : (∑ j ∈ (S.erase i).filter (fun j => i < j), ρ ^ Int.natAbs ((i.val : ℤ) - j.val)) ≤
      ρ / (1 - ρ) := by
    refine hhalf _ (fun j => j.val - i.val) ?_ ?_ ?_
    · intro j hj
      have hlt : i.val < j.val := (Finset.mem_filter.mp hj).2
      omega
    · intro j hj
      have hlt : i.val < j.val := (Finset.mem_filter.mp hj).2
      have hjlt : j.val < T := j.isLt
      omega
    · intro j₁ hj₁ j₂ hj₂ heq
      dsimp only at heq
      have h1 : i.val < j₁.val := (Finset.mem_filter.mp hj₁).2
      have h2 : i.val < j₂.val := (Finset.mem_filter.mp hj₂).2
      exact Fin.ext (by omega)
  have hlo : (∑ j ∈ (S.erase i).filter (fun j => ¬ i < j), ρ ^ Int.natAbs ((i.val : ℤ) - j.val)) ≤
      ρ / (1 - ρ) := by
    refine hhalf _ (fun j => i.val - j.val) ?_ ?_ ?_
    · intro j hj
      have hle : j.val ≤ i.val := not_lt.mp (Finset.mem_filter.mp hj).2
      omega
    · intro j hj
      have hmem := Finset.mem_filter.mp hj
      have hne : j.val ≠ i.val := fun h => (Finset.ne_of_mem_erase hmem.1) (Fin.ext h)
      have hle : j.val ≤ i.val := not_lt.mp hmem.2
      have hilt : i.val < T := i.isLt
      omega
    · intro j₁ hj₁ j₂ hj₂ heq
      dsimp only at heq
      have h1 : j₁.val ≤ i.val := not_lt.mp (Finset.mem_filter.mp hj₁).2
      have h2 : j₂.val ≤ i.val := not_lt.mp (Finset.mem_filter.mp hj₂).2
      exact Fin.ext (by omega)
  calc
    ∑ j ∈ S.erase i, ρ ^ Int.natAbs ((i.val : ℤ) - j.val)
        = (∑ j ∈ (S.erase i).filter (fun j => i < j), ρ ^ Int.natAbs ((i.val : ℤ) - j.val)) +
          (∑ j ∈ (S.erase i).filter (fun j => ¬ i < j), ρ ^ Int.natAbs ((i.val : ℤ) - j.val)) :=
            (Finset.sum_filter_add_sum_filter_not (S.erase i) (fun j => i < j) _).symm
    _ ≤ ρ / (1 - ρ) + ρ / (1 - ρ) := add_le_add hhi hlo
    _ = 2 * ρ / (1 - ρ) := by ring

/-- Step 1️⃣ (`eq:return_variance_bound`) proved directly on `rewardToGo r t`:
under almost-surely bounded per-step rewards `|r_k| ≤ rmax` (`eq:bounded_rewards`) and geometric
covariance decay `|Cov(r_i, r_j)| ≤ M ρ^{|i - j|}` for `t ≤ i, j` with `i ≠ j`
(`eq:mixing_assumption`), `M ≥ 0`, and `ρ ∈ [0, 1)`, the variance of `G_t = ∑_{k ≥ t} r_k` is
bounded by `(T - t) K_r`. -/
lemma rewardToGo_variance_bound_of_mixing {T : ℕ} (r : Fin T → Ω → ℝ)
    (rmax M ρ : ℝ) (hM : 0 ≤ M) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hrMeas : ∀ k : Fin T, AEStronglyMeasurable (r k) μ)
    (hbound : ∀ k : Fin T, ∀ᵐ τ ∂μ, |r k τ| ≤ rmax)
    (t : Fin T)
    (hmix : ∀ i j : Fin T, t ≤ i → t ≤ j → i ≠ j →
      |totalCovariance μ (r i) (r j)| ≤ M * ρ ^ Int.natAbs ((i.val : ℤ) - j.val)) :
    totalVariance μ (rewardToGo r t) ≤
      ((T - t.val : ℕ) : ℝ) * rewardVarianceConst rmax M ρ := by
  have hrLp : ∀ k : Fin T, MemLp (r k) 2 μ := fun k =>
    MemLp.of_bound (hrMeas k) rmax (by simpa [Real.norm_eq_abs] using hbound k)
  let S : Finset (Fin T) := Finset.Ici t
  have hcard : S.card = T - t.val := by simp [S]
  rw [show rewardToGo r t = fun τ => ∑ k ∈ S, r k τ from rfl,
    totalVariance_finsetSum S r (fun k _ => hrLp k)]
  have hdiag : ∑ k ∈ S, totalVariance μ (r k) ≤ ((T - t.val : ℕ) : ℝ) * rmax ^ 2 := by
    have hdiag_term : ∀ k ∈ S, totalVariance μ (r k) ≤ rmax ^ 2 := by
      intro k _
      calc
        totalVariance μ (r k) ≤ 𝔼[τ ∂μ, ‖r k τ‖ ^ 2] := totalVariance_le_secondMoment (hrLp k)
        _ ≤ 𝔼[τ ∂μ, rmax ^ 2] := by
          refine integral_mono_ae (hrLp k).norm.integrable_sq (integrable_const _) ?_
          filter_upwards [hbound k] with τ hτ
          simp only [Real.norm_eq_abs]
          exact pow_le_pow_left₀ (abs_nonneg _) hτ 2
        _ = rmax ^ 2 := by simp
    calc
      ∑ k ∈ S, totalVariance μ (r k) ≤ ∑ _k ∈ S, rmax ^ 2 := Finset.sum_le_sum hdiag_term
      _ = ((T - t.val : ℕ) : ℝ) * rmax ^ 2 := by simp [hcard]
  have hoff : ∑ i ∈ S, ∑ j ∈ S.erase i, totalCovariance μ (r i) (r j) ≤
      ((T - t.val : ℕ) : ℝ) * (2 * M * ρ / (1 - ρ)) := by
    have hoff_term : ∀ i ∈ S,
        ∑ j ∈ S.erase i, totalCovariance μ (r i) (r j) ≤ 2 * M * ρ / (1 - ρ) := by
      intro i hi
      have hti : t ≤ i := Finset.mem_Ici.mp hi
      calc
        ∑ j ∈ S.erase i, totalCovariance μ (r i) (r j)
            ≤ ∑ j ∈ S.erase i, M * ρ ^ Int.natAbs ((i.val : ℤ) - j.val) :=
              Finset.sum_le_sum fun j hj => by
                have htj : t ≤ j := Finset.mem_Ici.mp (Finset.mem_of_mem_erase hj)
                exact (le_abs_self _).trans (hmix i j hti htj (Finset.ne_of_mem_erase hj).symm)
        _ = M * ∑ j ∈ S.erase i, ρ ^ Int.natAbs ((i.val : ℤ) - j.val) := by rw [Finset.mul_sum]
        _ ≤ M * (2 * ρ / (1 - ρ)) :=
              mul_le_mul_of_nonneg_left (sum_erase_geom_le hρ0 hρ1 S i) hM
        _ = 2 * M * ρ / (1 - ρ) := by ring
    calc
      ∑ i ∈ S, ∑ j ∈ S.erase i, totalCovariance μ (r i) (r j)
          ≤ ∑ _i ∈ S, (2 * M * ρ / (1 - ρ)) := Finset.sum_le_sum hoff_term
      _ = ((T - t.val : ℕ) : ℝ) * (2 * M * ρ / (1 - ρ)) := by simp [hcard]
  unfold rewardVarianceConst
  linarith

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] in
/-- Step 1️⃣ (`eq:return_variance_bound`) for the state-dependent value baseline
`b(s_t) = 𝔼[G_t | s_t]`: applying `rewardToGo_variance_bound_of_mixing` on each reachable state
fiber `condMeasure μ (state t) x` and aggregating via the tower property
(`integral_eq_sum_condMeasure`) proves `𝔼[(G_t - b(s_t))²] ≤ (T - t) K_r` under conditional
reward mixing almost surely in `s_t` (`eq:mixing_assumption`). -/
lemma stateValueBaseline_mse_bound_of_cond_mixing {T : ℕ} {S : Type*} [Fintype S] [DecidableEq S]
    (state : Fin T → Ω → S) (hstate : ∀ t x, MeasurableSet {τ | state t τ = x})
    (r : Fin T → Ω → ℝ) (rmax M ρ : ℝ) (hM : 0 ≤ M) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hrMeas : ∀ k : Fin T, AEStronglyMeasurable (r k) μ)
    (hbound : ∀ k : Fin T, ∀ᵐ τ ∂μ, |r k τ| ≤ rmax)
    (t : Fin T)
    (hmix : ∀ x : S, μ {τ | state t τ = x} ≠ 0 →
      ∀ i j : Fin T, t ≤ i → t ≤ j → i ≠ j →
        |totalCovariance (condMeasure μ (state t) x) (r i) (r j)| ≤
          M * ρ ^ Int.natAbs ((i.val : ℤ) - j.val)) :
    𝔼[τ ∂μ, (rewardToGo r t τ - stateValueBaseline μ state (rewardToGo r) t τ) ^ 2] ≤
      ((T - t.val : ℕ) : ℝ) * rewardVarianceConst rmax M ρ := by
  have hrLp : ∀ k : Fin T, MemLp (r k) 2 μ := fun k =>
    MemLp.of_bound (hrMeas k) rmax (by simpa [Real.norm_eq_abs] using hbound k)
  have hGLp : MemLp (rewardToGo r t) 2 μ :=
    memLp_finsetSum (Finset.Ici t) fun k _ => hrLp k
  have hbLp : MemLp (stateValueBaseline μ state (rewardToGo r) t) 2 μ :=
    memLp_comp_finiteState (state t) (hstate t)
      (fun x => 𝔼[condMeasure μ (state t) x; rewardToGo r t])
  have hint : Integrable
      (fun τ => (rewardToGo r t τ - stateValueBaseline μ state (rewardToGo r) t τ) ^ 2) μ := by
    have h := (hGLp.sub hbLp).norm.integrable_sq
    simpa [Real.norm_eq_abs, sq_abs] using h
  rw [integral_eq_sum_condMeasure (state t) (hstate t) hint]
  have hfiber : ∀ x : S,
      μ.real {τ | state t τ = x} •
        𝔼[τ ∂(condMeasure μ (state t) x),
          (rewardToGo r t τ - stateValueBaseline μ state (rewardToGo r) t τ) ^ 2] ≤
        μ.real {τ | state t τ = x} *
          (((T - t.val : ℕ) : ℝ) * rewardVarianceConst rmax M ρ) := by
    intro x
    by_cases h0 : μ {τ | state t τ = x} = 0
    · simp [Measure.real, h0]
    · have : IsProbabilityMeasure (condMeasure μ (state t) x) :=
        isProbabilityMeasure_condMeasure (state t) x h0
      have hae : ∀ᵐ τ ∂(condMeasure μ (state t) x), state t τ = x :=
        condMeasure_ae_eq (state t) x (hstate t x)
      have hvar_eq :
          𝔼[τ ∂(condMeasure μ (state t) x),
              (rewardToGo r t τ - stateValueBaseline μ state (rewardToGo r) t τ) ^ 2] =
            totalVariance (condMeasure μ (state t) x) (rewardToGo r t) := by
        unfold totalVariance
        refine integral_congr_ae ?_
        filter_upwards [hae] with τ hτ
        simp [stateValueBaseline, hτ, Real.norm_eq_abs, sq_abs]
      have hvar_le :
          totalVariance (condMeasure μ (state t) x) (rewardToGo r t) ≤
            ((T - t.val : ℕ) : ℝ) * rewardVarianceConst rmax M ρ :=
        rewardToGo_variance_bound_of_mixing (μ := condMeasure μ (state t) x) r rmax M ρ
          hM hρ0 hρ1
          (fun k => (hrMeas k).mono_ac (condMeasure_absolutelyContinuous (state t) x))
          (fun k => condMeasure_ae (state t) x (hbound k))
          t (hmix x h0)
      simp only [smul_eq_mul, hvar_eq]
      exact mul_le_mul_of_nonneg_left hvar_le ENNReal.toReal_nonneg
  calc
    ∑ x : S, μ.real {τ | state t τ = x} •
        𝔼[τ ∂(condMeasure μ (state t) x),
          (rewardToGo r t τ - stateValueBaseline μ state (rewardToGo r) t τ) ^ 2]
        ≤ ∑ x : S, μ.real {τ | state t τ = x} *
            (((T - t.val : ℕ) : ℝ) * rewardVarianceConst rmax M ρ) :=
          Finset.sum_le_sum fun x _ => hfiber x
    _ = (∑ x : S, μ.real {τ | state t τ = x}) *
          (((T - t.val : ℕ) : ℝ) * rewardVarianceConst rmax M ρ) := by rw [← Finset.sum_mul]
    _ = ((T - t.val : ℕ) : ℝ) * rewardVarianceConst rmax M ρ := by
          rw [sum_measureReal_fiber_eq_one (state t) (hstate t), one_mul]

/-! ### Step 2️⃣: Per-step second moments (`eq:per_step_moment_bound`) -/

omit [CompleteSpace E] [IsProbabilityMeasure μ] in
/-- Almost-sure score boundedness `‖X_t‖² ≤ C` together with `G_t - b_t ∈ L²(μ)` automatically
ensures `Y_t = (G_t - b_t) • X_t ∈ L²(μ)`. -/
lemma memLp_baselineStep {T : ℕ} (X : Fin T → Ω → E) (G b : Fin T → Ω → ℝ)
    (C : ℝ) (t : Fin T)
    (hXmeas : AEStronglyMeasurable (X t) μ)
    (hGb : MemLp (fun τ => G t τ - b t τ) 2 μ)
    (hXbound : ∀ᵐ τ ∂μ, ‖X t τ‖ ^ 2 ≤ C) :
    MemLp (baselineStep X G b t) 2 μ := by
  refine hGb.of_le_mul (hGb.aestronglyMeasurable.smul hXmeas) (c := Real.sqrt C) ?_
  filter_upwards [hXbound] with τ hτ
  have hnormX : ‖X t τ‖ ≤ Real.sqrt C := by
    have hsq : Real.sqrt (‖X t τ‖ ^ 2) ≤ Real.sqrt C := Real.sqrt_le_sqrt hτ
    simpa [Real.sqrt_sq (norm_nonneg _)] using hsq
  calc
    ‖baselineStep X G b t τ‖ = ‖G t τ - b t τ‖ * ‖X t τ‖ := norm_smul _ _
    _ ≤ ‖G t τ - b t τ‖ * Real.sqrt C := mul_le_mul_of_nonneg_left hnormX (norm_nonneg _)
    _ = Real.sqrt C * ‖G t τ - b t τ‖ := mul_comm _ _

omit [CompleteSpace E] [IsProbabilityMeasure μ] in
/-- Equation `eq:per_step_moment_bound`: when the per-step score norm is bounded almost surely by
`‖X_t‖² ≤ C` (`eq:bounded_scores`) and the centered return second moment satisfies
`𝔼[(G_t - b_t)²] ≤ (T - t) K_r` (`eq:return_variance_bound`), the per-step baseline contribution
`Y_t = (G_t - b_t) • X_t` satisfies `𝔼[‖Y_t‖²] ≤ (T - t) K_r C`. -/
lemma baselineStep_secondMoment_bound {T : ℕ} (X : Fin T → Ω → E) (G b : Fin T → Ω → ℝ)
    (Kr C : ℝ) (hC : 0 ≤ C) (t : Fin T)
    (hY : MemLp (baselineStep X G b t) 2 μ)
    (hGb : MemLp (fun τ => G t τ - b t τ) 2 μ)
    (hXbound : ∀ᵐ τ ∂μ, ‖X t τ‖ ^ 2 ≤ C)
    (hGvar : 𝔼[τ ∂μ, (G t τ - b t τ) ^ 2] ≤ ((T - t.val : ℕ) : ℝ) * Kr) :
    𝔼[τ ∂μ, ‖baselineStep X G b t τ‖ ^ 2] ≤ ((T - t.val : ℕ) : ℝ) * Kr * C := by
  have hpoint : ∀ᵐ τ ∂μ, ‖baselineStep X G b t τ‖ ^ 2 ≤ (G t τ - b t τ) ^ 2 * C := by
    filter_upwards [hXbound] with τ hτ
    simp only [baselineStep, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
    exact mul_le_mul_of_nonneg_left hτ (sq_nonneg _)
  have hint_rhs : Integrable (fun τ => (G t τ - b t τ) ^ 2 * C) μ := by
    have h1 := hGb.norm.integrable_sq
    simp only [Real.norm_eq_abs, sq_abs] at h1
    exact h1.mul_const C
  calc
    𝔼[τ ∂μ, ‖baselineStep X G b t τ‖ ^ 2]
        ≤ 𝔼[τ ∂μ, (G t τ - b t τ) ^ 2 * C] :=
          integral_mono_ae hY.norm.integrable_sq hint_rhs hpoint
    _ = 𝔼[τ ∂μ, (G t τ - b t τ) ^ 2] * C := integral_mul_const C _
    _ ≤ (((T - t.val : ℕ) : ℝ) * Kr) * C := mul_le_mul_of_nonneg_right hGvar hC
    _ = ((T - t.val : ℕ) : ℝ) * Kr * C := by ring

/-! ### Step 3️⃣: Summing over all time steps (`eq:grad_mixing_assumption`, `eq:baseline_second_moment`, `eq:baseline_variance_bound`) -/

/-- Exact triangular sum identity appearing in `eq:baseline_second_moment`:
`2 * ∑_{t=0}^{T-1} (T - t) = T (T + 1)`, proved via Mathlib's `Finset.sum_range_reflect` and
Gauss' summation formula `Finset.sum_range_id_mul_two`. -/
lemma sum_range_sub_eq (T : ℕ) :
    2 * (∑ t ∈ Finset.range T, (T - t)) = T * (T + 1) := by
  have hrefl : ∑ t ∈ Finset.range T, (T - t) = ∑ t ∈ Finset.range T, (t + 1) := by
    rw [← Finset.sum_range_reflect (fun t => t + 1) T]
    refine Finset.sum_congr rfl fun t ht => ?_
    have := Finset.mem_range.mp ht
    omega
  have hgauss := Finset.sum_range_id_mul_two (T + 1)
  rw [Finset.sum_range_succ'] at hgauss
  simp only [add_zero, Nat.add_sub_cancel] at hgauss
  linarith

/-- Real-valued triangular horizon sum on `Fin T` (`eq:baseline_second_moment`):
`∑_{t=0}^{T-1} (T - t) = T (T + 1) / 2`. -/
lemma sum_horizon_remaining_eq (T : ℕ) :
    (∑ t : Fin T, ((T - t.val : ℕ) : ℝ)) = (T : ℝ) * ((T : ℝ) + 1) / 2 := by
  have hnat : 2 * (∑ t : Fin T, (T - t.val)) = T * (T + 1) := by
    rw [Fin.sum_univ_eq_sum_range (fun t => T - t) T]
    exact sum_range_sub_eq T
  have hreal : (2 : ℝ) * (∑ t : Fin T, ((T - t.val : ℕ) : ℝ)) = (T : ℝ) * ((T : ℝ) + 1) := by
    exact_mod_cast hnat
  linarith

/-- Quadratic upper bound on the triangular horizon sum in `eq:baseline_second_moment`:
`T (T + 1) / 2 ≤ T²` for all `T : ℕ`. -/
lemma half_mul_succ_le_sq (T : ℕ) :
    (T : ℝ) * ((T : ℝ) + 1) / 2 ≤ (T : ℝ) ^ 2 := by
  have hT : (T : ℝ) ≤ (T : ℝ) ^ 2 := by
    have : T ≤ T * T := Nat.le_mul_self T
    simpa [sq] using (Nat.cast_le (α := ℝ)).mpr this
  linarith

/-- Quadratic upper bound on the horizon sum in `eq:baseline_second_moment`:
`∑_{t=0}^{T-1} (T - t) ≤ T²`. -/
lemma sum_horizon_remaining_le_sq (T : ℕ) :
    (∑ t : Fin T, ((T - t.val : ℕ) : ℝ)) ≤ (T : ℝ) ^ 2 := by
  rw [sum_horizon_remaining_eq T]
  exact half_mul_succ_le_sq T

omit [CompleteSpace E] in
/-- Under geometric correlation decay `|Cov(Y_i, Y_j)| ≤ ρ^{|i - j|} √(Var(Y_i) Var(Y_j))`
(`eq:grad_mixing_assumption`, `ρ ∈ [0, 1)`), AM-GM (`√(ab) ≤ (a + b)/2`) and `sum_erase_geom_le`
bound the total variance of `∑_t Y_t` by `((1 + ρ) / (1 - ρ)) ∑_t Var(Y_t)`. When `ρ = 0`
(uncorrelated steps), the factor reduces to `1`. -/
lemma totalVariance_finsetSum_of_corr_decay {T : ℕ} (Y : Fin T → Ω → E)
    (ρ : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hY : ∀ t, MemLp (Y t) 2 μ)
    (hcorr : ∀ i j : Fin T, i ≠ j →
      |totalCovariance μ (Y i) (Y j)| ≤
        ρ ^ Int.natAbs ((i.val : ℤ) - j.val) *
          Real.sqrt (totalVariance μ (Y i) * totalVariance μ (Y j))) :
    totalVariance μ (scoreSum Y) ≤
      ((1 + ρ) / (1 - ρ)) * ∑ t : Fin T, totalVariance μ (Y t) := by
  have hvar_nonneg : ∀ t : Fin T, 0 ≤ totalVariance μ (Y t) := fun t =>
    integral_nonneg fun _ => sq_nonneg _
  have hcov_le : ∀ i : Fin T, ∀ j ∈ (Finset.univ : Finset (Fin T)).erase i,
      totalCovariance μ (Y i) (Y j) ≤
        (1 / 2 : ℝ) * (ρ ^ Int.natAbs ((i.val : ℤ) - j.val) * totalVariance μ (Y i) +
          ρ ^ Int.natAbs ((i.val : ℤ) - j.val) * totalVariance μ (Y j)) := by
    intro i j hj
    have hne : i ≠ j := (Finset.ne_of_mem_erase hj).symm
    have hsqrt : Real.sqrt (totalVariance μ (Y i) * totalVariance μ (Y j)) ≤
        (totalVariance μ (Y i) + totalVariance μ (Y j)) / 2 := by
      have hsq : 0 ≤ (Real.sqrt (totalVariance μ (Y i)) - Real.sqrt (totalVariance μ (Y j))) ^ 2 :=
        sq_nonneg _
      rw [Real.sqrt_mul (hvar_nonneg i)]
      nlinarith [Real.sq_sqrt (hvar_nonneg i), Real.sq_sqrt (hvar_nonneg j)]
    have h1 := (le_abs_self _).trans (hcorr i j hne)
    have h2 : ρ ^ Int.natAbs ((i.val : ℤ) - j.val) *
        Real.sqrt (totalVariance μ (Y i) * totalVariance μ (Y j)) ≤
        ρ ^ Int.natAbs ((i.val : ℤ) - j.val) *
          ((totalVariance μ (Y i) + totalVariance μ (Y j)) / 2) :=
      mul_le_mul_of_nonneg_left hsqrt (pow_nonneg hρ0 _)
    linarith
  have hswap : (∑ i : Fin T, ∑ j ∈ (Finset.univ : Finset (Fin T)).erase i,
        ρ ^ Int.natAbs ((i.val : ℤ) - j.val) * totalVariance μ (Y j)) =
      ∑ j : Fin T, ∑ i ∈ (Finset.univ : Finset (Fin T)).erase j,
        ρ ^ Int.natAbs ((j.val : ℤ) - i.val) * totalVariance μ (Y j) := by
    have herase : ∀ (i : Fin T) (g : Fin T → ℝ),
        (∑ j ∈ (Finset.univ : Finset (Fin T)).erase i, g j) =
          ∑ j : Fin T, if j = i then 0 else g j := fun i g => by
      rw [← Finset.sum_erase_add _ _ (Finset.mem_univ i)]
      simp only [ite_true, add_zero]
      exact Finset.sum_congr rfl fun j hj => by simp [Finset.ne_of_mem_erase hj]
    simp_rw [herase]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
    by_cases hij : i = j
    · simp [hij]
    · simp only [hij, Ne.symm hij, ite_false]
      congr 2
      omega
  have hoff : ∑ i : Fin T, ∑ j ∈ (Finset.univ : Finset (Fin T)).erase i,
        totalCovariance μ (Y i) (Y j) ≤
      (2 * ρ / (1 - ρ)) * ∑ t : Fin T, totalVariance μ (Y t) := by
    have hsum1 : ∑ i : Fin T, ∑ j ∈ (Finset.univ : Finset (Fin T)).erase i,
          totalCovariance μ (Y i) (Y j) ≤
        (1 / 2 : ℝ) * ((∑ i : Fin T, ∑ j ∈ (Finset.univ : Finset (Fin T)).erase i,
            ρ ^ Int.natAbs ((i.val : ℤ) - j.val) * totalVariance μ (Y i)) +
          (∑ i : Fin T, ∑ j ∈ (Finset.univ : Finset (Fin T)).erase i,
            ρ ^ Int.natAbs ((i.val : ℤ) - j.val) * totalVariance μ (Y j))) := by
      rw [← Finset.sum_add_distrib, Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      rw [← Finset.sum_add_distrib, Finset.mul_sum]
      exact Finset.sum_le_sum (hcov_le i)
    have hboth : (∑ i : Fin T, ∑ j ∈ (Finset.univ : Finset (Fin T)).erase i,
          ρ ^ Int.natAbs ((i.val : ℤ) - j.val) * totalVariance μ (Y i)) ≤
        (2 * ρ / (1 - ρ)) * ∑ t : Fin T, totalVariance μ (Y t) := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      rw [← Finset.sum_mul]
      exact mul_le_mul_of_nonneg_right (sum_erase_geom_le hρ0 hρ1 Finset.univ i) (hvar_nonneg i)
    rw [hswap] at hsum1
    linarith
  have h1ρ : 1 - ρ ≠ 0 := ne_of_gt (sub_pos.mpr hρ1)
  calc
    totalVariance μ (scoreSum Y)
        = ∑ t : Fin T, totalVariance μ (Y t) +
          ∑ i : Fin T, ∑ j ∈ (Finset.univ : Finset (Fin T)).erase i,
            totalCovariance μ (Y i) (Y j) :=
          totalVariance_finsetSum Finset.univ Y (fun t _ => hY t)
    _ ≤ ∑ t : Fin T, totalVariance μ (Y t) +
          (2 * ρ / (1 - ρ)) * ∑ t : Fin T, totalVariance μ (Y t) := by linarith
    _ = ((1 + ρ) / (1 - ρ)) * ∑ t : Fin T, totalVariance μ (Y t) := by
          field_simp [h1ρ]
          ring

/-- Core theorem corresponding to Equations `eq:baseline_variance_bound` and
`eq:baseline_second_moment` in the blog post under geometric correlation decay
`|Cov(Y_i, Y_j)| ≤ ρ^{|i - j|} √(Var(Y_i) Var(Y_j))` (`eq:grad_mixing_assumption`, `ρ ∈ [0, 1)`).
The `calc` block mirrors `eq:baseline_second_moment` step-for-step, including the exact triangular
sum `T (T + 1) / 2 ≤ T²`. Works on any probability space `(Ω, μ)` and real Hilbert space `E`. -/
theorem baseline_variance_bound {T : ℕ} (X : Fin T → Ω → E) (G b : Fin T → Ω → ℝ)
    (Kr C ρ : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hY : ∀ t, MemLp (baselineStep X G b t) 2 μ)
    (hcorr : ∀ i j : Fin T, i ≠ j →
      |totalCovariance μ (baselineStep X G b i) (baselineStep X G b j)| ≤
        ρ ^ Int.natAbs ((i.val : ℤ) - j.val) *
          Real.sqrt (totalVariance μ (baselineStep X G b i) *
            totalVariance μ (baselineStep X G b j)))
    (hstep : ∀ t : Fin T, 𝔼[τ ∂μ, ‖baselineStep X G b t τ‖ ^ 2] ≤ ((T - t.val : ℕ) : ℝ) * Kr * C) :
    totalVariance μ (baselineEstimator X G b) ≤
      ((1 + ρ) / (1 - ρ)) * (T : ℝ) ^ 2 * Kr * C := by
  have htri_bound :
      ((T : ℝ) * ((T : ℝ) + 1) / 2) * (Kr * C) ≤ (T : ℝ) ^ 2 * (Kr * C) := by
    rcases Nat.eq_zero_or_pos T with rfl | hT
    · simp
    · have ht0 := hstep ⟨0, hT⟩
      have h0_nonneg : 0 ≤ 𝔼[τ ∂μ, ‖baselineStep X G b ⟨0, hT⟩ τ‖ ^ 2] :=
        integral_nonneg fun _ => sq_nonneg _
      have hTKrC : 0 ≤ (T : ℝ) * (Kr * C) := by
        simpa [mul_assoc] using h0_nonneg.trans ht0
      have hKrC : 0 ≤ Kr * C := nonneg_of_mul_nonneg_right hTKrC (Nat.cast_pos.mpr hT)
      exact mul_le_mul_of_nonneg_right (half_mul_succ_le_sq T) hKrC
  have hmix_nonneg : 0 ≤ (1 + ρ) / (1 - ρ) :=
    div_nonneg (by linarith) (sub_pos.mpr hρ1).le
  -- Step 3️⃣ chain of inequalities (`eq:baseline_second_moment` in Part 2):
  calc
    -- Line 1: expand `Var(∑_t Y_t)` and bound off-diagonal covariances via geometric correlation decay
    totalVariance μ (baselineEstimator X G b)
        ≤ ((1 + ρ) / (1 - ρ)) * ∑ t : Fin T, totalVariance μ (baselineStep X G b t) :=
          totalVariance_finsetSum_of_corr_decay (baselineStep X G b) ρ hρ0 hρ1 hY hcorr
    -- Line 2: bound each step's variance by its second moment `Var(Y_t) ≤ 𝔼[‖Y_t‖²]`
    _ ≤ ((1 + ρ) / (1 - ρ)) * ∑ t : Fin T, 𝔼[τ ∂μ, ‖baselineStep X G b t τ‖ ^ 2] :=
          mul_le_mul_of_nonneg_left
            (Finset.sum_le_sum fun t _ => totalVariance_le_secondMoment (hY t)) hmix_nonneg
    -- Line 3 (`eq:per_step_moment_bound`): bound each per-step second moment `𝔼[‖Y_t‖²] ≤ (T - t) K_r C`
    _ ≤ ((1 + ρ) / (1 - ρ)) * ∑ t : Fin T, (((T - t.val : ℕ) : ℝ) * Kr * C) :=
          mul_le_mul_of_nonneg_left
            (Finset.sum_le_sum fun t _ => hstep t) hmix_nonneg
    -- Line 4: evaluate the exact triangular sum `∑_{t=0}^{T-1} (T - t) = T (T + 1) / 2`
    _ = ((1 + ρ) / (1 - ρ)) * (((T : ℝ) * ((T : ℝ) + 1) / 2) * (Kr * C)) := by
          congr 1
          simp_rw [mul_assoc, ← Finset.sum_mul, sum_horizon_remaining_eq]
    -- Line 5: bound `T (T + 1) / 2 ≤ T²`
    _ ≤ ((1 + ρ) / (1 - ρ)) * ((T : ℝ) ^ 2 * (Kr * C)) :=
          mul_le_mul_of_nonneg_left htri_bound hmix_nonneg
    -- Rearrange factors: `((1 + ρ) / (1 - ρ)) T² (K_r C) = ((1 + ρ) / (1 - ρ)) T² K_r C`
    _ = ((1 + ρ) / (1 - ρ)) * (T : ℝ) ^ 2 * Kr * C := by ring

/-- General theorem combining Step 2️⃣ (`baselineStep_secondMoment_bound`) and Step 3️⃣
(`baseline_variance_bound`) for any baseline `b : Fin T → Ω → ℝ` (including state-dependent
baselines) on any probability space `(Ω, μ)` and real Hilbert space `E`: when per-step score norms
satisfy `‖X_t‖² ≤ C` almost surely (`eq:bounded_scores`), centered return MSE satisfies
`𝔼[(G_t - b_t)²] ≤ (T - t) K_r`, and per-step gradient contributions satisfy geometric correlation
decay (`eq:grad_mixing_assumption`), the total variance satisfies
`Var(ĝ_b) ≤ ((1 + ρ) / (1 - ρ)) T² K_r C`. -/
theorem baseline_variance_bound_of_return_variance
    {T : ℕ} (X : Fin T → Ω → E) (G b : Fin T → Ω → ℝ)
    (Kr ρ C : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hXmeas : ∀ t, AEStronglyMeasurable (X t) μ)
    (hGb : ∀ t, MemLp (fun τ => G t τ - b t τ) 2 μ)
    (hcorr : ∀ i j : Fin T, i ≠ j →
      |totalCovariance μ (baselineStep X G b i) (baselineStep X G b j)| ≤
        ρ ^ Int.natAbs ((i.val : ℤ) - j.val) *
          Real.sqrt (totalVariance μ (baselineStep X G b i) *
            totalVariance μ (baselineStep X G b j)))
    (hXbound : ∀ t, ∀ᵐ τ ∂μ, ‖X t τ‖ ^ 2 ≤ C)
    (hGvar : ∀ t : Fin T,
      𝔼[τ ∂μ, (G t τ - b t τ) ^ 2] ≤ ((T - t.val : ℕ) : ℝ) * Kr) :
    totalVariance μ (baselineEstimator X G b)
      ≤ ((1 + ρ) / (1 - ρ)) * (T : ℝ) ^ 2 * Kr * C := by
  have hC_of : ∀ t : Fin T, 0 ≤ C := fun t => by
    obtain ⟨τ₀, hτ₀⟩ := (hXbound t).exists
    exact (sq_nonneg _).trans hτ₀
  have hY : ∀ t, MemLp (baselineStep X G b t) 2 μ := fun t =>
    memLp_baselineStep X G b C t (hXmeas t) (hGb t) (hXbound t)
  apply baseline_variance_bound X G b Kr C ρ hρ0 hρ1 hY hcorr
  intro t
  exact baselineStep_secondMoment_bound X G b Kr C (hC_of t) t
    (hY t) (hGb t) (hXbound t) (hGvar t)

/-- End-to-end theorem matching the main lemma in Part 2 for the **state-dependent** value
baseline `b(s_t) = 𝔼[G_t | s_t]` (`stateValueBaseline`) on any probability space `(Ω, μ)`, any real
Hilbert space `E`, and any finite state space `S`. Wires Step 1️⃣
(`stateValueBaseline_mse_bound_of_cond_mixing`), Step 2️⃣ (`baselineStep_secondMoment_bound`), and
Step 3️⃣ (`baseline_variance_bound`) directly from:
- almost-surely bounded per-step rewards `|r_k| ≤ r_max` (`eq:bounded_rewards`),
- almost-surely bounded per-step score norms `‖X_t‖² ≤ C` (`eq:bounded_scores`),
- conditional reward covariance decay `|Cov(r_i, r_j | s_t)| ≤ M ρ^{|i - j|}` almost surely in `s_t`
  for `t ≤ i, j`, `i ≠ j` (`eq:mixing_assumption`),
- geometric correlation decay on `Y_t` (`eq:grad_mixing_assumption`). -/
theorem baseline_variance_bound_of_cond_mixing
    {T : ℕ} {S : Type*} [Fintype S] [DecidableEq S]
    (state : Fin T → Ω → S) (hstate : ∀ t x, MeasurableSet {τ | state t τ = x})
    (X : Fin T → Ω → E) (r : Fin T → Ω → ℝ)
    (rmax M ρ C : ℝ) (hM : 0 ≤ M) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hXmeas : ∀ t, AEStronglyMeasurable (X t) μ)
    (hrMeas : ∀ k, AEStronglyMeasurable (r k) μ)
    (hr : ∀ k, ∀ᵐ τ ∂μ, |r k τ| ≤ rmax)
    (hmix : ∀ t : Fin T, ∀ x : S, μ {τ | state t τ = x} ≠ 0 →
      ∀ i j : Fin T, t ≤ i → t ≤ j → i ≠ j →
        |totalCovariance (condMeasure μ (state t) x) (r i) (r j)| ≤
          M * ρ ^ Int.natAbs ((i.val : ℤ) - j.val))
    (hcorr : ∀ i j : Fin T, i ≠ j →
      |totalCovariance μ
          (baselineStep X (rewardToGo r) (stateValueBaseline μ state (rewardToGo r)) i)
          (baselineStep X (rewardToGo r) (stateValueBaseline μ state (rewardToGo r)) j)| ≤
        ρ ^ Int.natAbs ((i.val : ℤ) - j.val) *
          Real.sqrt (totalVariance μ
              (baselineStep X (rewardToGo r) (stateValueBaseline μ state (rewardToGo r)) i) *
            totalVariance μ
              (baselineStep X (rewardToGo r) (stateValueBaseline μ state (rewardToGo r)) j)))
    (hXbound : ∀ t, ∀ᵐ τ ∂μ, ‖X t τ‖ ^ 2 ≤ C) :
    totalVariance μ (baselineEstimator X (rewardToGo r) (stateValueBaseline μ state (rewardToGo r)))
      ≤ ((1 + ρ) / (1 - ρ)) * (T : ℝ) ^ 2 * rewardVarianceConst rmax M ρ * C := by
  have hrLp : ∀ k, MemLp (r k) 2 μ := fun k =>
    MemLp.of_bound (hrMeas k) rmax (by simpa [Real.norm_eq_abs] using hr k)
  have hGLp : ∀ t, MemLp (rewardToGo r t) 2 μ := fun t =>
    memLp_finsetSum (Finset.Ici t) fun k _ => hrLp k
  have hbLp : ∀ t, MemLp (stateValueBaseline μ state (rewardToGo r) t) 2 μ := fun t =>
    memLp_comp_finiteState (state t) (hstate t)
      (fun x => 𝔼[condMeasure μ (state t) x; rewardToGo r t])
  apply baseline_variance_bound_of_return_variance X (rewardToGo r)
    (stateValueBaseline μ state (rewardToGo r)) (rewardVarianceConst rmax M ρ) ρ C
    hρ0 hρ1 hXmeas (fun t => (hGLp t).sub (hbLp t)) hcorr hXbound
  intro t
  exact stateValueBaseline_mse_bound_of_cond_mixing state hstate r rmax M ρ
    hM hρ0 hρ1 hrMeas hr t (hmix t)

/-- Unconditional companion theorem for the **state-independent** expected-return baseline
`b_t = 𝔼[G_t]` under unconditional reward covariance decay `|Cov(r_i, r_j)| ≤ M ρ^{|i - j|}` on
any probability space `(Ω, μ)` and real Hilbert space `E` (requiring no state space `S`). -/
theorem baseline_variance_bound_of_mixing
    {T : ℕ} (X : Fin T → Ω → E) (r : Fin T → Ω → ℝ)
    (rmax M ρ C : ℝ) (hM : 0 ≤ M) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hXmeas : ∀ t, AEStronglyMeasurable (X t) μ)
    (hrMeas : ∀ k, AEStronglyMeasurable (r k) μ)
    (hr : ∀ k, ∀ᵐ τ ∂μ, |r k τ| ≤ rmax)
    (hmix : ∀ i j : Fin T, i ≠ j →
      |totalCovariance μ (r i) (r j)| ≤ M * ρ ^ Int.natAbs ((i.val : ℤ) - j.val))
    (hcorr : ∀ i j : Fin T, i ≠ j →
      |totalCovariance μ (baselineStep X (rewardToGo r) (fun t _ => 𝔼[μ; rewardToGo r t]) i)
          (baselineStep X (rewardToGo r) (fun t _ => 𝔼[μ; rewardToGo r t]) j)| ≤
        ρ ^ Int.natAbs ((i.val : ℤ) - j.val) *
          Real.sqrt (totalVariance μ (baselineStep X (rewardToGo r) (fun t _ => 𝔼[μ; rewardToGo r t]) i) *
            totalVariance μ (baselineStep X (rewardToGo r) (fun t _ => 𝔼[μ; rewardToGo r t]) j)))
    (hXbound : ∀ t, ∀ᵐ τ ∂μ, ‖X t τ‖ ^ 2 ≤ C) :
    totalVariance μ (baselineEstimator X (rewardToGo r) (fun t _ => 𝔼[μ; rewardToGo r t]))
      ≤ ((1 + ρ) / (1 - ρ)) * (T : ℝ) ^ 2 * rewardVarianceConst rmax M ρ * C := by
  have hrLp : ∀ k, MemLp (r k) 2 μ := fun k =>
    MemLp.of_bound (hrMeas k) rmax (by simpa [Real.norm_eq_abs] using hr k)
  have hGLp : ∀ t, MemLp (rewardToGo r t) 2 μ := fun t =>
    memLp_finsetSum (Finset.Ici t) fun k _ => hrLp k
  apply baseline_variance_bound_of_return_variance X (rewardToGo r)
    (fun t _ => 𝔼[μ; rewardToGo r t]) (rewardVarianceConst rmax M ρ) ρ C hρ0 hρ1 hXmeas
    (fun t => (hGLp t).sub (memLp_const _)) hcorr hXbound
  intro t
  have hvar := rewardToGo_variance_bound_of_mixing r rmax M ρ hM hρ0 hρ1 hrMeas hr t
    (fun i j _ _ hij => hmix i j hij)
  simpa [totalVariance, Real.norm_eq_abs, sq_abs] using hvar

end PolicyGradient

#print axioms PolicyGradient.PolicyRollout.baselineEstimator_unbiased
#print axioms PolicyGradient.baseline_variance_bound_of_return_variance
#print axioms PolicyGradient.baseline_variance_bound_of_cond_mixing
#print axioms PolicyGradient.baseline_variance_bound_of_mixing
