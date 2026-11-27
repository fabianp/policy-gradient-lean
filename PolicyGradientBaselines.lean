import PolicyGradientVariance

/-!
# Policy Gradients Part 2: Baselines ($O(T^2)$ Variance Bound)

Companion to [Policy Gradients Part 2: Baselines](https://fa.bianp.net/blog/2026/policy-gradient-baselines/).

This file imports `PolicyGradientVariance` (Part 1), reusing its `𝔼[...]` notations,
`totalVariance`, `scoreSum`, `totalVariance_eq`, `totalVariance_le_secondMoment`,
`orthogonal_of_lt`, and `score_sum_secondMoment`.

The structure mirrors the definitions and derivations in Part 2 step by step:

* **Control Variates (`eq:generic_cv` – `eq:cv_variance`)**:
  - `totalCovariance μ Y Z` defines the inner-product covariance `𝔼[⟪Y - 𝔼[Y], Z - 𝔼[Z]⟫]`.
  - `controlVariate_unbiased` proves that subtracting a zero-mean control variate `Z` preserves
    the expected value: `𝔼[Y - Z] = 𝔼[Y]`.
  - `totalVariance_sub` proves the control-variate variance identity (`eq:cv_variance`):
    `Var(Y - Z) = Var(Y) + Var(Z) - 2 Cov(Y, Z)`.
* **Baselines as Control Variates & Expected Return Baselines (`eq:pg_raw_estimator` – `eq:expected_return_baseline`)**:
  - `rewardToGo r t τ = ∑ k ∈ Finset.Ici t, r k τ` is the reward-to-go `G_t`.
  - `baselineStep X G b t τ = (G_t(τ) - b_t(τ)) • X_t(τ)` is the centered per-step gradient
    contribution `Y_t`, and `baselineEstimator X G b = scoreSum (baselineStep X G b)` is `ĝ_b(τ)`
    (`eq:baseline_estimator`).
  - `baseline_cond_zero_mean` proves that scaling a zero-mean score by a state-dependent scalar
    baseline `b(s_t)` still has zero conditional mean (`eq:score_zero_mean_conditional`).
  - `mse_eq_variance_add_sq` and `expected_return_minimizes_mse` prove that choosing the baseline
    equal to the expected return `b = 𝔼[G]` minimizes the mean squared error `𝔼[(G - c)²]` over all
    constants `c` (`eq:expected_return_baseline`).
* **Quadratic $O(T^2)$ Variance Bound (`eq:bounded_rewards` – `eq:baseline_second_moment`)**:
  - **Step 1️⃣ (`eq:return_variance_bound`)**: `totalVariance_finsetSum`, `geom_sum_Ico_le`,
    `return_variance_bound_of_mixing`, and `rewardToGo_variance_bound_of_mixing` prove directly
    on `rewardToGo r t` that under bounded rewards `|r_k| ≤ rmax` and geometric covariance decay
    `|Cov(r_i, r_j)| ≤ M ρ^{|i-j|}`, `Var(G_t) ≤ (T - t) K_r`, where
    `K_r = rmax² + 2 M ρ / (1 - ρ)` (`rewardVarianceConst`).
  - **Step 2️⃣ (`eq:per_step_moment_bound`)**: `baselineStep_secondMoment_bound` combines the
    score bound `‖X_t‖² ≤ C` with the centered return variance bound `𝔼[(G_t - b_t)²] ≤ (T - t) K_r`
    to obtain `𝔼[‖Y_t‖²] ≤ (T - t) K_r C`.
  - **Step 3️⃣ (`eq:baseline_second_moment` & `eq:baseline_variance_bound`)**:
    `totalVariance_finsetSum_of_corr_decay`, `sum_range_sub_eq`, and
    `sum_horizon_remaining_le_sq` combine Steps 1️⃣–3️⃣ under geometric correlation decay
    `|Cov(Y_i, Y_j)| ≤ ρ^{|i-j|} √(Var(Y_i) Var(Y_j))` to prove:

        totalVariance μ (baselineEstimator X G b) ≤ ((1 + ρ) / (1 - ρ)) T² K_r C.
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

/-! ### Baselines as Control Variates & Expected Return (`eq:pg_raw_estimator` – `eq:expected_return_baseline`) -/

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

/-- Equation `eq:return_variance_bound`: if `m = T - t` centered rewards have per-step variance
bounded by `rmax²` (`eq:bounded_rewards`) and off-diagonal covariance bounded by `2 M ρ / (1 - ρ)`
from geometric mixing (`eq:mixing_assumption`), then the total variance of their sum is bounded by
`m K_r = (T - t) (rmax² + 2 M ρ / (1 - ρ))`. -/
lemma return_variance_bound_of_mixing (m : ℕ) (rmax M ρ : ℝ)
    (diagSum offDiagSum : ℝ)
    (hdiag : diagSum ≤ (m : ℝ) * rmax ^ 2)
    (hoff : offDiagSum ≤ (m : ℝ) * (2 * M * ρ / (1 - ρ))) :
    diagSum + offDiagSum ≤ (m : ℝ) * rewardVarianceConst rmax M ρ := by
  unfold rewardVarianceConst
  linarith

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
  have hsplit : ∑ j ∈ S.erase i, ρ ^ Int.natAbs ((i.val : ℤ) - j.val) =
      (∑ j ∈ (S.erase i).filter (fun j => i < j), ρ ^ (j.val - i.val)) +
      (∑ j ∈ (S.erase i).filter (fun j => ¬ i < j), ρ ^ (i.val - j.val)) := by
    rw [← Finset.sum_filter_add_sum_filter_not (S.erase i) (fun j => i < j)]
    congr 1
    · refine Finset.sum_congr rfl fun j hj => ?_
      have hlt : i.val < j.val := (Finset.mem_filter.mp hj).2
      congr 1
      omega
    · refine Finset.sum_congr rfl fun j hj => ?_
      have hle : j.val ≤ i.val := not_lt.mp (Finset.mem_filter.mp hj).2
      congr 1
      omega
  have hhi : (∑ j ∈ (S.erase i).filter (fun j => i < j), ρ ^ (j.val - i.val)) ≤ ρ / (1 - ρ) := by
    have hsub : (Finset.image (fun j : Fin T => j.val - i.val)
        ((S.erase i).filter (fun j => i < j))) ⊆ Finset.Ico 1 (T + 1) := by
      intro d hd
      rcases Finset.mem_image.mp hd with ⟨j, hj, rfl⟩
      have hlt : i.val < j.val := (Finset.mem_filter.mp hj).2
      have hjlt : j.val < T := j.isLt
      exact Finset.mem_Ico.mpr ⟨by omega, by omega⟩
    have hinj : Set.InjOn (fun j : Fin T => j.val - i.val)
        ↑((S.erase i).filter (fun j => i < j)) := by
      intro j₁ hj₁ j₂ hj₂ heq
      dsimp only at heq
      have h1 : i.val < j₁.val := (Finset.mem_filter.mp hj₁).2
      have h2 : i.val < j₂.val := (Finset.mem_filter.mp hj₂).2
      exact Fin.ext (by omega)
    calc
      ∑ j ∈ (S.erase i).filter (fun j => i < j), ρ ^ (j.val - i.val)
          = ∑ d ∈ Finset.image (fun j : Fin T => j.val - i.val)
              ((S.erase i).filter (fun j => i < j)), ρ ^ d := by
            rw [Finset.sum_image (fun j₁ hj₁ j₂ hj₂ h => hinj hj₁ hj₂ h)]
      _ ≤ ∑ d ∈ Finset.Ico 1 (T + 1), ρ ^ d :=
            Finset.sum_le_sum_of_subset_of_nonneg hsub fun d _ _ => pow_nonneg hρ0 d
      _ ≤ ρ / (1 - ρ) := hgeom
  have hlo : (∑ j ∈ (S.erase i).filter (fun j => ¬ i < j), ρ ^ (i.val - j.val)) ≤ ρ / (1 - ρ) := by
    have hsub : (Finset.image (fun j : Fin T => i.val - j.val)
        ((S.erase i).filter (fun j => ¬ i < j))) ⊆ Finset.Ico 1 (T + 1) := by
      intro d hd
      rcases Finset.mem_image.mp hd with ⟨j, hj, rfl⟩
      have hmem := Finset.mem_filter.mp hj
      have hne : j.val ≠ i.val := fun h => (Finset.ne_of_mem_erase hmem.1) (Fin.ext h)
      have hle : j.val ≤ i.val := not_lt.mp hmem.2
      have hilt : i.val < T := i.isLt
      exact Finset.mem_Ico.mpr ⟨by omega, by omega⟩
    have hinj : Set.InjOn (fun j : Fin T => i.val - j.val)
        ↑((S.erase i).filter (fun j => ¬ i < j)) := by
      intro j₁ hj₁ j₂ hj₂ heq
      dsimp only at heq
      have h1 : j₁.val ≤ i.val := not_lt.mp (Finset.mem_filter.mp hj₁).2
      have h2 : j₂.val ≤ i.val := not_lt.mp (Finset.mem_filter.mp hj₂).2
      exact Fin.ext (by omega)
    calc
      ∑ j ∈ (S.erase i).filter (fun j => ¬ i < j), ρ ^ (i.val - j.val)
          = ∑ d ∈ Finset.image (fun j : Fin T => i.val - j.val)
              ((S.erase i).filter (fun j => ¬ i < j)), ρ ^ d := by
            rw [Finset.sum_image (fun j₁ hj₁ j₂ hj₂ h => hinj hj₁ hj₂ h)]
      _ ≤ ∑ d ∈ Finset.Ico 1 (T + 1), ρ ^ d :=
            Finset.sum_le_sum_of_subset_of_nonneg hsub fun d _ _ => pow_nonneg hρ0 d
      _ ≤ ρ / (1 - ρ) := hgeom
  calc
    ∑ j ∈ S.erase i, ρ ^ Int.natAbs ((i.val : ℤ) - j.val)
        ≤ ρ / (1 - ρ) + ρ / (1 - ρ) := by linarith
    _ = 2 * ρ / (1 - ρ) := by ring

/-- Step 1️⃣ (`eq:return_variance_bound`) proved directly on `rewardToGo r t`:
under bounded per-step rewards `|r_k| ≤ rmax` (`eq:bounded_rewards`) and geometric covariance decay
`|Cov(r_i, r_j)| ≤ M ρ^{|i - j|}` (`eq:mixing_assumption`) with `M ≥ 0` and `ρ ∈ [0, 1)`,
the variance of `G_t = ∑_{k ≥ t} r_k` is bounded by `(T - t) K_r`. -/
lemma rewardToGo_variance_bound_of_mixing {T : ℕ} (r : Fin T → Ω → ℝ)
    (rmax M ρ : ℝ) (hM : 0 ≤ M) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hr : ∀ k : Fin T, MemLp (r k) 2 μ)
    (hbound : ∀ k τ, |r k τ| ≤ rmax)
    (hmix : ∀ i j : Fin T, i ≠ j →
      |totalCovariance μ (r i) (r j)| ≤ M * ρ ^ Int.natAbs ((i.val : ℤ) - j.val))
    (t : Fin T) :
    totalVariance μ (rewardToGo r t) ≤
      ((T - t.val : ℕ) : ℝ) * rewardVarianceConst rmax M ρ := by
  let S : Finset (Fin T) := Finset.Ici t
  have hcard : S.card = T - t.val := by
    simp [S]
  rw [show rewardToGo r t = fun τ => ∑ k ∈ S, r k τ from rfl,
    totalVariance_finsetSum S r (fun k _ => hr k)]
  apply return_variance_bound_of_mixing (T - t.val) rmax M ρ
  · -- Diagonal bound: `∑_{k ≥ t} Var(r_k) ≤ (T - t) rmax²`
    have hdiag_term : ∀ k ∈ S, totalVariance μ (r k) ≤ rmax ^ 2 := by
      intro k _
      calc
        totalVariance μ (r k) ≤ 𝔼[τ ∂μ, ‖r k τ‖ ^ 2] := totalVariance_le_secondMoment (hr k)
        _ ≤ 𝔼[τ ∂μ, rmax ^ 2] := by
          refine integral_mono_ae (hr k).norm.integrable_sq (integrable_const _)
            (Eventually.of_forall fun τ => ?_)
          simp only [Real.norm_eq_abs]
          exact pow_le_pow_left₀ (abs_nonneg _) (hbound k τ) 2
        _ = rmax ^ 2 := by simp
    calc
      ∑ k ∈ S, totalVariance μ (r k) ≤ ∑ _k ∈ S, rmax ^ 2 := Finset.sum_le_sum hdiag_term
      _ = ((T - t.val : ℕ) : ℝ) * rmax ^ 2 := by simp [hcard]
  · -- Off-diagonal bound: `∑_{i ≥ t} ∑_{j ≥ t, j ≠ i} Cov(r_i, r_j) ≤ (T - t) (2 M ρ / (1 - ρ))`
    have hoff_term : ∀ i ∈ S,
        ∑ j ∈ S.erase i, totalCovariance μ (r i) (r j) ≤ 2 * M * ρ / (1 - ρ) := by
      intro i _
      calc
        ∑ j ∈ S.erase i, totalCovariance μ (r i) (r j)
            ≤ ∑ j ∈ S.erase i, M * ρ ^ Int.natAbs ((i.val : ℤ) - j.val) :=
              Finset.sum_le_sum fun j hj =>
                (le_abs_self _).trans (hmix i j (Finset.ne_of_mem_erase hj).symm)
        _ = M * ∑ j ∈ S.erase i, ρ ^ Int.natAbs ((i.val : ℤ) - j.val) := by
              rw [Finset.mul_sum]
        _ ≤ M * (2 * ρ / (1 - ρ)) :=
              mul_le_mul_of_nonneg_left (sum_erase_geom_le hρ0 hρ1 S i) hM
        _ = 2 * M * ρ / (1 - ρ) := by ring
    calc
      ∑ i ∈ S, ∑ j ∈ S.erase i, totalCovariance μ (r i) (r j)
          ≤ ∑ _i ∈ S, (2 * M * ρ / (1 - ρ)) := Finset.sum_le_sum hoff_term
      _ = ((T - t.val : ℕ) : ℝ) * (2 * M * ρ / (1 - ρ)) := by simp [hcard]

/-! ### Step 2️⃣: Per-step second moments (`eq:per_step_moment_bound`) -/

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

/-! ### Step 3️⃣: Summing over all time steps (`eq:baseline_second_moment` & `eq:baseline_variance_bound`) -/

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

/-- Quadratic upper bound on the horizon sum in `eq:baseline_second_moment`:
`∑_{t=0}^{T-1} (T - t) ≤ T²`. -/
lemma sum_horizon_remaining_le_sq (T : ℕ) :
    (∑ t : Fin T, ((T - t.val : ℕ) : ℝ)) ≤ (T : ℝ) ^ 2 := by
  have hterm : ∀ t : Fin T, ((T - t.val : ℕ) : ℝ) ≤ (T : ℝ) := by
    intro t
    exact Nat.cast_le.mpr (Nat.sub_le T t.val)
  calc
    (∑ t : Fin T, ((T - t.val : ℕ) : ℝ))
        ≤ ∑ _t : Fin T, (T : ℝ) := Finset.sum_le_sum (fun t _ => hterm t)
    _ = (T : ℝ) ^ 2 := by simp [sq]

omit [CompleteSpace E] in
/-- Under geometric correlation decay `|Cov(Y_i, Y_j)| ≤ ρ^{|i - j|} √(Var(Y_i) Var(Y_j))`
(`ρ ∈ [0, 1)`), AM-GM (`√(ab) ≤ (a + b)/2`) and `sum_erase_geom_le` bound the total variance
of `∑_t Y_t` by `((1 + ρ) / (1 - ρ)) ∑_t Var(Y_t)`. When `ρ = 0` (uncorrelated steps),
the factor reduces to `1`. -/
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
    calc
      (∑ i : Fin T, ∑ j ∈ (Finset.univ : Finset (Fin T)).erase i,
          ρ ^ Int.natAbs ((i.val : ℤ) - j.val) * totalVariance μ (Y j))
          = ∑ i : Fin T, ∑ j : Fin T,
              if j = i then 0 else ρ ^ Int.natAbs ((i.val : ℤ) - j.val) * totalVariance μ (Y j) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            symm
            rw [← Finset.sum_erase_add _ _ (Finset.mem_univ i)]
            simp only [ite_true, add_zero]
            refine Finset.sum_congr rfl fun j hj => ?_
            simp [Finset.ne_of_mem_erase hj]
      _ = ∑ j : Fin T, ∑ i : Fin T,
              if j = i then 0 else ρ ^ Int.natAbs ((i.val : ℤ) - j.val) * totalVariance μ (Y j) :=
            Finset.sum_comm
      _ = ∑ j : Fin T, ∑ i ∈ (Finset.univ : Finset (Fin T)).erase j,
              ρ ^ Int.natAbs ((j.val : ℤ) - i.val) * totalVariance μ (Y j) := by
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [← Finset.sum_erase_add _ _ (Finset.mem_univ j)]
            simp only [ite_true, add_zero]
            refine Finset.sum_congr rfl fun i hi => ?_
            have hne : j ≠ i := (Finset.ne_of_mem_erase hi).symm
            simp only [hne, ite_false]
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
    have hdiag_bound : ∀ i : Fin T,
        (∑ j ∈ (Finset.univ : Finset (Fin T)).erase i,
          ρ ^ Int.natAbs ((i.val : ℤ) - j.val) * totalVariance μ (Y i)) ≤
        (2 * ρ / (1 - ρ)) * totalVariance μ (Y i) := by
      intro i
      rw [← Finset.sum_mul]
      exact mul_le_mul_of_nonneg_right (sum_erase_geom_le hρ0 hρ1 Finset.univ i) (hvar_nonneg i)
    have hboth : (∑ i : Fin T, ∑ j ∈ (Finset.univ : Finset (Fin T)).erase i,
          ρ ^ Int.natAbs ((i.val : ℤ) - j.val) * totalVariance μ (Y i)) ≤
        (2 * ρ / (1 - ρ)) * ∑ t : Fin T, totalVariance μ (Y t) := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun i _ => hdiag_bound i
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
`|Cov(Y_i, Y_j)| ≤ ρ^{|i - j|} √(Var(Y_i) Var(Y_j))` (`ρ ∈ [0, 1)`). Works on any
probability space `(Ω, μ)` and real Hilbert space `E`. -/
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
  -- Establish `(∑_t (T - t)) * (K_r C) ≤ T² * (K_r C)` without needing sign assumptions on `K_r, C`:
  -- when `T = 0` both sides are `0`, and when `T > 0`, `0 ≤ 𝔼[‖Y_0‖²] ≤ T K_r C` implies `0 ≤ K_r C`.
  have hsum_bound : (∑ t : Fin T, ((T - t.val : ℕ) : ℝ)) * (Kr * C) ≤ (T : ℝ) ^ 2 * (Kr * C) := by
    rcases Nat.eq_zero_or_pos T with rfl | hT
    · simp
    · have ht0 := hstep ⟨0, hT⟩
      have h0_nonneg : 0 ≤ 𝔼[τ ∂μ, ‖baselineStep X G b ⟨0, hT⟩ τ‖ ^ 2] :=
        integral_nonneg fun _ => sq_nonneg _
      have hTKrC : 0 ≤ (T : ℝ) * (Kr * C) := by
        simpa [mul_assoc] using h0_nonneg.trans ht0
      have hKrC : 0 ≤ Kr * C := nonneg_of_mul_nonneg_right hTKrC (Nat.cast_pos.mpr hT)
      exact mul_le_mul_of_nonneg_right (sum_horizon_remaining_le_sq T) hKrC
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
    -- Line 4: factor `K_r C` out of the sum over time steps `t`
    _ = ((1 + ρ) / (1 - ρ)) * ((∑ t : Fin T, ((T - t.val : ℕ) : ℝ)) * (Kr * C)) := by
          congr 1
          simp_rw [mul_assoc, ← Finset.sum_mul]
    -- Line 5: bound the triangular horizon sum `∑_{t=0}^{T-1} (T - t) = T(T+1)/2 ≤ T²`
    _ ≤ ((1 + ρ) / (1 - ρ)) * ((T : ℝ) ^ 2 * (Kr * C)) :=
          mul_le_mul_of_nonneg_left hsum_bound hmix_nonneg
    -- Rearrange factors: `((1 + ρ) / (1 - ρ)) T² (K_r C) = ((1 + ρ) / (1 - ρ)) T² K_r C`
    _ = ((1 + ρ) / (1 - ρ)) * (T : ℝ) ^ 2 * Kr * C := by ring

/-- Main theorem combining Step 2️⃣ (`baselineStep_secondMoment_bound`) and Step 3️⃣
(`baseline_variance_bound`) on any probability space `(Ω, μ)` and real Hilbert space `E`:
when per-step score norms satisfy `‖X_t‖² ≤ C` (`eq:bounded_scores`), centered return variance
satisfies `𝔼[(G_t - b_t)²] ≤ (T - t) K_r` (`eq:return_variance_bound`), and per-step gradient
contributions satisfy geometric correlation decay `|Cov(Y_i, Y_j)| ≤ ρ^{|i-j|} √(Var(Y_i) Var(Y_j))`,
the total variance satisfies `Var(ĝ_b) ≤ ((1 + ρ) / (1 - ρ)) T² K_r C`. -/
theorem baseline_variance_bound_of_return_variance
    {T : ℕ} (X : Fin T → Ω → E) (G b : Fin T → Ω → ℝ)
    (rmax M ρ C : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hY : ∀ t, MemLp (baselineStep X G b t) 2 μ)
    (hGb : ∀ t, MemLp (fun τ => G t τ - b t τ) 2 μ)
    (hcorr : ∀ i j : Fin T, i ≠ j →
      |totalCovariance μ (baselineStep X G b i) (baselineStep X G b j)| ≤
        ρ ^ Int.natAbs ((i.val : ℤ) - j.val) *
          Real.sqrt (totalVariance μ (baselineStep X G b i) *
            totalVariance μ (baselineStep X G b j)))
    (hXbound : ∀ t, ∀ᵐ τ ∂μ, ‖X t τ‖ ^ 2 ≤ C)
    (hGvar : ∀ t : Fin T,
      𝔼[τ ∂μ, (G t τ - b t τ) ^ 2] ≤ ((T - t.val : ℕ) : ℝ) * rewardVarianceConst rmax M ρ) :
    totalVariance μ (baselineEstimator X G b)
      ≤ ((1 + ρ) / (1 - ρ)) * (T : ℝ) ^ 2 * rewardVarianceConst rmax M ρ * C := by
  apply baseline_variance_bound X G b (rewardVarianceConst rmax M ρ) C ρ hρ0 hρ1 hY hcorr
  intro t
  have hC : 0 ≤ C := by
    have hnonempty : (∀ᵐ τ ∂μ, ‖X t τ‖ ^ 2 ≤ C) → ∃ τ, ‖X t τ‖ ^ 2 ≤ C :=
      fun h => h.exists
    obtain ⟨τ₀, hτ₀⟩ := hnonempty (hXbound t)
    exact (sq_nonneg _).trans hτ₀
  exact baselineStep_secondMoment_bound X G b (rewardVarianceConst rmax M ρ) C hC t
    (hY t) (hGb t) (hXbound t) (hGvar t)

/-- End-to-end theorem wiring Step 1️⃣ (`rewardToGo_variance_bound_of_mixing`), Step 2️⃣
(`baselineStep_secondMoment_bound`), and Step 3️⃣ (`baseline_variance_bound`) directly from
bounded per-step rewards `|r_k| ≤ r_max` (`eq:bounded_rewards`), geometric reward covariance decay
`|Cov(r_i, r_j)| ≤ M ρ^{|i-j|}` (`eq:mixing_assumption`), bounded per-step score norms
`‖X_t‖² ≤ C` (`eq:bounded_scores`), and geometric correlation decay on `Y_t` on any probability
space `(Ω, μ)` and real Hilbert space `E`. -/
theorem baseline_variance_bound_of_mixing
    {T : ℕ} (X : Fin T → Ω → E) (r : Fin T → Ω → ℝ)
    (rmax M ρ C : ℝ) (hM : 0 ≤ M) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hrLp : ∀ k, MemLp (r k) 2 μ)
    (hY : ∀ t, MemLp (baselineStep X (rewardToGo r) (fun t _ => 𝔼[μ; rewardToGo r t]) t) 2 μ)
    (hr : ∀ k τ, |r k τ| ≤ rmax)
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
  have hGLp : ∀ t, MemLp (rewardToGo r t) 2 μ := fun t =>
    memLp_finsetSum (Finset.Ici t) fun k _ => hrLp k
  apply baseline_variance_bound_of_return_variance X (rewardToGo r)
    (fun t _ => 𝔼[μ; rewardToGo r t]) rmax M ρ C hρ0 hρ1 hY
    (fun t => (hGLp t).sub (memLp_const _)) hcorr hXbound
  intro t
  have hvar := rewardToGo_variance_bound_of_mixing r rmax M ρ hM hρ0 hρ1 hrLp hr hmix t
  simpa [totalVariance, Real.norm_eq_abs, sq_abs] using hvar

end PolicyGradient

#print axioms PolicyGradient.baseline_variance_bound_of_return_variance
#print axioms PolicyGradient.baseline_variance_bound_of_mixing
