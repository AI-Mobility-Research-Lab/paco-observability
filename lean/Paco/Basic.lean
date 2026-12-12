import Mathlib

/-!
# PACO information-attribution framework (formal kernel)

Formalization of the attribution framework of §III of the PACO manuscript
(IEEE Transactions on Intelligent Transportation Systems).

The paper's evidence is empirical (beam-level ray casting, V2X-Real
validation, bootstrap intervals) and is *not* formalized here. What *is*
formalized is the exact mathematical kernel the paper's numbers rest on:
a finite set of road users with nonnegative weights, nested visible sets
`B ⊆ U ⊆ C ⊆ S` (baseline onboard, changed onboard, full reference),
the observability fraction `O(X) = (∑ i ∈ X, w i) / W`, and the
identities the paper uses throughout:

* conservation `O_B + ΔO_onboard + ΔO_infra = O_C`,
* monotonicity of the two increments,
* the four-way partition of the reference scene,
* the gain–loss formula for non-nested sensing changes.

Notation mapping to the paper: `B = B_k` (baseline onboard observations),
`U = U_k` (changed onboard observations), `C = C_k = U_k ∪ I_k`
(full reference), `S = univ` (all road users in the scene),
`obs w X = O(X)`, `O_C = 1` when `C = univ`.
-/

open Finset BigOperators

namespace Paco

variable {α : Type*} [Fintype α]

/-- Observability of a set `X` of targets: the fraction of the total
weight `W = ∑ i, w i` carried by the targets in `X`. -/
noncomputable def obs (w : α → ℝ) (X : Finset α) : ℝ :=
  (∑ i ∈ X, w i) / (∑ i, w i)

/-- Full-reference observability: every target is visible, so `O = 1`. -/
theorem obs_univ (w : α → ℝ) (hW : 0 < ∑ i, w i) :
    obs w Finset.univ = 1 := by
  simp only [obs, div_eq_one_iff_eq hW.ne']

/-- **Conservation.** Baseline observability plus the onboard gain plus the
infrastructure-complementary fraction equals full-reference observability:
`O_B + ΔO_onboard + ΔO_infra = O_C`. -/
theorem conservation (w : α → ℝ) (B U C : Finset α) :
    obs w B + (obs w U - obs w B) + (obs w C - obs w U) = obs w C := by
  simp only [obs]
  ring

/-- **Monotonicity (onboard).** The onboard sensing change never loses
observability when the visible set only grows (`B ⊆ U`). -/
theorem monotone_onboard (w : α → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hW : 0 < ∑ i, w i) (B U : Finset α) (h : B ⊆ U) :
    0 ≤ obs w U - obs w B := by
  have hsum : (∑ i ∈ B, w i) ≤ ∑ i ∈ U, w i :=
    Finset.sum_le_sum_of_subset_of_nonneg h (fun i _ _ => hw i)
  simp only [obs, div_sub_div_same]
  exact div_nonneg (sub_nonneg.mpr hsum) hW.le

/-- **Monotonicity (infrastructure).** Roadside sensing never loses
observability when the visible set only grows (`U ⊆ C`). -/
theorem monotone_infra (w : α → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hW : 0 < ∑ i, w i) (U C : Finset α) (h : U ⊆ C) :
    0 ≤ obs w C - obs w U := by
  have hsum : (∑ i ∈ U, w i) ≤ ∑ i ∈ C, w i :=
    Finset.sum_le_sum_of_subset_of_nonneg h (fun i _ _ => hw i)
  simp only [obs, div_sub_div_same]
  exact div_nonneg (sub_nonneg.mpr hsum) hW.le

/-- **Four-way partition (disjointness).** The attribution partition
`B`, `U \ B`, `C \ U`, `S \ C` consists of pairwise disjoint pieces. -/
theorem partition_disjoint [DecidableEq α] (B U C : Finset α) (hBU : B ⊆ U) (hUC : U ⊆ C) :
    Disjoint B (U \ B) ∧ Disjoint B (C \ U) ∧ Disjoint B (Finset.univ \ C) ∧
      Disjoint (U \ B) (C \ U) ∧ Disjoint (U \ B) (Finset.univ \ C) ∧
      Disjoint (C \ U) (Finset.univ \ C) := by
  have hBC : B ⊆ C := hBU.trans hUC
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [Finset.disjoint_left]; intro a ha hb
    exact (Finset.mem_sdiff.mp hb).2 ha
  · rw [Finset.disjoint_left]; intro a ha hb
    exact (Finset.mem_sdiff.mp hb).2 (hBU ha)
  · rw [Finset.disjoint_left]; intro a ha hb
    exact (Finset.mem_sdiff.mp hb).2 (hBC ha)
  · rw [Finset.disjoint_left]; intro a ha hb
    exact (Finset.mem_sdiff.mp hb).2 (Finset.mem_sdiff.mp ha).1
  · rw [Finset.disjoint_left]; intro a ha hb
    exact (Finset.mem_sdiff.mp hb).2 (hUC (Finset.mem_sdiff.mp ha).1)
  · rw [Finset.disjoint_left]; intro a ha hb
    exact (Finset.mem_sdiff.mp hb).2 (Finset.mem_sdiff.mp ha).1

/-- **Four-way partition (weights).** The weights of the four attribution
pieces sum to the total weight `W`. -/
theorem partition_weight [DecidableEq α] (w : α → ℝ) (B U C : Finset α) (hBU : B ⊆ U)
    (hUC : U ⊆ C) :
    (∑ i ∈ B, w i) + (∑ i ∈ U \ B, w i) + (∑ i ∈ C \ U, w i) +
      (∑ i ∈ Finset.univ \ C, w i) = ∑ i, w i := by
  have h1 := Finset.sum_sdiff (f := w) hBU
  have h2 := Finset.sum_sdiff (f := w) hUC
  have h3 := Finset.sum_sdiff (f := w) (Finset.subset_univ C)
  linarith

/-- **Four-way partition (fractions).** The observability fractions of the
four attribution pieces sum to one. -/
theorem partition_obs [DecidableEq α] (w : α → ℝ) (hW : 0 < ∑ i, w i) (B U C : Finset α)
    (hBU : B ⊆ U) (hUC : U ⊆ C) :
    obs w B + obs w (U \ B) + obs w (C \ U) + obs w (Finset.univ \ C) = 1 := by
  have hw := partition_weight w B U C hBU hUC
  simp only [obs, ← add_div, div_eq_one_iff_eq hW.ne']
  linarith

/-- **Gain–loss formula.** For a non-nested sensing change from `X` to `Y`,
the change in observability is the gained weight minus the lost weight,
divided by the total weight: `O(Y) - O(X) = (G - L) / W`, where
`G = ∑ i ∈ Y \ X, w i` and `L = ∑ i ∈ X \ Y, w i`. -/
theorem gain_loss [DecidableEq α] (w : α → ℝ) (X Y : Finset α) :
    obs w Y - obs w X =
      ((∑ i ∈ Y \ X, w i) - (∑ i ∈ X \ Y, w i)) / (∑ i, w i) := by
  have hYX : (∑ i ∈ Y \ X, w i) + (∑ i ∈ X, w i) = ∑ i ∈ X ∪ Y, w i := by
    have h := Finset.sum_sdiff (f := w) (Finset.subset_union_left : X ⊆ X ∪ Y)
    rwa [Finset.union_sdiff_left] at h
  have hXY : (∑ i ∈ X \ Y, w i) + (∑ i ∈ Y, w i) = ∑ i ∈ X ∪ Y, w i := by
    have h := Finset.sum_sdiff (f := w) (Finset.subset_union_right : Y ⊆ X ∪ Y)
    rwa [Finset.union_sdiff_right] at h
  simp only [obs, div_sub_div_same]
  congr 1
  linarith

end Paco
