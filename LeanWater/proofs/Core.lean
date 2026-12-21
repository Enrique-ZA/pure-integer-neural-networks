/-!
# FiberWater core integer helpers

Clamping, absolute value, fixed-point interpolation and the unit-interval
linear map used by the HUD learning graph, formalizing the arithmetic of
`Latex/Water.md`.
-/

namespace Water

/-- Clamp an integer to `[lo, hi]`. -/
def clampI (v lo hi : Int) : Int := if v < lo then lo else if hi < v then hi else v

theorem clampI_bounds {v lo hi : Int} (h : lo ≤ hi) :
    lo ≤ clampI v lo hi ∧ clampI v lo hi ≤ hi := by
  unfold clampI
  split
  · omega
  · split <;> omega

theorem clampI_id {v lo hi : Int} (hlo : lo ≤ v) (hhi : v ≤ hi) : clampI v lo hi = v := by
  unfold clampI
  rw [ite_eq_right (by omega), ite_eq_right (by omega)]

/-- Clamp a natural number to `[lo, hi]`. -/
def clampN (v lo hi : Nat) : Nat := if v < lo then lo else if hi < v then hi else v

theorem clampN_bounds {v lo hi : Nat} (h : lo ≤ hi) :
    lo ≤ clampN v lo hi ∧ clampN v lo hi ≤ hi := by
  unfold clampN
  split
  · omega
  · split <;> omega

theorem clampN_id {v lo hi : Nat} (hlo : lo ≤ v) (hhi : v ≤ hi) : clampN v lo hi = v := by
  unfold clampN
  rw [ite_eq_right (by omega), ite_eq_right (by omega)]

/-- Absolute value as a nonnegative integer. -/
def absI (x : Int) : Int := if x < 0 then -x else x

theorem absI_nonneg (x : Int) : 0 ≤ absI x := by
  unfold absI
  split <;> omega

theorem le_absI (x : Int) : x ≤ absI x := by
  unfold absI
  split <;> omega

theorem neg_le_absI (x : Int) : -x ≤ absI x := by
  unfold absI
  split <;> omega

theorem int_le_or_lt (a b : Int) : a ≤ b ∨ b < a := by
  rcases Int.lt_or_le b a with h | h
  · exact Or.inr h
  · exact Or.inl h

theorem mul_self_nonneg (x : Int) : 0 ≤ x * x := by
  rcases int_le_or_lt 0 x with h | h
  · exact Int.mul_nonneg h h
  · have hnx : 0 ≤ -x := by omega
    have hm := Int.mul_nonneg hnx hnx
    rwa [Int.neg_mul_neg] at hm

theorem mul_self_le_sq {x : Int} {A : Nat} (h1 : -((A : Int)) ≤ x) (h2 : x ≤ (A : Int)) :
    x * x ≤ (A : Int) * (A : Int) := by
  rcases int_le_or_lt 0 x with hx | hx
  · exact Int.mul_le_mul h2 h2 hx (by omega)
  · have hnx : -x ≤ (A : Int) := by omega
    have hnn : 0 ≤ -x := by omega
    have h := Int.mul_le_mul hnx hnx hnn (by omega)
    rwa [Int.neg_mul_neg] at h

/-- Percentage-weighted interpolation `a + (b - a) * w / 100`. -/
def lerpPct (a b w : Int) : Int := a + (b - a) * w / 100

theorem lerpPct_bounds {a b w : Int} (hw : 0 ≤ w ∧ w ≤ 100) (hab : a ≤ b) :
    a ≤ lerpPct a b w ∧ lerpPct a b w ≤ b := by
  have h0 : 0 ≤ (b - a) * w / 100 :=
    Int.ediv_nonneg (Int.mul_nonneg (by omega) hw.1) (by decide)
  have h1 : (b - a) * w / 100 ≤ b - a := by
    rw [Int.ediv_le_iff_le_mul (by decide : (0 : Int) < 100)]
    have hm : (b - a) * w ≤ (b - a) * 100 :=
      Int.mul_le_mul_of_nonneg_left hw.2 (by omega)
    omega
  unfold lerpPct
  omega

theorem lerpPct_bounds' {a b w : Int} (hw : 0 ≤ w ∧ w ≤ 100) (hab : b ≤ a) :
    b ≤ lerpPct a b w ∧ lerpPct a b w ≤ a := by
  have hnonpos : b - a ≤ 0 := by omega
  have hprod : (b - a) * w ≤ 0 :=
    Int.mul_nonpos_of_nonpos_of_nonneg hnonpos hw.1
  have ht0 : (b - a) * w / 100 ≤ 0 := by
    rw [Int.ediv_le_iff_le_mul (by decide : (0 : Int) < 100)]
    omega
  have ht1 : b - a ≤ (b - a) * w / 100 := by
    have hm : (b - a) * 100 ≤ (b - a) * w :=
      Int.mul_le_mul_of_nonpos_left hnonpos hw.2
    have h := Int.ediv_le_ediv (a := (b - a) * 100) (b := (b - a) * w) (c := 100)
      (by decide) hm
    have hc : (b - a) * 100 / 100 = b - a := by
      rw [Int.mul_comm]
      exact Int.mul_ediv_cancel_left _ (by decide : (100 : Int) ≠ 0)
    rwa [hc] at h
  unfold lerpPct
  omega

theorem lerpPct_zero (a b : Int) : lerpPct a b 0 = a := by
  unfold lerpPct
  simp

theorem lerpPct_hundred (a b : Int) : lerpPct a b 100 = b := by
  unfold lerpPct
  rw [show (b - a) * 100 / 100 = b - a by
    rw [Int.mul_comm]
    exact Int.mul_ediv_cancel_left (b - a) (by decide)]
  omega

/-- Linear map of `v` from the unit interval onto `[u,w]`. -/
def mapUnit (v u w : Int) : Int := u + v * (w - u)

theorem mapUnit_bounds {v u w : Int} (hv : 0 ≤ v ∧ v ≤ 1) (h : u ≤ w) :
    u ≤ mapUnit v u w ∧ mapUnit v u w ≤ w := by
  have h0 : 0 ≤ v * (w - u) := Int.mul_nonneg hv.1 (by omega)
  have h1 : v * (w - u) ≤ 1 * (w - u) :=
    Int.mul_le_mul_of_nonneg_right hv.2 (by omega)
  unfold mapUnit
  omega

theorem mapUnit_bounds' {v u w : Int} (hv : 0 ≤ v ∧ v ≤ 1) (h : w ≤ u) :
    w ≤ mapUnit v u w ∧ mapUnit v u w ≤ u := by
  have h0 : v * (w - u) ≤ 0 :=
    Int.mul_nonpos_of_nonneg_of_nonpos hv.1 (by omega)
  have h1 : -1 * (u - w) ≤ v * (w - u) := by
    have hm : 1 * (w - u) ≤ v * (w - u) :=
      Int.mul_le_mul_of_nonpos_right hv.2 (by omega)
    omega
  unfold mapUnit
  omega

theorem mapUnit_zero (u w : Int) : mapUnit 0 u w = u := by
  unfold mapUnit
  simp

theorem mapUnit_one (u w : Int) : mapUnit 1 u w = w := by
  unfold mapUnit
  omega

end Water
