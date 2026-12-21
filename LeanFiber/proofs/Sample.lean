import proofs.Forward
/-!
# FiberBrain plasticity, argmax and Boltzmann sampling

Online Hebbian update of the winning basin, argmax over outputs and head
slices, integer Boltzmann head probabilities and the SplitMix sampling draw,
formalizing Sections 5 (step 6) and 6 of `Latex/FB.md`.
-/
namespace Fiber

/-! ## Argmax -/

/-- Argmax over `n` entries of `v`, ties keeping the earlier index. -/
def argmaxAux (v : Nat → Int) : Nat → Nat
  | 0 => 0
  | i + 1 =>
    let b := argmaxAux v i
    if v i > v b then i else b

theorem argmaxAux_lt (v : Nat → Int) (n : Nat) (h : 0 < n) : argmaxAux v n < n := by
  induction n with
  | zero => omega
  | succ n ih =>
    cases n with
    | zero => simp [argmaxAux]
    | succ k =>
      have hb : argmaxAux v (k + 1) < k + 1 := ih (by omega)
      have hstep : argmaxAux v (k + 2) =
          if v (k + 1) > v (argmaxAux v (k + 1)) then k + 1 else argmaxAux v (k + 1) := rfl
      rw [hstep]
      split <;> omega

/-- Argmax within the slice `[start, start+len)`. -/
def argmaxHead (v : Nat → Int) (start len : Nat) : Nat :=
  start + argmaxAux (fun i => v (start + i)) len

theorem argmaxHead_lt (v : Nat → Int) (start len : Nat) (h : 0 < len) :
    argmaxHead v start len < start + len := by
  unfold argmaxHead
  have := argmaxAux_lt (fun i => v (start + i)) len h
  omega

/-- Argmax over the output array. -/
def argmax (v : Nat → Int) (outputCount : Nat) : Nat := argmaxAux v outputCount

theorem argmax_lt (v : Nat → Int) (outputCount : Nat) (h : 0 < outputCount) :
    argmax v outputCount < outputCount :=
  argmaxAux_lt v outputCount h

/-! ## Hebbian plasticity -/

/-- Weight delta for the winning output basin. -/
def hebbDelta (reward srcAmp : Int) : Int :=
  let d := reward * srcAmp / 32
  if d = 0 then (if 0 < reward * srcAmp then 1 else -1) else d

theorem hebbDelta_bounds {reward srcAmp : Int} {R : Nat}
    (hr : -(R : Int) ≤ reward ∧ reward ≤ (R : Int))
    (ha : -128 ≤ srcAmp ∧ srcAmp ≤ 127) :
    -((R : Int) * 4 + 1) ≤ hebbDelta reward srcAmp ∧
      hebbDelta reward srcAmp ≤ (R : Int) * 4 + 1 := by
  have hn : (reward * srcAmp).natAbs ≤ R * 128 := by
    have h1 : reward.natAbs ≤ R := natAbs_le_of_bounds (by omega) (by omega)
    have h2 : srcAmp.natAbs ≤ 128 := natAbs_le_of_bounds (by omega) (by omega)
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul h1 h2
  have hprod : -((R * 128 : Nat) : Int) ≤ reward * srcAmp ∧
      reward * srcAmp ≤ ((R * 128 : Nat) : Int) := by
    have hcast : ((reward * srcAmp).natAbs : Int) ≤ ((R * 128 : Nat) : Int) := by omega
    constructor
    · have := Int.le_natAbs (a := -(reward * srcAmp))
      rw [Int.natAbs_neg] at this
      omega
    · have := Int.le_natAbs (a := reward * srcAmp)
      omega
  unfold hebbDelta
  dsimp only
  by_cases hd : reward * srcAmp / 32 = 0
  · rw [ite_eq_left hd]
    by_cases hp : 0 < reward * srcAmp
    · rw [ite_eq_left hp]
      omega
    · rw [ite_eq_right hp]
      omega
  · rw [ite_eq_right hd]
    omega

/-- Clipped weight after a Hebbian delta. -/
def hebbWeight (w delta : Int) : Int := clampI (w + delta) (-127) 127

theorem hebbWeight_bounds (w delta : Int) : -127 ≤ hebbWeight w delta ∧ hebbWeight w delta ≤ 127 :=
  clampI_bounds (by decide)

/-- Phase basin update for hidden neurons assigned to the winning output. -/
def hebbPhase (phase reward ampX : Int) : Int :=
  clampI (phase + (reward * ampX) / 4) (-16000) 16000

theorem hebbPhase_bounds (phase reward ampX : Int) :
    -16000 ≤ hebbPhase phase reward ampX ∧ hebbPhase phase reward ampX ≤ 16000 :=
  clampI_bounds (by decide)

/-! ## Boltzmann head probabilities -/

/-- Shifted integer distance `d_i`. -/
def shiftedDist (maxZ z invTemp : Int) : Int := (maxZ - z) * invTemp / 128

theorem shiftedDist_nonneg {maxZ z invTemp : Int} (h : z ≤ maxZ) (hi : 0 ≤ invTemp) :
    0 ≤ shiftedDist maxZ z invTemp := by
  unfold shiftedDist
  have hp : 0 ≤ (maxZ - z) * invTemp := Int.mul_nonneg (by omega) hi
  exact Int.ediv_nonneg hp (by decide)

/-- Boltzmann weight of one head entry. -/
def headWeight (outAcc : Nat → Int) (start : Nat) (invTemp : Int) (maxZ : Int) (i : Nat) : Nat :=
  boltzmannExp (shiftedDist maxZ (outAcc (start + i)) invTemp)

theorem headWeight_bounds (outAcc : Nat → Int) (start : Nat) (invTemp : Int) (maxZ : Int)
    (i : Nat) : 1 ≤ headWeight outAcc start invTemp maxZ i ∧
      headWeight outAcc start invTemp maxZ i ≤ 256 :=
  boltzmannExp_bounds _

/-- Sum of the first `n` head weights. -/
def sumWeights (p : Nat → Nat) : Nat → Nat
  | 0 => 0
  | i + 1 => sumWeights p i + p i

theorem sumWeights_bounds (p : Nat → Nat) (hp : ∀ i, 1 ≤ p i ∧ p i ≤ 256) (n : Nat) :
    n ≤ sumWeights p n ∧ sumWeights p n ≤ n * 256 := by
  induction n with
  | zero => simp [sumWeights]
  | succ n ih =>
    have h := hp n
    simp only [sumWeights]
    omega

/-- Q8 probability `floor(p * 256 / sum)`. -/
def probQ8 (p sum : Nat) : Nat := (p <<< 8) / sum

theorem probQ8_le (p sum : Nat) (h : p ≤ sum) (_hs : 0 < sum) : probQ8 p sum ≤ 256 := by
  unfold probQ8
  rw [Nat.shiftLeft_eq]
  have : p * 256 ≤ sum * 256 := Nat.mul_le_mul_right 256 h
  exact Nat.div_le_of_le_mul this

/-- SplitMix draw mapped into the weight sum. -/
def sampleDraw (h sum : Nat) : Nat := (h >>> 33) % sum

theorem sampleDraw_lt (h sum : Nat) (hs : 0 < sum) : sampleDraw h sum < sum :=
  Nat.mod_lt _ hs

end Fiber
