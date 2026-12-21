import proofs.Sample
/-!
# FiberBrain credit assignment and backpropagation

Supervised/reinforced head credit, straight-through softmax Jacobian,
output and hidden backpropagation, regression credit, formalizing Section 7
of `Latex/FB.md`.
-/
namespace Fiber

/-! ## Head credit -/

/-- One-hot target minus softmax probability. -/
def rawErr (target i probQ8 : Nat) : Int := (if i = target then 256 else 0) - (probQ8 : Int)

theorem rawErr_bounds (target i probQ8 : Nat) (h : probQ8 ≤ 256) :
    -256 ≤ rawErr target i probQ8 ∧ rawErr target i probQ8 ≤ 256 := by
  unfold rawErr
  split <;> omega

/-- Q8 output error after reward scaling. -/
def headErr (raw rewardQ4 : Int) : Int := clampI (raw * rewardQ4 / 16) (-512) 512

theorem headErr_bounds (raw rewardQ4 : Int) : -512 ≤ headErr raw rewardQ4 ∧ headErr raw rewardQ4 ≤ 512 :=
  clampI_bounds (by decide)

/-- External Q8 output credit. -/
def extErr (e : Int) : Int := clampI e (-512) 512

theorem extErr_bounds (e : Int) : -512 ≤ extErr e ∧ extErr e ≤ 512 :=
  clampI_bounds (by decide)

/-- Weighted softmax dot used by the straight-through Jacobian. -/
def stDotAux (prob u : Nat → Int) : Nat → Int
  | 0 => 0
  | i + 1 => stDotAux prob u i + prob i * u i / 256

theorem stDotAux_bounds (prob u : Nat → Int) (len : Nat) {U : Nat}
    (hp : ∀ i, 0 ≤ prob i ∧ prob i ≤ 256) (hu : ∀ i, -(U : Int) ≤ u i ∧ u i ≤ (U : Int)) :
    -((len : Int) * (U : Int)) ≤ stDotAux prob u len ∧
      stDotAux prob u len ≤ (len : Int) * (U : Int) := by
  have hterm : ∀ i, -((U : Int)) ≤ prob i * u i / 256 ∧ prob i * u i / 256 ≤ (U : Int) := by
    intro i
    have hpi := hp i
    have hui := hu i
    have hnp : (prob i).natAbs ≤ 256 := natAbs_le_of_bounds (by omega) (by omega)
    have hnu : (u i).natAbs ≤ U := natAbs_le_of_bounds (by omega) (by omega)
    have hpr := mul_bounds_of_natAbs hnp hnu
    constructor
    · have := Int.ediv_le_ediv (a := -(((256 * U : Nat) : Int))) (b := prob i * u i)
        (c := 256) (by decide) (by omega)
      omega
    · have := Int.ediv_le_ediv (a := prob i * u i) (b := ((256 * U : Nat) : Int))
        (c := 256) (by decide) (by omega)
      omega
  induction len with
  | zero => simp [stDotAux]
  | succ len ih =>
    have ht := hterm len
    simp only [stDotAux]
    rw [Int.natCast_add, Int.natCast_one, Int.add_mul, Int.one_mul]
    omega

/-- Straight-through softmax Jacobian entry, clamped to Q8. -/
def stEntry (prob u dot len : Int) : Int := clampI ((prob * (u - dot) * len) / 256) (-256) 256

theorem stEntry_bounds (prob u dot len : Int) :
    -256 ≤ stEntry prob u dot len ∧ stEntry prob u dot len ≤ 256 :=
  clampI_bounds (by decide)

/-! ## Backpropagation -/

/-- Fiber delta in backprop, Q15 scale.
-/
def bpDelta (err srcAmp lrQ4 : Int) : Int := err * srcAmp * lrQ4 / 1024

theorem bpDelta_bounds {err srcAmp lrQ4 : Int} {L : Nat}
    (he : -512 ≤ err ∧ err ≤ 512) (ha : -128 ≤ srcAmp ∧ srcAmp ≤ 127)
    (hl : -(L : Int) ≤ lrQ4 ∧ lrQ4 ≤ (L : Int)) :
    -((L : Int) * 64) ≤ bpDelta err srcAmp lrQ4 ∧ bpDelta err srcAmp lrQ4 ≤ (L : Int) * 64 := by
  have hne : err.natAbs ≤ 512 := natAbs_le_of_bounds (by omega) (by omega)
  have hna : srcAmp.natAbs ≤ 128 := natAbs_le_of_bounds (by omega) (by omega)
  have hnl : lrQ4.natAbs ≤ L := natAbs_le_of_bounds (by omega) (by omega)
  have hp := mul_bounds_of_natAbs hne hna
  have hn2 : (err * srcAmp).natAbs ≤ 512 * 128 := by
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul hne hna
  have hp2 : (err * srcAmp * lrQ4).natAbs ≤ 512 * 128 * L := by
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul hn2 hnl
  have hcast : ((err * srcAmp * lrQ4).natAbs : Int) ≤ (((512 * 128 * L : Nat) : Int)) := by omega
  unfold bpDelta
  constructor
  · have := Int.ediv_le_ediv (a := -(((512 * 128 * L : Nat) : Int))) (b := err * srcAmp * lrQ4)
      (c := 1024) (by decide) (by
        have := Int.le_natAbs (a := -(err * srcAmp * lrQ4))
        rw [Int.natAbs_neg] at this
        omega)
    omega
  · have := Int.ediv_le_ediv (a := err * srcAmp * lrQ4) (b := ((512 * 128 * L : Nat) : Int))
      (c := 1024) (by decide) (by
        have := Int.le_natAbs (a := err * srcAmp * lrQ4)
        omega)
    omega

/-- Phase basin after an error-driven update. -/
def phaseFromErr (phase err lrQ4 : Int) : Int :=
  clampI (phase + err * lrQ4 / 32) (-16000) 16000

theorem phaseFromErr_bounds (phase err lrQ4 : Int) :
    -16000 ≤ phaseFromErr phase err lrQ4 ∧ phaseFromErr phase err lrQ4 ≤ 16000 :=
  clampI_bounds (by decide)

/-- Hidden error contributed by one output fiber. -/
def hidErrTerm (err oldW : Int) : Int := err * oldW / 32

theorem hidErrTerm_bounds {err oldW : Int} (he : -512 ≤ err ∧ err ≤ 512)
    (hw : -127 ≤ oldW ∧ oldW ≤ 127) :
    -2048 ≤ hidErrTerm err oldW ∧ hidErrTerm err oldW ≤ 2048 := by
  have hne : err.natAbs ≤ 512 := natAbs_le_of_bounds (by omega) (by omega)
  have hnw : oldW.natAbs ≤ 127 := natAbs_le_of_bounds (by omega) (by omega)
  have hp := mul_bounds_of_natAbs hne hnw
  unfold hidErrTerm
  constructor
  · have := Int.ediv_le_ediv (a := -(((512 * 127 : Nat) : Int))) (b := err * oldW)
      (c := 32) (by decide) (by omega)
    omega
  · have := Int.ediv_le_ediv (a := err * oldW) (b := ((512 * 127 : Nat) : Int))
      (c := 32) (by decide) (by omega)
    omega

/-- Exact integer tanh derivative scaled to Q7.
-/
def derivQ7 (amp : Int) : Int :=
  let rem := 128 - amp.natAbs
  max 2 (rem * rem / 64)

theorem derivQ7_bounds (amp : Int) (h : amp.natAbs ≤ 128) :
    2 ≤ derivQ7 amp ∧ derivQ7 amp ≤ 256 := by
  unfold derivQ7
  dsimp only
  have hrem : 128 - amp.natAbs ≤ 128 := by omega
  have hsq : (128 - amp.natAbs) * (128 - amp.natAbs) ≤ 128 * 128 :=
    Nat.mul_le_mul hrem hrem
  have hdiv : (128 - amp.natAbs) * (128 - amp.natAbs) / 64 ≤ 16384 / 64 :=
    Nat.div_le_div_right hsq
  have h2 : (((128 - amp.natAbs) * (128 - amp.natAbs) / 64 : Nat) : Int) ≤ 256 := by omega
  exact ⟨Int.le_max_left 2 _, Int.max_le.mpr ⟨by decide, h2⟩⟩

/-- Hidden gradient clamped to Q11.
-/
def gHOf (hidErr deriv : Int) : Int := clampI (hidErr * deriv / 128) (-1024) 1024

theorem gHOf_bounds (hidErr deriv : Int) : -1024 ≤ gHOf hidErr deriv ∧ gHOf hidErr deriv ≤ 1024 :=
  clampI_bounds (by decide)

/-- Input credit clamped to Q10. -/
def inputCredit (hidErr : Int) : Int := clampI hidErr (-1024) 1024

theorem inputCredit_bounds (hidErr : Int) :
    -1024 ≤ inputCredit hidErr ∧ inputCredit hidErr ≤ 1024 :=
  clampI_bounds (by decide)

/-! ## Regression -/

/-- Q8 regression error from a Q7 target and prediction. -/
def regErr (targetQ7 predQ7 : Int) : Int := (targetQ7 - predQ7) * 2

theorem regErr_bounds {targetQ7 predQ7 : Int} (ht : -127 ≤ targetQ7 ∧ targetQ7 ≤ 127)
    (hp : -127 ≤ predQ7 ∧ predQ7 ≤ 127) : -512 ≤ regErr targetQ7 predQ7 ∧
      regErr targetQ7 predQ7 ≤ 512 := by
  unfold regErr
  omega

/-- Clamped Q8 regression error. -/
def regErrClamped (targetQ7 predQ7 : Int) : Int := clampI (regErr targetQ7 predQ7) (-512) 512

theorem regErrClamped_bounds (targetQ7 predQ7 : Int) :
    -512 ≤ regErrClamped targetQ7 predQ7 ∧ regErrClamped targetQ7 predQ7 ≤ 512 :=
  clampI_bounds (by decide)

end Fiber
