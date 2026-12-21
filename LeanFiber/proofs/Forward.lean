import proofs.Accum
/-!
# FiberBrain forward pass

Q7 input encoding, multi-fiber dot products, hidden fields, anchored
relaxation, half-step/confidence metrics, collective basin readout and the
output layer, formalizing Section 5 of `Latex/FB.md`.
-/
namespace Fiber

/-! ## Metrics and tanh -/

/-- Manhattan magnitude of a signed pair. -/
def magOf (fx fy : Int) : Nat := fx.natAbs + fy.natAbs

/-- Half-step indicator `[mag ≤ 12]`. -/
def halfStepOf (mag : Nat) : Nat := if mag ≤ 12 then 1 else 0

/-- Division-free confidence `[0,1023]`. -/
def confOfMag (mag : Nat) : Nat :=
  if mag ≤ 12 then mag * 42 else min 1023 (512 + (mag - 12) * 4)

theorem halfStepOf_le (mag : Nat) : halfStepOf mag ≤ 1 := by
  unfold halfStepOf
  split <;> omega

theorem confOfMag_le (mag : Nat) : confOfMag mag ≤ 1023 := by
  unfold confOfMag
  split
  · omega
  · exact Nat.min_le_left _ _

/-- Temperature-selected integer tanh. -/
def tau (x : Int) (temp : Nat) : Int :=
  if temp = 64 then intTanh64Fast x else intTanh128 x temp

theorem tau_bounds (x : Int) (temp : Nat) : -128 ≤ tau x temp ∧ tau x temp ≤ 128 := by
  unfold tau
  split
  · have h := intTanh64Fast_bounds x
    omega
  · exact intTanh128_bounds x temp

/-! ## Input encoding -/

/-- Clean Q7 X encoding. -/
def qX (x : Int) : Int := clampI (127 * x) (-127) 127

/-- Clean Q7 Y encoding. -/
def qY (x : Int) : Int := clampI ((2 * x - 1) * 127) (-127) 127

theorem qX_bounds (x : Int) : -127 ≤ qX x ∧ qX x ≤ 127 :=
  clampI_bounds (by decide)

theorem qY_bounds (x : Int) : -127 ≤ qY x ∧ qY x ≤ 127 :=
  clampI_bounds (by decide)

/-! ## Generic product bounds -/

theorem natAbs_le_of_bounds {a : Int} {A : Nat} (h1 : -(A : Int) ≤ a) (h2 : a ≤ (A : Int)) :
    a.natAbs ≤ A := by
  rcases Int.natAbs_eq a with h | h
  · have : (a.natAbs : Int) = a := by
      rw [h]
      simp
    omega
  · have : (a.natAbs : Int) = -a := by rw [h]; omega
    omega

theorem mul_bounds_of_natAbs {a b : Int} {A B : Nat} (ha : a.natAbs ≤ A) (hb : b.natAbs ≤ B) :
    -((A * B : Nat) : Int) ≤ a * b ∧ a * b ≤ ((A * B : Nat) : Int) := by
  have hnab : (a * b).natAbs = a.natAbs * b.natAbs := Int.natAbs_mul a b
  have hprod : (a * b).natAbs ≤ A * B := by
    rw [hnab]
    exact Nat.mul_le_mul ha hb
  have hcast : ((a * b).natAbs : Int) ≤ ((A * B : Nat) : Int) := by omega
  constructor
  · have := Int.le_natAbs (a := -(a * b))
    rw [Int.natAbs_neg] at this
    omega
  · have := Int.le_natAbs (a := a * b)
    omega

/-! ## Multi-fiber dot product -/

/-- Dot product over `k` fibers. -/
def dotAux (w a : Nat → Int) (src : Nat → Nat) (row : Nat) : Nat → Int
  | 0 => 0
  | k + 1 => dotAux w a src row k + w (row + k) * a (src (row + k))

/-- Full multi-fiber dot product. -/
def dotX (w a : Nat → Int) (src : Nat → Nat) (row fibers : Nat) : Int := dotAux w a src row fibers

theorem dotAux_bounds (w a : Nat → Int) (src : Nat → Nat) (row : Nat)
    (hw : ∀ i, -127 ≤ w i ∧ w i ≤ 127)
    (ha : ∀ i, -128 ≤ a i ∧ a i ≤ 127) (k : Nat) :
    -((k : Int) * 16256) ≤ dotAux w a src row k ∧
      dotAux w a src row k ≤ (k : Int) * 16256 := by
  induction k with
  | zero => simp [dotAux]
  | succ k ih =>
    have hw' := hw (row + k)
    have ha' := ha (src (row + k))
    have hna : (w (row + k)).natAbs ≤ 127 := natAbs_le_of_bounds (by omega) (by omega)
    have hnb : (a (src (row + k))).natAbs ≤ 128 := natAbs_le_of_bounds (by omega) (by omega)
    have hp := mul_bounds_of_natAbs hna hnb
    simp only [dotAux]
    omega

theorem dotX_bounds (w a : Nat → Int) (src : Nat → Nat) (row fibers : Nat)
    (hw : ∀ i, -127 ≤ w i ∧ w i ≤ 127)
    (ha : ∀ i, -128 ≤ a i ∧ a i ≤ 127) :
    -((fibers : Int) * 16256) ≤ dotX w a src row fibers ∧
      dotX w a src row fibers ≤ (fibers : Int) * 16256 :=
  dotAux_bounds w a src row hw ha fibers

/-! ## Hidden fields -/

/-- Balanced hidden threshold. -/
def hiddenBiasOf (bias fw0 : Int) : Int := bias * 8 + fw0 * 2

theorem hiddenBiasOf_bounds {bias fw0 : Int} (hb : -8 ≤ bias ∧ bias ≤ 7)
    (hf : -4 ≤ fw0 ∧ fw0 ≤ 3) : -72 ≤ hiddenBiasOf bias fw0 ∧ hiddenBiasOf bias fw0 ≤ 62 := by
  unfold hiddenBiasOf
  omega

/-- Hidden X field from dot product and threshold. -/
def fieldXOf (dot hiddenBias : Int) : Int := dot / 64 + hiddenBias

theorem fieldXOf_bounds {dot hiddenBias : Int} {D : Nat}
    (hd1 : -((D : Int)) ≤ dot) (hd2 : dot ≤ (D : Int))
    (hb1 : -72 ≤ hiddenBias) (hb2 : hiddenBias ≤ 62) :
    -((D : Int) / 64) - 73 ≤ fieldXOf dot hiddenBias ∧
      fieldXOf dot hiddenBias ≤ (D : Int) / 64 + 62 := by
  unfold fieldXOf
  constructor
  · have := Int.ediv_le_ediv (a := -((D : Int))) (b := dot) (c := 64) (by decide) hd1
    omega
  · have := Int.ediv_le_ediv (a := dot) (b := (D : Int)) (c := 64) (by decide) hd2
    omega

/-- Pairwise Y term. -/
def pairYOf (s0 s1 fw1 : Int) : Int := (((s0 * s1) / 128) * (fw1 * 2 + 1)) / 4

theorem pairYOf_bounds {s0 s1 fw1 : Int} (h0 : -128 ≤ s0 ∧ s0 ≤ 127)
    (h1 : -128 ≤ s1 ∧ s1 ≤ 127) (hf : -4 ≤ fw1 ∧ fw1 ≤ 3) :
    -224 ≤ pairYOf s0 s1 fw1 ∧ pairYOf s0 s1 fw1 ≤ 224 := by
  have hn0 : s0.natAbs ≤ 128 := natAbs_le_of_bounds (by omega) (by omega)
  have hn1 : s1.natAbs ≤ 128 := natAbs_le_of_bounds (by omega) (by omega)
  have hp := mul_bounds_of_natAbs hn0 hn1
  have hq : -16384 ≤ s0 * s1 ∧ s0 * s1 ≤ 16384 := by
    constructor <;> omega
  have hdiv : -128 ≤ (s0 * s1) / 128 ∧ (s0 * s1) / 128 ≤ 128 := by
    constructor
    · have := Int.ediv_le_ediv (a := (-16384 : Int)) (b := s0 * s1) (c := 128) (by decide) hq.1
      simpa using this
    · have := Int.ediv_le_ediv (a := s0 * s1) (b := (16384 : Int)) (c := 128) (by decide) hq.2
      simpa using this
  have hf' : -7 ≤ fw1 * 2 + 1 ∧ fw1 * 2 + 1 ≤ 7 := by omega
  have hmul : -896 ≤ (s0 * s1) / 128 * (fw1 * 2 + 1) ∧
      (s0 * s1) / 128 * (fw1 * 2 + 1) ≤ 896 := by
    have hn : ((s0 * s1) / 128).natAbs ≤ 128 := natAbs_le_of_bounds (by omega) (by omega)
    have hnf : (fw1 * 2 + 1).natAbs ≤ 7 := natAbs_le_of_bounds (by omega) (by omega)
    have hp2 := mul_bounds_of_natAbs hn hnf
    constructor <;> omega
  unfold pairYOf
  constructor
  · have := Int.ediv_le_ediv (a := (-896 : Int)) (b := (s0 * s1) / 128 * (fw1 * 2 + 1))
      (c := 4) (by decide) hmul.1
    simpa using this
  · have := Int.ediv_le_ediv (a := (s0 * s1) / 128 * (fw1 * 2 + 1)) (b := (896 : Int))
      (c := 4) (by decide) hmul.2
    simpa using this

/-- Hidden Y field. -/
def fieldYOf (pairY bias : Int) : Int := pairY + bias * 4

theorem fieldYOf_bounds {pairY bias : Int} (hp1 : -224 ≤ pairY) (hp2 : pairY ≤ 224)
    (hb : -8 ≤ bias ∧ bias ≤ 7) : -256 ≤ fieldYOf pairY bias ∧ fieldYOf pairY bias ≤ 252 := by
  unfold fieldYOf
  omega

/-- One anchored relaxation pass. -/
def relaxField (anchor dot hiddenBias : Int) : Int :=
  (anchor * 3 + dot / 64 + hiddenBias) / 4

theorem relaxField_bounds {anchor dot hiddenBias : Int} {A D : Nat}
    (ha1 : -((A : Int)) ≤ anchor) (ha2 : anchor ≤ (A : Int))
    (hd1 : -((D : Int)) ≤ dot) (hd2 : dot ≤ (D : Int))
    (hb1 : -72 ≤ hiddenBias) (hb2 : hiddenBias ≤ 62) :
    (-((A : Int) * 3) - ((D : Int) / 64) - 73 - 72) / 4 ≤ relaxField anchor dot hiddenBias ∧
      relaxField anchor dot hiddenBias ≤
        ((A : Int) * 3 + (D : Int) / 64 + 62) / 4 := by
  unfold relaxField
  constructor
  · apply Int.ediv_le_ediv (by decide)
    have := Int.ediv_le_ediv (a := -((D : Int))) (b := dot) (c := 64) (by decide) hd1
    omega
  · apply Int.ediv_le_ediv (by decide)
    have := Int.ediv_le_ediv (a := dot) (b := (D : Int)) (c := 64) (by decide) hd2
    omega

/-! ## Basin readout -/

/-- Output basin index of hidden neuron `h`. -/
def basinIndex (h inputCount outputCount : Nat) : Nat := (h - inputCount) % outputCount

theorem basinIndex_lt (h inputCount outputCount : Nat) (hO : 0 < outputCount) :
    basinIndex h inputCount outputCount < outputCount :=
  Nat.mod_lt _ hO

/-- Phase/amplitude basin contribution. -/
def basinContrib (phaseAmp ampX : Int) : Int := phaseAmp * ampX / 8192

theorem basinContrib_bounds {phaseAmp ampX : Int} (hp : -16000 ≤ phaseAmp ∧ phaseAmp ≤ 16000)
    (ha : -128 ≤ ampX ∧ ampX ≤ 127) :
    -250 ≤ basinContrib phaseAmp ampX ∧ basinContrib phaseAmp ampX ≤ 250 := by
  have hnp : phaseAmp.natAbs ≤ 16000 := natAbs_le_of_bounds (by omega) (by omega)
  have hna : ampX.natAbs ≤ 128 := natAbs_le_of_bounds (by omega) (by omega)
  have hp := mul_bounds_of_natAbs hnp hna
  unfold basinContrib
  constructor
  · have := Int.ediv_le_ediv (a := -((16000 * 128 : Nat) : Int)) (b := phaseAmp * ampX)
      (c := 8192) (by decide) (by omega)
    simpa using this
  · have := Int.ediv_le_ediv (a := phaseAmp * ampX) (b := ((16000 * 128 : Nat) : Int))
      (c := 8192) (by decide) (by omega)
    simpa using this

/-! ## Output layer -/

/-- Input-dependent output scale. -/
def outScaleOf (firstOut inputCount outputCount : Nat) : Nat :=
  192 + 24 * max 1 ((firstOut - inputCount) / outputCount)

theorem outScaleOf_ge (firstOut inputCount outputCount : Nat) :
    192 ≤ outScaleOf firstOut inputCount outputCount := by
  unfold outScaleOf
  omega

/-- Output bias from phase basin and gene bias. -/
def outBiasOf (phaseAmp bias : Int) : Int := phaseAmp / 128 + bias * 4

theorem outBiasOf_bounds {phaseAmp bias : Int} (hp : -16000 ≤ phaseAmp ∧ phaseAmp ≤ 16000)
    (hb : -8 ≤ bias ∧ bias ≤ 7) :
    -125 + 4 * (-8) ≤ outBiasOf phaseAmp bias ∧ outBiasOf phaseAmp bias ≤ 125 + 4 * 7 := by
  unfold outBiasOf
  omega

/-- Total output field. -/
def totalFieldOf (dot outAcc outBias : Int) : Int := dot / 64 + outAcc + outBias

theorem totalFieldOf_bounds {dot outAcc outBias : Int} {D A B : Nat}
    (hd1 : -((D : Int)) ≤ dot) (hd2 : dot ≤ (D : Int))
    (ha1 : -((A : Int)) ≤ outAcc) (ha2 : outAcc ≤ (A : Int))
    (hb1 : -(B : Int) ≤ outBias) (hb2 : outBias ≤ (B : Int)) :
    -((D : Int) / 64) - 1 - (A : Int) - (B : Int) ≤ totalFieldOf dot outAcc outBias ∧
      totalFieldOf dot outAcc outBias ≤ (D : Int) / 64 + (A : Int) + (B : Int) := by
  unfold totalFieldOf
  constructor
  · have := Int.ediv_le_ediv (a := -((D : Int))) (b := dot) (c := 64) (by decide) hd1
    omega
  · have := Int.ediv_le_ediv (a := dot) (b := (D : Int)) (c := 64) (by decide) hd2
    omega

/-- Normalized output in Q10, `field * 1024 / (|field| + scale)`. -/
def outNormQ10 (field scale : Int) : Int := field * 1024 / (field.natAbs + scale)

theorem outNormQ10_bounds {field scale : Int} (hs : 0 < scale) :
    -1024 ≤ outNormQ10 field scale ∧ outNormQ10 field scale ≤ 1024 := by
  have hden : (0 : Int) < (field.natAbs : Int) + scale := by
    have := Int.natCast_nonneg field.natAbs
    omega
  have hle : field ≤ (field.natAbs : Int) := Int.le_natAbs
  have hge : -((field.natAbs : Int)) ≤ field := by
    have := Int.le_natAbs (a := -field)
    rw [Int.natAbs_neg] at this
    omega
  unfold outNormQ10
  constructor
  · rw [Int.le_ediv_iff_mul_le hden]
    omega
  · rw [Int.ediv_le_iff_le_mul hden]
    omega

end Fiber
