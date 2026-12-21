import proofs.HalfStep
/-!
# QCA quantum fibre neuron and XOR demonstration

Formalizes the integer content of Sections 12 and 13 of `Latex/QCA.md`:
splitmix-derived weight ranges, fibre index sets, missing-input imputation bounds,
forward-pass branch bounds (amplitude, confidence, tri-state), training co-activation
bounds, phase-mask tunnelling, and the XOR-demo encoding/feature dimensions.
-/

namespace QCA

/-! ## Deterministic initialisation -/

/-- Weight in `{-3,...,4}` from a splitmix word. -/
def weightFromPRNG (x : Nat) : Int := (x % 8 : Int) - 3

theorem weightFromPRNG_mem (x : Nat) :
    -3 ≤ weightFromPRNG x ∧ weightFromPRNG x ≤ 4 := by
  unfold weightFromPRNG
  have h := Nat.mod_lt x (by decide : 0 < 8)
  omega

/-- Pair weight from a splitmix word. -/
def pairFromPRNG (x : Nat) : Int := (x % 4 : Int) - 1

theorem pairFromPRNG_mem (x : Nat) :
    -1 ≤ pairFromPRNG x ∧ pairFromPRNG x ≤ 2 := by
  unfold pairFromPRNG
  have h := Nat.mod_lt x (by decide : 0 < 4)
  omega

/-- Quibit indices in fibre `f`: `f, f+F, f+2F, ...` below `n`. -/
def fiberIndices (F f n : Nat) : List Nat :=
  (List.range n).filter (fun q => q % F = f)

theorem mem_fiberIndices {F f n q : Nat} :
    q ∈ fiberIndices F f n ↔ q < n ∧ q % F = f := by
  simp [fiberIndices]

theorem fiberIndices_lt {F f n q : Nat} (h : q ∈ fiberIndices F f n) : q < n :=
  (mem_fiberIndices.mp h).1

/-! ## Missing-input imputation -/

/-- Bipolar encoding of an input. -/
def bipolar (x : Int) : Int := if x > 0 then 128 else -128

theorem bipolar_bounds (x : Int) : -128 ≤ bipolar x ∧ bipolar x ≤ 128 := by
  unfold bipolar
  split <;> omega

/-- Missing input estimate, denominator `|{j}| + 1`, clipped to `(-128,128)`. -/
def imputeEstimate (sum : Int) (count : Nat) (_coact : Int) : Int :=
  clip (-96) 96 (sum / ((count : Int) + 1))

theorem imputeEstimate_bounds (sum : Int) (count : Nat) (coact : Int) :
    -96 ≤ imputeEstimate sum count coact ∧ imputeEstimate sum count coact ≤ 96 :=
  ⟨le_clip _ _ _, clip_le _ _ _ (by decide)⟩

theorem imputeDenom_pos (count : Nat) : 0 < (count : Int) + 1 := by
  have : (0 : Int) ≤ count := Int.natCast_nonneg count
  omega

/-! ## Forward pass branches -/

/-- Sign with `sgn 0 = 0`. -/
def sign (z : Int) : Int := if z < 0 then -1 else if z = 0 then 0 else 1

theorem sign_bounds (z : Int) : -1 ≤ sign z ∧ sign z ≤ 1 := by
  unfold sign
  by_cases h : z < 0
  · simp [h]
  · by_cases h0 : z = 0
    · simp [h0]
    · simp [h, h0]

/-- Uncertainty band, at least one. -/
def band (edgeBias spread missing N : Nat) : Nat :=
  max 1 (edgeBias + spread / 4 + (64 * missing / N) / 4)

theorem band_ge_one (edgeBias spread missing N : Nat) : 1 ≤ band edgeBias spread missing N :=
  Nat.le_max_left _ _

/-- Tri-state code: `2` = HALF_STEP, `1` = definite one, `0` = definite zero. -/
def stateCode (z bandv : Int) : Nat :=
  if z.natAbs ≤ bandv.natAbs then 2 else if 0 < z then 1 else 0

theorem stateCode_le_two (z bandv : Int) : stateCode z bandv ≤ 2 := by
  unfold stateCode
  by_cases h : z.natAbs ≤ bandv.natAbs
  · simp [h]
  · simp [h]
    split <;> omega

theorem stateCode_eq_two_iff (z bandv : Int) :
    stateCode z bandv = 2 ↔ z.natAbs ≤ bandv.natAbs := by
  unfold stateCode
  by_cases h : z.natAbs ≤ bandv.natAbs
  · simp [h]
  · simp [h]
    split <;> simp

/-- Amplitude branch: clipped `127 z / band` inside the band, `128 sgn z` outside. -/
def ampBranch (z bandv : Int) : Int :=
  if z.natAbs ≤ bandv.natAbs then clip (-127) 127 (127 * z / bandv)
  else 128 * sign z

theorem ampBranch_bounds (z bandv : Int) :
    -128 ≤ ampBranch z bandv ∧ ampBranch z bandv ≤ 128 := by
  unfold ampBranch
  split
  · have h1 := le_clip (-127) 127 (127 * z / bandv)
    have h2 := clip_le (-127) 127 (127 * z / bandv) (by decide)
    omega
  · have hs := sign_bounds z
    omega

/-- Confidence branch, capped at `1024`. -/
def confBranch (z bandv : Int) : Nat :=
  if z.natAbs ≤ bandv.natAbs then 512 * z.natAbs / bandv.natAbs
  else Nat.min 1024 (512 + 512 * (z.natAbs - bandv.natAbs) / Nat.max 1 z.natAbs)

theorem confBranch_le (z bandv : Int) : confBranch z bandv ≤ 1024 := by
  unfold confBranch
  split
  · rename_i h
    have hm : 512 * z.natAbs ≤ bandv.natAbs * 512 := by
      rw [Nat.mul_comm 512 (z.natAbs)]
      exact Nat.mul_le_mul_right 512 h
    have h512 : 512 * z.natAbs / bandv.natAbs ≤ 512 :=
      Nat.div_le_of_le_mul (m := 512 * z.natAbs) (k := bandv.natAbs) (n := 512) hm
    omega
  · exact Nat.le_trans (Nat.min_le_left _ _) (by decide)

/-- Prediction `[z > 0]`. -/
def predictPos (z : Int) : Bool := decide (0 < z)

theorem predictPos_iff (z : Int) : predictPos z = true ↔ 0 < z := by
  simp [predictPos]

/-- Sign of a training error, `s(e) = 1` iff `e > 0`. -/
def errSign (e : Int) : Int := if e > 0 then 1 else -1

theorem errSign_bounds (e : Int) : errSign e = 1 ∨ errSign e = -1 := by
  unfold errSign
  split <;> simp

/-- Co-activation memory update for an input bit `x ∈ {0,1}`. -/
def coactUpdate (coact : Int) (x : Nat) : Int :=
  clip (-128) 128 (coact + errSign (2 * (x : Int) - 1))

theorem coactUpdate_bounds (coact : Int) (x : Nat) :
    -128 ≤ coactUpdate coact x ∧ coactUpdate coact x ≤ 128 :=
  ⟨le_clip _ _ _, clip_le _ _ _ (by decide)⟩

/-- Phase-mask toggle at fibre `f`. -/
def toggleMask (mask f : Nat) : Nat := mask ^^^ 2 ^ f

theorem testBit_toggleMask (mask f : Nat) :
    (toggleMask mask f).testBit f = !(mask.testBit f) := by
  unfold toggleMask
  rw [Nat.testBit_xor, Nat.testBit_two_pow_self]
  cases mask.testBit f <;> rfl

theorem toggleMask_involutive (mask f : Nat) : toggleMask (toggleMask mask f) f = mask := by
  unfold toggleMask
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem toggleMask_ne (mask f : Nat) : toggleMask mask f ≠ mask := by
  intro h
  have hb := congrArg (fun v => v.testBit f) h
  rw [testBit_toggleMask] at hb
  cases hm : mask.testBit f <;> simp [hm] at hb

/-- Bounded edge bias after reward: decrease by one above four. -/
def edgeBiasDecay (edgeBias : Nat) (correct : Bool) : Nat :=
  if correct ∧ 4 < edgeBias then edgeBias - 1 else edgeBias

theorem edgeBiasDecay_le (edgeBias : Nat) (correct : Bool) :
    edgeBiasDecay edgeBias correct ≤ edgeBias := by
  unfold edgeBiasDecay
  split
  · omega
  · exact Nat.le_refl _

/-! ## XOR demonstration -/

/-- Two 4-cell blocks at offsets 6 and 14 in an `N`-cell row. -/
def xorEncode (a b N : Nat) : List Nat :=
  (List.range N).map (fun i =>
    if 6 ≤ i ∧ i < 10 then a else if 14 ≤ i ∧ i < 18 then b else 0)

theorem xorEncode_length (a b N : Nat) : (xorEncode a b N).length = N := by
  unfold xorEncode
  simp

/-- Backend feature dimension: complex `3N`, strand `5N`, fibre `4N + F`. -/
def featureDim : Nat → Nat → Nat → Nat
  | 0, N, _ => 3 * N
  | 1, N, _ => 5 * N
  | _, N, F => 4 * N + F

theorem featureDim_values (N F : Nat) :
    featureDim 0 N F = 3 * N ∧ featureDim 1 N F = 5 * N ∧
      featureDim 2 N F = 4 * N + F := by
  simp [featureDim]

/-- Half-step marker. -/
def halfStepMarker : Nat := 2

/-- Missing-input marker. -/
def missingBit : Int := -1

/-- Interwoven fibre strides. -/
def strides : List Nat := [1, 3, 7, 13, 29]

/-- Confidence scale. -/
def confScale : Nat := 1024

/-- Coherence scale. -/
def cohScale : Nat := 2048

theorem backend_constants :
    halfStepMarker = 2 ∧ missingBit = -1 ∧ strides = [1, 3, 7, 13, 29] ∧
      confScale = 1024 ∧ cohScale = 2048 := by
  decide

end QCA
