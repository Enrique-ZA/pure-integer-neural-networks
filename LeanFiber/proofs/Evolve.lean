import proofs.Layout
import proofs.Masks
/-!
# FiberBrain mutation and initialization

Mutation thresholds and Gaussian jumps, gene and weight clamps, uniform and
small initialization, crossover selection and input clamping, formalizing
Sections 2 and 3 of `Latex/FB.md`.
-/

namespace Fiber

/-! ## Mutation thresholds -/

/-- Per-gene threshold `floor(rate * 2^32)`, with `rate` in Q32. -/
def mutateThreshold (rateQ32 : Nat) : Nat := min rateQ32 4294967296

theorem mutateThreshold_le (rateQ32 : Nat) : mutateThreshold rateQ32 ≤ 4294967296 :=
  Nat.min_le_right _ _

/-- Whether a SplitMix word hits the threshold. -/
def mutHit (st thresh : Nat) : Bool := (st &&& 0xFFFFFFFF) < thresh

theorem mutHit_iff (st thresh : Nat) :
    mutHit st thresh = true ↔ st % 4294967296 < thresh := by
  unfold mutHit
  rw [show (0xFFFFFFFF : Nat) = 2 ^ 32 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]
  exact decide_eq_true_iff

/-- Gaussian jump with a nonzero minimum of `±minJump`. -/
def gaussDelta (h : Nat) (scale : Int) (minJump : Int) : Int :=
  let d := intGaussianStep h scale
  if d = 0 then (if h &&& 1 = 0 then minJump else -minJump) else d

theorem gaussSum_lower (hash : Nat) : -512 ≤ gaussSum hash := (gaussSum_bounds hash).1

theorem gaussSum_upper (hash : Nat) : gaussSum hash ≤ 508 := (gaussSum_bounds hash).2

theorem gaussDelta2400_bounds (h : Nat) :
    -4800 ≤ gaussDelta h 2400 256 ∧ gaussDelta h 2400 256 ≤ 4800 := by
  unfold gaussDelta intGaussianStep
  dsimp only
  have h1 := gaussSum_lower h
  have h2 := gaussSum_upper h
  split
  · split <;> omega
  · omega

theorem gaussDelta22_bounds (h : Nat) :
    -44 ≤ gaussDelta h 22 4 ∧ gaussDelta h 22 4 ≤ 44 := by
  unfold gaussDelta intGaussianStep
  dsimp only
  have h1 := gaussSum_lower h
  have h2 := gaussSum_upper h
  split
  · split <;> omega
  · omega

/-- Small-gene direction from bit 32 of the word. -/
def smallDelta (st : Nat) : Int := if (st >>> 32) &&& 1 = 0 then 1 else -1

theorem smallDelta_cases (st : Nat) : smallDelta st = 1 ∨ smallDelta st = -1 := by
  unfold smallDelta
  split <;> simp

/-! ## Clamped gene updates -/

/-- Phase mutation, clamped to the basin range. -/
def phaseMutate (phase : Int) (h : Nat) : Int :=
  clampI (phase + gaussDelta h 2400 256) (-16000) 16000

/-- Bias mutation. -/
def biasMutate (b : Int) (st : Nat) : Int := clampI (b + smallDelta st) (-8) 7

/-- `fw0` mutation. -/
def fw0Mutate (w : Int) (st : Nat) : Int := clampI (w + smallDelta st) (-4) 3

/-- `fw1` mutation. -/
def fw1Mutate (w : Int) (st : Nat) : Int := clampI (w + smallDelta st) (-4) 3

/-- Fiber-weight mutation. -/
def weightMutate (w : Int) (h : Nat) : Int := clampI (w + gaussDelta h 22 4) (-127) 127

theorem phaseMutate_bounds (phase : Int) (h : Nat) :
    -16000 ≤ phaseMutate phase h ∧ phaseMutate phase h ≤ 16000 :=
  clampI_bounds (by decide)

theorem biasMutate_bounds (b : Int) (st : Nat) :
    -8 ≤ biasMutate b st ∧ biasMutate b st ≤ 7 :=
  clampI_bounds (by decide)

theorem fw0Mutate_bounds (w : Int) (st : Nat) :
    -4 ≤ fw0Mutate w st ∧ fw0Mutate w st ≤ 3 :=
  clampI_bounds (by decide)

theorem fw1Mutate_bounds (w : Int) (st : Nat) :
    -4 ≤ fw1Mutate w st ∧ fw1Mutate w st ≤ 3 :=
  clampI_bounds (by decide)

theorem weightMutate_bounds (w : Int) (h : Nat) :
    -127 ≤ weightMutate w h ∧ weightMutate w h ≤ 127 :=
  clampI_bounds (by decide)

/-! ## Uniform initialization -/

/-- Phase span `2 * 16000 + 1`. -/
def phaseSpan : Nat := 32001

theorem phaseSpan_eq : phaseSpan = 32001 := rfl

/-- Uniform phase in `[-16000,16000]`. -/
def randomPhase (st : Nat) : Int := ((st % phaseSpan : Nat) : Int) - 16000

theorem randomPhase_bounds (st : Nat) : -16000 ≤ randomPhase st ∧ randomPhase st ≤ 16000 := by
  unfold randomPhase phaseSpan
  have h := Nat.mod_lt st (by decide : 0 < 32001)
  omega

/-- Uniform bias in `[-8,7]`. -/
def randomBias (st : Nat) : Int := (((st >>> 20) &&& 0xF : Nat) : Int) - 8

theorem randomBias_bounds (st : Nat) : -8 ≤ randomBias st ∧ randomBias st ≤ 7 := by
  unfold randomBias
  have h : (st >>> 20) &&& 0xF ≤ 15 := by
    have h := and_15 (st >>> 20)
    omega
  omega

/-- Uniform `fw0` in `[-4,3]`. -/
def randomFw0 (st : Nat) : Int := (((st >>> 24) &&& 0x7 : Nat) : Int) - 4

/-- Uniform `fw1` in `[-4,3]`. -/
def randomFw1 (st : Nat) : Int := (((st >>> 28) &&& 0x7 : Nat) : Int) - 4

theorem randomFw0_bounds (st : Nat) : -4 ≤ randomFw0 st ∧ randomFw0 st ≤ 3 := by
  unfold randomFw0
  have h : (st >>> 24) &&& 0x7 ≤ 7 := by
    have h := and_7 (st >>> 24)
    omega
  omega

theorem randomFw1_bounds (st : Nat) : -4 ≤ randomFw1 st ∧ randomFw1 st ≤ 3 := by
  unfold randomFw1
  have h : (st >>> 28) &&& 0x7 ≤ 7 := by
    have h := and_7 (st >>> 28)
    omega
  omega

/-- Uniform Q7 weight in `[-127,127]`. -/
def randomWeight (st : Nat) : Int := -127 + (((st >>> 32) % 255 : Nat) : Int)

theorem randomWeight_bounds (st : Nat) : -127 ≤ randomWeight st ∧ randomWeight st ≤ 127 := by
  unfold randomWeight
  have h := Nat.mod_lt (st >>> 32) (by decide : 0 < 255)
  omega

/-! ## Small initialization -/

/-- Fan-in cap in `[1,127]`. -/
def smallCap (maxAbsWeight : Nat) : Nat := clampN maxAbsWeight 1 127

theorem smallCap_bounds (maxAbsWeight : Nat) :
    1 ≤ smallCap maxAbsWeight ∧ smallCap maxAbsWeight ≤ 127 :=
  clampN_bounds (by decide)

/-- Span `2 cap + 1`. -/
def smallSpan (cap : Nat) : Nat := 2 * cap + 1

theorem smallSpan_le (cap : Nat) (h : cap ≤ 127) : smallSpan cap ≤ 255 := by
  unfold smallSpan
  omega

theorem smallSpan_pos (cap : Nat) : 0 < smallSpan cap := by
  unfold smallSpan
  omega

/-- Centered small bias in `[-2,1]`. -/
def smallBias (st : Nat) : Int := (((st >>> 20) &&& 0x3 : Nat) : Int) - 2

theorem smallBias_bounds (st : Nat) : -2 ≤ smallBias st ∧ smallBias st ≤ 1 := by
  unfold smallBias
  have h : (st >>> 20) &&& 0x3 ≤ 3 := by
    rw [show (0x3 : Nat) = 2 ^ 2 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]
    have h := Nat.mod_lt (st >>> 20) (by decide : 0 < 4)
    omega
  omega

/-- Centered small weight. -/
def smallWeight (st cap : Nat) : Int := (((st >>> 32) % smallSpan cap : Nat) : Int) - cap

theorem smallWeight_bounds (st cap : Nat) :
    -(cap : Int) ≤ smallWeight st cap ∧ smallWeight st cap ≤ cap := by
  unfold smallWeight smallSpan
  have h := Nat.mod_lt (st >>> 32) (by omega : 0 < 2 * cap + 1)
  omega

/-! ## Crossover and inputs -/

/-- Crossover gene choice. -/
def crossPick (st bit a b : Nat) : Nat := if st &&& bit = 0 then a else b

theorem crossPick_cases (st bit a b : Nat) :
    crossPick st bit a b = a ∨ crossPick st bit a b = b := by
  unfold crossPick
  split <;> simp

/-- Clamp a sensor value to `[-1,1]`. -/
def inputClamp (v : Int) : Int := clampI v (-1) 1

theorem inputClamp_bounds (v : Int) : -1 ≤ inputClamp v ∧ inputClamp v ≤ 1 :=
  clampI_bounds (by decide)

/-- Number of inputs copied by `setInputs`. -/
def copiedInputs (inputCount len : Nat) : Nat := min inputCount len

theorem copiedInputs_le (inputCount len : Nat) : copiedInputs inputCount len ≤ inputCount :=
  Nat.min_le_left _ _

theorem copiedInputs_le_len (inputCount len : Nat) : copiedInputs inputCount len ≤ len :=
  Nat.min_le_right _ _

end Fiber
