import proofs.Credit
/-!
# FiberBrain pure-integer evaluation and accessors

Zero-float forward evaluation, Q7 output, source and output accessors, and
the slice reset range, formalizing Section 8 of `Latex/FB.md`.
-/
namespace Fiber

/-- Author input clamp to Q7. -/
def evalInputAmp (x : Int) : Int := clampI x (-127) 127

theorem evalInputAmp_bounds (x : Int) : -127 ≤ evalInputAmp x ∧ evalInputAmp x ≤ 127 :=
  clampI_bounds (by decide)

/-- Collective basin contribution used by the evaluation path. -/
def evalOutAcc (phaseAmp ampX : Int) : Int := basinContrib phaseAmp ampX

theorem evalOutAcc_bounds {phaseAmp ampX : Int} (hp : -16000 ≤ phaseAmp ∧ phaseAmp ≤ 16000)
    (ha : -128 ≤ ampX ∧ ampX ≤ 127) :
    -250 ≤ evalOutAcc phaseAmp ampX ∧ evalOutAcc phaseAmp ampX ≤ 250 :=
  basinContrib_bounds hp ha

/-- Total output field of the evaluation path. -/
def evalTotalField (dot outAcc phaseAmp bias : Int) : Int :=
  totalFieldOf dot outAcc (outBiasOf phaseAmp bias)

/-- Q7 output through the fast tanh.
-/
def outQ7 (total : Int) : Int := intTanh64Fast (total / 2)

theorem outQ7_bounds (total : Int) : -127 ≤ outQ7 total ∧ outQ7 total ≤ 127 := by
  unfold outQ7
  exact intTanh64Fast_bounds _

/-- Source accessor `sourceOf(j,k) = source[j*fibers+k]`.
-/
def sourceOf (source : Nat → Nat) (j fibers k : Nat) : Nat := source (j * fibers + k)

theorem sourceOf_lt {source : Nat → Nat} {j fibers k size : Nat}
    (h : ∀ i, source i < size) : sourceOf source j fibers k < size :=
  h _

/-- Output accessor. -/
def getOutput (outputs : Nat → Int) (o : Nat) : Int := outputs o

/-- Raw pre-activation accessor. -/
def getRawOutput (outAcc : Nat → Int) (o : Nat) : Int := outAcc o

/-- Number of int words in a slice of `size` neurons. -/
def sliceInts (size : Nat) : Nat := size * neuronInts

theorem sliceInts_eq (size : Nat) : sliceInts size = 2 * size := by
  unfold sliceInts neuronInts
  omega

theorem reset_range {base size N : Nat} (h : base + size ≤ N) :
    2 * base + sliceInts size ≤ 2 * N := by
  rw [sliceInts_eq]
  omega

end Fiber
