import proofs.Wiring
/-!
# FiberBrain weight accumulator and scratch buffers

Q15 master accumulator, clamping to the Q7 weight range, lazy buffer
lengths and weight decay, formalizing Section 4 of `Latex/FB.md`.
-/
namespace Fiber

/-- Accumulator lower bound `MIN_WEIGHT << 8`. -/
def wMinAcc : Int := -32512

/-- Accumulator upper bound `MAX_WEIGHT << 8`. -/
def wMaxAcc : Int := 32512

theorem wMinAcc_eq : wMinAcc = minWeight * 256 := by decide

theorem wMaxAcc_eq : wMaxAcc = maxWeight * 256 := by decide

/-- Q15 accumulator value of a Q7 weight. -/
def accOfWeight (w : Int) : Int := w * 256

theorem accOfWeight_bounds {w : Int} (h : -127 ≤ w ∧ w ≤ 127) :
    wMinAcc ≤ accOfWeight w ∧ accOfWeight w ≤ wMaxAcc := by
  unfold accOfWeight wMinAcc wMaxAcc
  omega

/-- Clamp an accumulator to the Q15 range. -/
def accClamp (a : Int) : Int := clampI a (-32512) 32512

theorem accClamp_bounds (a : Int) : wMinAcc ≤ accClamp a ∧ accClamp a ≤ wMaxAcc :=
  clampI_bounds (by decide)

theorem accClamp_idem (a : Int) : accClamp (accClamp a) = accClamp a := by
  unfold accClamp
  exact clampI_id (clampI_bounds (by decide)).1 (clampI_bounds (by decide)).2

/-- Byte weight recovered from an accumulator. -/
def weightOfAcc (a : Int) : Int := a / 256

theorem weightOfAcc_bounds {a : Int} (h : wMinAcc ≤ a ∧ a ≤ wMaxAcc) :
    -127 ≤ weightOfAcc a ∧ weightOfAcc a ≤ 127 := by
  unfold weightOfAcc wMinAcc wMaxAcc at *
  omega

/-- One accumulator update with optional right-shift decay. -/
def decayAcc (acc : Int) (shift : Nat) : Int :=
  if 0 < shift then acc - acc / (2 ^ shift : Int) else acc

theorem decayAcc_zero (acc : Int) : decayAcc acc 0 = acc := by
  unfold decayAcc
  simp

theorem decayAcc_le {acc : Int} (h : 0 ≤ acc) (shift : Nat) : decayAcc acc shift ≤ acc := by
  unfold decayAcc
  split
  · have h1 := Int.ediv_le_self (2 ^ shift : Int) h
    have h3 : (0 : Int) ≤ (2 ^ shift : Int) := Int.natCast_nonneg _
    have h2 := Int.ediv_nonneg h h3
    omega
  · omega

/-- Hidden-error buffer length. -/
def hidErrLen (size : Nat) : Nat := size

/-- Output-error buffer length. -/
def outErrLen (outputCount : Nat) : Nat := outputCount

/-- Head-probability buffer length. -/
def headProbLen (maxHeadLen outputCount : Nat) : Nat := max maxHeadLen outputCount

theorem outputCount_le_headProbLen (maxHeadLen outputCount : Nat) :
    outputCount ≤ headProbLen maxHeadLen outputCount :=
  Nat.le_max_right _ _

theorem maxHeadLen_le_headProbLen (maxHeadLen outputCount : Nat) :
    maxHeadLen ≤ headProbLen maxHeadLen outputCount :=
  Nat.le_max_left _ _

end Fiber
