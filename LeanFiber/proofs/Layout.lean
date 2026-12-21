import proofs.Prims
/-!
# FiberBrain layout, bounds and constants

Brain slice geometry, layer split, genome dimensions and the initial
SplitMix state, formalizing Section 1 of `Latex/FB.md`.
-/

namespace Fiber

/-! ## Constants -/

/-- Minimum signed Q7 weight. -/
def minWeight : Int := -127

/-- Maximum signed Q7 weight. -/
def maxWeight : Int := 127

/-- Default number of CRAM mixing passes. -/
def defaultMixSteps : Nat := 3

/-- Phase basin clamp, shared with the lattice. -/
def phaseClamp : Nat := 16000

/-- 32-bit ints per neuron word record. -/
def neuronInts : Nat := 2

/-- Bytes per neuron word record. -/
def neuronBytes : Nat := neuronInts * 4

theorem minWeight_eq : minWeight = -127 := rfl

theorem maxWeight_eq : maxWeight = 127 := rfl

theorem defaultMixSteps_eq : defaultMixSteps = 3 := rfl

/-- Clamp the mixing-pass count below at one. -/
def setMixSteps (n : Nat) : Nat := max 1 n

theorem setMixSteps_pos (n : Nat) : 0 < setMixSteps n := by
  unfold setMixSteps
  omega

theorem setMixSteps_of_pos {n : Nat} (h : 0 < n) : setMixSteps n = n := by
  unfold setMixSteps
  exact Nat.max_eq_right (by omega)

theorem setMixSteps_le (n : Nat) : setMixSteps n ≤ max 1 n := Nat.le_refl _

/-! ## Slice geometry -/

/-- First output neuron of a brain of `size` neurons with `outputCount` outputs. -/
def firstOutput (size outputCount : Nat) : Nat := size - outputCount

/-- Number of hidden neurons. -/
def hiddenCount (size inputCount outputCount : Nat) : Nat :=
  firstOutput size outputCount - inputCount

/-- Constructor range requirements. -/
def validShape (size inputCount outputCount fibers : Nat) : Prop :=
  1 ≤ inputCount ∧ 1 ≤ outputCount ∧ 2 ≤ fibers ∧ inputCount + outputCount ≤ size

theorem validShape_input {size inputCount outputCount fibers : Nat}
    (h : validShape size inputCount outputCount fibers) : 1 ≤ inputCount := h.1

theorem validShape_output {size inputCount outputCount fibers : Nat}
    (h : validShape size inputCount outputCount fibers) : 1 ≤ outputCount := h.2.1

theorem validShape_fibers {size inputCount outputCount fibers : Nat}
    (h : validShape size inputCount outputCount fibers) : 2 ≤ fibers := h.2.2.1

theorem validShape_size {size inputCount outputCount fibers : Nat}
    (h : validShape size inputCount outputCount fibers) : inputCount + outputCount ≤ size :=
  h.2.2.2

theorem firstOutput_le_size (size outputCount : Nat) : firstOutput size outputCount ≤ size :=
  Nat.sub_le _ _

theorem firstOutput_add (size outputCount : Nat) (h : outputCount ≤ size) :
    firstOutput size outputCount + outputCount = size :=
  Nat.sub_add_cancel h

theorem hiddenCount_add {size inputCount outputCount : Nat}
    (h : inputCount + outputCount ≤ size) :
    inputCount + hiddenCount size inputCount outputCount + outputCount = size := by
  unfold hiddenCount firstOutput
  omega

theorem hiddenCount_le_size (size inputCount outputCount : Nat) :
    hiddenCount size inputCount outputCount ≤ size := by
  unfold hiddenCount firstOutput
  omega

/-! ## Layers -/

/-- Input layer membership. -/
def isInput (inputCount j : Nat) : Prop := j < inputCount

/-- Hidden layer membership. -/
def isHidden (inputCount firstOut j : Nat) : Prop := inputCount ≤ j ∧ j < firstOut

/-- Output layer membership. -/
def isOutput (firstOut j : Nat) : Prop := firstOut ≤ j

theorem layers_partition (inputCount firstOut size j : Nat)
    (hfo : firstOut + (size - firstOut) = size) :
    isInput inputCount j ∨ isHidden inputCount firstOut j ∨ isOutput firstOut j := by
  unfold isInput isHidden isOutput
  omega

theorem input_not_hidden (inputCount firstOut j : Nat) (h : isInput inputCount j) :
    ¬ isHidden inputCount firstOut j := by
  unfold isInput isHidden at *
  omega

theorem hidden_not_output (inputCount firstOut j : Nat) (h : isHidden inputCount firstOut j) :
    ¬ isOutput firstOut j := by
  unfold isHidden isOutput at *
  omega

/-- Lattice word offset of local neuron `j`. -/
def neuronOffset (base j : Nat) : Nat := 2 * (base + j)

theorem neuronOffset_eq (base j : Nat) : neuronOffset base j = 2 * base + 2 * j := by
  unfold neuronOffset
  omega

theorem neuronOffset_mono {base j k : Nat} (h : j ≤ k) : neuronOffset base j ≤ neuronOffset base k := by
  unfold neuronOffset
  omega

/-! ## Genome dimensions -/

/-- Number of phase entries in a genome. -/
def genomePhaseLen (size : Nat) : Nat := size

/-- Number of weight entries in a genome. -/
def genomeWeightLen (size fibers : Nat) : Nat := size * fibers

theorem genomePhaseLen_eq (size : Nat) : genomePhaseLen size = size := rfl

theorem genomeWeightLen_eq (size fibers : Nat) : genomeWeightLen size fibers = size * fibers := rfl

/-! ## Initial RNG -/

/-- Base-seeded initial SplitMix state. -/
def rngInit (seed base : Nat) : Nat := splitmix64 (Nat.xor seed (golden64 * (base + 1)))

/-- System-seeded mutation refresh. -/
def mutateSeed (rng nano : Nat) : Nat := splitmix64 (Nat.xor rng nano)

theorem rngInit_lt (seed base : Nat) : rngInit seed base < m64 :=
  splitmix64_lt _

theorem mutateSeed_lt (rng nano : Nat) : mutateSeed rng nano < m64 :=
  splitmix64_lt _

end Fiber
