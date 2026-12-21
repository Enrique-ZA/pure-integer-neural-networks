import proofs.Evolve
/-!
# FiberBrain wiring and weight decoding

Feed-forward source wiring, SplitMix hash fields and Q7 weight decoding,
formalizing Section 3 of `Latex/FB.md`.
-/
namespace Fiber

/-! ## Weight span -/

/-- Number of representable Q7 weights. -/
def weightSpan : Nat := 255

theorem weightSpan_eq : (weightSpan : Int) = maxWeight - minWeight + 1 := by
  decide

/-- Row base of neuron `j`. -/
def rowOf (j fibers : Nat) : Nat := j * fibers

/-- Flat fiber index. -/
def fiberIndex (j fibers f : Nat) : Nat := j * fibers + f

theorem fiberIndex_lt {j fibers f size : Nat} (hj : j < size) (hf : f < fibers) :
    fiberIndex j fibers f < size * fibers := by
  unfold fiberIndex
  have hrow : j * fibers < size * fibers :=
    Nat.mul_lt_mul_of_pos_right hj (by omega : 0 < fibers)
  have hgap : (j + 1) * fibers ≤ size * fibers :=
    Nat.mul_le_mul_right fibers (by omega)
  have hsucc : (j + 1) * fibers = j * fibers + fibers := by rw [Nat.succ_mul]
  omega

/-! ## Hash fields -/

/-- Source-wiring hash: depends on the seed and local index only. -/
def sourceHash (seed j k : Nat) : Nat :=
  splitmix64 (Nat.xor (Nat.xor seed (golden64 * j)) ((k + 1) <<< 56))

/-- Weight hash: also uses the absolute lattice index. -/
def weightHash (seed base j k : Nat) : Nat :=
  splitmix64 (Nat.xor (Nat.xor seed (golden64 * (base + j))) ((k + 1) <<< 56))

theorem sourceHash_lt (seed j k : Nat) : sourceHash seed j k < m64 :=
  splitmix64_lt _

theorem weightHash_lt (seed base j k : Nat) : weightHash seed base j k < m64 :=
  splitmix64_lt _

/-- Q7 weight decoded from a hash word. -/
def decodeWeight (h : Nat) : Int := minWeight + (((h >>> 40) % weightSpan : Nat) : Int)

theorem decodeWeight_bounds (h : Nat) : -127 ≤ decodeWeight h ∧ decodeWeight h ≤ 127 := by
  unfold decodeWeight weightSpan minWeight
  have h' := Nat.mod_lt (h >>> 40) (by decide : 0 < 255)
  omega

/-- Packed byte of a decoded weight. -/
def weightByte (h : Nat) : Nat := toWord8 (decodeWeight h)

theorem weightByte_roundtrip (h : Nat) : signed8 (weightByte h) = decodeWeight h := by
  unfold weightByte
  have hb := decodeWeight_bounds h
  exact signed8_toWord8 (by omega) hb.2

/-! ## Source wiring -/

/-- Upper bound used by the fallback branch. -/
def limitOf (firstOut j : Nat) : Nat := if firstOut ≤ j then firstOut else j

theorem limitOf_le (firstOut j : Nat) : limitOf firstOut j ≤ firstOut := by
  unfold limitOf
  split <;> omega

theorem limitOf_le_self (firstOut j : Nat) : limitOf firstOut j ≤ j := by
  unfold limitOf
  split <;> omega

theorem limitOf_pos {firstOut j : Nat} (hfo : 0 < firstOut) (hj : 0 < j) :
    0 < limitOf firstOut j := by
  unfold limitOf
  split <;> omega

theorem limitOf_lt {firstOut j size : Nat} (h : limitOf firstOut j < firstOut)
    (hfo : firstOut ≤ size) : limitOf firstOut j < size :=
  Nat.lt_of_lt_of_le h hfo

/-- Hidden-neuron source wiring. -/
def hiddenSource (inputCount j k hsrc : Nat) : Nat :=
  if k < inputCount then (j - inputCount + k) % inputCount
  else if inputCount < j then
    inputCount + ((((hsrc >>> 8) % (j - inputCount)) + (k - inputCount)) % (j - inputCount))
  else (hsrc >>> 8) % j

theorem hiddenSource_lt {inputCount j k hsrc : Nat} (hi : 1 ≤ inputCount)
    (h : inputCount ≤ j) : hiddenSource inputCount j k hsrc < j + 1 := by
  unfold hiddenSource
  split
  · have hmod : (j - inputCount + k) % inputCount < inputCount :=
      Nat.mod_lt _ (by omega)
    omega
  · split
    · have ha : 0 < j - inputCount := by omega
      have hmod := Nat.mod_lt ((hsrc >>> 8) % (j - inputCount) + (k - inputCount)) ha
      omega
    · have hj : 0 < j := Nat.lt_of_lt_of_le hi h
      have hmod := Nat.mod_lt (hsrc >>> 8) hj
      omega

/-- Output-neuron source wiring. -/
def outputSource (inputCount outputCount firstOut fibers hiddenCount j k hsrc : Nat) : Nat :=
  if k < 2 then (2 * (j - firstOut) + k) % inputCount
  else if 0 < hiddenCount then
    inputCount + ((j - firstOut) * max 1 (hiddenCount / max 1 outputCount)
      + (k - 2) * max 1 (hiddenCount / max 1 (fibers - 2))
      + (hsrc >>> 8) % max 1 (max 1 (hiddenCount / max 1 (fibers - 2)))) % hiddenCount
  else (hsrc >>> 8) % limitOf firstOut j

theorem outputSource_lt {inputCount outputCount firstOut fibers hiddenCount j k hsrc : Nat}
    (hi : 1 ≤ inputCount) (hle : inputCount ≤ firstOut) (hj : firstOut ≤ j)
    (hh : hiddenCount = firstOut - inputCount) :
    outputSource inputCount outputCount firstOut fibers hiddenCount j k hsrc < firstOut + 1 := by
  unfold outputSource
  split
  · have hmod : (2 * (j - firstOut) + k) % inputCount < inputCount :=
      Nat.mod_lt _ (by omega)
    omega
  · split
    · have hmod := Nat.mod_lt
        ((j - firstOut) * max 1 (hiddenCount / max 1 outputCount)
          + (k - 2) * max 1 (hiddenCount / max 1 (fibers - 2))
          + (hsrc >>> 8) % max 1 (max 1 (hiddenCount / max 1 (fibers - 2))))
        (by omega : 0 < hiddenCount)
      omega
    · have hlim : limitOf firstOut j = firstOut := by
        unfold limitOf
        rw [ite_eq_left hj]
      have hmod := Nat.mod_lt (hsrc >>> 8) (by omega : 0 < firstOut)
      rw [hlim]
      omega

/-- Full source wiring dispatch. -/
def wiringSource (seed inputCount outputCount fibers size j k : Nat) : Nat :=
  let firstOut := firstOutput size outputCount
  let hidden := hiddenCount size inputCount outputCount
  let hsrc := sourceHash seed j k
  if j < inputCount then j
  else if j < firstOut then hiddenSource inputCount j k hsrc
  else outputSource inputCount outputCount firstOut fibers hidden j k hsrc

end Fiber
