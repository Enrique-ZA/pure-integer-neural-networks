import proofs.Core
/-!
# QLAT pure-integer LUTs and primitives

Boltzmann and tanh tables, integer tanh, SplitMix64, Rule 110 on 32-bit
words, bipolar ReLU and the Irwin-Hall Gaussian step, formalizing Section 2
of `Latex/Fiber.md`.
-/


namespace Fiber

/-! ## Boltzmann table -/

/-- `INT_EXP[d] ~= 256 * exp(-d / 8)` for `d = 0..63`. -/
def intExp : List Nat :=
  [256, 226, 199, 176, 155, 137, 121, 107,
    94,  83,  73,  65,  57,  50,  44,  39,
    35,  31,  27,  24,  21,  19,  16,  14,
    13,  11,  10,   9,   8,   7,   6,   5,
     5,   4,   4,   3,   3,   2,   2,   2,
     2,   2,   1,   1,   1,   1,   1,   1,
     1,   1,   1,   1,   1,   1,   1,   1,
     1,   1,   1,   1,   1,   1,   1,   1]

theorem intExp_length : intExp.length = 64 := by decide

/-- Table lookup with a saturated fallback of `1`. -/
def intExpAt (d : Nat) : Nat := intExp.getD d 1

theorem getD_mem {α : Type} (l : List α) (d : Nat) (a : α) : l.getD d a ∈ a :: l := by
  rw [List.getD_eq_getElem?_getD]
  cases h : l[d]? with
  | none => simp
  | some x =>
    have hx : x ∈ l := List.mem_of_getElem? h
    simp [hx]

theorem intExp_bounds_mem : ∀ v ∈ intExp, 1 ≤ v ∧ v ≤ 256 := by
  have hall : intExp.all (fun v => decide (1 ≤ v ∧ v ≤ 256)) = true := by decide
  have h := List.all_eq_true.mp hall
  intro v hv
  exact of_decide_eq_true (h v hv)

theorem intExpAt_bounds (d : Nat) : 1 ≤ intExpAt d ∧ intExpAt d ≤ 256 := by
  unfold intExpAt
  rcases List.mem_cons.mp (getD_mem intExp d 1) with h | h
  · rw [h]
    omega
  · exact intExp_bounds_mem _ h

/-- Boltzmann factor `~= 256 * exp(-d / 8)`, saturated at both ends. -/
def boltzmannExp (d : Int) : Nat :=
  if d ≤ 0 then 256 else if d < 64 then intExpAt d.toNat else 1

theorem boltzmannExp_bounds (d : Int) :
    1 ≤ boltzmannExp d ∧ boltzmannExp d ≤ 256 := by
  unfold boltzmannExp
  split
  · omega
  · split
    · exact intExpAt_bounds _
    · omega

/-! ## Integer tanh -/

/-- Division-free LUT for `int_tanh_128(x, 64)` in magnitude. -/
def tanh64Lut (i : Nat) : Nat := min 127 (128 * i / (i + 64))

theorem tanh64Lut_le_127 (i : Nat) : tanh64Lut i ≤ 127 := Nat.min_le_left _ _

theorem tanh64Lut_le_128 (i : Nat) : tanh64Lut i ≤ 128 := by
  have := tanh64Lut_le_127 i
  omega

theorem tanh64Lut_zero : tanh64Lut 0 = 0 := by decide

/-- Sign-magnitude collapse `sgn_0(x) * y`. -/
def signMag (x : Int) (y : Nat) : Int := if 0 ≤ x then (y : Int) else -(y : Int)

/-- Division-free fast path at temperature `64`. -/
def intTanh64Fast (x : Int) : Int :=
  signMag x (if x.natAbs < 512 then tanh64Lut x.natAbs else 127)

theorem intTanh64Fast_bounds (x : Int) :
    -127 ≤ intTanh64Fast x ∧ intTanh64Fast x ≤ 127 := by
  unfold intTanh64Fast signMag
  have hy : (if x.natAbs < 512 then tanh64Lut x.natAbs else 127) ≤ 127 := by
    split
    · exact tanh64Lut_le_127 _
    · omega
  split <;> omega

/-- Integer tanh: LUT at `temp = 64`, rational fallback otherwise. -/
def intTanh128 (x : Int) (temp : Nat) : Int :=
  if temp = 64 then intTanh64Fast x
  else
    let t := max 1 temp
    let ax := x.natAbs
    let y := min 128 (128 * ax / (ax + t))
    signMag x y

theorem intTanh128_bounds (x : Int) (temp : Nat) :
    -128 ≤ intTanh128 x temp ∧ intTanh128 x temp ≤ 128 := by
  unfold intTanh128
  split
  · have h := intTanh64Fast_bounds x
    omega
  · unfold signMag
    dsimp only
    have hy : min 128 (128 * x.natAbs / (x.natAbs + max 1 temp)) ≤ 128 :=
      Nat.min_le_left _ _
    have hy0 : 0 ≤ min 128 (128 * x.natAbs / (x.natAbs + max 1 temp)) := Nat.zero_le _
    split <;> omega

/-! ## SplitMix64 -/

/-- Golden-ratio 64-bit increment. -/
def golden64 : Nat := 0x9E3779B97F4A7C15

/-- First SplitMix64 multiplier. -/
def mixA : Nat := 0xBF58476D1CE4E5B9

/-- Second SplitMix64 multiplier. -/
def mixB : Nat := 0x94D049BB133111EB

/-- Exact SplitMix64 hash on 64-bit words. -/
def splitmix64 (x : Nat) : Nat :=
  let x0 := mask64 (golden64 + x)
  let x1 := mask64 (mixA * Nat.xor x0 (x0 >>> 30))
  let x2 := mask64 (mixB * Nat.xor x1 (x1 >>> 27))
  Nat.xor x2 (x2 >>> 31)

theorem splitmix64_lt (x : Nat) : splitmix64 x < m64 := by
  unfold splitmix64
  exact xor_lt_m64 (mask64_lt _)
    (Nat.lt_of_le_of_lt (Nat.shiftRight_le _ 31) (mask64_lt _))

/-! ## 32-bit rotations and Rule 110 -/

/-- 32-bit rotate left. -/
def rol32 (x n : Nat) : Nat :=
  mask32 ((x <<< (n % 32)) ||| (x >>> (32 - n % 32)))

/-- 32-bit rotate right. -/
def rotr32 (x n : Nat) : Nat :=
  mask32 ((x >>> (n % 32)) ||| (x <<< (32 - n % 32)))

theorem rol32_lt (x n : Nat) : rol32 x n < m32 := mask32_lt _

theorem rotr32_lt (x n : Nat) : rotr32 x n < m32 := mask32_lt _

/-- 32-bit complement of a word. -/
def not32 (x : Nat) : Nat := m32 - 1 - x

theorem not32_lt {x : Nat} (h : x < m32) : not32 x < m32 := by
  unfold not32
  omega

/-- Packed cyclic Rule 110 step on 32 cells. -/
def rule110Step32 (state : Nat) : Nat :=
  let left := rotr32 state 1
  let right := rol32 state 1
  mask32 (Nat.xor state right ||| (not32 left &&& state &&& right))

theorem rule110Step32_lt (state : Nat) : rule110Step32 state < m32 :=
  mask32_lt _

/-! ## ReLU and Gaussian step -/

/-- Arithmetic right shift of positive values, zero otherwise. -/
def bipolarRelu (x : Int) (shift : Nat) : Int :=
  if 0 < x then x / (2 ^ shift : Int) else 0

theorem bipolarRelu_bounds (x : Int) (shift : Nat) :
    0 ≤ bipolarRelu x shift ∧ bipolarRelu x shift ≤ absI x := by
  unfold bipolarRelu
  have hp : (0 : Int) < (2 ^ shift : Int) :=
    Int.natCast_pos.mpr (Nat.two_pow_pos shift)
  split
  · constructor
    · exact Int.ediv_nonneg (by omega) (by omega)
    · have := Int.ediv_le_self (2 ^ shift : Int) (by omega : 0 ≤ x)
      rw [absI]
      rw [ite_eq_right (by omega : ¬ x < 0)]
      exact this
  · have h := absI_nonneg x
    omega

/-- Signed 8-bit slice `k` of a 64-bit hash. -/
def byteSlice (hash : Nat) (k : Nat) : Int :=
  signed8 ((hash >>> (8 * k)) &&& 0xFF)

/-- Irwin-Hall sum of four signed byte slices. -/
def gaussSum (hash : Nat) : Int :=
  byteSlice hash 0 + byteSlice hash 1 + byteSlice hash 2 + byteSlice hash 3

theorem gaussSum_bounds (hash : Nat) : -512 ≤ gaussSum hash ∧ gaussSum hash ≤ 508 := by
  have h0 := signed8_bounds (hash &&& 0xFF)
  have h1 := signed8_bounds ((hash >>> 8) &&& 0xFF)
  have h2 := signed8_bounds ((hash >>> 16) &&& 0xFF)
  have h3 := signed8_bounds ((hash >>> 24) &&& 0xFF)
  have hg : gaussSum hash = signed8 (hash &&& 0xFF) + signed8 ((hash >>> 8) &&& 0xFF)
      + signed8 ((hash >>> 16) &&& 0xFF) + signed8 ((hash >>> 24) &&& 0xFF) := rfl
  rw [hg]
  omega

/-- Scaled Gaussian step `floor(s * scale / 256)`. -/
def intGaussianStep (hash : Nat) (scale : Int) : Int :=
  gaussSum hash * scale / 256

end Fiber
