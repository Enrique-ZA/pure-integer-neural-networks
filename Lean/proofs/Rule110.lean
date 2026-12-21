import proofs.ByteAlphabet
/-!
# 64-cell Rule 110 engine

Formalizes the pure-integer 64-cell periodic Rule 110 primitives matching
`Source/ca110_perceptron.py` and the imported `ca110_cross_pollinate.py`
operators `BACKGROUND_64`, `rotl64`, and `ca_step_64`.
-/


namespace CA110

/-- Elementary Cellular Automaton Rule 110 local transition. -/
def rule (l c r : Bool) : Bool :=
  (c ^^ r) || (!l && c)

theorem rule_truth_table (l c r : Bool) :
    rule l c r = (110 : Nat).testBit (4 * l.toNat + 2 * c.toNat + r.toNat) := by
  cases l <;> cases c <;> cases r <;> rfl

/-- Bit-packed 64-cell Rule 110 step. -/
def caStep64 (s : Word) : Word :=
  let l := s.rotateRight 1
  let r := s.rotateLeft 1
  (s ^^^ r) ||| ((~~~l) &&& s)

/-- MSB-first cell indexing matching `bits_to_int` / `ca_step_64`. -/
def cell (s : Word) (i : Fin 64) : Bool := s.getMsbD i.val

def leftIndex (i : Fin 64) : Fin 64 := ⟨(i.val + 63) % 64, by omega⟩

def rightIndex (i : Fin 64) : Fin 64 := ⟨(i.val + 1) % 64, by omega⟩

def caStep (cells : Fin 64 → Bool) (i : Fin 64) : Bool :=
  rule (cells (leftIndex i)) (cells i) (cells (rightIndex i))

theorem caStep64_equiv (s : Word) (i : Fin 64) :
    cell (caStep64 s) i = caStep (cell s) i := by
  have hi := i.isLt
  have hl := (leftIndex i).isLt
  have hr := (rightIndex i).isLt
  simp only [caStep, cell, BitVec.getMsbD_eq_getLsbD, hi, hl, hr, decide_true,
    Bool.true_and, caStep64, BitVec.getLsbD_or, BitVec.getLsbD_and,
    BitVec.getLsbD_xor, BitVec.getLsbD_not]
  have hbit : 64 - 1 - i.val < 64 := by omega
  rw [BitVec.getLsbD_rotateRight_of_lt (by decide),
    BitVec.getLsbD_rotateLeft_of_le (by decide)]
  simp only [hbit, decide_true, Bool.true_and, leftIndex, rightIndex, rule]
  have leftEq :
      (if 64 - 1 - i.val < 64 - 1 then s.getLsbD (1 + (64 - 1 - i.val))
        else s.getLsbD (64 - 1 - i.val - (64 - 1))) =
        s.getLsbD (64 - 1 - (i.val + 63) % 64) := by
    split <;> congr 1 <;> omega
  have rightEq :
      (if 64 - 1 - i.val < 1 then s.getLsbD (63 + (64 - 1 - i.val))
        else s.getLsbD (64 - 1 - i.val - 1)) =
        s.getLsbD (64 - 1 - (i.val + 1) % 64) := by
    split <;> congr 1 <;> omega
  rw [leftEq, rightEq]

theorem caStep64_iterate_equiv (s : Word) (steps : Nat) :
    cell (Nat.repeat caStep64 steps s) = Nat.repeat caStep steps (cell s) := by
  induction steps generalizing s with
  | zero => rfl
  | succ steps ih =>
    change cell (caStep64 (Nat.repeat caStep64 steps s)) =
      caStep (Nat.repeat caStep steps (cell s))
    rw [← ih]
    exact funext (caStep64_equiv _)

/-- Exact 64-bit left rotation (`rotl64` in Python). -/
def rotl64 (v : Word) (s : Nat) : Word :=
  v.rotateLeft (s % 64)

theorem rotl64_zero (v : Word) : rotl64 v 0 = v := by
  unfold rotl64
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp [hi]

theorem rotl64_64 (v : Word) : rotl64 v 64 = v :=
  rotl64_zero v

theorem rotl64_rotateRight_inv (v : Word) (s : Nat) :
    (rotl64 v s).rotateRight (s % 64) = v := by
  unfold rotl64
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  generalize hk : s % 64 = k
  have hk_lt : k < 64 := hk ▸ Nat.mod_lt s (by decide)
  rw [BitVec.getLsbD_rotateRight_of_lt hk_lt]
  split
  · rw [BitVec.getLsbD_rotateLeft_of_le hk_lt]
    have h1 : ¬ (k + i < k) := by omega
    have h2 : k + i < 64 := by omega
    simp [h1, h2]
  · simp only [hi, decide_true, Bool.true_and]
    rw [BitVec.getLsbD_rotateLeft_of_le hk_lt]
    have h1 : i - (64 - k) < k := by omega
    simp only [h1, ↓reduceIte]
    congr 1
    omega

/-- Rule 110 background ether constant `BACKGROUND_64`. -/
def background64 : Word := BitVec.ofNat 64 0x2f2d90a69a5bd6d3

/-- Exact `ca_step_64(x, steps) = G^steps(x)`. -/
def caRepeat : Nat → Word → Word
  | 0, x => x
  | n + 1, x => caStep64 (caRepeat n x)

theorem caRepeat_zero (x : Word) : caRepeat 0 x = x := rfl

theorem caRepeat_add (a b : Nat) (x : Word) :
    caRepeat (a + b) x = caRepeat a (caRepeat b x) := by
  induction a generalizing x with
  | zero => rw [Nat.zero_add, caRepeat_zero]
  | succ a ih =>
    have h : a + 1 + b = a + b + 1 := by omega
    rw [h]
    simp only [caRepeat]
    rw [ih]

/-- Exact pure-integer 64-bit population count (`int.bit_count()`). -/
def popcountN : Nat → Word → Nat
  | 0, _ => 0
  | k + 1, x => (if x.getLsbD k then 1 else 0) + popcountN k x

def popcount64 (x : Word) : Nat := popcountN 64 x

theorem popcountN_le (k : Nat) (x : Word) : popcountN k x ≤ k := by
  induction k with
  | zero => simp [popcountN]
  | succ k ih =>
    simp only [popcountN]
    split <;> omega

theorem popcount64_le (x : Word) : popcount64 x ≤ 64 :=
  popcountN_le 64 x

theorem popcountN_xor_triangle (k : Nat) (x y z : Word) :
    popcountN k (x ^^^ z) ≤ popcountN k (x ^^^ y) + popcountN k (y ^^^ z) := by
  induction k with
  | zero => simp [popcountN]
  | succ k ih =>
    simp only [popcountN, BitVec.getLsbD_xor]
    cases x.getLsbD k <;> cases y.getLsbD k <;> cases z.getLsbD k <;> simp <;> omega

theorem popcount64_xor_triangle (x y z : Word) :
    popcount64 (x ^^^ z) ≤ popcount64 (x ^^^ y) + popcount64 (y ^^^ z) :=
  popcountN_xor_triangle 64 x y z

end CA110
