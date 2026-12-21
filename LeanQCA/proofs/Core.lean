/-!
# Shared integer helpers for the QCA formalization

Pure-integer masks, clipping, FNV-1a hashing, splitmix64, and list folds used
by the QCA perceptron modules. All results stay in Lean 4 core `Init`.
-/

namespace QCA

/-- `2^64`, the word modulus of the source implementation. -/
def m64 : Nat := 2 ^ 64

theorem m64_pos : 0 < m64 := Nat.two_pow_pos 64

/-- Reduction modulo `2^64`. -/
def mask64 (x : Nat) : Nat := x % m64

theorem mask64_lt (x : Nat) : mask64 x < m64 :=
  Nat.mod_lt _ m64_pos

theorem mask64_id {x : Nat} (h : x < m64) : mask64 x = x :=
  Nat.mod_eq_of_lt h

theorem xor_lt_pow2 {a b n : Nat} (ha : a < 2 ^ n) (hb : b < 2 ^ n) :
    Nat.xor a b < 2 ^ n :=
  Nat.xor_lt_two_pow ha hb

/-- FNV-1a offset basis. -/
def fnvInit : Nat := 1469598103934665603

/-- FNV-1a prime. -/
def fnvPrime : Nat := 1099511628211

/-- One FNV-1a byte step. -/
def fnvStep (h b : Nat) : Nat := mask64 (fnvPrime * Nat.xor h b)

theorem fnvStep_lt (h b : Nat) : fnvStep h b < m64 :=
  mask64_lt _

/-- FNV-1a accumulator over a byte list. -/
def fnvAux : Nat → List Nat → Nat
  | acc, [] => acc
  | acc, b :: bs => fnvAux (fnvStep acc b) bs

/-- FNV-1a over a byte list. -/
def fnv (l : List Nat) : Nat := fnvAux fnvInit l

theorem fnvAux_mask_lt (l : List Nat) : ∀ acc : Nat, fnvAux (mask64 acc) l < m64 := by
  induction l with
  | nil => intro acc; exact mask64_lt acc
  | cons b bs ih => intro acc; exact ih (fnvPrime * Nat.xor (mask64 acc) b)

theorem fnvAux_lt (acc : Nat) (l : List Nat) (hacc : acc < m64) :
    fnvAux acc l < m64 := by
  rw [← mask64_id hacc]
  exact fnvAux_mask_lt l acc

theorem fnvInit_lt : fnvInit < m64 := by
  have h : m64 = 2 ^ 32 * 2 ^ 32 := by
    unfold m64
    rw [show (64 : Nat) = 32 + 32 by decide, Nat.pow_add]
  rw [h]
  decide

theorem fnv_lt (l : List Nat) : fnv l < m64 :=
  fnvAux_lt fnvInit l fnvInit_lt

/-- splitmix64 finalizer, with every intermediate reduced modulo `2^64`. -/
def splitmix (x : Nat) : Nat :=
  let a := mask64 (0x9E3779B97F4A7C15 + x)
  let b := mask64 (0xBF58476D1CE4E5B9 * Nat.xor a (a >>> 30))
  let c := mask64 (0x94D049BB133111EB * Nat.xor b (b >>> 27))
  Nat.xor c (c >>> 31)

theorem splitmix_lt (x : Nat) : splitmix x < m64 := by
  unfold splitmix
  exact xor_lt_pow2 (mask64_lt _)
    (Nat.lt_of_le_of_lt (Nat.shiftRight_le _ 31) (mask64_lt _))

/-- Saturating integer clamp to `[lo, hi]`. -/
def clip (lo hi v : Int) : Int := max lo (min hi v)

theorem le_clip (lo hi v : Int) : lo ≤ clip lo hi v :=
  Int.le_max_left _ _

theorem clip_le (lo hi v : Int) (h : lo ≤ hi) : clip lo hi v ≤ hi := by
  unfold clip
  exact Int.max_le.mpr ⟨h, Int.min_le_left _ _⟩

theorem clip_id (lo hi v : Int) (hlo : lo ≤ v) (hhi : v ≤ hi) :
    clip lo hi v = v := by
  unfold clip
  rw [Int.min_eq_right hhi, Int.max_eq_right hlo]

theorem clip_le_max (lo hi v : Int) : clip lo hi v ≤ max lo v := by
  unfold clip
  exact Int.max_le.mpr
    ⟨Int.le_max_left _ _, Int.le_trans (Int.min_le_right _ _) (Int.le_max_right _ _)⟩

/-- Saturating natural clamp to `[lo, hi]`. -/
def clipN (lo hi v : Nat) : Nat := max lo (min hi v)

theorem le_clipN (lo hi v : Nat) : lo ≤ clipN lo hi v :=
  Nat.le_max_left _ _

theorem clipN_le (lo hi v : Nat) (h : lo ≤ hi) : clipN lo hi v ≤ hi :=
  Nat.max_le.mpr ⟨h, Nat.min_le_left _ _⟩

theorem clipN_id (lo hi v : Nat) (hlo : lo ≤ v) (hhi : v ≤ hi) :
    clipN lo hi v = v := by
  unfold clipN
  rw [Nat.min_eq_right hhi, Nat.max_eq_right hlo]

/-- Maximum of a natural-number list (`0` on the empty list). -/
def listMax : List Nat → Nat
  | [] => 0
  | x :: xs => max x (listMax xs)

/-- Minimum of a natural-number list (`0` on the empty list). -/
def listMin : List Nat → Nat
  | [] => 0
  | x :: xs => min x (listMin xs)

theorem le_listMax (x : Nat) (xs : List Nat) (h : x ∈ xs) : x ≤ listMax xs := by
  induction xs with
  | nil => cases h
  | cons y ys ih =>
    rcases List.mem_cons.mp h with hxy | hys
    · subst hxy
      exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih hys) (Nat.le_max_right _ _)

theorem listMin_le (x : Nat) (xs : List Nat) (h : x ∈ xs) : listMin xs ≤ x := by
  induction xs with
  | nil => cases h
  | cons y ys ih =>
    rcases List.mem_cons.mp h with hxy | hys
    · subst hxy
      exact Nat.min_le_left _ _
    · exact Nat.le_trans (Nat.min_le_right _ _) (ih hys)

theorem listMin_le_listMax (xs : List Nat) (h : xs ≠ []) :
    listMin xs ≤ listMax xs := by
  cases xs with
  | nil => exact absurd rfl h
  | cons x xs =>
    exact Nat.le_trans (listMin_le x (x :: xs) (List.mem_cons_self ..))
      (le_listMax x (x :: xs) (List.mem_cons_self ..))

/-- Sum of an integer list. -/
def sumInt : List Int → Int
  | [] => 0
  | x :: xs => x + sumInt xs

theorem sumInt_append (l1 l2 : List Int) :
    sumInt (l1 ++ l2) = sumInt l1 + sumInt l2 := by
  induction l1 with
  | nil => simp [sumInt]
  | cons x xs ih => simp [sumInt, ih, Int.add_assoc]

/-- Boolean parity of a list of bits. -/
def parity : List Bool → Bool
  | [] => false
  | b :: bs => xor b (parity bs)

theorem parity_append (l1 l2 : List Bool) :
    parity (l1 ++ l2) = xor (parity l1) (parity l2) := by
  induction l1 with
  | nil => simp [parity]
  | cons b bs ih =>
    simp only [List.cons_append, parity, ih]
    cases b <;> cases parity bs <;> cases parity l2 <;> rfl

end QCA
