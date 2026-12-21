import proofs.Amplitudes
/-!
# QCA integer strand lattice

Formalizes the exact integer content of Section 4 of `Latex/QCA.md`: the
flat address-key bijection, amplitudes encoded as integers over `sqrt 2` scales,
marginal probabilities and thresholds, Hadamard/Pauli actions, entangling norm
multiplication, memory counts, and exact cumulative-square sampling.
-/

namespace QCA

/-! ## Address keys -/

/-- A lattice address: a site or a half-step edge. -/
inductive Addr where
  | site : Nat → Addr
  | edge : Nat → Addr
  deriving DecidableEq, Repr

/-- Flat key: `2i` for site `i`, `2i+1` for edge `i`. -/
def keyOf : Addr → Nat
  | Addr.site i => 2 * i
  | Addr.edge i => 2 * i + 1

/-- Index half of a flat key. -/
def keyIndex (k : Nat) : Nat := k / 2

/-- Whether a flat key denotes an edge. -/
def keyIsEdge (k : Nat) : Bool := k % 2 == 1

/-- Address decoded from a flat key. -/
def keyAddr (k : Nat) : Addr :=
  if k % 2 = 1 then Addr.edge (k / 2) else Addr.site (k / 2)

theorem keyOf_site (i : Nat) : keyOf (Addr.site i) = 2 * i := rfl

theorem keyOf_edge (i : Nat) : keyOf (Addr.edge i) = 2 * i + 1 := rfl

theorem site_keyIndex (i : Nat) : keyIndex (keyOf (Addr.site i)) = i := by
  simp [keyIndex, keyOf, Nat.mul_div_right _ (by decide : 0 < 2)]

theorem edge_keyIndex (i : Nat) : keyIndex (keyOf (Addr.edge i)) = i := by
  have hd : (2 * i + 1) / 2 = i := by omega
  simp [keyIndex, keyOf, hd]

theorem keyAddr_keyOf (a : Addr) : keyAddr (keyOf a) = a := by
  cases a with
  | site i =>
    have hd : (2 * i) / 2 = i := Nat.mul_div_right i (by decide : 0 < 2)
    simp [keyAddr, keyOf, hd]
  | edge i =>
    have hm : (2 * i + 1) % 2 = 1 := by omega
    have hd : (2 * i + 1) / 2 = i := by omega
    simp [keyAddr, keyOf, hm, hd]

theorem keyOf_keyAddr (k : Nat) : keyOf (keyAddr k) = k := by
  unfold keyAddr
  have hdiv : 2 * (k / 2) + k % 2 = k := Nat.div_add_mod k 2
  rcases Nat.mod_two_eq_zero_or_one k with h | h
  · rw [ite_eq_right (by omega : ¬ k % 2 = 1)]
    simp only [keyOf]
    omega
  · rw [ite_eq_left h]
    simp only [keyOf]
    omega

theorem keyIsEdge_keyOf (a : Addr) :
    keyIsEdge (keyOf a) =
      (match a with | Addr.site _ => false | Addr.edge _ => true) := by
  cases a with
  | site i =>
    have h : (2 * i) % 2 = 0 := Nat.mul_mod_right 2 i
    simp [keyIsEdge, keyOf, h]
  | edge i =>
    have h : (2 * i + 1) % 2 = 1 := by omega
    simp [keyIsEdge, keyOf, h]

/-! ## Exact amplitude encoding -/

/-- `(a0,a1,s)` is the physical pair `(a0,a1) / sqrt 2^s`. -/
structure Enc where
  a0 : Int
  a1 : Int
  s : Nat

/-- Numerator of the squared physical norm, `a0^2 + a1^2`. -/
def encNum (e : Enc) : Int := e.a0 * e.a0 + e.a1 * e.a1

/-- Hadamard: integer part `(a0+a1, a0-a1)` with one more `sqrt 2`. -/
def hadamardEnc (e : Enc) : Enc := ⟨e.a0 + e.a1, e.a0 - e.a1, e.s + 1⟩

theorem hadamardEnc_num (e : Enc) : encNum (hadamardEnc e) = 2 * encNum e := by
  unfold encNum hadamardEnc
  grind

theorem hadamardEnc_scale (e : Enc) : (hadamardEnc e).s = e.s + 1 := rfl

/-- Pauli-X swaps the two components. -/
def pauliXEnc (e : Enc) : Enc := ⟨e.a1, e.a0, e.s⟩

theorem pauliXEnc_num (e : Enc) : encNum (pauliXEnc e) = encNum e := by
  unfold encNum pauliXEnc
  grind

/-- One scale-reduction step: divide an even numerator by two and the scale by two. -/
def reduceEnc (e : Enc) : Enc := ⟨e.a0 / 2, e.a1 / 2, e.s - 2⟩

theorem reduceEnc_num {e : Enc} (h0 : e.a0 % 2 = 0) (h1 : e.a1 % 2 = 0) :
    encNum (reduceEnc e) * 4 = encNum e := by
  have e0 : e.a0 / 2 * 2 = e.a0 := Int.ediv_mul_cancel_of_emod_eq_zero h0
  have e1 : e.a1 / 2 * 2 = e.a1 := Int.ediv_mul_cancel_of_emod_eq_zero h1
  unfold encNum reduceEnc
  grind

/-! ## Strand states -/

/-- A pair state: four signed amplitudes and a scale. -/
structure StrandState where
  a00 : Int
  a01 : Int
  a10 : Int
  a11 : Int
  s : Nat

/-- Total squared numerator. -/
def strandTotal (st : StrandState) : Int :=
  st.a00 * st.a00 + st.a01 * st.a01 + st.a10 * st.a10 + st.a11 * st.a11

/-- Marginal numerator of outcome `1` at endpoint `a`. -/
def margA1 (st : StrandState) : Int := st.a10 * st.a10 + st.a11 * st.a11

/-- Marginal numerator of outcome `1` at endpoint `b`. -/
def margB1 (st : StrandState) : Int := st.a01 * st.a01 + st.a11 * st.a11

/-- Parity numerator: both endpoints equal in the `00` and `11` branches. -/
def paritySame (st : StrandState) : Int := st.a00 * st.a00 + st.a11 * st.a11

theorem mul_self_nonneg (x : Int) : 0 ≤ x * x := by
  have h2 : x ^ 2 = x * x := by
    rw [show (2 : Nat) = 1 + 1 from rfl, Int.pow_succ, Int.pow_one]
  have h : 0 ≤ x ^ 2 := Int.sq_nonneg x
  rwa [h2] at h

theorem margA1_le_total (st : StrandState) : margA1 st ≤ strandTotal st := by
  unfold margA1 strandTotal
  have h : 0 ≤ st.a00 * st.a00 + st.a01 * st.a01 := by
    have h0 := mul_self_nonneg st.a00
    have h1 := mul_self_nonneg st.a01
    omega
  omega

/-- Integer threshold bit `[2 n1 > total]`. -/
def intBit (n1 total : Nat) : Bool := decide (total < 2 * n1)

/-- Superposed `[0 < n1 < total]`. -/
def isSuperposedInt (n1 total : Nat) : Bool := decide (0 < n1 ∧ n1 < total)

/-- Hadamard on endpoint `a` of a strand. -/
def hadamardA (st : StrandState) : StrandState :=
  ⟨st.a00 + st.a10, st.a01 + st.a11, st.a00 - st.a10, st.a01 - st.a11, st.s + 1⟩

theorem hadamardA_total (st : StrandState) :
    strandTotal (hadamardA st) = 2 * strandTotal st := by
  unfold strandTotal hadamardA
  grind

/-- Hadamard on endpoint `b` of a strand. -/
def hadamardB (st : StrandState) : StrandState :=
  ⟨st.a00 + st.a01, st.a00 - st.a01, st.a10 + st.a11, st.a10 - st.a11, st.s + 1⟩

theorem hadamardB_total (st : StrandState) :
    strandTotal (hadamardB st) = 2 * strandTotal st := by
  unfold strandTotal hadamardB
  grind

/-- Pauli-X on endpoint `a`. -/
def pauliXA (st : StrandState) : StrandState :=
  ⟨st.a10, st.a11, st.a00, st.a01, st.s⟩

theorem pauliXA_total (st : StrandState) : strandTotal (pauliXA st) = strandTotal st := by
  unfold strandTotal pauliXA
  grind

/-- Tensor product of two free addresses, scales added. -/
def entangle (e f : Enc) : StrandState :=
  ⟨e.a0 * f.a0, e.a0 * f.a1, e.a1 * f.a0, e.a1 * f.a1, e.s + f.s⟩

theorem entangle_total (e f : Enc) :
    strandTotal (entangle e f) = encNum e * encNum f := by
  unfold strandTotal entangle encNum
  grind

/-! ## Memory bounds -/

/-- Stored integers for `N` addresses and `S` strands. -/
def storedInts (N S : Nat) : Nat := 4 * N + 4 * S

/-- Amplitudes of a full complex statevector on `N` sites and `N` edges. -/
def fullStatevector (N : Nat) : Nat := 2 ^ (2 * N)

theorem eight_mul_lt_two_pow_two_mul (N : Nat) (h : 3 ≤ N) : 8 * N < 2 ^ (2 * N) := by
  have hN : N < 2 ^ N := Nat.lt_two_pow_self
  have hle : N + 3 ≤ 2 * N := by omega
  have h8 : 8 * N < 8 * 2 ^ N := Nat.mul_lt_mul_of_pos_left hN (by decide)
  have hpow : 8 * 2 ^ N = 2 ^ (N + 3) := by
    rw [show (8 : Nat) = 2 ^ 3 by decide, Nat.mul_comm, ← Nat.pow_add]
  rw [hpow] at h8
  exact Nat.lt_of_lt_of_le h8 (Nat.pow_le_pow_right (by decide) hle)

theorem storedInts_lt_full (N S : Nat) (hS : S ≤ N) (hN : 3 ≤ N) :
    storedInts N S < fullStatevector N := by
  unfold storedInts fullStatevector
  have h8 := eight_mul_lt_two_pow_two_mul N hN
  omega

/-! ## Exact cumulative-square sampling -/

/-- Sum of a natural-number list. -/
def listSum : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSum xs

/-- If `r` is below the total weight, some proper prefix already exceeds `r`. -/
theorem exists_prefix_sum_gt (l : List Nat) (r : Nat) (h : r < listSum l) :
    ∃ k, k < l.length ∧ r < listSum (l.take (k + 1)) := by
  induction l generalizing r with
  | nil => simp [listSum] at h
  | cons x xs ih =>
    by_cases hx : r < x
    · exact ⟨0, by simp, by simpa [listSum] using hx⟩
    · have hxle : x ≤ r := Nat.le_of_not_gt hx
      have htail : r - x < listSum xs := by
        simp [listSum] at h
        omega
      obtain ⟨k, hk, hkr⟩ := ih (r - x) htail
      refine ⟨k + 1, by simp [hk], ?_⟩
      rw [List.take_succ_cons, listSum]
      omega

end QCA
