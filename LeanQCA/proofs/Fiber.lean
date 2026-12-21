import proofs.Strand
/-!
# QCA fibre lattice layout and fibre reservoir features

Formalizes the combinatorial content of Sections 6 and 7 of `Latex/QCA.md`:
flat qubit indexing, fibre decomposition, the 2-D view round trip, the fibre
count clamp, the ternary readout code, memory counts, and the length of the
fibre-reservoir feature map.
-/

namespace QCA

/-! ## Flat indexing -/

/-- Even flat index is a site, odd is an edge. -/
def addrOfQubit (q : Nat) : Addr :=
  if q % 2 = 1 then Addr.edge (q / 2) else Addr.site (q / 2)

/-- Flat qubit index of an address. -/
def qubitOfAddr : Addr → Nat := keyOf

theorem addrOfQubit_qubitOfAddr (a : Addr) : addrOfQubit (qubitOfAddr a) = a :=
  keyAddr_keyOf a

theorem qubitOfAddr_addrOfQubit (q : Nat) : qubitOfAddr (addrOfQubit q) = q :=
  keyOf_keyAddr q

/-- Fibre of a flat qubit. -/
def fiberOf (F q : Nat) : Nat := q % F

/-- Position of a flat qubit inside its fibre. -/
def fiberPosition (F q : Nat) : Nat := q / F

/-- All flat qubits below `n` that belong to fibre `f`. -/
def fiberQubits (F f n : Nat) : List Nat :=
  (List.range n).filter (fun q => q % F = f)

theorem mem_fiberQubits {F f n q : Nat} :
    q ∈ fiberQubits F f n ↔ q < n ∧ q % F = f := by
  simp [fiberQubits]

theorem fiberQubits_nodup (F f n : Nat) : (fiberQubits F f n).Nodup := by
  unfold fiberQubits
  exact List.Pairwise.filter _ List.nodup_range

/-- 2-D row/column view of a flat index. -/
def flat2d (C q : Nat) : Nat × Nat := (q / C, q % C)

theorem flat2d_roundtrip (C q : Nat) :
    (flat2d C q).1 * C + (flat2d C q).2 = q := by
  unfold flat2d
  rw [Nat.mul_comm]
  exact Nat.div_add_mod q C

/-- Fibre count clamp `max 1 (min F (2N))`. -/
def clampF (F N : Nat) : Nat := max 1 (min F (2 * N))

theorem clampF_bounds (F N : Nat) (hN : 0 < N) :
    1 ≤ clampF F N ∧ clampF F N ≤ 2 * N := by
  unfold clampF
  constructor
  · exact Nat.le_max_left _ _
  · exact Nat.max_le.mpr ⟨by omega, Nat.min_le_right _ _⟩

/-! ## Ternary readout code -/

/-- Code `0` = deterministic `0`, `1` = deterministic `1`, `2` = superposed. -/
def p1Code (det bit : Bool) : Nat :=
  if det then if bit then 1 else 0 else 2

theorem p1Code_cases (det bit : Bool) :
    p1Code det bit = 0 ∨ p1Code det bit = 1 ∨ p1Code det bit = 2 := by
  cases det <;> cases bit <;> simp [p1Code]

theorem p1Code_le_two (det bit : Bool) : p1Code det bit ≤ 2 := by
  rcases p1Code_cases det bit with h | h | h <;> omega

theorem p1Code_eq_zero_iff (det bit : Bool) :
    p1Code det bit = 0 ↔ det = true ∧ bit = false := by
  cases det <;> cases bit <;> simp [p1Code]

theorem p1Code_eq_one_iff (det bit : Bool) :
    p1Code det bit = 1 ↔ det = true ∧ bit = true := by
  cases det <;> cases bit <;> simp [p1Code]

theorem p1Code_eq_two_iff (det bit : Bool) :
    p1Code det bit = 2 ↔ det = false := by
  cases det <;> cases bit <;> simp [p1Code]

/-! ## Memory counts -/

/-- Six 64-bit words per qubit (`2N` qubits). -/
def stateWords (N : Nat) : Nat := 6 * (2 * N)

/-- Amplitudes of a full statevector on `2N` qubits. -/
def fullAmplitudes (N : Nat) : Nat := 2 ^ (2 * N)

theorem twelve_mul_lt_two_pow_two_mul (N : Nat) (hN : 3 ≤ N) :
    12 * N < 2 ^ (2 * N) := by
  by_cases h3 : N = 3
  · subst h3
    decide
  · have h4 : 4 ≤ N := by omega
    have hN' : N < 2 ^ N := Nat.lt_two_pow_self
    have h1 : 12 * N < 16 * N := by omega
    have h2 : 16 * N ≤ 16 * 2 ^ N := Nat.mul_le_mul_left 16 (Nat.le_of_lt hN')
    have h3' : 16 * 2 ^ N = 2 ^ (N + 4) := by
      rw [show (16 : Nat) = 2 ^ 4 by decide, ← Nat.pow_add]
      congr 1
      omega
    have h4' : 2 ^ (N + 4) ≤ 2 ^ (2 * N) := Nat.pow_le_pow_right (by decide) (by omega)
    exact Nat.lt_of_lt_of_le (Nat.lt_of_lt_of_le h1 h2)
      (Nat.le_trans (Nat.le_of_eq h3') h4')

theorem stateWords_lt_full (N : Nat) (hN : 3 ≤ N) : stateWords N < fullAmplitudes N := by
  unfold stateWords fullAmplitudes
  have h := twelve_mul_lt_two_pow_two_mul N hN
  omega

/-! ## Fibre reservoir feature map -/

/-- Concatenation of the six feature blocks of Section 7. -/
def fiberFeatures (site edge both xorS xorE parities : List Nat) : List Nat :=
  site ++ edge ++ both ++ xorS ++ xorE ++ parities

theorem fiberFeatures_length (site edge both xorS xorE parities : List Nat)
    (N F : Nat) (hs : site.length = N) (he : edge.length = N)
    (hb : both.length = N) (hxs : xorS.length = N / 2)
    (hxe : xorE.length = N / 2) (hp : parities.length = F) :
    (fiberFeatures site edge both xorS xorE parities).length =
      3 * N + 2 * (N / 2) + F := by
  unfold fiberFeatures
  rw [List.length_append, List.length_append, List.length_append,
    List.length_append, List.length_append, hs, he, hb, hxs, hxe, hp]
  omega

theorem fiberFeatures_length_even (site edge both xorS xorE parities : List Nat)
    (N F : Nat) (hN : N % 2 = 0) (hs : site.length = N) (he : edge.length = N)
    (hb : both.length = N) (hxs : xorS.length = N / 2)
    (hxe : xorE.length = N / 2) (hp : parities.length = F) :
    (fiberFeatures site edge both xorS xorE parities).length = 4 * N + F := by
  rw [fiberFeatures_length site edge both xorS xorE parities N F hs he hb hxs hxe hp]
  have h2 : N / 2 + N / 2 = N := by omega
  omega

/-- Deterministic sampling hash: FNV-1a of the input bits, bounded by `2^64`. -/
def samplingHash (bits : List Nat) : Nat := fnv bits

theorem samplingHash_lt (bits : List Nat) : samplingHash bits < m64 :=
  fnv_lt bits

end QCA
