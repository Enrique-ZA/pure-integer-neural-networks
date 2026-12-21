import proofs.Neuron
/-!
# QCA integer stabilizer tableau

Formalizes the GF(2) row algebra of Section 5 of `Latex/QCA.md`: Pauli rows
`(-1)^r Z^z X^x`, symplectic row multiplication, gate actions on the `X`/`Z`
bits and signs, and the measurement step that clears `X_q` through a pivot row.
-/

namespace QCA

/-- A Pauli row `(-1)^r Z^z X^x` on `N` qubits. -/
structure Row (N : Nat) where
  r : Bool
  x : Fin N → Bool
  z : Fin N → Bool

/-- Pointwise XOR of bit functions. -/
def xorFun {N : Nat} (a b : Fin N → Bool) : Fin N → Bool :=
  fun i => xor (a i) (b i)

theorem xorFun_apply {N : Nat} (a b : Fin N → Bool) (i : Fin N) :
    xorFun a b i = xor (a i) (b i) := rfl

theorem xorFun_self {N : Nat} (a : Fin N → Bool) (i : Fin N) :
    xorFun a a i = false := by
  simp [xorFun]

/-- Symplectic product `x_a . z_b` over `GF(2)`. -/
def dotAux {N : Nat} (a b : Fin N → Bool) : List (Fin N) → Bool
  | [] => false
  | i :: is => xor (a i && b i) (dotAux a b is)

/-- Symplectic product over all qubits. -/
def dot {N : Nat} (a b : Fin N → Bool) : Bool := dotAux a b (List.finRange N)

theorem dotAux_comm {N : Nat} (a b : Fin N → Bool) (l : List (Fin N)) :
    dotAux a b l = dotAux b a l := by
  induction l with
  | nil => rfl
  | cons i is ih =>
    simp only [dotAux, ih]
    cases a i <;> cases b i <;> rfl

theorem dot_comm {N : Nat} (a b : Fin N → Bool) : dot a b = dot b a :=
  dotAux_comm a b (List.finRange N)

/-- Row multiplication `g_i <- g_i g_j` with the symplectic phase. -/
def rowsum {N : Nat} (a b : Row N) : Row N :=
  ⟨xor a.r (xor b.r (dot a.x b.z)), xorFun a.x b.x, xorFun a.z b.z⟩

theorem rowsum_r {N : Nat} (a b : Row N) :
    (rowsum a b).r = xor a.r (xor b.r (dot a.x b.z)) := rfl

theorem rowsum_x {N : Nat} (a b : Row N) (i : Fin N) :
    (rowsum a b).x i = xor (a.x i) (b.x i) := rfl

theorem rowsum_z {N : Nat} (a b : Row N) (i : Fin N) :
    (rowsum a b).z i = xor (a.z i) (b.z i) := rfl

theorem rowsum_x_self {N : Nat} (a : Row N) : (rowsum a a).x = fun _ => false := by
  funext i
  simp [rowsum, xorFun]

theorem rowsum_z_self {N : Nat} (a : Row N) : (rowsum a a).z = fun _ => false := by
  funext i
  simp [rowsum, xorFun]

theorem rowsum_r_self {N : Nat} (a : Row N) : (rowsum a a).r = dot a.x a.z := by
  simp [rowsum_r]

/-! ## Gate actions -/

/-- Hadamard on qubit `q`: swap `x` and `z` there, sign from `XZ = iY`. -/
def hGate {N : Nat} (q : Fin N) (a : Row N) : Row N :=
  { r := if a.x q && a.z q then !a.r else a.r
    x := fun i => if i = q then a.z q else a.x i
    z := fun i => if i = q then a.x q else a.z i }

theorem hGate_x_q {N : Nat} (q : Fin N) (a : Row N) : (hGate q a).x q = a.z q := by
  simp [hGate]

theorem hGate_z_q {N : Nat} (q : Fin N) (a : Row N) : (hGate q a).z q = a.x q := by
  simp [hGate]

theorem hGate_x_other {N : Nat} (q : Fin N) (a : Row N) (i : Fin N) (hi : i ≠ q) :
    (hGate q a).x i = a.x i := by
  simp [hGate, hi]

theorem hGate_z_other {N : Nat} (q : Fin N) (a : Row N) (i : Fin N) (hi : i ≠ q) :
    (hGate q a).z i = a.z i := by
  simp [hGate, hi]

theorem hGate_r_of_both {N : Nat} (q : Fin N) (a : Row N)
    (hx : a.x q = true) (hz : a.z q = true) : (hGate q a).r = !a.r := by
  simp [hGate, hx, hz]

/-- Pauli-X on qubit `q`: conjugate the row, flipping the sign where `z_q = 1`. -/
def xGate {N : Nat} (q : Fin N) (a : Row N) : Row N :=
  { a with r := xor a.r (a.z q) }

theorem xGate_r {N : Nat} (q : Fin N) (a : Row N) :
    (xGate q a).r = xor a.r (a.z q) := rfl

theorem xGate_x {N : Nat} (q : Fin N) (a : Row N) : (xGate q a).x = a.x := rfl

theorem xGate_z {N : Nat} (q : Fin N) (a : Row N) : (xGate q a).z = a.z := rfl

/-- Pauli-Z on qubit `q`: sign flips where `x_q = 1`. -/
def zGate {N : Nat} (q : Fin N) (a : Row N) : Row N :=
  { a with r := xor a.r (a.x q) }

theorem zGate_r {N : Nat} (q : Fin N) (a : Row N) :
    (zGate q a).r = xor a.r (a.x q) := rfl

/-- CNOT with control `c` and target `t`. -/
def cnotGate {N : Nat} (c t : Fin N) (a : Row N) : Row N :=
  { r := a.r
    x := fun i => if i = t then xor (a.x t) (a.x c) else a.x i
    z := fun i => if i = c then xor (a.z c) (a.z t) else a.z i }

theorem cnotGate_x_t {N : Nat} (c t : Fin N) (a : Row N) :
    (cnotGate c t a).x t = xor (a.x t) (a.x c) := by
  simp [cnotGate]

theorem cnotGate_x_other {N : Nat} (c t : Fin N) (a : Row N) (i : Fin N) (hi : i ≠ t) :
    (cnotGate c t a).x i = a.x i := by
  simp [cnotGate, hi]

theorem cnotGate_z_c {N : Nat} (c t : Fin N) (a : Row N) :
    (cnotGate c t a).z c = xor (a.z c) (a.z t) := by
  simp [cnotGate]

theorem cnotGate_z_other {N : Nat} (c t : Fin N) (a : Row N) (i : Fin N) (hi : i ≠ c) :
    (cnotGate c t a).z i = a.z i := by
  simp [cnotGate, hi]

theorem cnotGate_involutive {N : Nat} (c t : Fin N) (hct : c ≠ t) (a : Row N) :
    cnotGate c t (cnotGate c t a) = a := by
  cases a with
  | mk r x z =>
    simp only [cnotGate, Row.mk.injEq]
    refine ⟨trivial, ?_, ?_⟩
    · funext i
      by_cases hi : i = t
      · subst hi
        simp only [ite_true]
        rw [ite_eq_right hct, Bool.xor_assoc, Bool.xor_self, Bool.xor_false]
      · simp [hi]
    · funext i
      by_cases hi : i = c
      · subst hi
        simp only [ite_true]
        rw [ite_eq_right (fun h : t = i => hct h.symm), Bool.xor_assoc, Bool.xor_self, Bool.xor_false]
      · simp [hi]

/-! ## Measurement -/

/-- One row-sum with a pivot row when `X_q` is present. -/
def clearPivot {N : Nat} (pivot : Row N) (q : Fin N) (a : Row N) : Row N :=
  if a.x q then rowsum a pivot else a

/-- Measuring qubit `q` with pivot `p` clears `X_q` from the row. -/
theorem clearPivot_x_q {N : Nat} (p q : Fin N) (tab : Fin N → Row N)
    (hp : (tab p).x q = true) (a : Row N) : (clearPivot (tab p) q a).x q = false := by
  unfold clearPivot
  by_cases h : a.x q
  · rw [ite_eq_left h]
    rw [rowsum_x]
    simp [h, hp]
  · rw [ite_eq_right h]
    cases hx : a.x q <;> simp_all

/-- Deterministic readout condition on the destabilizer rows. -/
def deterministic {N : Nat} (destab : List (Row N)) (q : Fin N) : Prop :=
  ∀ a ∈ destab, a.x q = false

theorem deterministic_iff {N : Nat} (destab : List (Row N)) (q : Fin N) :
    deterministic destab q ↔ ∀ a ∈ destab, a.x q = false := Iff.rfl

end QCA
