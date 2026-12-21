import proofs.Rule110
/-!
# QCA amplitudes, gates, measurement metrics, and DFT3

Formalizes the exact integer content of Sections 2 and 3 of `Latex/QCA.md`:
Hadamard and Pauli gates on integer amplitude pairs, norm scaling, the exact
Eisenstein-integer orthogonality of the 3-mode beam splitter, integer
probabilities and coherence, and the reservoir feature-map length.
-/

namespace QCA

/-! ## Integer two-component amplitudes -/

/-- Two signed integer amplitudes. -/
structure Amp where
  a0 : Int
  a1 : Int

/-- Squared norm `a0^2 + a1^2`. -/
def ampNormSq (v : Amp) : Int := v.a0 * v.a0 + v.a1 * v.a1

/-- Hadamard gate on one amplitude pair (an extra `sqrt 2` factor is tracked
by the scale in the exact strand encoding). -/
def hadamard (v : Amp) : Amp := ⟨v.a0 + v.a1, v.a0 - v.a1⟩

theorem hadamard_normSq (v : Amp) : ampNormSq (hadamard v) = 2 * ampNormSq v := by
  unfold ampNormSq hadamard
  grind

/-- Pauli-X swaps the two components. -/
def pauliX (v : Amp) : Amp := ⟨v.a1, v.a0⟩

theorem pauliX_normSq (v : Amp) : ampNormSq (pauliX v) = ampNormSq v := by
  unfold ampNormSq pauliX
  grind

/-- Integer rotation `[[cos,-sin],[sin,cos]]`. -/
def rotate (cos sin : Int) (v : Amp) : Amp :=
  ⟨cos * v.a0 - sin * v.a1, sin * v.a0 + cos * v.a1⟩

theorem rotate_normSq (cos sin : Int) (v : Amp) (h : cos * cos + sin * sin = 1) :
    ampNormSq (rotate cos sin v) = ampNormSq v := by
  unfold ampNormSq rotate
  grind

/-- Quarter-turn phase gate `(a0,a1) -> (-a1,a0)`. -/
def phase90 (v : Amp) : Amp := ⟨-v.a1, v.a0⟩

theorem phase90_normSq (v : Amp) : ampNormSq (phase90 v) = ampNormSq v := by
  unfold ampNormSq phase90
  grind

/-! ## Integer probabilities and coherence -/

/-- Nonnegative amplitude pair. -/
structure AmpN where
  a0 : Nat
  a1 : Nat

def totalN (v : AmpN) : Nat := v.a0 * v.a0 + v.a1 * v.a1

theorem a1_sq_le_total (v : AmpN) : v.a1 * v.a1 ≤ totalN v := by
  unfold totalN
  exact Nat.le_add_left _ _

/-- Outcome probability in permille, `floor(1000 a1^2 / total)`. -/
def permille (v : AmpN) : Nat :=
  if totalN v = 0 then 0 else 1000 * (v.a1 * v.a1) / totalN v

theorem permille_le_1000 (v : AmpN) : permille v ≤ 1000 := by
  unfold permille
  by_cases h : totalN v = 0
  · simp [h]
  · have hpos : 0 < totalN v := Nat.pos_of_ne_zero h
    rw [ite_eq_right h]
    have hle : 1000 * (v.a1 * v.a1) ≤ totalN v * 1000 := by
      rw [Nat.mul_comm (totalN v)]
      exact Nat.mul_le_mul_left _ (a1_sq_le_total v)
    exact Nat.div_le_of_le_mul hle

theorem permille_lt_1000 (v : AmpN) (h0 : v.a0 ≠ 0) : permille v < 1000 := by
  unfold permille
  have hpos : 0 < totalN v := by
    unfold totalN
    exact Nat.lt_of_lt_of_le (Nat.mul_pos (Nat.pos_of_ne_zero h0) (Nat.pos_of_ne_zero h0))
      (Nat.le_add_right _ _)
  rw [ite_eq_right (by omega : ¬ totalN v = 0)]
  apply (Nat.div_lt_iff_lt_mul hpos).mpr
  have hlt : v.a1 * v.a1 < totalN v := by
    unfold totalN
    have : 0 < v.a0 * v.a0 := Nat.mul_pos (Nat.pos_of_ne_zero h0) (Nat.pos_of_ne_zero h0)
    omega
  exact Nat.mul_lt_mul_of_pos_left (k := 1000) hlt (by decide)

/-- Integer threshold bit `[2 a1^2 > total]`. -/
def bitN (v : AmpN) : Bool := decide (totalN v < 2 * (v.a1 * v.a1))

theorem bitN_iff (v : AmpN) : bitN v = true ↔ totalN v < 2 * (v.a1 * v.a1) := by
  simp [bitN]

theorem bitN_iff_half (v : AmpN) :
    bitN v = true ↔ 2 * (v.a1 * v.a1) > totalN v := by
  rw [bitN_iff]

/-- Coherence on the `1024` scale, `floor(2048 a0 a1 / total)`. -/
def coherence1024 (v : AmpN) : Nat :=
  if totalN v = 0 then 0 else 2048 * (v.a0 * v.a1) / totalN v

theorem two_mul_mul_le_total (v : AmpN) : 2 * (v.a0 * v.a1) ≤ totalN v := by
  unfold totalN
  have hsq : (0:Int) ≤ ((v.a0:Int) - v.a1)^2 := Int.sq_nonneg _
  grind

theorem coherence1024_le (v : AmpN) : coherence1024 v ≤ 1024 := by
  unfold coherence1024
  by_cases h : totalN v = 0
  · simp [h]
  · have hpos : 0 < totalN v := Nat.pos_of_ne_zero h
    rw [ite_eq_right (by omega : ¬ totalN v = 0)]
    have hmul : 2048 * (v.a0 * v.a1) ≤ totalN v * 1024 := by
      have h2 := two_mul_mul_le_total v
      have h := Nat.mul_le_mul_right 1024 h2
      calc 2048 * (v.a0 * v.a1) = (2 * 1024) * (v.a0 * v.a1) := by
            rw [show 2048 = 2 * 1024 by decide]
        _ = (2 * (v.a0 * v.a1)) * 1024 := by ac_rfl
        _ ≤ totalN v * 1024 := h
    exact Nat.div_le_of_le_mul hmul

/-! ## Reservoir feature map -/

/-- Thresholded triple feature coordinates `(site, edge, coherence)`. -/
def feature3 (P Q Coh : List Nat) : List Nat :=
  P.map (fun p => if 512 ≤ p then 1 else 0) ++
  Q.map (fun q => if 512 ≤ q then 1 else 0) ++
  Coh.map (fun c => if 256 ≤ c then 1 else 0)

theorem feature3_length (P Q Coh : List Nat) :
    (feature3 P Q Coh).length = P.length + Q.length + Coh.length := by
  simp [feature3, Nat.add_assoc]

theorem feature3_length_three (P Q Coh : List Nat) (N : Nat)
    (hP : P.length = N) (hQ : Q.length = N) (hC : Coh.length = N) :
    (feature3 P Q Coh).length = 3 * N := by
  rw [feature3_length, hP, hQ, hC]
  omega

/-! ## Eisenstein integers and the DFT3 beam splitter -/

/-- Eisenstein integer `re + im * W` with `W^2 + W + 1 = 0`. -/
structure Eisen where
  re : Int
  im : Int
  deriving DecidableEq, Repr

def eAdd (u v : Eisen) : Eisen := ⟨u.re + v.re, u.im + v.im⟩

def eNeg (u : Eisen) : Eisen := ⟨-u.re, -u.im⟩

/-- Multiplication with `W^2 = -1 - W`. -/
def eMul (u v : Eisen) : Eisen :=
  ⟨u.re * v.re - u.im * v.im, u.re * v.im + u.im * v.re - u.im * v.im⟩

/-- Complex conjugation `W -> W^2 = -1 - W`. -/
def eConj (u : Eisen) : Eisen := ⟨u.re - u.im, -u.im⟩

/-- Norm `a^2 - a b + b^2 = |a + bW|^2`. -/
def eNorm (u : Eisen) : Int := u.re * u.re - u.re * u.im + u.im * u.im

theorem eNorm_mul (u v : Eisen) : eNorm (eMul u v) = eNorm u * eNorm v := by
  unfold eNorm eMul
  grind

def W3 : Eisen := ⟨0, 1⟩

def W3sq : Eisen := ⟨-1, -1⟩

theorem W3_add_W3sq : eAdd W3 W3sq = ⟨-1, 0⟩ := by decide

theorem W3_cube : eMul (eMul W3 W3) W3 = ⟨1, 0⟩ := by decide

/-- The unscaled 3-mode DFT matrix `G` (the beam splitter is `G / sqrt 3`). -/
def G (i j : Nat) : Eisen :=
  match i, j with
  | 0, _ => ⟨1, 0⟩
  | _, 0 => ⟨1, 0⟩
  | 1, 1 => W3
  | 1, _ => W3sq
  | _, 1 => W3sq
  | _, _ => W3

/-- Adjoint `G^dagger`. -/
def Gdag (i j : Nat) : Eisen := eConj (G j i)

def matMul3 (A B : Nat → Nat → Eisen) (i j : Nat) : Eisen :=
  (List.range 3).foldl (fun acc k => eAdd acc (eMul (A i k) (B k j))) ⟨0, 0⟩

/-- Entrywise `G G^dagger = 3 I`, i.e. the beam splitter `G/sqrt 3` is unitary.
    All nine entries are checked exactly in the Eisenstein integers. -/
theorem DFT3_orthogonality :
    matMul3 G Gdag 0 0 = ⟨3, 0⟩ ∧ matMul3 G Gdag 0 1 = ⟨0, 0⟩ ∧
    matMul3 G Gdag 0 2 = ⟨0, 0⟩ ∧ matMul3 G Gdag 1 0 = ⟨0, 0⟩ ∧
    matMul3 G Gdag 1 1 = ⟨3, 0⟩ ∧ matMul3 G Gdag 1 2 = ⟨0, 0⟩ ∧
    matMul3 G Gdag 2 0 = ⟨0, 0⟩ ∧ matMul3 G Gdag 2 1 = ⟨0, 0⟩ ∧
    matMul3 G Gdag 2 2 = ⟨3, 0⟩ := by
  decide

end QCA
