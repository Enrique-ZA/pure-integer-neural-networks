import proofs.Perceptron
/-!
# QCA half-step fibre lattice and upgraded reservoir

Formalizes the integer metrics of Sections 10 and 11 of `Latex/QCA.md`:
probability/coherence/confidence on the `1024` scale, amplitude rescaling,
tri-state loading, weave and interference bounds, readout, and the upgraded
reservoir feature length and mean confidence.
-/

namespace QCA

/-! ## Integer metrics -/

/-- Nonnegative amplitude pair. -/
structure Pair where
  a0 : Nat
  a1 : Nat

def pairTotal (v : Pair) : Nat := v.a0 * v.a0 + v.a1 * v.a1

theorem a1_sq_le_pairTotal (v : Pair) : v.a1 * v.a1 ≤ pairTotal v := by
  unfold pairTotal
  exact Nat.le_add_left _ _

theorem a0a1_two_le_pairTotal (v : Pair) : 2 * (v.a0 * v.a1) ≤ pairTotal v := by
  unfold pairTotal
  have hsq : (0:Int) ≤ ((v.a0:Int) - v.a1)^2 := Int.sq_nonneg _
  grind

/-- Probability on `[0,1024]`. -/
def prob1024 (v : Pair) : Nat :=
  if pairTotal v = 0 then 512 else 1024 * (v.a1 * v.a1) / pairTotal v

theorem prob1024_le (v : Pair) : prob1024 v ≤ 1024 := by
  unfold prob1024
  by_cases h : pairTotal v = 0
  · simp [h]
  · have hpos : 0 < pairTotal v := Nat.pos_of_ne_zero h
    rw [ite_eq_right (by omega : ¬ pairTotal v = 0)]
    have hle : 1024 * (v.a1 * v.a1) ≤ pairTotal v * 1024 := by
      rw [Nat.mul_comm (pairTotal v)]
      exact Nat.mul_le_mul_left _ (a1_sq_le_pairTotal v)
    exact Nat.div_le_of_le_mul hle

/-- Coherence on `[0,1024]`, `floor(2048 a0 a1 / total)`. -/
def coh1024 (v : Pair) : Nat :=
  if pairTotal v = 0 then 1024 else 2048 * (v.a0 * v.a1) / pairTotal v

theorem coh1024_le (v : Pair) : coh1024 v ≤ 1024 := by
  unfold coh1024
  by_cases h : pairTotal v = 0
  · simp [h]
  · have hpos : 0 < pairTotal v := Nat.pos_of_ne_zero h
    rw [ite_eq_right (by omega : ¬ pairTotal v = 0)]
    have h2 := a0a1_two_le_pairTotal v
    have hmul : 2048 * (v.a0 * v.a1) ≤ pairTotal v * 1024 := by
      have h1024 : 2 * (v.a0 * v.a1) * 1024 ≤ pairTotal v * 1024 :=
        Nat.mul_le_mul_right 1024 h2
      calc 2048 * (v.a0 * v.a1) = (2 * 1024) * (v.a0 * v.a1) := by
            rw [show 2048 = 2 * 1024 by decide]
        _ = (2 * (v.a0 * v.a1)) * 1024 := by ac_rfl
        _ ≤ pairTotal v * 1024 := h1024
    exact Nat.div_le_of_le_mul hmul

/-- Confidence `clip(1024 - coherence, 0, 1024)`. -/
def conf1024 (v : Pair) : Nat := clipN 0 1024 (1024 - coh1024 v)

theorem conf1024_le (v : Pair) : conf1024 v ≤ 1024 := by
  unfold conf1024
  exact clipN_le _ _ _ (by decide)

theorem conf1024_eq_zero_of_coh_ge (v : Pair) (h : 1024 ≤ coh1024 v) :
    conf1024 v = 0 := by
  unfold conf1024
  rw [show 1024 - coh1024 v = 0 by omega]
  exact clipN_id _ _ _ (by decide) (by decide)

theorem prob1024_zero (v : Pair) (h : pairTotal v = 0) : prob1024 v = 512 := by
  simp [prob1024, h]

theorem coh1024_zero (v : Pair) (h : pairTotal v = 0) : coh1024 v = 1024 := by
  simp [coh1024, h]

/-! ## Amplitude rescaling -/

/-- Halve with rounding while the maximum exceeds `256`. -/
def normReduceAux : Nat → Nat × Nat → Nat × Nat
  | 0, a => a
  | k + 1, a =>
    if 256 < max a.1 a.2 then normReduceAux k ((a.1 + 1) / 2, (a.2 + 1) / 2) else a

theorem max_half_le (a : Nat × Nat) :
    max ((a.1 + 1) / 2) ((a.2 + 1) / 2) ≤ (max a.1 a.2 + 1) / 2 := by
  omega

theorem normReduceAux_bound (fuel : Nat) (a : Nat × Nat)
    (h : max a.1 a.2 ≤ 256 * 2 ^ fuel) :
    max (normReduceAux fuel a).1 (normReduceAux fuel a).2 ≤ 256 := by
  induction fuel generalizing a with
  | zero => simpa [normReduceAux] using h
  | succ k ih =>
    unfold normReduceAux
    by_cases hb : 256 < max a.1 a.2
    · rw [ite_eq_left hb]
      apply ih
      have hhalf := max_half_le a
      have hpow : 256 * 2 ^ (k + 1) = 2 * (256 * 2 ^ k) := by rw [Nat.pow_succ]; omega
      omega
    · rw [ite_eq_right hb]
      omega

/-- The rescaling reaches the `256` band within `max a0 a1` steps. -/
theorem normReduce_bound (a : Nat × Nat) :
    max (normReduceAux (max a.1 a.2) a).1 (normReduceAux (max a.1 a.2) a).2 ≤ 256 := by
  apply normReduceAux_bound
  have h1 : max a.1 a.2 ≤ 2 ^ (max a.1 a.2) := Nat.le_of_lt Nat.lt_two_pow_self
  have h2 : 1 ≤ 2 ^ (max a.1 a.2) := Nat.one_le_two_pow
  omega

/-- Tri-state loading: `0 -> (16,0)`, `1 -> (0,16)`, missing -> `(16,16)`. -/
def loadTristate (x : Int) : Nat × Nat :=
  if x = 0 then (16, 0) else if x = 1 then (0, 16) else (16, 16)

theorem loadTristate_zero : loadTristate 0 = (16, 0) := by simp [loadTristate]

theorem loadTristate_one : loadTristate 1 = (0, 16) := by simp [loadTristate]

theorem loadTristate_other (x : Int) (h0 : x ≠ 0) (h1 : x ≠ 1) :
    loadTristate x = (16, 16) := by
  unfold loadTristate
  rw [ite_eq_right h0, ite_eq_right h1]

/-! ## Weave and interference -/

/-- Confidence-weighted beam-splitter pair for two neighbouring sites. -/
def weaveMetric (a0i a1i a0j a1j confi confj e0i e1i : Nat) : Nat × Nat :=
  let wi := 1 + confi / 128
  let wj := 1 + confj / 128
  (wi * a0i + wj * a0j + e0i / 2, wi * a1i + wj * a1j + e1i / 2)

theorem weaveMetric_fst_ge (a0i a1i a0j a1j confi confj e0i e1i : Nat) :
    e0i / 2 ≤ (weaveMetric a0i a1i a0j a1j confi confj e0i e1i).1 := by
  dsimp [weaveMetric]
  omega

theorem weaveMetric_snd_ge (a0i a1i a0j a1j confi confj e0i e1i : Nat) :
    e1i / 2 ≤ (weaveMetric a0i a1i a0j a1j confi confj e0i e1i).2 := by
  dsimp [weaveMetric]
  omega

/-- `q(P,b)` on the `1024` probability scale. -/
def q1024 (P : Nat) (b : Bool) : Nat := if b then P else 1024 - P

theorem q1024_le (P : Nat) (b : Bool) (h : P ≤ 1024) : q1024 P b ≤ 1024 := by
  cases b <;> simp [q1024] <;> omega

/-- One multilinear-expectation term, `q q q / 2^20`. -/
def interferenceTerm (Pl Pc Pr : Nat) (l c r : Bool) : Nat :=
  q1024 Pl l * q1024 Pc c * q1024 Pr r / 1048576

theorem interferenceTerm_le (Pl Pc Pr : Nat) (hl : Pl ≤ 1024) (hc : Pc ≤ 1024)
    (hr : Pr ≤ 1024) (l c r : Bool) : interferenceTerm Pl Pc Pr l c r ≤ 1024 := by
  unfold interferenceTerm
  have h1 := q1024_le Pl l hl
  have h2 := q1024_le Pc c hc
  have h3 := q1024_le Pr r hr
  have hprod : q1024 Pl l * q1024 Pc c * q1024 Pr r ≤ 1024 * 1024 * 1024 :=
    Nat.mul_le_mul (Nat.mul_le_mul h1 h2) h3
  have hnum : 1024 * 1024 * 1024 = 1024 * 1048576 := by decide
  rw [hnum] at hprod
  exact Nat.div_le_of_le_mul hprod

/-- The interference numerator over the `T = 1` neighbourhoods. -/
def interferenceNum (Pl Pc Pr : Nat) : Nat :=
  ((neighborhoods.filter (fun nb => T nb.l nb.c nb.r)).foldl
    (fun acc nb => acc + interferenceTerm Pl Pc Pr nb.l nb.c nb.r)) 0

theorem foldl_add_init_nat {α : Type} (l : List α) (f : α → Nat) (a d : Nat) :
    l.foldl (fun acc j => acc + f j) (a + d) =
      l.foldl (fun acc j => acc + f j) a + d := by
  induction l generalizing a with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [show a + d + f x = (a + f x) + d by omega, ih]

theorem foldl_add_le {α : Type} (l : List α) (f : α → Nat) (B : Nat)
    (h : ∀ x ∈ l, f x ≤ B) : l.foldl (fun acc x => acc + f x) 0 ≤ l.length * B := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, List.length_cons, Nat.zero_add]
    have hx := h x (by simp)
    have hxs : ∀ y ∈ xs, f y ≤ B := fun y hy => h y (List.mem_cons_of_mem _ hy)
    have hfold := ih hxs
    calc xs.foldl (fun acc y => acc + f y) (f x)
        = xs.foldl (fun acc y => acc + f y) 0 + f x := by
          simpa using foldl_add_init_nat xs f 0 (f x)
      _ ≤ xs.length * B + B := Nat.add_le_add hfold hx
      _ = (xs.length + 1) * B := by rw [Nat.succ_mul]

theorem interferenceNum_le (Pl Pc Pr : Nat) (hl : Pl ≤ 1024) (hc : Pc ≤ 1024)
    (hr : Pr ≤ 1024) : interferenceNum Pl Pc Pr ≤ 8 * 1024 := by
  unfold interferenceNum
  change List.foldl (fun acc nb => acc + interferenceTerm Pl Pc Pr nb.l nb.c nb.r) 0
    (List.filter (fun nb => T nb.l nb.c nb.r) neighborhoods) ≤ 8 * 1024
  have hterm : ∀ nb ∈ List.filter (fun nb => T nb.l nb.c nb.r) neighborhoods,
      interferenceTerm Pl Pc Pr nb.l nb.c nb.r ≤ 1024 :=
    fun nb _ => interferenceTerm_le Pl Pc Pr hl hc hr nb.l nb.c nb.r
  have hfold := foldl_add_le _ _ 1024 hterm
  have hlen : (List.filter (fun nb => T nb.l nb.c nb.r) neighborhoods).length ≤ 8 := by
    have := List.length_filter_le (fun nb => T nb.l nb.c nb.r) neighborhoods
    simpa [neighborhoods] using this
  exact Nat.le_trans hfold (Nat.mul_le_mul_right _ hlen)

/-- Integer blend `mix1 = floor((3 num + P_edge)/4)`. -/
def mix1 (num pe : Nat) : Nat := (3 * num + pe) / 4

/-- Complementary blend `mix0 = 1024 - mix1`. -/
def mix0 (num pe : Nat) : Nat := 1024 - mix1 num pe

theorem mix1_le (num pe : Nat) (hn : num ≤ 8192) (hp : pe ≤ 1024) :
    mix1 num pe ≤ 6400 := by
  unfold mix1
  have : 3 * num + pe ≤ 4 * 6400 := by omega
  exact Nat.div_le_of_le_mul this

theorem mix0_le (num pe : Nat) : mix0 num pe ≤ 1024 := by
  unfold mix0
  omega

/-- Positive integer amplitude from a blend, `max 0 (mix/8)`. -/
def ampFromMix (mix : Nat) : Nat := max 0 (mix / 8)

theorem ampFromMix_le (mix : Nat) : ampFromMix mix ≤ mix := by
  unfold ampFromMix
  exact Nat.max_le.mpr ⟨Nat.zero_le _, Nat.div_le_self _ _⟩

/-- Retrieval pair `metrics(e(i) + e(i-1) + s(i))`. -/
def retrievePair (e0 e1 s0 s1 : Nat) : Pair := ⟨e0 + s0, e1 + s1⟩

/-- Retrieved bit `[P >= 512]`. -/
def retrieveBit (v : Pair) : Bool := decide (512 ≤ prob1024 v)

theorem retrieveBit_pred_le (v : Pair) : prob1024 v ≤ 1024 :=
  prob1024_le v

/-! ## Upgraded reservoir -/

/-- Four feature blocks of Section 11. -/
def upgradedFeatures (P E unc xor : List Nat) : List Nat := P ++ E ++ unc ++ xor

theorem upgradedFeatures_length (P E unc xor : List Nat) (N : Nat)
    (hP : P.length = N) (hE : E.length = N) (hu : unc.length = N)
    (hx : xor.length = N) : (upgradedFeatures P E unc xor).length = 4 * N := by
  unfold upgradedFeatures
  rw [List.length_append, List.length_append, List.length_append, hP, hE, hu, hx]
  omega

/-- Mean confidence over the paired site/edge confidences. -/
def meanConf (pairs : List (Nat × Nat)) : Nat :=
  if pairs = [] then 0
  else (pairs.foldl (fun acc p => acc + (p.1 + p.2) / 2) 0) / pairs.length

theorem foldl_conf_le (pairs : List (Nat × Nat)) (h : ∀ p ∈ pairs, p.1 ≤ 1024 ∧ p.2 ≤ 1024) :
    pairs.foldl (fun acc p => acc + (p.1 + p.2) / 2) 0 ≤ pairs.length * 1024 := by
  induction pairs with
  | nil => simp
  | cons p ps ih =>
    simp only [List.foldl_cons, List.length_cons, Nat.zero_add]
    have hp := h p (by simp)
    have hps : ∀ q ∈ ps, q.1 ≤ 1024 ∧ q.2 ≤ 1024 := fun q hq => h q (List.mem_cons_of_mem _ hq)
    have hfold := ih hps
    have hterm : (p.1 + p.2) / 2 ≤ 1024 :=
      Nat.div_le_of_le_mul (by omega : p.1 + p.2 ≤ 2 * 1024)
    calc ps.foldl (fun acc p => acc + (p.1 + p.2) / 2) ((p.1 + p.2) / 2)
        = ps.foldl (fun acc p => acc + (p.1 + p.2) / 2) 0 + (p.1 + p.2) / 2 := by
          simpa using foldl_add_init_nat ps (fun p => (p.1 + p.2) / 2) 0 ((p.1 + p.2) / 2)
      _ ≤ ps.length * 1024 + 1024 := Nat.add_le_add hfold hterm
      _ = (ps.length + 1) * 1024 := by rw [Nat.succ_mul]

theorem meanConf_le (pairs : List (Nat × Nat))
    (h : ∀ p ∈ pairs, p.1 ≤ 1024 ∧ p.2 ≤ 1024) : meanConf pairs ≤ 1024 := by
  unfold meanConf
  by_cases he : pairs = []
  · simp [he]
  · have hpos : 0 < pairs.length := by
      cases pairs with
      | nil => exact absurd rfl he
      | cons p ps => simp
    rw [ite_eq_right (by omega : ¬ pairs = [])]
    have hsum := foldl_conf_le pairs h
    exact Nat.div_le_of_le_mul hsum

end QCA
