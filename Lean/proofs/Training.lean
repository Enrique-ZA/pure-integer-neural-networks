import proofs.Scoring
/-!
# CA110 training, generation, driver, and sparse checkpoints

Formalizes the perceptron margin rule, word-state advance, EOS/trigram stops,
stride shuffling, accuracy reporting, GRPO rollout selection, and sparse
checkpoint save/load round-trip from `Source/ca110_perceptron.py`.
-/


namespace CA110

/-! ## Perceptron margin -/

def dotBits : Nat → Word → (Nat → Int) → Int
  | 0, _, _ => 0
  | k + 1, row, w => (if row.getLsbD k then w k else 0) + dotBits k row w

def neuronScore (row : Word) (w : Nat → Int) (bias : Int) : Int :=
  bias + dotBits 64 row w

def updateWeight (row : Word) (w : Nat → Int) (delta : Int) (bit : Nat) : Int :=
  if row.getLsbD bit then clampW (w bit + delta) else w bit

theorem dotBits_add_exact (k : Nat) (row : Word) (w : Nat → Int) (delta : Int)
    (hunsat : ∀ i, i < k → row.getLsbD i = true →
      -wLimit ≤ w i + delta ∧ w i + delta ≤ wLimit) :
    dotBits k row (updateWeight row w delta) =
      dotBits k row w + (popcountN k row : Int) * delta := by
  induction k with
  | zero => simp [dotBits, popcountN]
  | succ k ih =>
    have hrec := ih (fun i hi hbit => hunsat i (by omega) hbit)
    simp only [dotBits, popcountN, updateWeight]
    cases hbit : row.getLsbD k
    · simp [hrec]
    · have hu := hunsat k (by omega) hbit
      have hcl := clampW_id_of_bounds (w k + delta) hu.1 hu.2
      simp only [↓reduceIte, hcl, hrec]
      have hc : ((1 + popcountN k row : Nat) : Int) * delta =
          delta + (popcountN k row : Int) * delta := by
        rw [Int.natCast_add, Int.add_mul]
        simp
      rw [hc]
      omega

/-- Exact margin improvement `2 * step * (popcount64 row + 1)` on an unsaturated mistake. -/
theorem margin_improves_exact
    (row : Word) (wGold wPred : Nat → Int) (bGold bPred step : Int)
    (hstep : 0 < step)
    (hgW : ∀ i, i < 64 → row.getLsbD i = true →
      -wLimit ≤ wGold i + step ∧ wGold i + step ≤ wLimit)
    (hpW : ∀ i, i < 64 → row.getLsbD i = true →
      -wLimit ≤ wPred i - step ∧ wPred i - step ≤ wLimit)
    (hgB : -wLimit ≤ bGold + step ∧ bGold + step ≤ wLimit)
    (hpB : -wLimit ≤ bPred - step ∧ bPred - step ≤ wLimit) :
    let newGold := neuronScore row (updateWeight row wGold step) (clampW (bGold + step))
    let newPred := neuronScore row (updateWeight row wPred (-step)) (clampW (bPred - step))
    let oldGold := neuronScore row wGold bGold
    let oldPred := neuronScore row wPred bPred
    (newGold - newPred) = (oldGold - oldPred) + 2 * step * ((popcount64 row : Int) + 1) ∧
    (oldGold - oldPred) < (newGold - newPred) := by
  dsimp only
  unfold neuronScore popcount64
  have h1 := dotBits_add_exact 64 row wGold step hgW
  have h2 := dotBits_add_exact 64 row wPred (-step) (by
    intro i hi hb
    have hp := hpW i hi hb
    omega)
  have hbg := clampW_id_of_bounds (bGold + step) hgB.1 hgB.2
  have hbp := clampW_id_of_bounds (bPred - step) hpB.1 hpB.2
  have hmul : 2 * step * ((popcountN 64 row : Int) + 1) =
      2 * ((popcountN 64 row : Int) * step) + 2 * step := by
    rw [Int.mul_add, Int.mul_one, Int.mul_assoc,
      Int.mul_comm step (popcountN 64 row : Int)]
  have hneg : (popcountN 64 row : Int) * (-step) = -((popcountN 64 row : Int) * step) :=
    Int.mul_neg _ _
  have hEq :
      (clampW (bGold + step) + dotBits 64 row (updateWeight row wGold step) -
        (clampW (bPred - step) + dotBits 64 row (updateWeight row wPred (-step)))) =
      (bGold + dotBits 64 row wGold - (bPred + dotBits 64 row wPred)) +
        2 * step * ((popcountN 64 row : Int) + 1) := by
    rw [h1, h2, hbg, hbp, hmul, hneg]
    omega
  refine ⟨hEq, ?_⟩
  rw [hEq, hmul]
  have hpc : (0 : Int) ≤ (popcountN 64 row : Int) * step :=
    Int.mul_nonneg (Int.natCast_nonneg _) (by omega)
  omega

def needsMarginUpdate (goldScore runnerUp : Int) : Bool :=
  decide (goldScore - runnerUp < 16)

theorem needsMarginUpdate_true_of_lt (g r : Int) (h : g - r < 16) :
    needsMarginUpdate g r = true := by
  simp [needsMarginUpdate, h]

theorem needsMarginUpdate_false_of_ge (g r : Int) (h : 16 ≤ g - r) :
    needsMarginUpdate g r = false := by
  simp [needsMarginUpdate]
  omega

/-! ## Word state and alphanumeric token rule -/

def isAlnum (b : Nat) : Bool :=
  decide (48 ≤ b ∧ b ≤ 57) || decide (65 ≤ b ∧ b ≤ 90) ||
    decide (97 ≤ b ∧ b ≤ 122)

def lowerByte (b : Nat) : Nat :=
  if 65 ≤ b ∧ b ≤ 90 then b + 32 else b

structure WordState where
  p2 : Word
  p1 : Word
  cur : List Nat

def advanceWordState (st : WordState) (b : Nat) : WordState :=
  if isAlnum b then { st with cur := st.cur ++ [b] }
  else if st.cur.isEmpty then st
  else
    { p2 := st.p1
      p1 := wordCa (st.cur.map lowerByte)
      cur := [] }

theorem advanceWordState_alnum (st : WordState) (b : Nat) (h : isAlnum b = true) :
    advanceWordState st b = { st with cur := st.cur ++ [b] } := by
  simp [advanceWordState, h]

theorem advanceWordState_non_alnum_empty (st : WordState) (b : Nat)
    (h : isAlnum b = false) (he : st.cur.isEmpty = true) :
    advanceWordState st b = st := by
  simp [advanceWordState, h, he]

theorem advanceWordState_non_alnum_nonempty (st : WordState) (b : Nat)
    (h : isAlnum b = false) (he : st.cur.isEmpty = false) :
    advanceWordState st b =
      { p2 := st.p1, p1 := wordCa (st.cur.map lowerByte), cur := [] } := by
  simp [advanceWordState, h, he]

/-! ## Generation sampling, EOS mask, tie boost, and trigram stop -/

def setScore : List Int → Nat → Int → List Int
  | [], _, _ => []
  | _ :: xs, 0, v => v :: xs
  | x :: xs, k + 1, v => x :: setScore xs k v

def getScore : List Int → Nat → Int
  | [], _ => 0
  | x :: _, 0 => x
  | _ :: xs, k + 1 => getScore xs k

def addScoreAt (scores : List Int) (k : Nat) (delta : Int) : List Int :=
  setScore scores k (getScore scores k + delta)

theorem setScore_length (scores : List Int) (k : Nat) (v : Int) :
    (setScore scores k v).length = scores.length := by
  induction scores generalizing k with
  | nil => cases k <;> rfl
  | cons x xs ih => cases k <;> simp [setScore, ih]

theorem getScore_setScore (scores : List Int) (k : Nat) (v : Int) :
    getScore (setScore scores k v) k = if k < scores.length then v else getScore scores k := by
  induction scores generalizing k with
  | nil => cases k <;> rfl
  | cons x xs ih =>
    cases k with
    | zero => simp [setScore, getScore]
    | succ k =>
      simp only [setScore, getScore, List.length_cons]
      have h := ih k
      by_cases hk : k < xs.length
      · simp [hk]
        omega
      · simp [hk] at h ⊢
        omega

def eosMaskScore (stepI : Nat) (scores : List Int) : List Int :=
  if stepI < 10 then setScore scores 0 (-10000000) else scores

theorem eosMaskScore_first (stepI : Nat) (scores : List Int)
    (h : stepI < 10) (hlen : 0 < scores.length) :
    getScore (eosMaskScore stepI scores) 0 = -10000000 := by
  cases scores with
  | nil => simp at hlen
  | cons x xs => simp [eosMaskScore, h, setScore, getScore]

def tieClass (r5 : Word) (caBias : Nat) : Nat :=
  (((ca2 (r5 ^^^ BitVec.ofNat 64 caBias)).toNat / 256) % 95) + 2

theorem tieClass_range (r5 : Word) (caBias : Nat) :
    2 ≤ tieClass r5 caBias ∧ tieClass r5 caBias ≤ 96 := by
  unfold tieClass
  have hm := Nat.mod_lt
    ((ca2 (r5 ^^^ BitVec.ofNat 64 caBias)).toNat / 256) (show 0 < 95 by decide)
  omega

def tieBoostScore (r5 : Word) (caBias : Nat) (scores : List Int) : List Int :=
  let k := tieClass r5 caBias
  addScoreAt scores k 12

theorem tieBoostScore_get (r5 : Word) (caBias : Nat) (scores : List Int)
    (hlen : tieClass r5 caBias < scores.length) :
    getScore (tieBoostScore r5 caBias scores) (tieClass r5 caBias) =
      getScore scores (tieClass r5 caBias) + 12 := by
  unfold tieBoostScore addScoreAt
  rw [getScore_setScore]
  simp [hlen]

def eosStop (nextByte : Nat) : Bool := nextByte == eosByte

theorem eosStop_iff (b : Nat) : eosStop b = true ↔ b = 3 := by
  simp [eosStop, eosByte]

abbrev Trigram := Word × Word × Word

def trigramStop (seen : List Trigram) (tri : Trigram) (stepI : Nat) : Prop :=
  30 ≤ stepI ∧ tri ∈ seen

theorem trigramStop_of_mem (seen : List Trigram) (tri : Trigram) (stepI : Nat)
    (hmem : tri ∈ seen) (hstep : 30 ≤ stepI) : trigramStop seen tri stepI :=
  ⟨hstep, hmem⟩

theorem trigramStop_before_30 (seen : List Trigram) (tri : Trigram) (stepI : Nat)
    (hstep : stepI < 30) : ¬ trigramStop seen tri stepI := by
  intro h
  exact Nat.not_le_of_gt hstep h.1

/-! ## Training driver: shuffle, accuracy, GRPO reward selection -/

def shuffleIndex (n i : Nat) : Nat := (i * 7919) % n

def trainEpochs : Nat := 5

def rlRounds : Nat := 2

def trainBudget : Nat := 220

def liveBudget : Nat := 260

def biasChoices : List Nat := [0, 17, 53, 97]

theorem shuffleIndex_lt (n i : Nat) (hn : 0 < n) : shuffleIndex n i < n := by
  unfold shuffleIndex
  exact Nat.mod_lt _ hn

theorem exists_dvd_of_mod_eq {n a b : Nat} (h : a % n = b % n) :
    n ∣ if a ≤ b then b - a else a - b := by
  have hsub : ∀ x : Nat, n ∣ x - x % n := fun x => Nat.dvd_sub_mod (n := n) x
  have hmodle : ∀ x : Nat, x % n ≤ x := fun x => Nat.mod_le x n
  have hma : a % n ≤ a := Nat.mod_le a n
  have hmb : b % n ≤ b := Nat.mod_le b n
  by_cases hab : a ≤ b
  · rw [ite_eq_left hab]
    have ha := hsub a
    have hb := hsub b
    have hd := Nat.dvd_sub hb ha
    have heq : b - b % n - (a - a % n) = b - a := by omega
    rwa [heq] at hd
  · have hba : b ≤ a := by omega
    rw [ite_eq_right hab]
    have ha := hsub a
    have hb := hsub b
    have hd := Nat.dvd_sub ha hb
    have heq : a - a % n - (b - b % n) = a - b := by omega
    rwa [heq] at hd

theorem shuffleIndex_injective (n i j : Nat) (hn : 0 < n)
    (hcop : Nat.Coprime n 7919) (hi : i < n) (hj : j < n)
    (heq : shuffleIndex n i = shuffleIndex n j) : i = j := by
  have hn0 : 0 < n := hn
  unfold shuffleIndex at heq
  have hdi := exists_dvd_of_mod_eq heq
  by_cases hij : i ≤ j
  · have hd : n ∣ j - i := by
      have hle : i * 7919 ≤ j * 7919 := Nat.mul_le_mul_right 7919 hij
      have hdiff : j * 7919 - i * 7919 = (j - i) * 7919 := by
        rw [Nat.sub_mul]
      rw [ite_eq_left hle, hdiff] at hdi
      exact hcop.dvd_of_dvd_mul_right hdi
    have hji : j - i = 0 := by
      by_cases h0 : j - i = 0
      · exact h0
      · exfalso
        have hpos : 0 < j - i := Nat.pos_of_ne_zero h0
        have hle : n ≤ j - i := Nat.le_of_dvd hpos hd
        omega
    omega
  · have hji : j ≤ i := by omega
    have hd : n ∣ i - j := by
      have hgt : j * 7919 < i * 7919 :=
        Nat.mul_lt_mul_of_pos_right (by omega) (by decide)
      have hnot : ¬ (i * 7919 ≤ j * 7919) := by omega
      have hdiff : i * 7919 - j * 7919 = (i - j) * 7919 := by
        rw [Nat.sub_mul]
      rw [ite_eq_right hnot, hdiff] at hdi
      exact hcop.dvd_of_dvd_mul_right hdi
    have hij0 : i - j = 0 := by
      by_cases h0 : i - j = 0
      · exact h0
      · exfalso
        have hpos : 0 < i - j := Nat.pos_of_ne_zero h0
        have hle : n ≤ i - j := Nat.le_of_dvd hpos hd
        omega
    omega

def accuracyPct (ok tot : Nat) : Nat :=
  (100 * ok) / Nat.max 1 tot

theorem accuracyPct_le_100 (ok tot : Nat) (h : ok ≤ tot) : accuracyPct ok tot ≤ 100 := by
  unfold accuracyPct
  cases tot with
  | zero =>
    have hok : ok = 0 := by omega
    simp [hok]
  | succ t =>
    have hmax : Nat.max 1 (t + 1) = t + 1 := Nat.max_eq_right (by omega)
    rw [hmax]
    have hmul : 100 * ok ≤ 100 * (t + 1) := by omega
    have hdiv := Nat.div_le_div_right (c := t + 1) hmul
    have heq : 100 * (t + 1) / (t + 1) = 100 := by
      rw [Nat.mul_comm]
      exact Nat.mul_div_right 100 (Nat.succ_pos t)
    simpa [heq] using hdiv

def rewardWithEos (r : Int) (eos : Bool) : Int :=
  r + (if eos then (20 : Int) else (-15 : Int))

theorem rewardWithEos_true (r : Int) : rewardWithEos r true = r + 20 := rfl

theorem rewardWithEos_false (r : Int) : rewardWithEos r false = r - 15 := by
  simp [rewardWithEos, Int.sub_eq_add_neg]

def qualifiesRollout (r : Int) (eos : Bool) (len : Nat) : Prop :=
  40 < rewardWithEos r eos ∧ 15 ≤ len

/-! ## Sparse checkpoint save/load -/

structure SparseModel where
  numCols : Nat
  active : Nat → List Nat
  payload : Nat → Nat → List Int

structure SparseFile where
  header : List Nat
  scales : List (List (Nat × List Int))

def saveScale (m : SparseModel) (s : Nat) : List (Nat × List Int) :=
  (m.active s).map (fun c => (c, m.payload s c))

def lookupEntry : List (Nat × List Int) → Nat → Option (List Int)
  | [], _ => none
  | (c, v) :: es, k => if c = k then some v else lookupEntry es k

theorem lookupEntry_map_of_mem (f : Nat → List Int) (xs : List Nat) (c : Nat)
    (h : c ∈ xs) :
    lookupEntry (xs.map (fun x => (x, f x))) c = some (f c) := by
  induction xs generalizing c with
  | nil => cases h
  | cons x xs ih =>
    simp only [List.map_cons, lookupEntry]
    by_cases hx : x = c
    · simp [hx]
    · have hmem : c ∈ xs := by
        rcases List.mem_cons.mp h with hxc | hxs
        · exact absurd hxc.symm hx
        · exact hxs
      simp [hx, ih c hmem]

theorem lookupEntry_saveScale_of_mem (m : SparseModel) (s c : Nat)
    (h : c ∈ m.active s) :
    lookupEntry (saveScale m s) c = some (m.payload s c) := by
  unfold saveScale
  exact lookupEntry_map_of_mem (fun x => m.payload s x) (m.active s) c h

def listGetD {α : Type} : List α → Nat → α → α
  | [], _, d => d
  | x :: _, 0, _ => x
  | _ :: xs, k + 1, d => listGetD xs k d

theorem listGetD_append {α : Type} (l1 l2 : List α) (k : Nat) (d : α) :
    listGetD (l1 ++ l2) k d =
      if k < l1.length then listGetD l1 k d
      else listGetD l2 (k - l1.length) d := by
  induction l1 generalizing k with
  | nil => simp
  | cons x xs ih =>
    cases k with
    | zero => simp [listGetD]
    | succ k =>
      simp only [List.cons_append, listGetD, List.length_cons]
      rw [ih k]
      by_cases hk : k < xs.length
      · have hks : k + 1 < xs.length + 1 := by omega
        simp [hk, hks]
      · have hks : ¬ (k + 1 < xs.length + 1) := by omega
        have hsub : k + 1 - (xs.length + 1) = k - xs.length := by omega
        simp [hk, hks, hsub]

theorem listGetD_map_range {α : Type} (f : Nat → α) (n s : Nat) (d : α)
    (hs : s < n) :
    listGetD ((List.range n).map f) s d = f s := by
  induction n generalizing s with
  | zero => omega
  | succ n ih =>
    cases s with
    | zero =>
      rw [List.range_succ_eq_map]
      simp [listGetD]
    | succ s =>
      rw [List.range_succ, List.map_append]
      rw [listGetD_append]
      have hlen : ((List.range n).map f).length = n := by simp
      simp only [hlen]
      by_cases hlt : s + 1 < n
      · rw [ite_eq_left hlt]
        exact ih (s + 1) hlt
      · have heq : s + 1 = n := by omega
        rw [ite_eq_right hlt]
        have hsub : s + 1 - n = 0 := by omega
        simp only [hsub, List.map_cons, List.map_nil, listGetD]
        rw [heq]

def saveSparse (m : SparseModel) : SparseFile :=
  { header := [numScales, m.numCols, numClasses],
    scales := (List.range numScales).map (fun s => saveScale m s) }

def loadScale (entries : List (Nat × List Int)) (c : Nat) : List Int :=
  match lookupEntry entries c with
  | some v => v
  | none => []

def loadSparse (f : SparseFile) : SparseModel :=
  { numCols := listGetD f.header 1 0
    active := fun s => (listGetD f.scales s []).map Prod.fst
    payload := fun s c => loadScale (listGetD f.scales s []) c }

theorem saveSparse_meta (m : SparseModel) :
    (saveSparse m).header = [numScales, m.numCols, numClasses] := rfl

theorem loadSparse_numCols (m : SparseModel) :
    (loadSparse (saveSparse m)).numCols = m.numCols := by
  simp [loadSparse, saveSparse, listGetD, numScales, numClasses]

theorem saveSparse_scaleEntries (m : SparseModel) (s : Nat) (hs : s < numScales) :
    listGetD (saveSparse m).scales s [] = saveScale m s := by
  unfold saveSparse
  exact listGetD_map_range (fun t => saveScale m t) numScales s [] hs

theorem map_fst_saveScale (m : SparseModel) (s : Nat) :
    (saveScale m s).map Prod.fst = m.active s := by
  unfold saveScale
  induction m.active s with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons] at ih ⊢
    rw [ih]

theorem loadSparse_active (m : SparseModel) (s : Nat) (hs : s < numScales) :
    (loadSparse (saveSparse m)).active s = m.active s := by
  unfold loadSparse
  simp only
  rw [saveSparse_scaleEntries m s hs, map_fst_saveScale]

theorem loadSparse_payload_of_mem (m : SparseModel) (s c : Nat)
    (hs : s < numScales) (hc : c ∈ m.active s) :
    (loadSparse (saveSparse m)).payload s c = m.payload s c := by
  unfold loadSparse
  simp only
  rw [saveSparse_scaleEntries m s hs]
  unfold loadScale
  rw [lookupEntry_saveScale_of_mem m s c hc]

end CA110
