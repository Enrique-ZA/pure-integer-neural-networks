import proofs.All

namespace CA110Challenge

abbrev Word := BitVec 64
def numClasses : Nat := 97
def numScales : Nat := 6
def wLimit : Int := 4096
def eosByte : Nat := 3
def byteToCls (b : Nat) : Nat :=
  if b = 3 then 0
  else if b = 10 then 1
  else if 32 ≤ b ∧ b ≤ 126 then 2 + (b - 32)
  else 255
def clsToByte (c : Nat) : Nat :=
  if c = 0 then 3
  else if c = 1 then 10
  else if 2 ≤ c ∧ c ≤ 96 then 32 + (c - 2)
  else 0
def validByte (b : Nat) : Prop :=
  b = 3 ∨ b = 10 ∨ (32 ≤ b ∧ b ≤ 126)
def byteBit (v k : Nat) : Bool :=
  decide ((v / 2 ^ k) % 2 = 1)
def bitAt (x : Word) (j : Nat) : Bool := x.getLsbD j
def activeBits (x : Word) : List Nat :=
  (List.range 64).filter (fun j => bitAt x j)
def rule (l c r : Bool) : Bool :=
  (c ^^ r) || (!l && c)
def caStep64 (s : Word) : Word :=
  let l := s.rotateRight 1
  let r := s.rotateLeft 1
  (s ^^^ r) ||| ((~~~l) &&& s)
def cell (s : Word) (i : Fin 64) : Bool := s.getMsbD i.val
def leftIndex (i : Fin 64) : Fin 64 := ⟨(i.val + 63) % 64, by omega⟩
def rightIndex (i : Fin 64) : Fin 64 := ⟨(i.val + 1) % 64, by omega⟩
def caStep (cells : Fin 64 → Bool) (i : Fin 64) : Bool :=
  rule (cells (leftIndex i)) (cells i) (cells (rightIndex i))
def rotl64 (v : Word) (s : Nat) : Word :=
  v.rotateLeft (s % 64)
def background64 : Word := BitVec.ofNat 64 0x2f2d90a69a5bd6d3
def caRepeat : Nat → Word → Word
  | 0, x => x
  | n + 1, x => caStep64 (caRepeat n x)
def popcountN : Nat → Word → Nat
  | 0, _ => 0
  | k + 1, x => (if x.getLsbD k then 1 else 0) + popcountN k x
def popcount64 (x : Word) : Nat := popcountN 64 x
def spreadLoop (phase b : Nat) : Nat → Word → Word
  | 0, acc => acc
  | k + 1, acc =>
      let acc' := if byteBit b k then
        acc ||| (BitVec.ofNat 64 1 <<< ((phase + 8 * k) % 64))
      else acc
      spreadLoop phase b k acc'
def spreadRow (phase b : Nat) : Word :=
  spreadLoop phase b 8 (BitVec.ofNat 64 0)
def wordCaStep (idx : Nat) (s : Word) (b : Nat) : Word :=
  let m1 := spreadRow (idx % 8) b
  let m2 := rotl64 (spreadRow ((idx + 3) % 8) b) 19
  let m3 := rotl64 (spreadRow ((idx + 5) % 8) b) 37
  caRepeat 2 (rotl64 s 13 ^^^ m1 ^^^ m2 ^^^ m3) ^^^ rotl64 m1 7
def wordCaAux : Nat → List Nat → Word → Word
  | _, [], s => s
  | idx, b :: bs, s => wordCaAux (idx + 1) bs (wordCaStep idx s b)
def wordCa (word : List Nat) : Word :=
  let st := wordCaAux 0 (word.take 16) (caRepeat 7 background64)
  caRepeat 4 st ^^^ rotl64 st 29
def stemConfig : Nat → Nat × Nat × Nat
  | 0 => (5, 7, 19)
  | 1 => (9, 13, 29)
  | 2 => (14, 17, 37)
  | 3 => (21, 23, 43)
  | _ => (5, 7, 19)
def stemCaStep (idx : Nat) (s : Word) (b : Nat) : Word :=
  caRepeat 3 (s ^^^ spreadRow (idx % 8) b)
def stemCaAux : Nat → List Nat → Word → Word
  | _, [], s => s
  | idx, b :: bs, s => stemCaAux (idx + 1) bs (stemCaStep idx s b)
def stemCa (stem : List Nat) (configId : Nat) : Word :=
  match stemConfig configId with
  | (seedSteps, rot1, rot2) =>
    let st := stemCaAux 0 stem (caRepeat seedSteps background64)
    let s1 := caRepeat 4 st
    let s2 := caRepeat 2 s1
    let s3 := caRepeat 3 s2
    s1 &&& rotl64 s2 rot1 &&& rotl64 s3 rot2
def intentCasFor (id : Nat) : Word :=
  match id % 8 with
  | 0 => 0x804f3cfa87023c12#64
  | 1 => 0xe55af5965ade82d0#64
  | 2 => 0xb0d82f05f49ab577#64
  | 3 => 0xa17660ccb2ef8b55#64
  | 4 => 0xa0e3912f999e418c#64
  | 5 => 0xbd600070cc7dba4e#64
  | 6 => 0x8a8ffb40ec8f2fc0#64
  | _ => 0xb64006692b8588e4#64
def ca2 (x : Word) : Word := caRepeat 2 x
def route (C s : Nat) (row : Word) : Nat :=
  ((ca2 (row ^^^ rotl64 background64 ((s * 13 + 7) % 64))).toNat / 1024) % C
def suffixN (w : Nat) (xs : List Nat) : List Nat :=
  if xs.length ≤ w then xs else xs.drop (xs.length - w)
def evolveState (state : Word) (idx : Nat) (b : Nat) : Word :=
  let m1 := spreadRow (idx % 8) b
  let m2 := rotl64 (spreadRow ((idx + 3) % 8) b) 19
  caRepeat 2 (rotl64 state 11 ^^^ m1 ^^^ m2)
def foldWindow : List Nat → Nat → Word → Word
  | [], _, s => s
  | b :: bs, idx, s => foldWindow bs (idx + 1) (evolveState s idx b)
def evolveByteWindow (buf : List Nat) (width steps : Nat) : Word :=
  caRepeat steps (foldWindow (suffixN width buf) 0 background64)
def row0 (buf : List Nat) : Word := evolveByteWindow buf 2 4
def row1 (buf : List Nat) : Word := evolveByteWindow buf 5 4
def row2 (buf : List Nat) : Word := evolveByteWindow buf 8 4
def row3 (p1 u : Word) : Word :=
  caRepeat 5 (background64 ^^^ rotl64 p1 7 ^^^ u)
def row4 (p2 p1 u : Word) : Word :=
  caRepeat 5 (background64 ^^^ rotl64 p2 13 ^^^ rotl64 p1 7 ^^^ u)
def row5 (intent phi p1 u : Word) : Word :=
  caRepeat 5
    (background64 ^^^ rotl64 intent 17 ^^^ rotl64 phi 29 ^^^ rotl64 p1 7 ^^^ u)
def computeScaleRows (buf : List Nat) (p2 p1 u intent phi : Word) : List Word :=
  [row0 buf, row1 buf, row2 buf, row3 p1 u, row4 p2 p1 u, row5 intent phi p1 u]
def stemRow (intent stemC p1 u : Word) : Word :=
  caRepeat 5
    (background64 ^^^ rotl64 intent 17 ^^^ rotl64 stemC 23 ^^^ rotl64 p1 7 ^^^ u)
def stemRows (stems : List Word) (intent p1 u : Word) : List Word :=
  stems.map (fun sc => stemRow intent sc p1 u)
def promptPhase (stems : List (List Nat)) : Word :=
  (stems.take 5).foldl
    (fun acc s => acc ||| stemCa s 0 ||| stemCa s 1) (BitVec.ofNat 64 0)
def scaleGain (inside : Bool) (s : Nat) : Int :=
  match s with
  | 0 => if inside then 1 else 0
  | 1 => if inside then 2 else 0
  | 2 => if inside then 3 else 0
  | 3 => if inside then 2 else 1
  | 4 => if inside then 3 else 2
  | 5 => if inside then 4 else 5
  | _ => 0
def stemGain (inside : Bool) : Int :=
  if inside then 2 else 4
structure Model where
  bias : Nat → Nat → Nat → Int
  weight : Nat → Nat → Nat → Nat → Int
  active : Nat → Nat → Bool
def columnScore (m : Model) (s c : Nat) (bits : List Nat) (k : Nat) : Int :=
  m.bias s c k + bits.foldl (fun acc j => acc + m.weight s c k j) 0
def scaleScoreGains (m : Model) (C : Nat) (inside : Bool) :
    List Word → Nat → Nat → Int
  | [], _, _ => 0
  | row :: rest, s, k =>
      let col := route C s row
      let g := scaleGain inside s
      let base := if g = 0 then 0
        else if m.active s col then
          g * columnScore m s col (activeBits row) k
        else 0
      base + scaleScoreGains m C inside rest (s + 1) k
def scaleScore (m : Model) (C : Nat) (inside : Bool) (rows : List Word) (k : Nat) : Int :=
  scaleScoreGains m C inside rows 0 k
def stemScoreGains (m : Model) (C : Nat) (inside : Bool) (extra : List Word)
    (k : Nat) : Int :=
  extra.foldl
    (fun acc row =>
      let col := route C 5 row
      if m.active 5 col then
        acc + stemGain inside * columnScore m 5 col (activeBits row) k
      else acc) 0
def scoreAt (m : Model) (C : Nat) (inside : Bool) (rows extra : List Word)
    (k : Nat) : Int :=
  scaleScore m C inside rows k + stemScoreGains m C inside extra k
def allScores (m : Model) (C : Nat) (inside : Bool) (rows extra : List Word) : List Int :=
  (List.range numClasses).map (fun k => scoreAt m C inside rows extra k)
def clampW (v : Int) : Int :=
  if v > wLimit then wLimit else if v < -wLimit then -wLimit else v
def updateBiasEntry (m : Model) (s c k gold pred : Nat) (step : Int) : Int :=
  if k = gold then clampW (m.bias s c k + step)
  else if k = pred ∧ pred < numClasses then clampW (m.bias s c k - step)
  else m.bias s c k
def updateWeightEntry (m : Model) (s c k j gold pred : Nat)
    (bits : List Nat) (step : Int) : Int :=
  if bits.contains j then
    if k = gold then clampW (m.weight s c k j + step)
    else if k = pred ∧ pred < numClasses then clampW (m.weight s c k j - step)
    else m.weight s c k j
  else m.weight s c k j
def updateColumn (m : Model) (s c : Nat) (bits : List Nat)
    (gold pred : Nat) (step : Int) : Model :=
  { bias := fun s' c' k =>
      if s' = s ∧ c' = c then updateBiasEntry m s c k gold pred step
      else m.bias s' c' k
    weight := fun s' c' k j =>
      if s' = s ∧ c' = c then updateWeightEntry m s c k j gold pred bits step
      else m.weight s' c' k j
    active := fun s' c' =>
      if s' = s ∧ c' = c then true else m.active s' c' }
def dotBits : Nat → Word → (Nat → Int) → Int
  | 0, _, _ => 0
  | k + 1, row, w => (if row.getLsbD k then w k else 0) + dotBits k row w
def neuronScore (row : Word) (w : Nat → Int) (bias : Int) : Int :=
  bias + dotBits 64 row w
def updateWeight (row : Word) (w : Nat → Int) (delta : Int) (bit : Nat) : Int :=
  if row.getLsbD bit then clampW (w bit + delta) else w bit
def needsMarginUpdate (goldScore runnerUp : Int) : Bool :=
  decide (goldScore - runnerUp < 16)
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
def eosMaskScore (stepI : Nat) (scores : List Int) : List Int :=
  if stepI < 10 then setScore scores 0 (-10000000) else scores
def tieClass (r5 : Word) (caBias : Nat) : Nat :=
  (((ca2 (r5 ^^^ BitVec.ofNat 64 caBias)).toNat / 256) % 95) + 2
def tieBoostScore (r5 : Word) (caBias : Nat) (scores : List Int) : List Int :=
  let k := tieClass r5 caBias
  addScoreAt scores k 12
def eosStop (nextByte : Nat) : Bool := nextByte == eosByte
abbrev Trigram := Word × Word × Word
def trigramStop (seen : List Trigram) (tri : Trigram) (stepI : Nat) : Prop :=
  30 ≤ stepI ∧ tri ∈ seen
def shuffleIndex (n i : Nat) : Nat := (i * 7919) % n
def trainEpochs : Nat := 5
def rlRounds : Nat := 2
def trainBudget : Nat := 220
def liveBudget : Nat := 260
def biasChoices : List Nat := [0, 17, 53, 97]
def accuracyPct (ok tot : Nat) : Nat :=
  (100 * ok) / Nat.max 1 tot
def rewardWithEos (r : Int) (eos : Bool) : Int :=
  r + (if eos then (20 : Int) else (-15 : Int))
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
def listGetD {α : Type} : List α → Nat → α → α
  | [], _, d => d
  | x :: _, 0, _ => x
  | _ :: xs, k + 1, d => listGetD xs k d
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

theorem caRepeat_eq (n : Nat) (x : Word) :
    caRepeat n x = CA110.caRepeat n x := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    change caStep64 (caRepeat n x) = CA110.caStep64 (CA110.caRepeat n x)
    rw [ih]
    rfl

theorem popcountN_eq (k : Nat) (x : Word) :
    popcountN k x = CA110.popcountN k x := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [popcountN, CA110.popcountN, ih]

theorem popcount64_eq (x : Word) :
    popcount64 x = CA110.popcount64 x := by
  unfold popcount64 CA110.popcount64
  exact popcountN_eq 64 x

theorem dotBits_eq (k : Nat) (row : Word) (w : Nat → Int) :
    dotBits k row w = CA110.dotBits k row w := by
  induction k generalizing row w with
  | zero => rfl
  | succ k ih =>
    simp only [dotBits, CA110.dotBits, ih]

theorem clampW_eq (v : Int) : clampW v = CA110.clampW v := rfl

theorem updateWeight_eq (row : Word) (w : Nat → Int) (delta : Int) :
    updateWeight row w delta = CA110.updateWeight row w delta := by
  funext bit
  unfold updateWeight CA110.updateWeight
  rw [clampW_eq]

theorem neuronScore_eq (row : Word) (w : Nat → Int) (bias : Int) :
    neuronScore row w bias = CA110.neuronScore row w bias := by
  unfold neuronScore CA110.neuronScore
  rw [dotBits_eq]

theorem suffixN_eq (w : Nat) (xs : List Nat) :
    suffixN w xs = CA110.suffixN w xs := rfl

theorem ca2_eq (x : Word) : ca2 x = CA110.ca2 x := by
  unfold ca2 CA110.ca2
  rw [caRepeat_eq]

theorem setScore_eq (scores : List Int) (k : Nat) (v : Int) :
    setScore scores k v = CA110.setScore scores k v := by
  induction scores generalizing k with
  | nil => cases k <;> rfl
  | cons x xs ih =>
    cases k with
    | zero => rfl
    | succ k => simp only [setScore, CA110.setScore, ih]

theorem getScore_eq (scores : List Int) (k : Nat) :
    getScore scores k = CA110.getScore scores k := by
  induction scores generalizing k with
  | nil => cases k <;> rfl
  | cons x xs ih =>
    cases k with
    | zero => rfl
    | succ k => simp only [getScore, CA110.getScore, ih]

theorem eosMaskScore_eq (stepI : Nat) (scores : List Int) :
    eosMaskScore stepI scores = CA110.eosMaskScore stepI scores := by
  by_cases h : stepI < 10
  · simp [eosMaskScore, CA110.eosMaskScore, h, setScore_eq]
  · simp [eosMaskScore, CA110.eosMaskScore, h]

theorem tieClass_eq (r5 : Word) (caBias : Nat) :
    tieClass r5 caBias = CA110.tieClass r5 caBias := by
  unfold tieClass CA110.tieClass
  rw [ca2_eq]

theorem addScoreAt_eq (scores : List Int) (k : Nat) (delta : Int) :
    addScoreAt scores k delta = CA110.addScoreAt scores k delta := by
  unfold addScoreAt CA110.addScoreAt
  rw [setScore_eq, getScore_eq]

theorem tieBoostScore_eq (r5 : Word) (caBias : Nat) (scores : List Int) :
    tieBoostScore r5 caBias scores = CA110.tieBoostScore r5 caBias scores := by
  simp [tieBoostScore, CA110.tieBoostScore, tieClass_eq, addScoreAt_eq]

def toCA (m : Model) : CA110.Model :=
  ⟨m.bias, m.weight, m.active⟩

theorem toCA_bias (m : Model) (s c k : Nat) :
    (toCA m).bias s c k = m.bias s c k := rfl

theorem toCA_weight (m : Model) (s c k j : Nat) :
    (toCA m).weight s c k j = m.weight s c k j := rfl

theorem toCA_updateColumn (m : Model) (s c : Nat) (bits : List Nat)
    (gold pred : Nat) (step : Int) :
    toCA (updateColumn m s c bits gold pred step) =
      CA110.updateColumn (toCA m) s c bits gold pred step := by
  rfl

theorem lookupEntry_map_of_mem_sol (f : Nat → List Int) (xs : List Nat) (c : Nat)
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

theorem listGetD_append_sol {α : Type} (l1 l2 : List α) (k : Nat) (d : α) :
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

theorem listGetD_map_range_sol {α : Type} (f : Nat → α) (n s : Nat) (d : α)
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
      rw [listGetD_append_sol]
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

theorem saveSparse_scaleEntries_sol (m : SparseModel) (s : Nat) (hs : s < numScales) :
    listGetD (saveSparse m).scales s [] = saveScale m s := by
  unfold saveSparse
  exact listGetD_map_range_sol (fun t => saveScale m t) numScales s [] hs

theorem map_fst_saveScale_sol (m : SparseModel) (s : Nat) :
    (saveScale m s).map Prod.fst = m.active s := by
  unfold saveScale
  induction m.active s with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons] at ih ⊢
    rw [ih]
