/-!
# CA110 Comparator Challenge specification
Standalone transparent definitions and twelve flagship statements for the
CA110 pure-integer perceptron and 64-cell Rule 110 suite.
-/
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

theorem class_table_and_active_bits :
    (∀ b : Nat, byteToCls b < numClasses ↔ validByte b) ∧
    (∀ b : Nat, validByte b → clsToByte (byteToCls b) = b) ∧
    (∀ c : Nat, c < numClasses → byteToCls (clsToByte c) = c) ∧
    (∀ c : Nat, c < numClasses → clsToByte c < 256) ∧
    (∀ (x : Word) (j : Nat), j ∈ activeBits x ↔ j < 64 ∧ bitAt x j = true) ∧
    (∀ x : Word, (activeBits x).Nodup) ∧
    (∀ x : Word, (activeBits x).length ≤ 64) := by sorry

theorem rule110_rotation_and_packing :
    (∀ l c r : Bool, rule l c r =
      (110 : Nat).testBit (4 * l.toNat + 2 * c.toNat + r.toNat)) ∧
    (∀ (s : Word) (i : Fin 64), cell (caStep64 s) i = caStep (cell s) i) ∧
    (∀ (s : Word) (steps : Nat),
      cell (Nat.repeat caStep64 steps s) = Nat.repeat caStep steps (cell s)) ∧
    (∀ v : Word, rotl64 v 0 = v) ∧
    (∀ v : Word, rotl64 v 64 = v) ∧
    (∀ (v : Word) (s : Nat), (rotl64 v s).rotateRight (s % 64) = v) ∧
    (∀ (a b : Nat) (x : Word), caRepeat (a + b) x = caRepeat a (caRepeat b x)) ∧
    (∀ (x y z : Word), popcount64 (x ^^^ z) ≤
      popcount64 (x ^^^ y) + popcount64 (y ^^^ z)) := by sorry

theorem evolve_byte_window :
    (∀ (w : Nat) (xs : List Nat), (suffixN w xs).length ≤ w) ∧
    (∀ (w : Nat) (xs : List Nat), xs.length ≤ w → suffixN w xs = xs) ∧
    (∀ xs : List Nat, suffixN 0 xs = []) ∧
    (∀ (b : Nat) (xs : List Nat) (w : Nat),
      suffixN (w + 1) (b :: xs) =
        if xs.length ≤ w then b :: xs else suffixN (w + 1) xs) ∧
    (∀ (buf : List Nat) (steps : Nat),
      evolveByteWindow buf 0 steps = caRepeat steps background64) ∧
    (∀ (buf1 buf2 : List Nat) (width steps : Nat),
      suffixN width buf1 = suffixN width buf2 →
      evolveByteWindow buf1 width steps = evolveByteWindow buf2 width steps) ∧
    (∀ id : Nat, intentCasFor (id + 8) = intentCasFor id) := by sorry

theorem model_tensor_layout :
    (∀ (buf : List Nat) (p2 p1 u intent phi : Word),
      (computeScaleRows buf p2 p1 u intent phi).length = numScales) ∧
    (∀ (stems : List Word) (intent p1 u : Word),
      (stemRows stems intent p1 u).length = stems.length) ∧
    promptPhase [] = BitVec.ofNat 64 0 ∧
    numScales = 6 ∧ numClasses = 97 := by sorry

theorem column_router_range :
    (∀ (C s : Nat) (row : Word), 0 < C → route C s row < C) ∧
    (∀ (C s : Nat) (row : Word),
      route C s row = ((ca2 (row ^^^ rotl64 background64 ((s * 13 + 7) % 64))).toNat / 1024) % C) := by sorry

theorem scale_and_stem_rows :
    (scaleGain true 0 = 1 ∧ scaleGain true 1 = 2 ∧ scaleGain true 2 = 3 ∧
      scaleGain true 3 = 2 ∧ scaleGain true 4 = 3 ∧ scaleGain true 5 = 4) ∧
    (scaleGain false 0 = 0 ∧ scaleGain false 1 = 0 ∧ scaleGain false 2 = 0 ∧
      scaleGain false 3 = 1 ∧ scaleGain false 4 = 2 ∧ scaleGain false 5 = 5) ∧
    stemGain true = 2 ∧ stemGain false = 4 := by sorry

theorem score_all_bytes_readout :
    (∀ (m : Model) (C : Nat) (inside : Bool) (rows extra : List Word),
      (allScores m C inside rows extra).length = numClasses) ∧
    (∀ (m : Model) (C : Nat) (inside : Bool) (rows extra : List Word)
      (k : Nat), k < numClasses →
      (allScores m C inside rows extra)[k]? = some (scoreAt m C inside rows extra k)) ∧
    (∀ (m : Model) (C : Nat) (inside : Bool) (extra : List Word) (k : Nat),
      scoreAt m C inside [] extra k = stemScoreGains m C inside extra k) := by sorry

theorem perceptron_update_bounds :
    (∀ v : Int, -wLimit ≤ clampW v ∧ clampW v ≤ wLimit) ∧
    (∀ v : Int, -wLimit ≤ v → v ≤ wLimit → clampW v = v) ∧
    (∀ (m : Model) (s c : Nat) (bits : List Nat) (gold pred : Nat) (step : Int),
      (updateColumn m s c bits gold pred step).active s c = true) ∧
    (∀ (m : Model) (s c : Nat) (bits : List Nat) (gold pred : Nat) (step : Int),
      (∀ s' c' k, -wLimit ≤ m.bias s' c' k ∧ m.bias s' c' k ≤ wLimit) →
      (∀ s' c' k j, -wLimit ≤ m.weight s' c' k j ∧ m.weight s' c' k j ≤ wLimit) →
      (∀ s' c' k, -wLimit ≤ (updateColumn m s c bits gold pred step).bias s' c' k ∧
        (updateColumn m s c bits gold pred step).bias s' c' k ≤ wLimit) ∧
      (∀ s' c' k j, -wLimit ≤ (updateColumn m s c bits gold pred step).weight s' c' k j ∧
        (updateColumn m s c bits gold pred step).weight s' c' k j ≤ wLimit)) ∧
    (∀ (m : Model) (s c : Nat) (bits : List Nat) (gold pred : Nat) (step : Int),
      (updateColumn m s c bits gold pred step).bias s c gold =
        clampW (m.bias s c gold + step)) ∧
    (∀ (m : Model) (s c : Nat) (bits : List Nat) (gold pred : Nat) (step : Int)
      (hne : pred ≠ gold) (hp : pred < numClasses),
      (updateColumn m s c bits gold pred step).bias s c pred =
        clampW (m.bias s c pred - step)) ∧
    (∀ (m : Model) (s c s' c' : Nat) (bits : List Nat) (gold pred : Nat) (step : Int),
      ¬ (s' = s ∧ c' = c) →
      (updateColumn m s c bits gold pred step).bias s' c' = m.bias s' c' ∧
      (updateColumn m s c bits gold pred step).weight s' c' = m.weight s' c' ∧
      (updateColumn m s c bits gold pred step).active s' c' = m.active s' c') := by sorry

theorem train_pair_step_and_margin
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
    (oldGold - oldPred) < (newGold - newPred) ∧
    (∀ g r : Int, g - r < 16 → needsMarginUpdate g r = true) ∧
    (∀ g r : Int, 16 ≤ g - r → needsMarginUpdate g r = false) := by sorry

theorem generate_sampling_and_stop :
    (∀ (scores : List Int) (k : Nat) (v : Int),
      (setScore scores k v).length = scores.length) ∧
    (∀ (scores : List Int) (k : Nat) (v : Int),
      getScore (setScore scores k v) k =
        if k < scores.length then v else getScore scores k) ∧
    (∀ (stepI : Nat) (scores : List Int), stepI < 10 → 0 < scores.length →
      getScore (eosMaskScore stepI scores) 0 = -10000000) ∧
    (∀ (r5 : Word) (caBias : Nat),
      2 ≤ tieClass r5 caBias ∧ tieClass r5 caBias ≤ 96) ∧
    (∀ (r5 : Word) (caBias : Nat) (scores : List Int),
      tieClass r5 caBias < scores.length →
      getScore (tieBoostScore r5 caBias scores) (tieClass r5 caBias) =
        getScore scores (tieClass r5 caBias) + 12) ∧
    (∀ b : Nat, eosStop b = true ↔ b = 3) ∧
    (∀ (seen : List Trigram) (tri : Trigram) (stepI : Nat),
      tri ∈ seen → 30 ≤ stepI → trigramStop seen tri stepI) ∧
    (∀ (seen : List Trigram) (tri : Trigram) (stepI : Nat),
      stepI < 30 → ¬ trigramStop seen tri stepI) ∧
    (∀ (st : WordState) (b : Nat), isAlnum b = true →
      advanceWordState st b = { st with cur := st.cur ++ [b] }) ∧
    (∀ (st : WordState) (b : Nat), isAlnum b = false → st.cur.isEmpty = true →
      advanceWordState st b = st) := by sorry

theorem training_driver_and_shuffle :
    trainEpochs = 5 ∧ rlRounds = 2 ∧ trainBudget = 220 ∧ liveBudget = 260 ∧
    biasChoices = [0, 17, 53, 97] ∧
    (∀ (n i : Nat), 0 < n → shuffleIndex n i < n) ∧
    (∀ (n i j : Nat), 0 < n → Nat.Coprime n 7919 → i < n → j < n →
      shuffleIndex n i = shuffleIndex n j → i = j) ∧
    (∀ (ok tot : Nat), ok ≤ tot → accuracyPct ok tot ≤ 100) ∧
    (∀ r : Int, rewardWithEos r true = r + 20 ∧ rewardWithEos r false = r - 15) := by sorry

theorem sparse_checkpoint_roundtrip :
    (∀ (m : SparseModel) (s c : Nat), c ∈ m.active s →
      lookupEntry (saveScale m s) c = some (m.payload s c)) ∧
    (∀ m : SparseModel, (saveSparse m).header = [numScales, m.numCols, numClasses]) ∧
    (∀ m : SparseModel, (loadSparse (saveSparse m)).numCols = m.numCols) ∧
    (∀ (m : SparseModel) (s : Nat), s < numScales →
      listGetD (saveSparse m).scales s [] = saveScale m s) ∧
    (∀ (m : SparseModel) (s : Nat), s < numScales →
      (loadSparse (saveSparse m)).active s = m.active s) ∧
    (∀ (m : SparseModel) (s c : Nat), s < numScales → c ∈ m.active s →
      (loadSparse (saveSparse m)).payload s c = m.payload s c) := by sorry
end CA110Challenge
