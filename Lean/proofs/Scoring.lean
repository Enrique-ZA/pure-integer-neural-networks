import proofs.Model
/-!
# CA110 perceptron scoring and mistake-driven updates

Formalizes `score_all_bytes`, scale gains, stem routing weights, column
readout, saturating update clipping, and the active-column update rule from
`Source/ca110_perceptron.py`.
-/


namespace CA110

/-- Pure-integer sparse perceptron model: biases, weights, active columns. -/
structure Model where
  bias : Nat → Nat → Nat → Int
  weight : Nat → Nat → Nat → Nat → Int
  active : Nat → Nat → Bool

def columnScore (m : Model) (s c : Nat) (bits : List Nat) (k : Nat) : Int :=
  m.bias s c k + bits.foldl (fun acc j => acc + m.weight s c k j) 0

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

theorem allScores_length (m : Model) (C : Nat) (inside : Bool)
    (rows extra : List Word) :
    (allScores m C inside rows extra).length = numClasses := by
  simp [allScores, numClasses]

theorem allScores_get (m : Model) (C : Nat) (inside : Bool)
    (rows extra : List Word) (k : Nat) (hk : k < numClasses) :
    (allScores m C inside rows extra)[k]? = some (scoreAt m C inside rows extra k) := by
  unfold allScores numClasses at *
  simp only [List.getElem?_map, List.getElem?_range hk, Option.map_some]

theorem scoreAt_empty_rows (m : Model) (C : Nat) (inside : Bool)
    (extra : List Word) (k : Nat) :
    scoreAt m C inside [] extra k = stemScoreGains m C inside extra k := by
  simp [scoreAt, scaleScore, scaleScoreGains]

theorem scaleGain_true_values :
    scaleGain true 0 = 1 ∧ scaleGain true 1 = 2 ∧ scaleGain true 2 = 3 ∧
    scaleGain true 3 = 2 ∧ scaleGain true 4 = 3 ∧ scaleGain true 5 = 4 := by
  decide

theorem scaleGain_false_values :
    scaleGain false 0 = 0 ∧ scaleGain false 1 = 0 ∧ scaleGain false 2 = 0 ∧
    scaleGain false 3 = 1 ∧ scaleGain false 4 = 2 ∧ scaleGain false 5 = 5 := by
  decide

theorem stemGain_values :
    stemGain true = 2 ∧ stemGain false = 4 := by
  decide

/-- Saturating integer clamp to `[-W_LIMIT, W_LIMIT] = [-4096, 4096]`. -/
def clampW (v : Int) : Int :=
  if v > wLimit then wLimit else if v < -wLimit then -wLimit else v

theorem clampW_bounds (v : Int) :
    -wLimit ≤ clampW v ∧ clampW v ≤ wLimit := by
  unfold clampW wLimit
  split
  · omega
  · split <;> omega

theorem clampW_id_of_bounds (v : Int)
    (hlo : -wLimit ≤ v) (hhi : v ≤ wLimit) : clampW v = v := by
  unfold clampW wLimit at *
  split
  · omega
  · split <;> omega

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

/-- One routed-column mistake update, activating the column. -/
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

theorem updateColumn_active (m : Model) (s c : Nat) (bits : List Nat)
    (gold pred : Nat) (step : Int) :
    (updateColumn m s c bits gold pred step).active s c = true := by
  simp [updateColumn]

theorem updateBiasEntry_bounds (m : Model) (s c k gold pred : Nat) (step : Int)
    (hb : -wLimit ≤ m.bias s c k ∧ m.bias s c k ≤ wLimit) :
    -wLimit ≤ updateBiasEntry m s c k gold pred step ∧
      updateBiasEntry m s c k gold pred step ≤ wLimit := by
  unfold updateBiasEntry
  by_cases hg : k = gold
  · rw [ite_eq_left hg]
    exact clampW_bounds _
  · by_cases hp : k = pred ∧ pred < numClasses
    · rw [ite_eq_right hg, ite_eq_left hp]
      exact clampW_bounds _
    · rw [ite_eq_right hg, ite_eq_right hp]
      exact hb

theorem updateWeightEntry_bounds (m : Model) (s c k j gold pred : Nat)
    (bits : List Nat) (step : Int)
    (hw : -wLimit ≤ m.weight s c k j ∧ m.weight s c k j ≤ wLimit) :
    -wLimit ≤ updateWeightEntry m s c k j gold pred bits step ∧
      updateWeightEntry m s c k j gold pred bits step ≤ wLimit := by
  unfold updateWeightEntry
  by_cases hc : bits.contains j
  · rw [ite_eq_left hc]
    by_cases hg : k = gold
    · rw [ite_eq_left hg]
      exact clampW_bounds _
    · by_cases hp : k = pred ∧ pred < numClasses
      · rw [ite_eq_right hg, ite_eq_left hp]
        exact clampW_bounds _
      · rw [ite_eq_right hg, ite_eq_right hp]
        exact hw
  · rw [ite_eq_right hc]
    exact hw

theorem updateColumn_bounds (m : Model) (s c : Nat) (bits : List Nat)
    (gold pred : Nat) (step : Int)
    (hB : ∀ s' c' k, -wLimit ≤ m.bias s' c' k ∧ m.bias s' c' k ≤ wLimit)
    (hW : ∀ s' c' k j, -wLimit ≤ m.weight s' c' k j ∧ m.weight s' c' k j ≤ wLimit) :
    (∀ s' c' k, -wLimit ≤ (updateColumn m s c bits gold pred step).bias s' c' k ∧
        (updateColumn m s c bits gold pred step).bias s' c' k ≤ wLimit) ∧
    (∀ s' c' k j, -wLimit ≤ (updateColumn m s c bits gold pred step).weight s' c' k j ∧
        (updateColumn m s c bits gold pred step).weight s' c' k j ≤ wLimit) := by
  constructor
  · intro s' c' k
    simp only [updateColumn]
    change -wLimit ≤
        (if s' = s ∧ c' = c then updateBiasEntry m s c k gold pred step else m.bias s' c' k) ∧
      (if s' = s ∧ c' = c then updateBiasEntry m s c k gold pred step else m.bias s' c' k) ≤ wLimit
    by_cases hsc : s' = s ∧ c' = c
    · rw [ite_eq_left hsc]
      exact updateBiasEntry_bounds m s c k gold pred step (hB s c k)
    · rw [ite_eq_right hsc]
      exact hB s' c' k
  · intro s' c' k j
    simp only [updateColumn]
    change -wLimit ≤
        (if s' = s ∧ c' = c then updateWeightEntry m s c k j gold pred bits step else m.weight s' c' k j) ∧
      (if s' = s ∧ c' = c then updateWeightEntry m s c k j gold pred bits step else m.weight s' c' k j) ≤ wLimit
    by_cases hsc : s' = s ∧ c' = c
    · rw [ite_eq_left hsc]
      exact updateWeightEntry_bounds m s c k j gold pred bits step (hW s c k j)
    · rw [ite_eq_right hsc]
      exact hW s' c' k j

theorem updateColumn_gold_bias (m : Model) (s c : Nat) (bits : List Nat)
    (gold pred : Nat) (step : Int) :
    (updateColumn m s c bits gold pred step).bias s c gold =
      clampW (m.bias s c gold + step) := by
  simp [updateColumn, updateBiasEntry]

theorem updateColumn_pred_bias (m : Model) (s c : Nat) (bits : List Nat)
    (gold pred : Nat) (step : Int) (hne : pred ≠ gold) (hp : pred < numClasses) :
    (updateColumn m s c bits gold pred step).bias s c pred =
      clampW (m.bias s c pred - step) := by
  simp [updateColumn, updateBiasEntry, hne, hp]

theorem updateColumn_other_bias (m : Model) (s c : Nat) (bits : List Nat)
    (gold pred k : Nat) (step : Int) (hkg : k ≠ gold)
    (hkp : k ≠ pred ∨ ¬ pred < numClasses) :
    (updateColumn m s c bits gold pred step).bias s c k = m.bias s c k := by
  have hkp' : ¬ (k = pred ∧ pred < numClasses) := by
    intro h
    rcases hkp with hne | hnot
    · exact hne h.1
    · exact hnot h.2
  simp only [updateColumn]
  change updateBiasEntry m s c k gold pred step = m.bias s c k
  unfold updateBiasEntry
  rw [ite_eq_right hkg, ite_eq_right hkp']

theorem updateColumn_outside (m : Model) (s c s' c' : Nat) (bits : List Nat)
    (gold pred : Nat) (step : Int) (hout : ¬ (s' = s ∧ c' = c)) :
    (updateColumn m s c bits gold pred step).bias s' c' =
        m.bias s' c' ∧
    (updateColumn m s c bits gold pred step).weight s' c' = m.weight s' c' ∧
    (updateColumn m s c bits gold pred step).active s' c' = m.active s' c' := by
  simp [updateColumn, hout]

theorem updateStart_true : (if true then 0 else 3) = 0 := rfl

theorem updateStart_false : (if false then 0 else 3) = 3 := rfl

end CA110
