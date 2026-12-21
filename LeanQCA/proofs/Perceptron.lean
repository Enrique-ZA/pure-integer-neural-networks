import proofs.Fiber
/-!
# QCA integer perceptron and byte-level language model

Formalizes Sections 8 and 9 of `Latex/QCA.md`: clipped mistake updates,
exact score movement, byte classes, routing, payload windows, parameter
memory, margin decisions, EOS suppression, and accuracy reporting.
-/

namespace QCA

/-! ## Clipped integer perceptron -/

/-- Perceptron weight limit `W_LIMIT = 4096`. -/
def wLimit : Int := 4096

/-- Saturating weight clip. -/
def clipW (v : Int) : Int := clip (-wLimit) wLimit v

theorem clipW_bounds (v : Int) :
    -wLimit ≤ clipW v ∧ clipW v ≤ wLimit :=
  ⟨le_clip _ _ _, clip_le _ _ _ (by unfold wLimit; decide)⟩

theorem clipW_id (v : Int) (hlo : -wLimit ≤ v) (hhi : v ≤ wLimit) :
    clipW v = v :=
  clip_id _ _ _ hlo hhi

/-- Sign of the target: `+1` for class `1`, `-1` for class `0`. -/
def signed (y : Bool) : Int := if y then 1 else -1

theorem signed_pos {y : Bool} (hy : y = true) : 0 < signed y := by
  subst hy; simp [signed]

theorem signed_neg {y : Bool} (hy : y = false) : signed y < 0 := by
  subst hy; simp [signed]

/-- One clipped perceptron update. -/
def updateW (eta : Int) (y : Bool) (w : Int) : Int := clipW (w + eta * signed y)

theorem updateW_bounds (eta : Int) (y : Bool) (w : Int) :
    -wLimit ≤ updateW eta y w ∧ updateW eta y w ≤ wLimit :=
  clipW_bounds _

theorem updateW_gt {eta w : Int} {y : Bool} (heta : 0 < eta) (hy : y = true)
    (hlo : -wLimit ≤ w + eta * signed y) (hhi : w + eta * signed y ≤ wLimit) :
    w < updateW eta y w := by
  have hpos : 0 < eta * signed y := Int.mul_pos heta (signed_pos hy)
  unfold updateW
  rw [clipW_id _ hlo hhi]
  omega

theorem updateW_lt {eta w : Int} {y : Bool} (heta : 0 < eta) (hy : y = false)
    (hlo : -wLimit ≤ w + eta * signed y) (hhi : w + eta * signed y ≤ wLimit) :
    updateW eta y w < w := by
  have hneg : eta * signed y < 0 := Int.mul_neg_of_pos_of_neg heta (signed_neg hy)
  unfold updateW
  rw [clipW_id _ hlo hhi]
  omega

/-- Perceptron score on the active set. -/
def score (bias : Int) (w : Nat → Int) (A : List Nat) : Int :=
  bias + A.foldl (fun acc j => acc + w j) 0

/-- Threshold prediction `[z > 0]`. -/
def predict (z : Int) : Bool := decide (0 < z)

/-- Weight vector after updating every active feature. -/
def updateAll (eta : Int) (y : Bool) (A : List Nat) (w : Nat → Int) : Nat → Int :=
  fun j => if j ∈ A then updateW eta y (w j) else w j

theorem foldl_ite_of_mem (l : List Nat) (P : Nat → Prop) [DecidablePred P]
    (u v : Nat → Int) (init : Int) (h : ∀ j ∈ l, P j) :
    l.foldl (fun acc j => acc + (if P j then u j else v j)) init =
      l.foldl (fun acc j => acc + u j) init := by
  induction l generalizing init with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [ite_eq_left (h x (by simp))]
    exact ih (init + u x) (fun j hj => h j (List.mem_cons_of_mem _ hj))

theorem foldl_add_init (l : List Nat) (f : Nat → Int) (a d : Int) :
    l.foldl (fun acc j => acc + f j) (a + d) =
      l.foldl (fun acc j => acc + f j) a + d := by
  induction l generalizing a with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [show a + d + f x = (a + f x) + d by omega, ih]

theorem fold_add_const_aux (A : List Nat) (f : Nat → Int) (d init : Int)
    (hnd : A.Nodup)
    (hb : ∀ j ∈ A, -wLimit ≤ f j + d ∧ f j + d ≤ wLimit) :
    A.foldl (fun acc j => acc + clipW (f j + d)) init =
      A.foldl (fun acc j => acc + f j) init + A.length * d := by
  induction A generalizing init with
  | nil => simp
  | cons x xs ih =>
    have hxs : xs.Nodup := (List.nodup_cons.mp hnd).2
    have hbxs : ∀ j ∈ xs, -wLimit ≤ f j + d ∧ f j + d ≤ wLimit :=
      fun j hj => hb j (List.mem_cons_of_mem _ hj)
    simp only [List.foldl_cons, List.length_cons]
    rw [clipW_id (f x + d) (hb x (by simp)).1 (hb x (by simp)).2]
    rw [ih (init + (f x + d)) hxs hbxs]
    rw [← Int.add_assoc, foldl_add_init]
    have hcast : ((xs.length + 1 : Nat) : Int) = (xs.length : Int) + 1 := by
      rw [Int.natCast_add, Int.natCast_one]
    rw [hcast, Int.add_mul, Int.one_mul]
    omega

theorem fold_add_const (A : List Nat) (f : Nat → Int) (d : Int) (hnd : A.Nodup)
    (hb : ∀ j ∈ A, -wLimit ≤ f j + d ∧ f j + d ≤ wLimit) :
    A.foldl (fun acc j => acc + clipW (f j + d)) 0 =
      A.foldl (fun acc j => acc + f j) 0 + A.length * d :=
  fold_add_const_aux A f d 0 hnd hb

/-- Exact score movement of one clipped mistake update. -/
theorem score_update (eta : Int) (y : Bool) (A : List Nat) (bias : Int)
    (w : Nat → Int) (hnd : A.Nodup) (_heta : 0 < eta)
    (hb : ∀ j ∈ A, -wLimit ≤ w j + eta * signed y ∧ w j + eta * signed y ≤ wLimit)
    (hbias : -wLimit ≤ bias + eta * signed y ∧ bias + eta * signed y ≤ wLimit) :
    score (clipW (bias + eta * signed y)) (updateAll eta y A w) A =
      score bias w A + (A.length + 1) * (eta * signed y) := by
  unfold score updateAll
  rw [clipW_id _ hbias.1 hbias.2]
  have hite : A.foldl (fun acc j => acc + (if j ∈ A then updateW eta y (w j) else w j)) 0 =
      A.foldl (fun acc j => acc + updateW eta y (w j)) 0 :=
    foldl_ite_of_mem A (fun j => j ∈ A) _ _ _ (fun j hj => hj)
  have hfold : A.foldl (fun acc j => acc + updateW eta y (w j)) 0 =
      A.foldl (fun acc j => acc + w j) 0 + A.length * (eta * signed y) := by
    simpa [updateW] using fold_add_const A w (eta * signed y) hnd hb
  rw [hite, hfold]
  rw [Int.add_mul, Int.one_mul]
  omega

/-- Accuracy percentage `floor(100 hits / max 1 total)`. -/
def accuracyPct (hits total : Nat) : Nat :=
  (100 * hits) / Nat.max 1 total

theorem accuracyPct_le_100 (hits total : Nat) (h : hits ≤ total) :
    accuracyPct hits total ≤ 100 := by
  unfold accuracyPct
  cases total with
  | zero =>
    have h0 : hits = 0 := by omega
    simp [h0]
  | succ t =>
    have hmax : Nat.max 1 (t + 1) = t + 1 := Nat.max_eq_right (by omega)
    rw [hmax]
    have hmul : 100 * hits ≤ 100 * (t + 1) := by omega
    have hmul' : 100 * hits ≤ (t + 1) * 100 := by
      rw [Nat.mul_comm (t + 1) 100]
      exact hmul
    exact Nat.div_le_of_le_mul hmul' 

/-! ## Byte classes -/

/-- Number of byte classes. -/
def numClasses : Nat := 97

/-- Byte to class: EOS `3` -> 0, newline `10` -> 1, printable -> 2+, else 255. -/
def byteToCls (b : Nat) : Nat :=
  if b = 3 then 0
  else if b = 10 then 1
  else if 32 ≤ b ∧ b ≤ 126 then 2 + (b - 32)
  else 255

/-- Class to byte. -/
def clsToByte (c : Nat) : Nat :=
  if c = 0 then 3
  else if c = 1 then 10
  else if 2 ≤ c ∧ c ≤ 96 then 32 + (c - 2)
  else 0

/-- Bytes covered by the class map. -/
def validByte (b : Nat) : Prop :=
  b = 3 ∨ b = 10 ∨ (32 ≤ b ∧ b ≤ 126)

theorem validByte_iff_cls_lt (b : Nat) : byteToCls b < numClasses ↔ validByte b := by
  unfold byteToCls numClasses validByte
  by_cases h3 : b = 3
  · subst b; simp
  · by_cases h10 : b = 10
    · subst b; simp [h3]
    · by_cases h32 : 32 ≤ b ∧ b ≤ 126
      · simp [h3, h10, h32]
        omega
      · simp [h3, h10, h32]

theorem clsToByte_byteToCls (b : Nat) (hb : validByte b) :
    clsToByte (byteToCls b) = b := by
  unfold validByte at hb
  rcases hb with rfl | rfl | ⟨hlo, hhi⟩
  · rfl
  · rfl
  · have h3 : b ≠ 3 := by omega
    have h10 : b ≠ 10 := by omega
    have hcls : byteToCls b = 2 + (b - 32) := by
      unfold byteToCls
      simp [h3, h10, hlo, hhi]
    rw [hcls]
    unfold clsToByte
    have hn1 : ¬ (2 + (b - 32) = 1) := by omega
    have hin : 2 ≤ 2 + (b - 32) ∧ 2 + (b - 32) ≤ 96 := by omega
    simp [hn1, hin]
    omega

theorem byteToCls_clsToByte (c : Nat) (hc : c < numClasses) :
    byteToCls (clsToByte c) = c := by
  unfold numClasses at hc
  by_cases h0 : c = 0
  · subst c; rfl
  · by_cases h1 : c = 1
    · subst c; rfl
    · have hge2 : 2 ≤ c := by omega
      have hle96 : c ≤ 96 := by omega
      have hcls : clsToByte c = 32 + (c - 2) := by
        unfold clsToByte
        simp [h0, h1, hge2, hle96]
      rw [hcls]
      unfold byteToCls
      have hn3 : ¬ (32 + (c - 2) = 3) := by omega
      have hn10 : ¬ (32 + (c - 2) = 10) := by omega
      have hin : 32 ≤ 32 + (c - 2) ∧ 32 + (c - 2) ≤ 126 := by omega
      simp [hn3, hn10, hin]
      omega

/-! ## Routing, payload windows, parameter memory -/

/-- Column router: FNV-style mixing of active indices modulo `C`. -/
def route (C s : Nat) (A : List Nat) : Nat :=
  (A.foldl (fun h j => mask64 (Nat.xor h (0x9E3779B97F4A7C15 + j + (h <<< 6) + (h >>> 2))))
    (mask64 (Nat.xor fnvInit (0x9E3779B97F4A7C15 * s)))) % C

theorem route_lt (C s : Nat) (A : List Nat) (hC : 0 < C) : route C s A < C :=
  Nat.mod_lt _ hC

/-- Suffix window of width `w`. -/
def suffixN (w : Nat) (xs : List Nat) : List Nat :=
  if xs.length ≤ w then xs else xs.drop (xs.length - w)

theorem suffixN_length_le (w : Nat) (xs : List Nat) : (suffixN w xs).length ≤ w := by
  unfold suffixN
  by_cases h : xs.length ≤ w
  · simp [h]
  · simp [h]
    omega

theorem payload0_length (buf : List Nat) : (suffixN 2 buf).length ≤ 2 :=
  suffixN_length_le _ _

theorem payload1_length (buf : List Nat) : (suffixN 5 buf).length ≤ 5 :=
  suffixN_length_le _ _

theorem payload2_length (buf : List Nat) : (suffixN 8 buf).length ≤ 8 :=
  suffixN_length_le _ _

/-- Parameter bytes `2 S C (97 D + 97)`. -/
def nbytes (S C D : Nat) : Nat := 2 * S * C * (numClasses * D + numClasses)

theorem nbytes_source : nbytes 6 16384 64 = 1239613440 := by decide

/-! ## Margin rule, EOS suppression -/

/-- Margin update needed when gold minus runner-up is below `16`. -/
def needsMargin (gold runnerUp : Int) : Bool := decide (gold - runnerUp < 16)

theorem needsMargin_true {g r : Int} (h : g - r < 16) : needsMargin g r = true := by
  simp [needsMargin, h]

theorem needsMargin_false {g r : Int} (h : 16 ≤ g - r) : needsMargin g r = false := by
  simp [needsMargin]
  omega

/-- Replace entry `k` of a score list. -/
def setScore : List Int → Nat → Int → List Int
  | [], _, _ => []
  | _ :: xs, 0, v => v :: xs
  | x :: xs, k + 1, v => x :: setScore xs k v

/-- Read entry `k` of a score list. -/
def getScore : List Int → Nat → Int
  | [], _ => 0
  | x :: _, 0 => x
  | _ :: xs, k + 1 => getScore xs k

/-- Suppress EOS (class 0) for the first five generated bytes. -/
def eosMaskScore (stepI : Nat) (scores : List Int) : List Int :=
  if stepI < 5 then setScore scores 0 (-10000000) else scores

theorem eosMaskScore_first (stepI : Nat) (scores : List Int) (h : stepI < 5)
    (hlen : 0 < scores.length) :
    getScore (eosMaskScore stepI scores) 0 = -10000000 := by
  cases scores with
  | nil => simp at hlen
  | cons x xs => simp [eosMaskScore, h, setScore, getScore]

/-- EOS stop predicate. -/
def eosStop (nextByte : Nat) : Bool := nextByte == 3

theorem eosStop_iff (b : Nat) : eosStop b = true ↔ b = 3 := by
  simp [eosStop]

end QCA
