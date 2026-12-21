import proofs.Imported
/-!
# CA110 model rows, routing, and prompt context

Formalizes `route`, `compute_scale_rows`, `_stem_rows`, and `_prompt_phase`
from `Source/ca110_perceptron.py`.
-/


namespace CA110

def ca2 (x : Word) : Word := caRepeat 2 x

/-- Pure-integer Rule 110 column router into `[0, C - 1]`. -/
def route (C s : Nat) (row : Word) : Nat :=
  ((ca2 (row ^^^ rotl64 background64 ((s * 13 + 7) % 64))).toNat / 1024) % C

/-- Exact window feeder used by scale rows 0..2. -/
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

theorem route_lt (C s : Nat) (row : Word) (hC : 0 < C) :
    route C s row < C := by
  unfold route
  exact Nat.mod_lt _ hC

theorem computeScaleRows_length (buf : List Nat) (p2 p1 u intent phi : Word) :
    (computeScaleRows buf p2 p1 u intent phi).length = numScales := rfl

theorem stemRows_length (stems : List Word) (intent p1 u : Word) :
    (stemRows stems intent p1 u).length = stems.length := by
  simp [stemRows]

theorem promptPhase_nil : promptPhase [] = BitVec.ofNat 64 0 := rfl

theorem suffixN_length_le (w : Nat) (xs : List Nat) :
    (suffixN w xs).length ≤ w := by
  unfold suffixN
  by_cases h : xs.length ≤ w
  · simp [h]
  · have hlt : w ≤ xs.length := Nat.le_of_not_ge h
    simp [h]
    omega

theorem suffixN_self_of_le (w : Nat) (xs : List Nat) (h : xs.length ≤ w) :
    suffixN w xs = xs := by
  unfold suffixN
  simp [h]

theorem suffixN_zero (xs : List Nat) : suffixN 0 xs = [] := by
  unfold suffixN
  by_cases h : xs.length ≤ 0
  · have h0 : xs = [] := List.length_eq_zero_iff.mp (by omega)
    subst h0
    simp
  · simp [h]

theorem evolveByteWindow_cons_suffix (b : Nat) (xs : List Nat) (w : Nat) :
    suffixN (w + 1) (b :: xs) =
      if xs.length ≤ w then b :: xs else suffixN (w + 1) xs := by
  unfold suffixN
  by_cases hx : xs.length ≤ w
  · have h1 : (b :: xs).length ≤ w + 1 := by simp; omega
    simp [hx]
  · have hxlt : w < xs.length := Nat.lt_of_not_ge hx
    have h1 : ¬ ((b :: xs).length ≤ w + 1) := by simp; omega
    by_cases h2 : xs.length ≤ w + 1
    · have heq : xs.length = w + 1 := by omega
      have hlen : (b :: xs).length - (w + 1) = 1 := by simp; omega
      simp only [hx, h1, h2, ite_false, ite_true, hlen]
      simp
    · simp only [hx, h1, h2, ite_false]
      change (b :: xs).drop (xs.length + 1 - (w + 1)) = xs.drop (xs.length - (w + 1))
      have hlen : xs.length + 1 - (w + 1) = xs.length - w := by omega
      rw [hlen]
      have hpos : xs.length - w = (xs.length - (w + 1)) + 1 := by omega
      rw [hpos, List.drop_succ_cons]

theorem evolveByteWindow_zero_width (buf : List Nat) (steps : Nat) :
    evolveByteWindow buf 0 steps = caRepeat steps background64 := by
  unfold evolveByteWindow
  rw [suffixN_zero]
  rfl

theorem evolveByteWindow_suffix_congr (buf1 buf2 : List Nat) (width steps : Nat)
    (h : suffixN width buf1 = suffixN width buf2) :
    evolveByteWindow buf1 width steps = evolveByteWindow buf2 width steps := by
  unfold evolveByteWindow
  rw [h]

end CA110
