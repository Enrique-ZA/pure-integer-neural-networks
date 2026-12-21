/-!
# CA110 byte alphabet and 64-cell active-bit extraction

Formalizes the 97-class byte table (`BYTE_TO_CLS`, `CLS_TO_BYTE`), constants
`NUM_CLASSES = 97`, `NUM_SCALES = 6`, `W_LIMIT = 4096`, and active-bit
extraction `active_bits_64` from `Source/ca110_perceptron.py`.
-/

namespace CA110

abbrev Word := BitVec 64

def numClasses : Nat := 97

def numScales : Nat := 6

def wLimit : Int := 4096

def eosByte : Nat := 3

/-- Byte-to-class map with sentinel `255` for bytes outside the alphabet. -/
def byteToCls (b : Nat) : Nat :=
  if b = 3 then 0
  else if b = 10 then 1
  else if 32 ≤ b ∧ b ≤ 126 then 2 + (b - 32)
  else 255

/-- Class-to-byte inverse on classes `0..96`. -/
def clsToByte (c : Nat) : Nat :=
  if c = 0 then 3
  else if c = 1 then 10
  else if 2 ≤ c ∧ c ≤ 96 then 32 + (c - 2)
  else 0

/-- Validity predicate matching the three mapped byte groups. -/
def validByte (b : Nat) : Prop :=
  b = 3 ∨ b = 10 ∨ (32 ≤ b ∧ b ≤ 126)

theorem validByte_iff_cls_lt (b : Nat) : byteToCls b < numClasses ↔ validByte b := by
  unfold byteToCls numClasses validByte
  by_cases h3 : b = 3
  · subst b
    simp
  · by_cases h10 : b = 10
    · subst b
      simp [h3]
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
  · subst h0; rfl
  · by_cases h1 : c = 1
    · subst h1; rfl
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

theorem clsToByte_lt_256 (c : Nat) (hc : c < numClasses) :
    clsToByte c < 256 := by
  unfold numClasses at hc
  unfold clsToByte
  by_cases h0 : c = 0
  · subst h0; simp
  · by_cases h1 : c = 1
    · subst h1; simp [h0]
    · have hge2 : 2 ≤ c := by omega
      have hle96 : c ≤ 96 := by omega
      simp [h0, h1, hge2, hle96]
      omega

/-- Byte-local bit lookup `_BYTE_BIT_LUT`. -/
def byteBit (v k : Nat) : Bool :=
  decide ((v / 2 ^ k) % 2 = 1)

/-- Bit `j` of a 64-bit word. -/
def bitAt (x : Word) (j : Nat) : Bool := x.getLsbD j

/-- Active bit indices `[0..63]` of a 64-cell Rule 110 row. -/
def activeBits (x : Word) : List Nat :=
  (List.range 64).filter (fun j => bitAt x j)

theorem mem_activeBits (x : Word) (j : Nat) :
    j ∈ activeBits x ↔ j < 64 ∧ bitAt x j = true := by
  simp [activeBits, bitAt]

theorem activeBits_nodup (x : Word) : (activeBits x).Nodup := by
  unfold activeBits
  exact List.Pairwise.filter (fun j => bitAt x j) List.nodup_range

theorem activeBits_length_le (x : Word) : (activeBits x).length ≤ 64 := by
  unfold activeBits
  have h := List.length_filter_le (fun j => decide (bitAt x j)) (List.range 64)
  simpa using h

end CA110
