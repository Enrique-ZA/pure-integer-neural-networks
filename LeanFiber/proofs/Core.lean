/-!
# QLAT core integer primitives

Machine-word masks, signed field interpretations, clamping and absolute
value, formalizing Section 2 of `Latex/Fiber.md`.
-/

namespace Fiber

/-! ## Machine words and masks -/

/-- `2^32` as a literal word modulus. -/
def m32 : Nat := 4294967296

/-- `2^64` as a literal word modulus. -/
def m64 : Nat := 18446744073709551616

theorem m32_eq_pow : m32 = 2 ^ 32 := by decide

theorem m64_eq_pow : m64 = 2 ^ 64 := by decide

theorem m32_pos : 0 < m32 := by decide

theorem m64_pos : 0 < m64 := by decide

/-- Reduction modulo `2^32`. -/
def mask32 (x : Nat) : Nat := x % m32

/-- Reduction modulo `2^64`. -/
def mask64 (x : Nat) : Nat := x % m64

theorem mask32_lt (x : Nat) : mask32 x < m32 := Nat.mod_lt _ m32_pos

theorem mask64_lt (x : Nat) : mask64 x < m64 := Nat.mod_lt _ m64_pos

theorem mask32_id {x : Nat} (h : x < m32) : mask32 x = x := Nat.mod_eq_of_lt h

theorem mask64_id {x : Nat} (h : x < m64) : mask64 x = x := Nat.mod_eq_of_lt h

theorem mask32_mask32 (x : Nat) : mask32 (mask32 x) = mask32 x :=
  Nat.mod_eq_of_lt (mask32_lt x)

theorem mask64_mask64 (x : Nat) : mask64 (mask64 x) = mask64 x :=
  Nat.mod_eq_of_lt (mask64_lt x)

theorem xor_lt_m32 {a b : Nat} (ha : a < m32) (hb : b < m32) :
    Nat.xor a b < m32 := by
  rw [m32_eq_pow] at ha hb ⊢
  exact Nat.xor_lt_two_pow ha hb

theorem xor_lt_m64 {a b : Nat} (ha : a < m64) (hb : b < m64) :
    Nat.xor a b < m64 := by
  rw [m64_eq_pow] at ha hb ⊢
  exact Nat.xor_lt_two_pow ha hb

/-! ## Signed field interpretations -/

/-- Signed 8-bit interpretation of the low byte. -/
def signed8 (x : Nat) : Int :=
  if x % 256 < 128 then ((x % 256 : Nat) : Int) else ((x % 256 : Nat) : Int) - 256

theorem signed8_bounds (x : Nat) : -128 ≤ signed8 x ∧ signed8 x ≤ 127 := by
  unfold signed8
  have h := Nat.mod_lt x (by decide : 0 < 256)
  split <;> omega

/-- Signed 16-bit interpretation. -/
def signed16 (x : Nat) : Int :=
  if x % 65536 < 32768 then ((x % 65536 : Nat) : Int)
  else ((x % 65536 : Nat) : Int) - 65536

theorem signed16_bounds (x : Nat) :
    -32768 ≤ signed16 x ∧ signed16 x ≤ 32767 := by
  unfold signed16
  have h := Nat.mod_lt x (by decide : 0 < 65536)
  split <;> omega

/-- Signed 32-bit interpretation. -/
def signed32 (x : Nat) : Int :=
  if x % m32 < 2147483648 then ((x % m32 : Nat) : Int)
  else ((x % m32 : Nat) : Int) - 4294967296

theorem signed32_bounds (x : Nat) :
    -2147483648 ≤ signed32 x ∧ signed32 x ≤ 2147483647 := by
  unfold signed32 m32
  have h := Nat.mod_lt x (by decide : 0 < 4294967296)
  split <;> omega

/-- Signed 4-bit interpretation. -/
def signed4 (x : Nat) : Int :=
  if x % 16 < 8 then ((x % 16 : Nat) : Int) else ((x % 16 : Nat) : Int) - 16

theorem signed4_bounds (x : Nat) : -8 ≤ signed4 x ∧ signed4 x ≤ 7 := by
  unfold signed4
  have h := Nat.mod_lt x (by decide : 0 < 16)
  split <;> omega

/-- Signed 3-bit interpretation. -/
def signed3 (x : Nat) : Int :=
  if x % 8 < 4 then ((x % 8 : Nat) : Int) else ((x % 8 : Nat) : Int) - 8

theorem signed3_bounds (x : Nat) : -4 ≤ signed3 x ∧ signed3 x ≤ 3 := by
  unfold signed3
  have h := Nat.mod_lt x (by decide : 0 < 8)
  split <;> omega

/-! ## Two's-complement words -/

/-- Low 8 bits of an integer. -/
def toWord8 (x : Int) : Nat := (x % 256).toNat

/-- Low 16 bits of an integer. -/
def toWord16 (x : Int) : Nat := (x % 65536).toNat

/-- Low 32 bits of an integer. -/
def toWord32 (x : Int) : Nat := (x % 4294967296).toNat

/-- Low 4 bits of an integer. -/
def toWord4 (x : Int) : Nat := (x % 16).toNat

/-- Low 3 bits of an integer. -/
def toWord3 (x : Int) : Nat := (x % 8).toNat

theorem toWord8_lt (x : Int) : toWord8 x < 256 := by
  unfold toWord8
  have h0 : 0 ≤ x % 256 := Int.emod_nonneg _ (by decide)
  rw [Int.toNat_lt h0]
  exact Int.emod_lt_of_pos _ (by decide)

theorem toWord16_lt (x : Int) : toWord16 x < 65536 := by
  unfold toWord16
  have h0 : 0 ≤ x % 65536 := Int.emod_nonneg _ (by decide)
  rw [Int.toNat_lt h0]
  exact Int.emod_lt_of_pos _ (by decide)

theorem toWord32_lt (x : Int) : toWord32 x < 4294967296 := by
  unfold toWord32
  have h0 : 0 ≤ x % 4294967296 := Int.emod_nonneg _ (by decide)
  rw [Int.toNat_lt h0]
  exact Int.emod_lt_of_pos _ (by decide)

theorem toWord4_lt (x : Int) : toWord4 x < 16 := by
  unfold toWord4
  have h0 : 0 ≤ x % 16 := Int.emod_nonneg _ (by decide)
  rw [Int.toNat_lt h0]
  exact Int.emod_lt_of_pos _ (by decide)

theorem toWord3_lt (x : Int) : toWord3 x < 8 := by
  unfold toWord3
  have h0 : 0 ≤ x % 8 := Int.emod_nonneg _ (by decide)
  rw [Int.toNat_lt h0]
  exact Int.emod_lt_of_pos _ (by decide)

theorem signed8_toWord8 {x : Int} (hlo : -128 ≤ x) (hhi : x ≤ 127) :
    signed8 (toWord8 x) = x := by
  by_cases h : x < 0
  · have hmod : x % 256 = x + 256 := by
      rw [Int.emod_eq_add_self_emod]
      exact Int.emod_eq_of_lt (by omega) (by omega)
    have htn : toWord8 x = (x + 256).toNat := by rw [toWord8, hmod]
    have hnon : 0 ≤ x + 256 := by omega
    have hcast : (((x + 256).toNat : Nat) : Int) = x + 256 := Int.toNat_of_nonneg hnon
    have hlt : (x + 256).toNat < 256 := by
      rw [Int.toNat_lt hnon]
      omega
    unfold signed8
    rw [htn, Nat.mod_eq_of_lt hlt, hcast,
      ite_eq_right (by omega : ¬ (x + 256).toNat < 128)]
    omega
  · have hx0 : 0 ≤ x := by omega
    have hmod : x % 256 = x := Int.emod_eq_of_lt hx0 (by omega)
    have htn : toWord8 x = x.toNat := by rw [toWord8, hmod]
    have hcast : ((x.toNat : Nat) : Int) = x := Int.toNat_of_nonneg hx0
    have hlt : x.toNat < 256 := by
      rw [Int.toNat_lt hx0]
      omega
    unfold signed8
    rw [htn, Nat.mod_eq_of_lt hlt, hcast,
      ite_eq_left (by omega : x.toNat < 128)]

theorem signed16_toWord16 {x : Int} (hlo : -32768 ≤ x) (hhi : x ≤ 32767) :
    signed16 (toWord16 x) = x := by
  by_cases h : x < 0
  · have hmod : x % 65536 = x + 65536 := by
      rw [Int.emod_eq_add_self_emod]
      exact Int.emod_eq_of_lt (by omega) (by omega)
    have htn : toWord16 x = (x + 65536).toNat := by rw [toWord16, hmod]
    have hnon : 0 ≤ x + 65536 := by omega
    have hcast : (((x + 65536).toNat : Nat) : Int) = x + 65536 := Int.toNat_of_nonneg hnon
    have hlt : (x + 65536).toNat < 65536 := by
      rw [Int.toNat_lt hnon]
      omega
    unfold signed16
    rw [htn, Nat.mod_eq_of_lt hlt, hcast,
      ite_eq_right (by omega : ¬ (x + 65536).toNat < 32768)]
    omega
  · have hx0 : 0 ≤ x := by omega
    have hmod : x % 65536 = x := Int.emod_eq_of_lt hx0 (by omega)
    have htn : toWord16 x = x.toNat := by rw [toWord16, hmod]
    have hcast : ((x.toNat : Nat) : Int) = x := Int.toNat_of_nonneg hx0
    have hlt : x.toNat < 65536 := by
      rw [Int.toNat_lt hx0]
      omega
    unfold signed16
    rw [htn, Nat.mod_eq_of_lt hlt, hcast,
      ite_eq_left (by omega : x.toNat < 32768)]

theorem signed32_toWord32 {x : Int}
    (hlo : -2147483648 ≤ x) (hhi : x ≤ 2147483647) :
    signed32 (toWord32 x) = x := by
  by_cases h : x < 0
  · have hmod : x % 4294967296 = x + 4294967296 := by
      rw [Int.emod_eq_add_self_emod]
      exact Int.emod_eq_of_lt (by omega) (by omega)
    have htn : toWord32 x = (x + 4294967296).toNat := by rw [toWord32, hmod]
    have hnon : 0 ≤ x + 4294967296 := by omega
    have hcast : (((x + 4294967296).toNat : Nat) : Int) = x + 4294967296 :=
      Int.toNat_of_nonneg hnon
    have hlt : (x + 4294967296).toNat < 4294967296 := by
      rw [Int.toNat_lt hnon]
      omega
    unfold signed32 m32
    rw [htn, Nat.mod_eq_of_lt hlt, hcast,
      ite_eq_right (by omega : ¬ (x + 4294967296).toNat < 2147483648)]
    omega
  · have hx0 : 0 ≤ x := by omega
    have hmod : x % 4294967296 = x := Int.emod_eq_of_lt hx0 (by omega)
    have htn : toWord32 x = x.toNat := by rw [toWord32, hmod]
    have hcast : ((x.toNat : Nat) : Int) = x := Int.toNat_of_nonneg hx0
    have hlt : x.toNat < 4294967296 := by
      rw [Int.toNat_lt hx0]
      omega
    unfold signed32 m32
    rw [htn, Nat.mod_eq_of_lt hlt, hcast,
      ite_eq_left (by omega : x.toNat < 2147483648)]

theorem signed4_toWord4 {x : Int} (hlo : -8 ≤ x) (hhi : x ≤ 7) :
    signed4 (toWord4 x) = x := by
  by_cases h : x < 0
  · have hmod : x % 16 = x + 16 := by
      rw [Int.emod_eq_add_self_emod]
      exact Int.emod_eq_of_lt (by omega) (by omega)
    have htn : toWord4 x = (x + 16).toNat := by rw [toWord4, hmod]
    have hnon : 0 ≤ x + 16 := by omega
    have hcast : (((x + 16).toNat : Nat) : Int) = x + 16 := Int.toNat_of_nonneg hnon
    have hlt : (x + 16).toNat < 16 := by
      rw [Int.toNat_lt hnon]
      omega
    unfold signed4
    rw [htn, Nat.mod_eq_of_lt hlt, hcast,
      ite_eq_right (by omega : ¬ (x + 16).toNat < 8)]
    omega
  · have hx0 : 0 ≤ x := by omega
    have hmod : x % 16 = x := Int.emod_eq_of_lt hx0 (by omega)
    have htn : toWord4 x = x.toNat := by rw [toWord4, hmod]
    have hcast : ((x.toNat : Nat) : Int) = x := Int.toNat_of_nonneg hx0
    have hlt : x.toNat < 16 := by
      rw [Int.toNat_lt hx0]
      omega
    unfold signed4
    rw [htn, Nat.mod_eq_of_lt hlt, hcast,
      ite_eq_left (by omega : x.toNat < 8)]

theorem signed3_toWord3 {x : Int} (hlo : -4 ≤ x) (hhi : x ≤ 3) :
    signed3 (toWord3 x) = x := by
  by_cases h : x < 0
  · have hmod : x % 8 = x + 8 := by
      rw [Int.emod_eq_add_self_emod]
      exact Int.emod_eq_of_lt (by omega) (by omega)
    have htn : toWord3 x = (x + 8).toNat := by rw [toWord3, hmod]
    have hnon : 0 ≤ x + 8 := by omega
    have hcast : (((x + 8).toNat : Nat) : Int) = x + 8 := Int.toNat_of_nonneg hnon
    have hlt : (x + 8).toNat < 8 := by
      rw [Int.toNat_lt hnon]
      omega
    unfold signed3
    rw [htn, Nat.mod_eq_of_lt hlt, hcast,
      ite_eq_right (by omega : ¬ (x + 8).toNat < 4)]
    omega
  · have hx0 : 0 ≤ x := by omega
    have hmod : x % 8 = x := Int.emod_eq_of_lt hx0 (by omega)
    have htn : toWord3 x = x.toNat := by rw [toWord3, hmod]
    have hcast : ((x.toNat : Nat) : Int) = x := Int.toNat_of_nonneg hx0
    have hlt : x.toNat < 8 := by
      rw [Int.toNat_lt hx0]
      omega
    unfold signed3
    rw [htn, Nat.mod_eq_of_lt hlt, hcast,
      ite_eq_left (by omega : x.toNat < 4)]

/-! ## Clamping and absolute value -/

/-- Clamp an integer to `[lo, hi]`. -/
def clampI (v lo hi : Int) : Int := if v < lo then lo else if hi < v then hi else v

theorem clampI_id {v lo hi : Int} (hlo : lo ≤ v) (hhi : v ≤ hi) : clampI v lo hi = v := by
  unfold clampI
  rw [ite_eq_right (by omega), ite_eq_right (by omega)]

theorem clampI_bounds {v lo hi : Int} (h : lo ≤ hi) :
    lo ≤ clampI v lo hi ∧ clampI v lo hi ≤ hi := by
  unfold clampI
  split
  · omega
  · split <;> omega

/-- Clamp a natural number to `[lo, hi]`. -/
def clampN (v lo hi : Nat) : Nat := if v < lo then lo else if hi < v then hi else v

theorem clampN_bounds {v lo hi : Nat} (h : lo ≤ hi) :
    lo ≤ clampN v lo hi ∧ clampN v lo hi ≤ hi := by
  unfold clampN
  split
  · omega
  · split <;> omega

/-- Absolute value as a nonnegative integer. -/
def absI (x : Int) : Int := if x < 0 then -x else x

theorem absI_nonneg (x : Int) : 0 ≤ absI x := by
  unfold absI
  split <;> omega

theorem le_absI (x : Int) : x ≤ absI x := by
  unfold absI
  split <;> omega

theorem neg_le_absI (x : Int) : -x ≤ absI x := by
  unfold absI
  split <;> omega

end Fiber
