import proofs.Core
/-!
# FiberWater droplet texture and ARGB packing

Normalized sprite coordinates, radial distance, falloff, luminance, alpha and
packed ARGB, formalizing Section 5 of `Latex/Water.md`.
-/

namespace Water

/-- Fixed-point scale for sprite coordinates. -/
def qScale : Nat := 1024

/-- Droplet texture size. -/
def texSize : Nat := 32

/-- Half offset `(s - 1) / 2` in Q10. -/
def texHalf : Nat := (texSize - 1) * qScale / 2

/-- Inverse radius `1 / (s / 2)` in Q10. -/
def invRQ : Nat := 2 * qScale / texSize

theorem texHalf_eq : texHalf = 15872 := by decide

theorem invRQ_eq : invRQ = 64 := by decide

/-- Normalized X coordinate in Q10 (the inverse-radius factor is one here). -/
def dxQ (x : Nat) : Int := ((x * qScale : Nat) : Int) - (texHalf : Int)

/-- Normalized Y coordinate in Q10. -/
def dyQ (y : Nat) : Int := ((y * qScale : Nat) : Int) - (texHalf : Int)

theorem dxQ_bounds (x : Nat) (h : x < texSize) : -15872 ≤ dxQ x ∧ dxQ x ≤ 15872 := by
  unfold dxQ qScale
  rw [texHalf_eq]
  have hts : texSize = 32 := rfl
  have hx : x ≤ 31 := by omega
  have hm : x * 1024 ≤ 31 * 1024 := Nat.mul_le_mul_right _ hx
  omega

theorem dyQ_bounds (y : Nat) (h : y < texSize) : -15872 ≤ dyQ y ∧ dyQ y ≤ 15872 :=
  dxQ_bounds y h

/-- Squared radial distance in Q20. -/
def d2Q (x y : Nat) : Int := dxQ x * dxQ x + dyQ y * dyQ y

theorem d2Q_nonneg (x y : Nat) : 0 ≤ d2Q x y := by
  have h1 := mul_self_nonneg (dxQ x)
  have h2 := mul_self_nonneg (dyQ y)
  unfold d2Q
  omega

theorem d2Q_le (x y : Nat) (hx : x < texSize) (hy : y < texSize) :
    d2Q x y ≤ (15872 : Int) * 15872 + (15872 : Int) * 15872 := by
  have h1 := dxQ_bounds x hx
  have h2 := dyQ_bounds y hy
  have h3 := mul_self_le_sq h1.1 h1.2
  have h4 := mul_self_le_sq h2.1 h2.2
  unfold d2Q
  exact Int.add_le_add h3 h4

/-- Transparent when the normalized radius reaches one. -/
def isTransparent (x y : Nat) : Bool := decide ((qScale * qScale : Nat) ≤ d2Q x y)

theorem isTransparent_iff (x y : Nat) :
    isTransparent x y = true ↔ ((qScale * qScale : Nat) : Int) ≤ d2Q x y :=
  decide_eq_true_iff

/-- Alpha in Q10: `constrain((1 - d^2) * 1.45, 0, 1)`. -/
def alphaQ (d2 : Int) : Int :=
  clampI ((((qScale : Int) * qScale - d2) * 145) / 100 / qScale) 0 qScale

theorem alphaQ_bounds (d2 : Int) : 0 ≤ alphaQ d2 ∧ alphaQ d2 ≤ qScale :=
  clampI_bounds (by decide)

/-- Luminance from a Q10 specular value in `[0,1]`. -/
def lumOf (specQ : Int) : Nat := clampN (220 + 35 * specQ.toNat / qScale) 0 255

theorem lumOf_bounds {specQ : Int} (_h0 : 0 ≤ specQ) (h1 : specQ ≤ qScale) :
    220 ≤ lumOf specQ ∧ lumOf specQ ≤ 255 := by
  have ht : specQ.toNat ≤ qScale := by
    rw [Int.toNat_le]
    exact h1
  have hspan : 35 * specQ.toNat / qScale ≤ 35 :=
    Nat.div_le_of_le_mul (by
      rw [Nat.mul_comm 35 specQ.toNat]
      exact Nat.mul_le_mul_right 35 ht)
  have hval : 220 + 35 * specQ.toNat / qScale ≤ 255 :=
    Nat.add_le_add_left hspan 220
  unfold lumOf
  rw [clampN_id (Nat.zero_le _) hval]
  exact ⟨Nat.le_add_right 220 _, hval⟩

/-- Alpha byte from Q10 alpha. -/
def aOf (alphaQ : Int) : Nat := clampN (255 * alphaQ.toNat / qScale) 0 255

theorem aOf_le (alphaQ : Int) : aOf alphaQ ≤ 255 := by
  unfold aOf
  exact (clampN_bounds (by decide : 0 ≤ 255)).2

theorem aOf_nonneg (alphaQ : Int) : 0 ≤ aOf alphaQ := by
  unfold aOf
  exact (clampN_bounds (by decide : 0 ≤ 255)).1

/-- Non-overlapping bit fields add: `a <<< i ||| b = a <<< i + b` when `b < 2^i`. -/
theorem or_add_of_lt {a b i : Nat} (h : b < 2 ^ i) : a <<< i ||| b = a <<< i + b :=
  (Nat.shiftLeft_add_eq_or_of_lt h a).symm

/-- Packed ARGB pixel, as the exact integer with non-overlapping byte fields. -/
def pixelOf (a lum : Nat) : Nat := a * 16777216 + lum * 65536 + lum * 256 + 255

theorem pixelOf_bits {a lum : Nat} (_ha : a < 256) (_hl : lum < 256) :
    pixelOf a lum = (a <<< 24) + ((lum <<< 16) + ((lum <<< 8) + 255)) := by
  unfold pixelOf
  rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq,
    show (2 : Nat) ^ 24 = 16777216 by decide,
    show (2 : Nat) ^ 16 = 65536 by decide,
    show (2 : Nat) ^ 8 = 256 by decide]
  omega

theorem and_255 (x : Nat) : x &&& 0xFF = x % 256 := by
  rw [show (0xFF : Nat) = 2 ^ 8 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

theorem pixelOf_alpha {a lum : Nat} (_ha : a < 256) (_hl : lum < 256) :
    pixelOf a lum / 16777216 = a := by
  rw [pixelOf]
  omega

theorem pixelOf_red {a lum : Nat} (_ha : a < 256) (_hl : lum < 256) :
    pixelOf a lum / 65536 % 256 = lum := by
  rw [pixelOf]
  have h1 : a * 16777216 + lum * 65536 + lum * 256 + 255
      = (lum * 256 + 255) + (a * 256 + lum) * 65536 := by omega
  rw [h1, Nat.add_mul_div_right _ _ (by decide : 0 < 65536)]
  have h2 : (lum * 256 + 255) / 65536 = 0 := Nat.div_eq_of_lt (by omega)
  rw [h2, Nat.zero_add]
  have h3 : (a * 256 + lum) % 256 = lum := by omega
  exact h3

theorem pixelOf_green {a lum : Nat} (_ha : a < 256) (_hl : lum < 256) :
    pixelOf a lum / 256 % 256 = lum := by
  rw [pixelOf]
  have h1 : a * 16777216 + lum * 65536 + lum * 256 + 255
      = 255 + (a * 65536 + lum * 256 + lum) * 256 := by omega
  rw [h1, Nat.add_mul_div_right _ _ (by decide : 0 < 256)]
  have h2 : 255 / 256 = 0 := Nat.div_eq_of_lt (by decide)
  rw [h2, Nat.zero_add]
  have h3 : (a * 65536 + lum * 256 + lum) % 256 = lum := by omega
  exact h3

theorem pixelOf_blue {a lum : Nat} (_ha : a < 256) (_hl : lum < 256) :
    pixelOf a lum % 256 = 255 := by
  rw [pixelOf]
  omega

theorem pixelOf_lt {a lum : Nat} (_ha : a < 256) (_hl : lum < 256) :
    pixelOf a lum < 4294967296 := by
  rw [pixelOf]
  omega

end Water
