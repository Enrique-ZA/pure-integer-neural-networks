import proofs.Prims
/-!
# QLAT neuron word layout

Field accessors and packing for the two 32-bit words of a neuron,
formalizing Section 3 of `Latex/QLAT.md`.
-/

namespace QLAT

/-! ## Mask helpers -/

theorem and_255 (x : Nat) : x &&& 0xFF = x % 256 := by
  rw [show (0xFF : Nat) = 2 ^ 8 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

theorem and_1023 (x : Nat) : x &&& 0x3FF = x % 1024 := by
  rw [show (0x3FF : Nat) = 2 ^ 10 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

theorem and_31 (x : Nat) : x &&& 0x1F = x % 32 := by
  rw [show (0x1F : Nat) = 2 ^ 5 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

theorem and_7 (x : Nat) : x &&& 0x7 = x % 8 := by
  rw [show (0x7 : Nat) = 2 ^ 3 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

theorem and_15 (x : Nat) : x &&& 0xF = x % 16 := by
  rw [show (0xF : Nat) = 2 ^ 4 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

theorem and_65535 (x : Nat) : x &&& 0xFFFF = x % 65536 := by
  rw [show (0xFFFF : Nat) = 2 ^ 16 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

/-! ## Word 0: amplitudes and phase -/

/-- `ampX` field, bits 0..7. -/
def ampXOf (w0 : Nat) : Int := signed8 (w0 &&& 0xFF)

/-- `ampY` field, bits 8..15. -/
def ampYOf (w0 : Nat) : Int := signed8 ((w0 >>> 8) &&& 0xFF)

/-- `phaseAmp` field, bits 16..31. -/
def phaseOf (w0 : Nat) : Int := signed16 ((w0 >>> 16) &&& 0xFFFF)

theorem ampXOf_bounds (w0 : Nat) : -128 ≤ ampXOf w0 ∧ ampXOf w0 ≤ 127 :=
  signed8_bounds _

theorem ampYOf_bounds (w0 : Nat) : -128 ≤ ampYOf w0 ∧ ampYOf w0 ≤ 127 :=
  signed8_bounds _

theorem phaseOf_bounds (w0 : Nat) : -32768 ≤ phaseOf w0 ∧ phaseOf w0 ≤ 32767 :=
  signed16_bounds _

/-- Pack amplitudes and phase into word 0. -/
def packW0 (ax ay ph : Int) : Nat :=
  (toWord8 ax &&& 0xFF) ||| ((toWord8 ay &&& 0xFF) <<< 8) ||| (toWord16 ph <<< 16)

theorem packW0_eq (ax ay ph : Int) :
    packW0 ax ay ph = toWord8 ax + toWord8 ay * 256 + toWord16 ph * 65536 := by
  unfold packW0
  have hx : toWord8 ax &&& 0xFF = toWord8 ax := by
    rw [show (0xFF : Nat) = 2 ^ 8 - 1 by decide]
    exact Nat.and_two_pow_sub_one_of_lt_two_pow (toWord8_lt ax)
  have hy : toWord8 ay &&& 0xFF = toWord8 ay := by
    rw [show (0xFF : Nat) = 2 ^ 8 - 1 by decide]
    exact Nat.and_two_pow_sub_one_of_lt_two_pow (toWord8_lt ay)
  rw [hx, hy]
  have hstep : (toWord8 ax ||| (toWord8 ay <<< 8)) ||| (toWord16 ph <<< 16)
      = (toWord16 ph <<< 16) ||| ((toWord8 ay <<< 8) ||| toWord8 ax) := by
    ac_rfl
  rw [hstep]
  have h1 : toWord8 ay <<< 8 + toWord8 ax = (toWord8 ay <<< 8) ||| toWord8 ax :=
    Nat.shiftLeft_add_eq_or_of_lt (by simpa using toWord8_lt ax) _
  rw [← h1]
  have hlow : toWord8 ay <<< 8 + toWord8 ax < 65536 := by
    have h2 := toWord8_lt ay
    have h3 := toWord8_lt ax
    rw [Nat.shiftLeft_eq]
    omega
  have h2 : toWord16 ph <<< 16 + (toWord8 ay <<< 8 + toWord8 ax)
      = (toWord16 ph <<< 16) ||| (toWord8 ay <<< 8 + toWord8 ax) :=
    Nat.shiftLeft_add_eq_or_of_lt hlow _
  rw [← h2, Nat.shiftLeft_eq, Nat.shiftLeft_eq]
  omega

theorem ampXOf_packW0 (ax ay ph : Int) (hax : -128 ≤ ax ∧ ax ≤ 127) :
    ampXOf (packW0 ax ay ph) = ax := by
  unfold ampXOf
  rw [packW0_eq, and_255]
  have h1 := toWord8_lt ax
  have h2 := toWord8_lt ay
  have h : (toWord8 ax + toWord8 ay * 256 + toWord16 ph * 65536) % 256 = toWord8 ax := by
    omega
  rw [h]
  exact signed8_toWord8 hax.1 hax.2

theorem ampYOf_packW0 (ax ay ph : Int) (hay : -128 ≤ ay ∧ ay ≤ 127) :
    ampYOf (packW0 ax ay ph) = ay := by
  unfold ampYOf
  rw [packW0_eq, and_255]
  have h1 := toWord8_lt ax
  have h2 := toWord8_lt ay
  have h : ((toWord8 ax + toWord8 ay * 256 + toWord16 ph * 65536) >>> 8) % 256
      = toWord8 ay := by
    rw [Nat.shiftRight_eq_div_pow]
    omega
  rw [h]
  exact signed8_toWord8 hay.1 hay.2

theorem phaseOf_packW0 (ax ay ph : Int) (hph : -32768 ≤ ph ∧ ph ≤ 32767) :
    phaseOf (packW0 ax ay ph) = ph := by
  unfold phaseOf
  rw [packW0_eq, and_65535]
  have h1 := toWord8_lt ax
  have h2 := toWord8_lt ay
  have h3 := toWord16_lt ph
  have h : ((toWord8 ax + toWord8 ay * 256 + toWord16 ph * 65536) >>> 16) % 65536
      = toWord16 ph := by
    rw [Nat.shiftRight_eq_div_pow]
    omega
  rw [h]
  exact signed16_toWord16 hph.1 hph.2

/-! ## Word 1: confidence, tunneling, flags -/

/-- `conf` field, bits 0..9. -/
def confOf (w1 : Nat) : Nat := w1 &&& 0x3FF

/-- `tunnelAcc` field, bits 10..14. -/
def tunnelOf (w1 : Nat) : Nat := (w1 >>> 10) &&& 0x1F

/-- `flags` field, bits 15..17. -/
def flagsOf (w1 : Nat) : Nat := (w1 >>> 15) &&& 0x7

theorem confOf_eq (w1 : Nat) : confOf w1 = w1 % 1024 := by
  unfold confOf
  exact and_1023 w1

theorem tunnelOf_eq (w1 : Nat) : tunnelOf w1 = (w1 / 1024) % 32 := by
  unfold tunnelOf
  rw [Nat.shiftRight_eq_div_pow, show (2 : Nat) ^ 10 = 1024 by decide, and_31]

theorem flagsOf_eq (w1 : Nat) : flagsOf w1 = (w1 / 32768) % 8 := by
  unfold flagsOf
  rw [Nat.shiftRight_eq_div_pow, show (2 : Nat) ^ 15 = 32768 by decide, and_7]

theorem confOf_le (w1 : Nat) : confOf w1 ≤ 1023 := by
  rw [confOf_eq]
  have h := Nat.mod_lt w1 (by decide : 0 < 1024)
  omega

theorem tunnelOf_le (w1 : Nat) : tunnelOf w1 ≤ 31 := by
  rw [tunnelOf_eq]
  have h := Nat.mod_lt (w1 / 1024) (by decide : 0 < 32)
  omega

theorem flagsOf_le (w1 : Nat) : flagsOf w1 ≤ 7 := by
  rw [flagsOf_eq]
  have h := Nat.mod_lt (w1 / 32768) (by decide : 0 < 8)
  omega

/-- Pack confidence, tunneling, flags and a 14-bit upper word. -/
def packW1 (conf tun flags hi : Nat) : Nat :=
  (conf &&& 0x3FF) ||| ((tun &&& 0x1F) <<< 10) ||| ((flags &&& 0x7) <<< 15)
    ||| (hi <<< 18)

theorem packW1_eq (conf tun flags hi : Nat) (hc : conf < 1024) (ht : tun < 32)
    (hf : flags < 8) :
    packW1 conf tun flags hi = conf + tun * 1024 + flags * 32768 + hi * 262144 := by
  unfold packW1
  have hx : conf &&& 0x3FF = conf := by
    rw [show (0x3FF : Nat) = 2 ^ 10 - 1 by decide]
    exact Nat.and_two_pow_sub_one_of_lt_two_pow (n := 10) (by simpa using hc)
  have hy : tun &&& 0x1F = tun := by
    rw [show (0x1F : Nat) = 2 ^ 5 - 1 by decide]
    exact Nat.and_two_pow_sub_one_of_lt_two_pow (n := 5) (by simpa using ht)
  have hz : flags &&& 0x7 = flags := by
    rw [show (0x7 : Nat) = 2 ^ 3 - 1 by decide]
    exact Nat.and_two_pow_sub_one_of_lt_two_pow (n := 3) (by simpa using hf)
  rw [hx, hy, hz]
  have hstep : ((conf ||| (tun <<< 10)) ||| (flags <<< 15)) ||| (hi <<< 18)
      = (hi <<< 18) ||| ((flags <<< 15) ||| ((tun <<< 10) ||| conf)) := by
    ac_rfl
  rw [hstep]
  have h1 : tun <<< 10 + conf = (tun <<< 10) ||| conf :=
    Nat.shiftLeft_add_eq_or_of_lt (by omega) _
  rw [← h1]
  have hlow1 : tun <<< 10 + conf < 32768 := by
    rw [Nat.shiftLeft_eq]
    omega
  have h2 : flags <<< 15 + (tun <<< 10 + conf)
      = (flags <<< 15) ||| (tun <<< 10 + conf) :=
    Nat.shiftLeft_add_eq_or_of_lt hlow1 _
  rw [← h2]
  have hlow2 : flags <<< 15 + (tun <<< 10 + conf) < 262144 := by
    rw [Nat.shiftLeft_eq]
    omega
  have h3 : hi <<< 18 + (flags <<< 15 + (tun <<< 10 + conf))
      = (hi <<< 18) ||| (flags <<< 15 + (tun <<< 10 + conf)) :=
    Nat.shiftLeft_add_eq_or_of_lt hlow2 _
  rw [← h3, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq]
  omega

theorem confOf_packW1 (conf tun flags hi : Nat) (hc : conf < 1024) (ht : tun < 32)
    (hf : flags < 8) : confOf (packW1 conf tun flags hi) = conf := by
  unfold confOf
  rw [packW1_eq conf tun flags hi hc ht hf, and_1023]
  omega

theorem tunnelOf_packW1 (conf tun flags hi : Nat) (hc : conf < 1024) (ht : tun < 32)
    (hf : flags < 8) : tunnelOf (packW1 conf tun flags hi) = tun := by
  unfold tunnelOf
  rw [packW1_eq conf tun flags hi hc ht hf, and_31,
    Nat.shiftRight_eq_div_pow, show (2 : Nat) ^ 10 = 1024 by decide]
  omega

theorem flagsOf_packW1 (conf tun flags hi : Nat) (hc : conf < 1024) (ht : tun < 32)
    (hf : flags < 8) : flagsOf (packW1 conf tun flags hi) = flags := by
  unfold flagsOf
  rw [packW1_eq conf tun flags hi hc ht hf, and_7,
    Nat.shiftRight_eq_div_pow, show (2 : Nat) ^ 15 = 32768 by decide]
  omega

/-! ## Upper metadata mask -/

/-- Bits 18..31 of word 1, preserving genes and wormhole direction. -/
def metaTopOf (w1 : Nat) : Nat := w1 &&& 0xFFFC0000

theorem metaTopOf_le (w1 : Nat) : metaTopOf w1 ≤ w1 := Nat.and_le_left

theorem metaTopOf_and_low (w1 : Nat) : metaTopOf w1 &&& 0x3FFFF = 0 := by
  unfold metaTopOf
  rw [Nat.and_assoc, show (0xFFFC0000 : Nat) &&& 0x3FFFF = 0 by decide]
  simp

end QLAT
