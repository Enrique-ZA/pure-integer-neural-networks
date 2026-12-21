import proofs.Pack
/-!
# QLAT initialization, genes and reset

Packed gene fields, deterministic lattice initialization, gene clamping,
state reset and gene copying, formalizing Section 4 of `Latex/QLAT.md`.
-/

namespace QLAT

theorem add_mul_div (a b k : Nat) (ha : a < k) (hk : 0 < k) : (a + b * k) / k = b := by
  rw [Nat.add_mul_div_right _ _ hk, Nat.div_eq_of_lt ha, Nat.zero_add]

/-! ## Packed gene accessors -/

/-- Signed 4-bit `bias`, bits 18..21. -/
def biasOf (w1 : Nat) : Int := signed4 ((w1 >>> 18) &&& 0xF)

/-- Signed 3-bit `fw0`, bits 22..24. -/
def fw0Of (w1 : Nat) : Int := signed3 ((w1 >>> 22) &&& 0x7)

/-- Signed 3-bit `fw1`, bits 25..27. -/
def fw1Of (w1 : Nat) : Int := signed3 ((w1 >>> 25) &&& 0x7)

/-- Wormhole direction, bits 28..31. -/
def wormOf (w1 : Nat) : Nat := (w1 >>> 28) &&& 0xF

theorem biasOf_bounds (w1 : Nat) : -8 ≤ biasOf w1 ∧ biasOf w1 ≤ 7 :=
  signed4_bounds _

theorem fw0Of_bounds (w1 : Nat) : -4 ≤ fw0Of w1 ∧ fw0Of w1 ≤ 3 :=
  signed3_bounds _

theorem fw1Of_bounds (w1 : Nat) : -4 ≤ fw1Of w1 ∧ fw1Of w1 ≤ 3 :=
  signed3_bounds _

theorem wormOf_le (w1 : Nat) : wormOf w1 ≤ 15 := by
  unfold wormOf
  have h := and_15 (w1 >>> 28)
  omega

/-- The 14-bit upper metadata word: bias, fw0, fw1 and wormhole direction. -/
def packMeta14 (bias fw0 fw1 worm : Int) : Nat :=
  toWord4 bias + toWord3 fw0 * 16 + toWord3 fw1 * 128 + toWord4 worm * 1024

theorem packMeta14_lt (bias fw0 fw1 worm : Int) :
    packMeta14 bias fw0 fw1 worm < 16384 := by
  unfold packMeta14
  have h1 := toWord4_lt bias
  have h2 := toWord3_lt fw0
  have h3 := toWord3_lt fw1
  have h4 := toWord4_lt worm
  omega

theorem biasOf_packW1 (conf tun flags : Nat) (bias fw0 fw1 worm : Int)
    (hc : conf < 1024) (ht : tun < 32) (hf : flags < 8)
    (hb : -8 ≤ bias ∧ bias ≤ 7) :
    biasOf (packW1 conf tun flags (packMeta14 bias fw0 fw1 worm)) = bias := by
  unfold biasOf
  rw [packW1_eq conf tun flags _ hc ht hf, and_15, Nat.shiftRight_eq_div_pow,
    show (2 : Nat) ^ 18 = 262144 by decide]
  have h2 := toWord4_lt bias
  have h3 := toWord3_lt fw0
  have h4 := toWord3_lt fw1
  have h5 := toWord4_lt worm
  have hlow : conf + tun * 1024 + flags * 32768 < 262144 := by omega
  have hmeta : (conf + tun * 1024 + flags * 32768
      + packMeta14 bias fw0 fw1 worm * 262144) / 262144
      = packMeta14 bias fw0 fw1 worm := by omega
  rw [hmeta]
  unfold packMeta14
  have h : (toWord4 bias + toWord3 fw0 * 16 + toWord3 fw1 * 128
      + toWord4 worm * 1024) % 16 = toWord4 bias := by omega
  rw [h]
  exact signed4_toWord4 hb.1 hb.2

theorem fw0Of_packW1 (conf tun flags : Nat) (bias fw0 fw1 worm : Int)
    (hc : conf < 1024) (ht : tun < 32) (hf : flags < 8)
    (hfw : -4 ≤ fw0 ∧ fw0 ≤ 3) :
    fw0Of (packW1 conf tun flags (packMeta14 bias fw0 fw1 worm)) = fw0 := by
  unfold fw0Of
  rw [packW1_eq conf tun flags _ hc ht hf, and_7, Nat.shiftRight_eq_div_pow,
    show (2 : Nat) ^ 22 = 4194304 by decide]
  have h1 := toWord4_lt bias
  have h3 := toWord3_lt fw0
  have h4 := toWord3_lt fw1
  have h5 := toWord4_lt worm
  have hlow : conf + tun * 1024 + flags * 32768 < 262144 := by omega
  have hmeta : (conf + tun * 1024 + flags * 32768
      + packMeta14 bias fw0 fw1 worm * 262144) / 4194304
      = packMeta14 bias fw0 fw1 worm / 16 := by omega
  rw [hmeta]
  unfold packMeta14
  have hde : toWord4 bias + toWord3 fw0 * 16 + toWord3 fw1 * 128 + toWord4 worm * 1024
      = toWord4 bias + (toWord3 fw0 + 8 * toWord3 fw1 + 64 * toWord4 worm) * 16 := by
    omega
  rw [hde, add_mul_div _ _ _ h1 (by decide : 0 < 16)]
  have h : (toWord3 fw0 + 8 * toWord3 fw1 + 64 * toWord4 worm) % 8 = toWord3 fw0 := by
    omega
  rw [h]
  exact signed3_toWord3 hfw.1 hfw.2

theorem fw1Of_packW1 (conf tun flags : Nat) (bias fw0 fw1 worm : Int)
    (hc : conf < 1024) (ht : tun < 32) (hf : flags < 8)
    (hfw : -4 ≤ fw1 ∧ fw1 ≤ 3) :
    fw1Of (packW1 conf tun flags (packMeta14 bias fw0 fw1 worm)) = fw1 := by
  unfold fw1Of
  rw [packW1_eq conf tun flags _ hc ht hf, and_7, Nat.shiftRight_eq_div_pow,
    show (2 : Nat) ^ 25 = 33554432 by decide]
  have h1 := toWord4_lt bias
  have h2 := toWord3_lt fw0
  have h4 := toWord3_lt fw1
  have h5 := toWord4_lt worm
  have hlow : conf + tun * 1024 + flags * 32768 < 262144 := by omega
  have hmeta : (conf + tun * 1024 + flags * 32768
      + packMeta14 bias fw0 fw1 worm * 262144) / 33554432
      = packMeta14 bias fw0 fw1 worm / 128 := by omega
  rw [hmeta]
  unfold packMeta14
  have hde : toWord4 bias + toWord3 fw0 * 16 + toWord3 fw1 * 128 + toWord4 worm * 1024
      = (toWord4 bias + 16 * toWord3 fw0) + (toWord3 fw1 + 8 * toWord4 worm) * 128 := by
    omega
  rw [hde, add_mul_div _ _ _ (by omega) (by decide : 0 < 128)]
  have h : (toWord3 fw1 + 8 * toWord4 worm) % 8 = toWord3 fw1 := by omega
  rw [h]
  exact signed3_toWord3 hfw.1 hfw.2

theorem wormOf_packW1 (conf tun flags : Nat) (bias fw0 fw1 : Int) (worm : Nat)
    (hc : conf < 1024) (ht : tun < 32) (hf : flags < 8) (hw : worm < 16) :
    wormOf (packW1 conf tun flags (packMeta14 bias fw0 fw1 worm)) = worm := by
  unfold wormOf
  rw [packW1_eq conf tun flags _ hc ht hf, and_15, Nat.shiftRight_eq_div_pow,
    show (2 : Nat) ^ 28 = 268435456 by decide]
  have h1 := toWord4_lt bias
  have h2 := toWord3_lt fw0
  have h3 := toWord3_lt fw1
  have h5 := toWord4_lt worm
  have hlow : conf + tun * 1024 + flags * 32768 < 262144 := by omega
  have hmeta : (conf + tun * 1024 + flags * 32768
      + packMeta14 bias fw0 fw1 worm * 262144) / 268435456
      = packMeta14 bias fw0 fw1 worm / 1024 := by
    rw [show (268435456 : Nat) = 262144 * 1024 by decide, ← Nat.div_div_eq_div_mul]
    have h1 : (conf + tun * 1024 + flags * 32768
        + packMeta14 bias fw0 fw1 worm * 262144) / 262144
        = packMeta14 bias fw0 fw1 worm := by omega
    rw [h1]
  rw [hmeta]
  unfold packMeta14
  have hde : toWord4 bias + toWord3 fw0 * 16 + toWord3 fw1 * 128 + toWord4 worm * 1024
      = (toWord4 bias + toWord3 fw0 * 16 + toWord3 fw1 * 128) + toWord4 worm * 1024 := by
    omega
  rw [hde, add_mul_div _ _ _ (by omega) (by decide : 0 < 1024), Nat.mod_eq_of_lt h5]
  have htw : toWord4 worm = worm := by
    unfold toWord4
    rw [Int.emod_eq_of_lt (by omega) (by omega)]
    simp
  omega

/-! ## Deterministic initialization -/

/-- Initial `ampX` from hash bits 32..36, centered at zero. -/
def initAmpX (s2 : Nat) : Int := (((s2 >>> 32) &&& 31 : Nat) : Int) - 16

/-- Initial `ampY` from hash bits 40..44, centered at zero. -/
def initAmpY (s2 : Nat) : Int := (((s2 >>> 40) &&& 31 : Nat) : Int) - 16

theorem initAmpX_bounds (s2 : Nat) : -16 ≤ initAmpX s2 ∧ initAmpX s2 ≤ 15 := by
  unfold initAmpX
  have h : (s2 >>> 32) &&& 31 ≤ 31 := by
    rw [and_31]
    have h := Nat.mod_lt (s2 >>> 32) (by decide : 0 < 32)
    omega
  omega

theorem initAmpY_bounds (s2 : Nat) : -16 ≤ initAmpY s2 ∧ initAmpY s2 ≤ 15 := by
  unfold initAmpY
  have h : (s2 >>> 40) &&& 31 ≤ 31 := by
    rw [and_31]
    have h := Nat.mod_lt (s2 >>> 40) (by decide : 0 < 32)
    omega
  omega

/-- Initial `fw0`: `(s1 & 7) - 3`, with zero replaced by one. -/
def initFw0 (s1 : Nat) : Int :=
  let v : Int := ((s1 &&& 7 : Nat) : Int) - 3
  if v = 0 then 1 else v

/-- Initial `fw1`: `((s1 >>> 4) & 7) - 3`, with zero replaced by minus one. -/
def initFw1 (s1 : Nat) : Int :=
  let v : Int := (((s1 >>> 4) &&& 7 : Nat) : Int) - 3
  if v = 0 then -1 else v

/-- Initial `bias`: `((s1 >>> 8) & 7) - 3`. -/
def initBias (s1 : Nat) : Int := (((s1 >>> 8) &&& 7 : Nat) : Int) - 3

/-- Initial wormhole direction: `(s1 >>> 12) & 0xF`. -/
def initWorm (s1 : Nat) : Nat := (s1 >>> 12) &&& 0xF

theorem initFw0_bounds (s1 : Nat) : -3 ≤ initFw0 s1 ∧ initFw0 s1 ≤ 4 := by
  unfold initFw0
  have h : (s1 &&& 7 : Nat) ≤ 7 := by
    rw [and_7]
    have h := Nat.mod_lt s1 (by decide : 0 < 8)
    omega
  dsimp only
  split <;> omega

theorem initFw1_bounds (s1 : Nat) : -3 ≤ initFw1 s1 ∧ initFw1 s1 ≤ 4 := by
  unfold initFw1
  have h : ((s1 >>> 4) &&& 7 : Nat) ≤ 7 := by
    rw [and_7]
    have h := Nat.mod_lt (s1 >>> 4) (by decide : 0 < 8)
    omega
  dsimp only
  split <;> omega

theorem initBias_bounds (s1 : Nat) : -3 ≤ initBias s1 ∧ initBias s1 ≤ 4 := by
  unfold initBias
  have h : ((s1 >>> 8) &&& 7 : Nat) ≤ 7 := by
    rw [and_7]
    have h := Nat.mod_lt (s1 >>> 8) (by decide : 0 < 8)
    omega
  omega

theorem initWorm_le (s1 : Nat) : initWorm s1 ≤ 15 := by
  unfold initWorm
  have h := and_15 (s1 >>> 12)
  omega

/-- Initial word 0. -/
def initW0 (s2 : Nat) : Nat := packW0 (initAmpX s2) (initAmpY s2) 0

/-- Initial word 1: confidence 512, initialized flag, genes from `s1`. -/
def initW1 (s1 : Nat) : Nat :=
  packW1 512 0 4 (packMeta14 (initBias s1) (initFw0 s1) (initFw1 s1) (initWorm s1))

theorem initW0_ampX (s2 : Nat) : ampXOf (initW0 s2) = initAmpX s2 := by
  unfold initW0
  exact ampXOf_packW0 _ _ _ (by have h := initAmpX_bounds s2; omega)

theorem initW0_ampY (s2 : Nat) : ampYOf (initW0 s2) = initAmpY s2 := by
  unfold initW0
  exact ampYOf_packW0 _ _ _ (by have h := initAmpY_bounds s2; omega)

theorem initW0_phase (s2 : Nat) : phaseOf (initW0 s2) = 0 := by
  unfold initW0
  exact phaseOf_packW0 _ _ _ (by decide)

theorem initW1_conf (s1 : Nat) : confOf (initW1 s1) = 512 := by
  unfold initW1
  exact confOf_packW1 _ _ _ _ (by decide) (by decide) (by decide)

theorem initW1_tunnel (s1 : Nat) : tunnelOf (initW1 s1) = 0 := by
  unfold initW1
  exact tunnelOf_packW1 _ _ _ _ (by decide) (by decide) (by decide)

theorem initW1_flags (s1 : Nat) : flagsOf (initW1 s1) = 4 := by
  unfold initW1
  exact flagsOf_packW1 _ _ _ _ (by decide) (by decide) (by decide)

theorem initW1_bias (s1 : Nat) : biasOf (initW1 s1) = initBias s1 := by
  unfold initW1
  exact biasOf_packW1 _ _ _ _ _ _ _ (by decide) (by decide) (by decide) (by have h := initBias_bounds s1; omega)

theorem initW1_worm (s1 : Nat) : wormOf (initW1 s1) = initWorm s1 := by
  unfold initW1
  exact wormOf_packW1 (conf := 512) (tun := 0) (flags := 4)
    (bias := initBias s1) (fw0 := initFw0 s1) (fw1 := initFw1 s1)
    (worm := initWorm s1) (by decide) (by decide) (by decide) (by have h := initWorm_le s1; omega)

/-! ## Gene clamping and state reset -/

/-- Clamp the CRAM phase basin. -/
def clampPhase (p : Int) : Int := clampI p (-16000) 16000

/-- Clamp the learned `bias`. -/
def clampBias (b : Int) : Int := clampI b (-8) 7

/-- Clamp `fw0`. -/
def clampFw0 (w : Int) : Int := clampI w (-4) 3

/-- Clamp `fw1`. -/
def clampFw1 (w : Int) : Int := clampI w (-4) 3

theorem clampPhase_bounds (p : Int) : -16000 ≤ clampPhase p ∧ clampPhase p ≤ 16000 := by
  unfold clampPhase
  exact clampI_bounds (v := p) (lo := -16000) (hi := 16000) (by decide)

theorem clampBias_bounds (b : Int) : -8 ≤ clampBias b ∧ clampBias b ≤ 7 := by
  unfold clampBias
  exact clampI_bounds (v := b) (lo := -8) (hi := 7) (by decide)

theorem clampFw0_bounds (w : Int) : -4 ≤ clampFw0 w ∧ clampFw0 w ≤ 3 := by
  unfold clampFw0
  exact clampI_bounds (v := w) (lo := -4) (hi := 3) (by decide)

theorem clampFw1_bounds (w : Int) : -4 ≤ clampFw1 w ∧ clampFw1 w ≤ 3 := by
  unfold clampFw1
  exact clampI_bounds (v := w) (lo := -4) (hi := 3) (by decide)

/-- Reset clears amplitudes and the tunnel accumulator. -/
def resetW0 (w0 : Nat) : Nat := w0 &&& 0xFFFF0000

/-- Reset restores confidence `512` and the initialized flag, keeping genes. -/
def resetW1 (w1 : Nat) : Nat :=
  (w1 &&& 0xFFFC0000) ||| 512 ||| (4 <<< 15)

theorem resetW0_le (w0 : Nat) : resetW0 w0 ≤ w0 := Nat.and_le_left

theorem signed8_zero : signed8 0 = 0 := by decide

theorem resetW0_ampX (w0 : Nat) : ampXOf (resetW0 w0) = 0 := by
  unfold ampXOf resetW0
  rw [Nat.and_assoc, show (0xFFFF0000 : Nat) &&& 0xFF = 0 by decide, Nat.and_zero]
  exact signed8_zero

theorem resetW0_ampY (w0 : Nat) : ampYOf (resetW0 w0) = 0 := by
  unfold ampYOf resetW0
  rw [Nat.shiftRight_and_distrib, Nat.and_assoc,
    show ((0xFFFF0000 : Nat) >>> 8) &&& 0xFF = 0 by decide, Nat.and_zero]
  exact signed8_zero

theorem resetW0_phase (w0 : Nat) : phaseOf (resetW0 w0) = phaseOf w0 := by
  unfold phaseOf resetW0
  rw [Nat.shiftRight_and_distrib, Nat.and_assoc,
    show ((0xFFFF0000 : Nat) >>> 16) &&& 0xFFFF = 0xFFFF by decide]

theorem resetW1_meta (w1 : Nat) : metaTopOf (resetW1 w1) = metaTopOf w1 := by
  unfold metaTopOf resetW1
  rw [Nat.and_or_distrib_right, Nat.and_or_distrib_right, Nat.and_assoc,
    show (0xFFFC0000 : Nat) &&& 0xFFFC0000 = 0xFFFC0000 by decide,
    show (512 : Nat) &&& 0xFFFC0000 = 0 by decide,
    show ((4 : Nat) <<< 15) &&& 0xFFFC0000 = 0 by decide]
  simp

theorem resetW1_conf (w1 : Nat) : confOf (resetW1 w1) = 512 := by
  unfold confOf resetW1
  rw [Nat.and_or_distrib_right, Nat.and_or_distrib_right, Nat.and_assoc,
    show (0xFFFC0000 : Nat) &&& 0x3FF = 0 by decide,
    show (512 : Nat) &&& 0x3FF = 512 by decide,
    show ((4 : Nat) <<< 15) &&& 0x3FF = 0 by decide]
  simp

theorem resetW1_tunnel (w1 : Nat) : tunnelOf (resetW1 w1) = 0 := by
  unfold tunnelOf resetW1
  rw [Nat.shiftRight_or_distrib, Nat.shiftRight_or_distrib, Nat.shiftRight_and_distrib,
    Nat.and_or_distrib_right, Nat.and_or_distrib_right, Nat.and_assoc,
    show ((0xFFFC0000 : Nat) >>> 10) &&& 0x1F = 0 by decide,
    show ((512 : Nat) >>> 10) &&& 0x1F = 0 by decide,
    show (((4 : Nat) <<< 15) >>> 10) &&& 0x1F = 0 by decide]
  simp

theorem resetW1_flags (w1 : Nat) : flagsOf (resetW1 w1) = 4 := by
  unfold flagsOf resetW1
  rw [Nat.shiftRight_or_distrib, Nat.shiftRight_or_distrib, Nat.shiftRight_and_distrib,
    Nat.and_or_distrib_right, Nat.and_or_distrib_right, Nat.and_assoc,
    show ((0xFFFC0000 : Nat) >>> 15) &&& 0x7 = 0 by decide,
    show ((512 : Nat) >>> 15) &&& 0x7 = 0 by decide,
    show (((4 : Nat) <<< 15) >>> 15) &&& 0x7 = 4 by decide]
  simp

end QLAT
