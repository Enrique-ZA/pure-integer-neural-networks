import proofs.Header
/-!
# QLAT in-place neuron step

Field assembly from fiber amplitudes, sensor, bias and phase basin, the
in-place tunneling and phase rules, the flags word, and the single-neuron
wrapper, formalizing Section 6 of `Latex/QLAT.md`.
-/

namespace QLAT

/-! ## Field assembly -/

/-- X field: sensor plus weighted fiber amplitude, bias and phase basin. -/
def fieldX (sensorX fiberAmpX bias phase fw0 : Int) : Int :=
  sensorX + (fw0 * fiberAmpX) / 8 + bias + phase / 512

/-- Y field: sensor plus weighted fiber amplitude minus half the bias. -/
def fieldY (sensorY fiberAmpY bias fw1 : Int) : Int :=
  sensorY + (fw1 * fiberAmpY) / 8 - bias / 2

theorem int_le_or_lt (a b : Int) : a ≤ b ∨ b < a := by
  rcases Int.lt_or_le b a with h | h
  · exact Or.inr h
  · exact Or.inl h

theorem mul_bounds_4_128 (a b : Int) (ha1 : -4 ≤ a) (ha2 : a ≤ 3)
    (hb1 : -128 ≤ b) (hb2 : b ≤ 127) : -512 ≤ a * b ∧ a * b ≤ 512 := by
  constructor
  · rcases int_le_or_lt 0 a with ha | ha
    · rcases int_le_or_lt 0 b with hb | hb
      · have h : 0 ≤ a * b := Int.mul_nonneg ha hb
        omega
      · have h1 : 3 * b ≤ a * b :=
          Int.mul_le_mul_of_nonpos_right (a := 3) (b := a) (c := b) ha2 (Int.le_of_lt hb)
        have h2 : (3 : Int) * (-128) ≤ 3 * b :=
          Int.mul_le_mul_of_nonneg_left hb1 (by decide)
        omega
    · rcases int_le_or_lt 0 b with hb | hb
      · have h1 : (-4) * b ≤ a * b :=
          Int.mul_le_mul_of_nonneg_right (a := -4) (b := a) (c := b) ha1 hb
        have h2 : (-4 : Int) * 127 ≤ (-4) * b :=
          Int.mul_le_mul_of_nonpos_left (a := -4) (b := 127) (c := b) (by decide) hb2
        omega
      · have hna : -a ≤ 4 := by omega
        have hnb : -b ≤ 128 := by omega
        have hn1 : 0 ≤ -a := by omega
        have hn2 : 0 ≤ -b := by omega
        have h : (-a) * (-b) ≤ 4 * 128 := Int.mul_le_mul hna hnb hn2 (by decide)
        rw [Int.neg_mul_neg] at h
        have h0 : 0 ≤ (-a) * (-b) := Int.mul_nonneg (by omega) (by omega)
        rw [Int.neg_mul_neg] at h0
        omega
  · rcases int_le_or_lt 0 a with ha | ha
    · rcases int_le_or_lt 0 b with hb | hb
      · have h : a * b ≤ 3 * 127 := Int.mul_le_mul ha2 hb2 hb (by decide)
        omega
      · have h : a * b ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos ha (Int.le_of_lt hb)
        omega
    · rcases int_le_or_lt 0 b with hb | hb
      · have h : a * b ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg (Int.le_of_lt ha) hb
        omega
      · have hna : -a ≤ 4 := by omega
        have hnb : -b ≤ 128 := by omega
        have hn1 : 0 ≤ -a := by omega
        have hn2 : 0 ≤ -b := by omega
        have h : (-a) * (-b) ≤ 4 * 128 := Int.mul_le_mul hna hnb hn2 (by decide)
        rw [Int.neg_mul_neg] at h
        omega

theorem ediv8_bounds {x : Int} (hlo : -512 ≤ x) (hhi : x ≤ 512) :
    -64 ≤ x / 8 ∧ x / 8 ≤ 64 := by
  constructor
  · have h := Int.ediv_le_ediv (a := -512) (b := x) (c := 8) (by decide) hlo
    simpa using h
  · have h := Int.ediv_le_ediv (a := x) (b := 512) (c := 8) (by decide) hhi
    simpa using h

theorem ediv512_bounds {x : Int} (hlo : -16000 ≤ x) (hhi : x ≤ 16000) :
    -32 ≤ x / 512 ∧ x / 512 ≤ 31 := by
  constructor
  · have h := Int.ediv_le_ediv (a := -16000) (b := x) (c := 512) (by decide) hlo
    simpa using h
  · have h := Int.ediv_le_ediv (a := x) (b := 16000) (c := 512) (by decide) hhi
    simpa using h

theorem fieldX_bounds (sensorX fiberAmpX bias phase fw0 : Int)
    (hs : -127 ≤ sensorX ∧ sensorX ≤ 127)
    (hf : -128 ≤ fiberAmpX ∧ fiberAmpX ≤ 127)
    (hb : -8 ≤ bias ∧ bias ≤ 7)
    (hp : -16000 ≤ phase ∧ phase ≤ 16000)
    (hw : -4 ≤ fw0 ∧ fw0 ≤ 3) :
    -231 ≤ fieldX sensorX fiberAmpX bias phase fw0 ∧
      fieldX sensorX fiberAmpX bias phase fw0 ≤ 229 := by
  have hprod := mul_bounds_4_128 fw0 fiberAmpX hw.1 hw.2 hf.1 hf.2
  have h8 := ediv8_bounds hprod.1 hprod.2
  have h512 := ediv512_bounds hp.1 hp.2
  unfold fieldX
  omega

theorem fieldY_bounds (sensorY fiberAmpY bias fw1 : Int)
    (hs : -127 ≤ sensorY ∧ sensorY ≤ 127)
    (hf : -128 ≤ fiberAmpY ∧ fiberAmpY ≤ 127)
    (hb : -8 ≤ bias ∧ bias ≤ 7)
    (hw : -4 ≤ fw1 ∧ fw1 ≤ 3) :
    -194 ≤ fieldY sensorY fiberAmpY bias fw1 ∧
      fieldY sensorY fiberAmpY bias fw1 ≤ 195 := by
  have hprod := mul_bounds_4_128 fw1 fiberAmpY hw.1 hw.2 hf.1 hf.2
  have h8 := ediv8_bounds hprod.1 hprod.2
  unfold fieldY
  omega

/-! ## In-place tunneling -/

/-- Tunnel accumulator for the in-place step. -/
def tunnelAfterInPlace (acc : Nat) (reward : Int) (halfStep : Nat) : Nat :=
  if reward < 0 then (if 16 ≤ acc + 4 then 0 else acc + 4)
  else if halfStep ≠ 0 then (if 16 ≤ acc + 1 then 0 else acc + 1)
  else if 0 < acc then acc - 1 else 0

theorem tunnelAfterInPlace_le (acc : Nat) (h : acc ≤ 31) (reward : Int)
    (halfStep : Nat) : tunnelAfterInPlace acc reward halfStep ≤ 31 := by
  unfold tunnelAfterInPlace
  split
  · split <;> omega
  · split
    · split <;> omega
    · split <;> omega

/-- Burst flag for the in-place step. -/
def tunneledInPlace (acc : Nat) (reward : Int) (halfStep : Nat) : Bool :=
  (halfStep ≠ 0 || reward < 0) && 16 ≤ acc + (if reward < 0 then 4 else 1)

/-- Output flags word. -/
def flagsAfter (halfStep tunneled : Nat) : Nat :=
  flagInitialized ||| halfStep ||| (tunneled <<< 1)

theorem flagsAfter_lt (halfStep tunneled : Nat) (hh : halfStep ≤ 1)
    (ht : tunneled ≤ 1) : flagsAfter halfStep tunneled < 8 := by
  unfold flagsAfter
  have h1 : flagInitialized < 8 := by decide
  have h2 : halfStep < 8 := by omega
  have h3 : tunneled <<< 1 < 8 := by
    rw [Nat.shiftLeft_eq]
    omega
  have h12 : flagInitialized ||| halfStep < 8 := Nat.or_lt_two_pow (n := 3) h1 h2
  exact Nat.or_lt_two_pow (n := 3) h12 h3

/-! ## Single-neuron wrapper -/

/-- Interwoven stride `17 + wormholeDir`. -/
def strideOf (w1 : Nat) : Nat := 17 + wormOf w1

theorem strideOf_bounds (w1 : Nat) : 17 ≤ strideOf w1 ∧ strideOf w1 ≤ 32 := by
  unfold strideOf
  have h := wormOf_le w1
  omega

/-- Neighbour index `(q + stride) mod N`. -/
def neighborIndex (q stride N : Nat) : Nat := (q + stride) % N

theorem neighborIndex_lt (q stride N : Nat) (hN : 0 < N) : neighborIndex q stride N < N :=
  Nat.mod_lt _ hN

/-- Update the total counters from one step's flags. -/
def countsAfter (upd tun flags : Nat) : Nat × Nat :=
  (upd + 1, if flags &&& flagTunneled ≠ 0 then tun + 1 else tun)

theorem countsAfter_fst (upd tun flags : Nat) : (countsAfter upd tun flags).1 = upd + 1 := rfl

theorem countsAfter_snd (upd tun flags : Nat) :
    (countsAfter upd tun flags).2 =
      if flags &&& flagTunneled ≠ 0 then tun + 1 else tun := rfl

theorem countsAfter_snd_le (upd tun flags : Nat) :
    (countsAfter upd tun flags).2 ≤ tun + 1 := by
  rw [countsAfter_snd]
  split <;> omega

end QLAT
