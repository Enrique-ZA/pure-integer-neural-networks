import proofs.Genes
/-!
# QLAT neuron step arithmetic

Half-step band, confidence, candidate collapse, tunneling, phase plasticity
and telemetry folds, formalizing Sections 5, 6 and 7 of `Latex/QLAT.md`.
-/

namespace QLAT

/-! ## Band and confidence -/

/-- Manhattan magnitude of the two fields. -/
def magOf (fx fy : Int) : Nat := fx.natAbs + fy.natAbs

/-- Half-step indicator `[mag ≤ 12]`. -/
def halfStepOf (mag : Nat) : Nat := if mag ≤ 12 then 1 else 0

/-- Division-free confidence `[0,1023]`. -/
def confOfMag (mag : Nat) : Nat :=
  if mag ≤ 12 then mag * 42 else min 1023 (512 + (mag - 12) * 4)

theorem halfStepOf_le (mag : Nat) : halfStepOf mag ≤ 1 := by
  unfold halfStepOf
  split <;> omega

theorem confOfMag_le (mag : Nat) : confOfMag mag ≤ 1023 := by
  unfold confOfMag
  split
  · omega
  · exact Nat.min_le_left _ _

theorem confOfMag_eq_half (mag : Nat) (h : mag ≤ 12) : confOfMag mag = mag * 42 := by
  unfold confOfMag
  rw [ite_eq_left h]

/-! ## Candidate collapse -/

/-- Candidate X amplitude at the current CRAM temperature. -/
def candX (fx : Int) (temp : Nat) : Int :=
  if temp = 64 then intTanh64Fast fx else intTanh128 fx temp

/-- Candidate Y amplitude at the current CRAM temperature. -/
def candY (fy : Int) (temp : Nat) : Int :=
  if temp = 64 then intTanh64Fast fy else intTanh128 fy temp

theorem candX_bounds (fx : Int) (temp : Nat) :
    -128 ≤ candX fx temp ∧ candX fx temp ≤ 128 := by
  unfold candX
  split
  · have h := intTanh64Fast_bounds fx
    omega
  · exact intTanh128_bounds fx temp

theorem candY_bounds (fy : Int) (temp : Nat) :
    -128 ≤ candY fy temp ∧ candY fy temp ≤ 128 := by
  unfold candY
  split
  · have h := intTanh64Fast_bounds fy
    omega
  · exact intTanh128_bounds fy temp

/-- Damped `3:1` blend or instant collapse, using an arithmetic right shift. -/
def collapse (old cand : Int) (damp : Bool) : Int :=
  if damp then (old * 3 + cand) / 4 else cand

theorem collapse_bounds {old cand : Int} (ho : -128 ≤ old ∧ old ≤ 127)
    (hc : -128 ≤ cand ∧ cand ≤ 128) (damp : Bool) :
    -128 ≤ collapse old cand damp ∧ collapse old cand damp ≤ 128 := by
  unfold collapse
  split
  · omega
  · exact hc

/-! ## Tunneling -/

/-- Direction sign from bit 28 of word 1. -/
def dirSign (w1 : Nat) : Int := if w1 &&& 0x10000000 = 0 then 1 else -1

theorem dirSign_bounds (w1 : Nat) : dirSign w1 = 1 ∨ dirSign w1 = -1 := by
  unfold dirSign
  split <;> simp

/-- Tunnel accumulator after one step. -/
def tunnelAfter (acc : Nat) (reward : Int) : Nat :=
  if reward < 0 then (if 16 ≤ acc + 4 then 0 else acc + 4)
  else if 0 < acc then acc - 1 else 0

theorem tunnelAfter_le (acc : Nat) (h : acc ≤ 31) (reward : Int) :
    tunnelAfter acc reward ≤ 31 := by
  unfold tunnelAfter
  split
  · split <;> omega
  · split <;> omega

/-- Burst condition for one step. -/
def tunneledAfter (acc : Nat) (reward : Int) : Bool :=
  reward < 0 && 16 ≤ acc + 4

theorem tunneledAfter_iff (acc : Nat) (reward : Int) :
    tunneledAfter acc reward = true ↔ reward < 0 ∧ 16 ≤ acc + 4 := by
  unfold tunneledAfter
  simp

/-- Y amplitude after a tunnel burst. -/
def tunnelAmpY (amp dir : Int) : Int := clampI (dir * 96 + amp / 2) (-127) 127

/-- X amplitude after a tunnel burst. -/
def tunnelAmpX (amp fx : Int) : Int :=
  clampI (amp + (if 0 ≤ fx then 32 else -32)) (-127) 127

theorem tunnelAmpY_bounds (amp dir : Int) :
    -127 ≤ tunnelAmpY amp dir ∧ tunnelAmpY amp dir ≤ 127 :=
  clampI_bounds (by decide)

theorem tunnelAmpX_bounds (amp fx : Int) :
    -127 ≤ tunnelAmpX amp fx ∧ tunnelAmpX amp fx ≤ 127 :=
  clampI_bounds (by decide)

/-! ## Phase plasticity -/

/-- Phase basin after reward, clamped to `[-16000,16000]`. -/
def phaseAfter (phase reward newAmpX : Int) : Int :=
  if reward = 0 then phase
  else clampI (phase + (if 0 ≤ newAmpX then 1 else -1) * (reward * 16))
    (-16000) 16000

theorem phaseAfter_bounds (phase reward newAmpX : Int)
    (h : -16000 ≤ phase ∧ phase ≤ 16000) :
    -16000 ≤ phaseAfter phase reward newAmpX ∧
      phaseAfter phase reward newAmpX ≤ 16000 := by
  unfold phaseAfter
  split
  · exact h
  · exact clampI_bounds (by decide)

/-- In-place phase plasticity: no amplitude-sign factor. -/
def phaseAfterInPlace (phase reward : Int) : Int :=
  if reward = 0 then phase
  else clampI (phase + reward * 16) (-16000) 16000

theorem phaseAfterInPlace_bounds (phase reward : Int)
    (h : -16000 ≤ phase ∧ phase ≤ 16000) :
    -16000 ≤ phaseAfterInPlace phase reward ∧
      phaseAfterInPlace phase reward ≤ 16000 := by
  unfold phaseAfterInPlace
  split
  · exact h
  · exact clampI_bounds (by decide)

/-! ## Telemetry -/

/-- Mean confidence of a slice, `512` when nothing ran. -/
def avgConf (confSum upd : Nat) : Nat := if upd = 0 then 512 else confSum / upd

theorem avgConf_le {confSum upd : Nat} (h : confSum ≤ upd * 1024) :
    avgConf confSum upd ≤ 1024 := by
  unfold avgConf
  split
  · omega
  · exact Nat.div_le_of_le_mul h

/-- Mean energy `1024 - avgConfidence`. -/
def meanEnergy (avg : Nat) : Nat := 1024 - avg

theorem meanEnergy_le {avg : Nat} (h : avg ≤ 1024) : meanEnergy avg ≤ 1024 := by
  unfold meanEnergy
  omega

theorem meanEnergy_eq_add (avg : Nat) (h : avg ≤ 1024) : meanEnergy avg + avg = 1024 := by
  unfold meanEnergy
  omega

/-! ## Direct-step word packing -/

/-- Packed word 0 after a direct step. -/
def directW0 (newAmpX newAmpY phase : Int) : Nat := packW0 newAmpX newAmpY phase

/-- Packed word 1 after a direct step. -/
def directW1 (conf tunnel flags : Nat) (mtop : Nat) : Nat :=
  (conf &&& 0x3FF) ||| ((tunnel &&& 0x1F) <<< 10) ||| ((flags &&& 0x7) <<< 15)
    ||| (mtop &&& 0xFFFC0000)

theorem directW1_conf (conf tunnel flags mtop : Nat) (hc : conf < 1024) :
    confOf (directW1 conf tunnel flags mtop) = conf := by
  unfold confOf directW1
  rw [Nat.and_or_distrib_right, Nat.and_or_distrib_right, Nat.and_or_distrib_right]
  rw [show (conf &&& 0x3FF) &&& 0x3FF = conf by
        rw [Nat.and_assoc, show 0x3FF &&& 0x3FF = 0x3FF by decide]
        exact Nat.and_two_pow_sub_one_of_lt_two_pow (n := 10) (by simpa using hc),
      show (((tunnel &&& 0x1F) <<< 10) &&& 0x3FF) = 0 by
        rw [and_1023, Nat.shiftLeft_eq]
        omega,
      show (((flags &&& 0x7) <<< 15) &&& 0x3FF) = 0 by
        rw [and_1023, Nat.shiftLeft_eq]
        omega,
      show (mtop &&& 0xFFFC0000) &&& 0x3FF = 0 by
        rw [Nat.and_assoc, show 0xFFFC0000 &&& 0x3FF = 0 by decide, Nat.and_zero]]
  simp

end QLAT
