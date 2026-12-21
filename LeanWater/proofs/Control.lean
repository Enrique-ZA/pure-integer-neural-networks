import proofs.Graph
/-!
# FiberWater control logic

Gravity presets, mode and view cycling, auto-graduation, banner ticks,
exponential smoothing and mouse-stir scaling, formalizing Sections 2, 3, 4
and 6 of `Latex/Water.md`.
-/

namespace Water

/-! ## Gravity presets -/

/-- Gravity X in Q100. -/
def gravX (preset : Nat) : Int :=
  match preset % 5 with
  | 0 => 0
  | 1 => 55
  | 2 => -55
  | 3 => 0
  | _ => 0

/-- Gravity Y in Q100. -/
def gravY (preset : Nat) : Int :=
  match preset % 5 with
  | 0 => 100
  | 1 => 85
  | 2 => 85
  | 3 => 0
  | _ => -100

/-- Gravity scale in Q100. -/
def gravScale (preset : Nat) : Int :=
  match preset % 5 with
  | 0 => 100
  | 1 => 100
  | 2 => 100
  | 3 => 0
  | _ => 100

theorem gravity_down : (gravX 0, gravY 0, gravScale 0) = (0, 100, 100) := rfl

theorem gravity_right : (gravX 1, gravY 1, gravScale 1) = (55, 85, 100) := rfl

theorem gravity_left : (gravX 2, gravY 2, gravScale 2) = (-55, 85, 100) := rfl

theorem gravity_zero : (gravX 3, gravY 3, gravScale 3) = (0, 0, 0) := rfl

theorem gravity_up : (gravX 4, gravY 4, gravScale 4) = (0, -100, 100) := rfl

/-- Next gravity preset, modulo five. -/
def nextGravity (p : Nat) : Nat := (p + 1) % 5

theorem nextGravity_lt (p : Nat) : nextGravity p < 5 := Nat.mod_lt _ (by decide)

theorem nextGravity_wrap : nextGravity 4 = 0 := by decide

/-! ## Mode and view -/

def modeTrain : Nat := 0

def modeNeural : Nat := 1

def modeRef : Nat := 2

/-- Cycle through the three engine modes. -/
def nextMode (m : Nat) : Nat := (m + 1) % 3

theorem nextMode_lt (m : Nat) : nextMode m < 3 := Nat.mod_lt _ (by decide)

theorem nextMode_train : nextMode 0 = 1 := by decide

theorem nextMode_neural : nextMode 1 = 2 := by decide

theorem nextMode_ref : nextMode 2 = 0 := by decide

def viewWater : Nat := 0

def viewQNeuron : Nat := 1

/-- Toggle between the two views. -/
def toggleView (v : Nat) : Nat := if v = 0 then 1 else 0

theorem toggleView_lt (v : Nat) : toggleView v < 2 := by
  unfold toggleView
  split <;> omega

theorem toggleView_invol {v : Nat} (h : v < 2) : toggleView (toggleView v) = v := by
  unfold toggleView
  split <;> split <;> omega

/-! ## Auto-graduation -/

/-- Graduation predicate: training mode, enough steps and `R^2 >= 0.975` (Q10 `975`). -/
def shouldGraduate (enabled graduated : Bool) (mode steps r2Q10 : Nat) : Bool :=
  enabled && !graduated && mode == 0 && (120000 ≤ steps) && (975 ≤ r2Q10)

theorem shouldGraduate_iff (enabled graduated : Bool) (mode steps r2Q10 : Nat) :
    shouldGraduate enabled graduated mode steps r2Q10 = true ↔
      enabled = true ∧ graduated = false ∧ mode = 0 ∧ 120000 ≤ steps ∧ 975 ≤ r2Q10 := by
  unfold shouldGraduate
  cases enabled <;> cases graduated <;>
    by_cases h3 : mode = 0 <;> by_cases h4 : 120000 ≤ steps <;> by_cases h5 : 975 ≤ r2Q10 <;>
    simp [h3, h4, h5, beq_iff_eq]

/-- Mode after the graduation check. -/
def modeAfter (enabled graduated : Bool) (mode steps r2Q10 : Nat) : Nat :=
  if shouldGraduate enabled graduated mode steps r2Q10 then modeNeural else mode

theorem modeAfter_lt {enabled graduated : Bool} {mode steps r2Q10 : Nat}
    (h : mode < 3) : modeAfter enabled graduated mode steps r2Q10 < 3 := by
  unfold modeAfter
  split
  · unfold modeNeural
    omega
  · exact h

/-- Banner ticks after the graduation check. -/
def bannerAfter (enabled graduated : Bool) (mode steps r2Q10 ticks : Nat) : Nat :=
  if shouldGraduate enabled graduated mode steps r2Q10 then 300 else ticks

/-! ## Banner ticks -/

/-- Banner duration for an action code. -/
def bannerTicks : Nat → Nat
  | 0 => 90
  | 1 => 120
  | 2 => 140
  | 3 => 160
  | 4 => 180
  | 5 => 200
  | 6 => 240
  | 7 => 300
  | _ => 0

theorem bannerTicks_values :
    bannerTicks 0 = 90 ∧ bannerTicks 1 = 120 ∧ bannerTicks 2 = 140 ∧
      bannerTicks 3 = 160 ∧ bannerTicks 4 = 180 ∧ bannerTicks 5 = 200 ∧
      bannerTicks 6 = 240 ∧ bannerTicks 7 = 300 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Countdown while positive. -/
def tickDown (t : Nat) : Nat := if 0 < t then t - 1 else 0

theorem tickDown_le (t : Nat) : tickDown t ≤ t := by
  unfold tickDown
  split <;> omega

theorem tickDown_pos {t : Nat} (h : 0 < t) : tickDown t = t - 1 := by
  unfold tickDown
  rw [ite_eq_left h]

/-- Set a banner: message index and ticks (the message itself is data). -/
def setBanner (ticks : Nat) : Nat × Nat := (ticks, ticks)

theorem setBanner_ticks (ticks : Nat) : (setBanner ticks).2 = ticks := rfl

/-! ## Smoothing and stir -/

/-- Simulation-time smoothing with weight `0.12`. -/
def smoothSim (old new : Int) : Int := lerpPct old new 12

/-- Render-time smoothing with weight `0.15`. -/
def smoothRender (old new : Int) : Int := lerpPct old new 15

/-- FPS smoothing with weight `0.10`. -/
def smoothFps (old new : Int) : Int := lerpPct old new 10

theorem smoothSim_bounds {old new : Int} (h : old ≤ new) :
    old ≤ smoothSim old new ∧ smoothSim old new ≤ new :=
  lerpPct_bounds (by decide) h

theorem smoothSim_bounds' {old new : Int} (h : new ≤ old) :
    new ≤ smoothSim old new ∧ smoothSim old new ≤ old :=
  lerpPct_bounds' (by decide) h

theorem smoothRender_bounds {old new : Int} (h : old ≤ new) :
    old ≤ smoothRender old new ∧ smoothRender old new ≤ new :=
  lerpPct_bounds (by decide) h

theorem smoothFps_bounds {old new : Int} (h : old ≤ new) :
    old ≤ smoothFps old new ∧ smoothFps old new ≤ new :=
  lerpPct_bounds (by decide) h

/-- Mouse stir delta, scaled by `0.65`. -/
def stirDelta (d : Int) : Int := d * 65 / 100

theorem stirDelta_nonneg {d : Int} (h : 0 ≤ d) : 0 ≤ stirDelta d := by
  unfold stirDelta
  exact Int.ediv_nonneg (Int.mul_nonneg h (by decide)) (by decide)

theorem stirDelta_le {d : Int} (h : 0 ≤ d) : stirDelta d ≤ d := by
  unfold stirDelta
  have h1 : d * 65 ≤ d * 100 := Int.mul_le_mul_of_nonneg_left (by decide) h
  have h2 := Int.ediv_le_ediv (a := d * 65) (b := d * 100) (c := 100) (by decide) h1
  have h3 : d * 100 / 100 = d := by
    rw [Int.mul_comm]
    exact Int.mul_ediv_cancel_left _ (by decide)
  omega

end Water
