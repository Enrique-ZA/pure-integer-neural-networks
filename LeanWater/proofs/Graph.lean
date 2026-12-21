import proofs.Geometry
/-!
# FiberWater learning-graph mapping

Vertical mapping of `R^2` history into the sparkline box, reference lines and
normalized history points, formalizing Section 4 of `Latex/Water.md`.
-/

namespace Water

/-- Length of the retained `R^2` history. -/
def historyLen : Nat := 64

/-- Bottom reference line. -/
def graphYZero (gy gh : Int) : Int := gy + gh - 8

/-- Top of the plotted area. -/
def graphYTop (gy : Int) : Int := gy + 24

theorem graphYTop_le {gy gh : Int} (h : 32 ≤ gh) : graphYTop gy ≤ graphYZero gy gh := by
  unfold graphYTop graphYZero
  omega

/-- `0.95` reference line. -/
def graphY95 (gy gh : Int) : Int := lerpPct (graphYZero gy gh) (graphYTop gy) 95

theorem graphY95_bounds {gy gh : Int} (h : 32 ≤ gh) :
    graphYTop gy ≤ graphY95 gy gh ∧ graphY95 gy gh ≤ graphYZero gy gh :=
  lerpPct_bounds' (by decide) (graphYTop_le h)

/-- Horizontal position of history point `i`. -/
def historyX (gx gw i : Nat) : Nat :=
  gx + 6 + (gw - 12) * i / max 1 (historyLen - 1)

theorem historyX_bounds {gx gw i : Nat} (hg : 12 ≤ gw) (hi : i < historyLen) :
    gx + 6 ≤ historyX gx gw i ∧ historyX gx gw i ≤ gx + gw - 6 := by
  have hd : max 1 (historyLen - 1) = 63 := by unfold historyLen; decide
  unfold historyX
  rw [hd]
  have hi' : i ≤ 63 := by unfold historyLen at hi; omega
  have hm : (gw - 12) * i ≤ (gw - 12) * 63 := Nat.mul_le_mul_left _ hi'
  have hm' : (gw - 12) * i ≤ 63 * (gw - 12) := by
    rw [Nat.mul_comm 63]
    exact hm
  have hdiv : (gw - 12) * i / 63 ≤ gw - 12 := Nat.div_le_of_le_mul hm'
  omega

/-- Clamped history value in `[0,1]` on the percent scale. -/
def graphV (hist : Nat → Int) (i : Nat) : Int := clampI (hist i) 0 100

theorem graphV_bounds (hist : Nat → Int) (i : Nat) :
    0 ≤ graphV hist i ∧ graphV hist i ≤ 100 :=
  clampI_bounds (by decide)

/-- Vertical position of a normalized history value. -/
def historyY (gy gh : Int) (v : Int) : Int := lerpPct (graphYZero gy gh) (graphYTop gy) v

theorem historyY_bounds {gy gh v : Int} (hg : 32 ≤ gh) (hv : 0 ≤ v ∧ v ≤ 100) :
    graphYTop gy ≤ historyY gy gh v ∧ historyY gy gh v ≤ graphYZero gy gh :=
  lerpPct_bounds' hv (graphYTop_le hg)

/-- Reference-line horizontal extent `[gx+6, gx+gw-6]`. -/
def graphLineX0 (gx : Nat) : Nat := gx + 6

def graphLineX1 (gx gw : Nat) : Nat := gx + gw - 6

theorem graphLine_ordered {gx gw : Nat} (h : 12 ≤ gw) :
    graphLineX0 gx ≤ graphLineX1 gx gw := by
  unfold graphLineX0 graphLineX1
  omega

end Water
