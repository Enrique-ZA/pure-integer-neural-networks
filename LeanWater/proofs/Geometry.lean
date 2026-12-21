import proofs.Core
/-!
# FiberWater canvas geometry

HUD panels, status banner box, tank guide strips, rock ellipse geometry and
placement radii, formalizing Sections 2, 3 and 4 of `Latex/Water.md`.
-/

namespace Water

/-! ## Canvas and panels -/

/-- Canvas width. -/
def canvasW : Nat := 1600

/-- Canvas height. -/
def canvasH : Nat := 900

theorem canvasW_eq : canvasW = 1600 := rfl

theorem canvasH_eq : canvasH = 900 := rfl

/-- Main HUD panel origin and size. -/
def hudMainX : Nat := 14

def hudMainY : Nat := 14

def hudMainW : Nat := 470

def hudMainH : Nat := 224

theorem hudMain_inside :
    hudMainX + hudMainW ≤ canvasW ∧ hudMainY + hudMainH ≤ canvasH := by decide

/-- Controls panel starts this far from the right edge. -/
def controlsInset : Nat := 434

def controlsX (W : Nat) : Nat := W - controlsInset

def controlsY : Nat := 14

def controlsW : Nat := 420

def controlsH : Nat := 122

theorem controlsY_inside : controlsY + controlsH ≤ canvasH := by decide

theorem controlsX_le {W : Nat} (h : controlsInset ≤ W) : controlsX W + controlsW ≤ W := by
  unfold controlsX controlsW controlsInset
  have hh : 434 ≤ W := h
  have h1 : W - 434 + 420 ≤ W - 434 + 434 :=
    Nat.add_le_add_left (by decide : 420 ≤ 434) _
  have h2 : W - 434 + 434 = W := Nat.sub_add_cancel hh
  omega

/-- Learning-graph region inside the main panel. -/
def graphX : Nat := 26

def graphY : Nat := 146

def graphW : Nat := 446

def graphH : Nat := 78

theorem graph_inside_panel :
    hudMainX ≤ graphX ∧ graphX + graphW ≤ hudMainX + hudMainW ∧
      hudMainY ≤ graphY ∧ graphY + graphH ≤ hudMainY + hudMainH := by decide

/-! ## Status banner box -/

/-- Banner text width plus padding. -/
def bannerWidth (tw : Nat) : Nat := tw + 32

/-- Horizontally centred banner origin. -/
def bannerX (W tw : Nat) : Nat := (W - bannerWidth tw) / 2

/-- Banner vertical origin, 44 pixels above the bottom. -/
def bannerY (H : Nat) : Nat := H - 44

theorem bannerX_centered {W tw : Nat} (h : bannerWidth tw ≤ W) :
    2 * bannerX W tw + bannerWidth tw ≤ W ∧ bannerX W tw + bannerWidth tw ≤ W := by
  have hd : 2 * ((W - bannerWidth tw) / 2) ≤ W - bannerWidth tw := by
    rw [Nat.mul_comm]
    exact Nat.div_mul_le_self _ _
  unfold bannerX
  omega

theorem bannerY_inside {H : Nat} (h : 44 ≤ H) : bannerY H + 30 ≤ H := by
  unfold bannerY
  omega

theorem banner_text_y (H : Nat) (h : 44 ≤ H) : bannerY H + 15 = H - 29 := by
  unfold bannerY
  omega

/-! ## Tank guide strips -/

/-- Floor strip top edge. -/
def floorStripY (H : Nat) : Nat := H - 4

/-- Wall strip thickness. -/
def wallStripW : Nat := 4

/-- Right wall strip origin. -/
def rightStripX (W : Nat) : Nat := W - 4

theorem strips_inside {W H : Nat} (hW : 4 ≤ W) (hH : 4 ≤ H) :
    floorStripY H + wallStripW ≤ H ∧ wallStripW ≤ W ∧ rightStripX W + wallStripW ≤ W := by
  unfold floorStripY wallStripW rightStripX
  omega

/-! ## Rock ellipses -/

/-- Body origin X. -/
def rockBodyX (rx rr : Int) : Int := rx - rr

/-- Body size. -/
def rockBodySize (rr : Int) : Int := 2 * rr

/-- Contact-shadow origin X. -/
def rockShadowX (rx rr : Int) : Int := rx - rr - 3

/-- Contact-shadow size. -/
def rockShadowSize (rr : Int) : Int := 2 * (rr + 3)

/-- Inner core origin X. -/
def rockCoreX (rx rr : Int) : Int := rx - rr * 86 / 100

/-- Inner core size. -/
def rockCoreSize (rr : Int) : Int := rr * 172 / 100

/-- Specular highlight origin X. -/
def rockSpecX (rx rr : Int) : Int := rx - rr * 56 / 100

/-- Specular highlight size. -/
def rockSpecSize (rr : Int) : Int := rr * 62 / 100

theorem rock_origin_offsets (rx rr : Int) :
    rockBodyX rx rr = rx - rr ∧ rockShadowX rx rr = rx - rr - 3 ∧
      rockCoreX rx rr = rx - rr * 86 / 100 ∧ rockSpecX rx rr = rx - rr * 56 / 100 := by
  unfold rockBodyX rockShadowX rockCoreX rockSpecX
  omega

theorem rock_sizes_nonneg {rr : Int} (h : 0 ≤ rr) :
    0 ≤ rockBodySize rr ∧ 0 ≤ rockShadowSize rr ∧ 0 ≤ rockCoreSize rr ∧
      0 ≤ rockSpecSize rr := by
  unfold rockBodySize rockShadowSize rockCoreSize rockSpecSize
  omega

/-! ## Rock radius controls -/

/-- Initial placement radius. -/
def placeRockRadius0 : Nat := 56

/-- Shrink by 8 with a floor of 18. -/
def shrinkRockRadius (r : Nat) : Nat := max 18 (r - 8)

/-- Grow by 8 with a ceiling of 130. -/
def growRockRadius (r : Nat) : Nat := min 130 (r + 8)

theorem shrinkRockRadius_bounds {r : Nat} (h : r ≤ 130) :
    18 ≤ shrinkRockRadius r ∧ shrinkRockRadius r ≤ 130 := by
  unfold shrinkRockRadius
  omega

theorem growRockRadius_bounds {r : Nat} (h : 18 ≤ r) :
    18 ≤ growRockRadius r ∧ growRockRadius r ≤ 130 := by
  unfold growRockRadius
  omega

theorem placeRockRadius0_bounds : 18 ≤ placeRockRadius0 ∧ placeRockRadius0 ≤ 130 := by
  decide

/-- Middle-click removal radius. -/
def middleRemoveRadius : Nat := 16

/-- X-key removal radius. -/
def xRemoveRadius : Nat := 24

theorem xRemoveRadius_gt_middle : middleRemoveRadius < xRemoveRadius := by decide

end Water
