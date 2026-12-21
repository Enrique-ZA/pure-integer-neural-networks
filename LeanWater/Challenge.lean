/-!
# FiberWater Comparator Challenge specification
Standalone transparent definitions and twelve flagship statements for the
FiberWater pure-integer fluid simulation suite.
-/
namespace WaterChallenge

def clampI (v lo hi : Int) : Int := if v < lo then lo else if hi < v then hi else v

def clampN (v lo hi : Nat) : Nat := if v < lo then lo else if hi < v then hi else v

def lerpPct (a b w : Int) : Int := a + (b - a) * w / 100

def qScale : Nat := 1024

def texSize : Nat := 32

def texHalf : Nat := (texSize - 1) * qScale / 2

def invRQ : Nat := 2 * qScale / texSize

def dxQ (x : Nat) : Int := ((x * qScale : Nat) : Int) - (texHalf : Int)

def dyQ (y : Nat) : Int := ((y * qScale : Nat) : Int) - (texHalf : Int)

def d2Q (x y : Nat) : Int := dxQ x * dxQ x + dyQ y * dyQ y

def isTransparent (x y : Nat) : Bool := decide ((qScale * qScale : Nat) ≤ d2Q x y)

def alphaQ (d2 : Int) : Int :=
  clampI ((((qScale : Int) * qScale - d2) * 145) / 100 / qScale) 0 qScale

def lumOf (specQ : Int) : Nat := clampN (220 + 35 * specQ.toNat / qScale) 0 255

def aOf (alphaQ : Int) : Nat := clampN (255 * alphaQ.toNat / qScale) 0 255

def pixelOf (a lum : Nat) : Nat := a * 16777216 + lum * 65536 + lum * 256 + 255

def canvasW : Nat := 1600

def canvasH : Nat := 900

def hudMainX : Nat := 14

def hudMainY : Nat := 14

def hudMainW : Nat := 470

def hudMainH : Nat := 224

def controlsInset : Nat := 434

def controlsX (W : Nat) : Nat := W - controlsInset

def controlsY : Nat := 14

def controlsW : Nat := 420

def controlsH : Nat := 122

def graphX : Nat := 26

def graphY : Nat := 146

def graphW : Nat := 446

def graphH : Nat := 78

def bannerWidth (tw : Nat) : Nat := tw + 32

def bannerX (W tw : Nat) : Nat := (W - bannerWidth tw) / 2

def bannerY (H : Nat) : Nat := H - 44

def floorStripY (H : Nat) : Nat := H - 4

def wallStripW : Nat := 4

def rightStripX (W : Nat) : Nat := W - 4

def rockBodyX (rx rr : Int) : Int := rx - rr

def rockBodySize (rr : Int) : Int := 2 * rr

def rockShadowX (rx rr : Int) : Int := rx - rr - 3

def rockShadowSize (rr : Int) : Int := 2 * (rr + 3)

def rockCoreX (rx rr : Int) : Int := rx - rr * 86 / 100

def rockCoreSize (rr : Int) : Int := rr * 172 / 100

def rockSpecX (rx rr : Int) : Int := rx - rr * 56 / 100

def rockSpecSize (rr : Int) : Int := rr * 62 / 100

def placeRockRadius0 : Nat := 56

def shrinkRockRadius (r : Nat) : Nat := max 18 (r - 8)

def growRockRadius (r : Nat) : Nat := min 130 (r + 8)

def middleRemoveRadius : Nat := 16

def xRemoveRadius : Nat := 24

def historyLen : Nat := 64

def graphYZero (gy gh : Int) : Int := gy + gh - 8

def graphYTop (gy : Int) : Int := gy + 24

def graphY95 (gy gh : Int) : Int := lerpPct (graphYZero gy gh) (graphYTop gy) 95

def historyX (gx gw i : Nat) : Nat :=
  gx + 6 + (gw - 12) * i / max 1 (historyLen - 1)

def graphV (hist : Nat → Int) (i : Nat) : Int := clampI (hist i) 0 100

def historyY (gy gh : Int) (v : Int) : Int := lerpPct (graphYZero gy gh) (graphYTop gy) v

def graphLineX0 (gx : Nat) : Nat := gx + 6

def graphLineX1 (gx gw : Nat) : Nat := gx + gw - 6

def gravX (preset : Nat) : Int :=
  match preset % 5 with
  | 0 => 0
  | 1 => 55
  | 2 => -55
  | 3 => 0
  | _ => 0

def gravY (preset : Nat) : Int :=
  match preset % 5 with
  | 0 => 100
  | 1 => 85
  | 2 => 85
  | 3 => 0
  | _ => -100

def gravScale (preset : Nat) : Int :=
  match preset % 5 with
  | 0 => 100
  | 1 => 100
  | 2 => 100
  | 3 => 0
  | _ => 100

def nextGravity (p : Nat) : Nat := (p + 1) % 5

def modeTrain : Nat := 0

def modeNeural : Nat := 1

def modeRef : Nat := 2

def nextMode (m : Nat) : Nat := (m + 1) % 3

def viewWater : Nat := 0

def viewQNeuron : Nat := 1

def toggleView (v : Nat) : Nat := if v = 0 then 1 else 0

def shouldGraduate (enabled graduated : Bool) (mode steps r2Q10 : Nat) : Bool :=
  enabled && !graduated && mode == 0 && (120000 ≤ steps) && (975 ≤ r2Q10)

def modeAfter (enabled graduated : Bool) (mode steps r2Q10 : Nat) : Nat :=
  if shouldGraduate enabled graduated mode steps r2Q10 then modeNeural else mode

def bannerAfter (enabled graduated : Bool) (mode steps r2Q10 ticks : Nat) : Nat :=
  if shouldGraduate enabled graduated mode steps r2Q10 then 300 else ticks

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

def tickDown (t : Nat) : Nat := if 0 < t then t - 1 else 0

def setBanner (ticks : Nat) : Nat × Nat := (ticks, ticks)

def smoothSim (old new : Int) : Int := lerpPct old new 12

def smoothRender (old new : Int) : Int := lerpPct old new 15

def smoothFps (old new : Int) : Int := lerpPct old new 10

def stirDelta (d : Int) : Int := d * 65 / 100

def numMolecules : Nat := 100000

def latticeSeed : Nat := 20260514

def dropletQ10 : Nat := 6656

def frameRate : Nat := 62

def dropletTextureSize : Nat := 32

def trainBatchSize : Nat := 1536

def trainLrQ4 : Nat := 12

def batchCapacity (N : Nat) : Nat := N + 2048

def gravityPreset0 : Nat := 0

def smoothFps0 : Nat := 60

def smoothSimMs0 : Nat := 11

def smoothRenderMsQ10 : Nat := 3500

def statusBannerTicks0 : Nat := 240

def hudRefreshPeriod : Nat := 6

def pctOf (p n : Nat) : Nat := p * n / 100

def damRock1R : Nat := 64

def damRock2R : Nat := 52

def twinRockR : Nat := 58

def addRockCount (count : Nat) : Nat := count + 1


theorem constants_and_canvas (N : Nat) :
    canvasW = 1600 ∧ canvasH = 900 ∧ numMolecules = 100000 ∧ dropletQ10 = 6656 ∧
    latticeSeed = 20260514 ∧ frameRate = 62 ∧ dropletTextureSize = 32 ∧
    trainBatchSize = 1536 ∧ trainLrQ4 = 12 ∧ batchCapacity numMolecules = 102048 ∧
    batchCapacity N ≤ batchCapacity (N + 1) ∧ gravityPreset0 = 0 ∧ smoothFps0 = 60 ∧
    smoothSimMs0 = 11 ∧ smoothRenderMsQ10 = 3500 ∧ statusBannerTicks0 = 240 ∧
    hudRefreshPeriod = 6 ∧ placeRockRadius0 = 56 := by
  sorry

theorem droplet_texture_math (x y : Nat) (hx : x < texSize) (hy : y < texSize) (d2 : Int) :
    texHalf = 15872 ∧ invRQ = 64 ∧
    (-15872 ≤ dxQ x ∧ dxQ x ≤ 15872) ∧ (-15872 ≤ dyQ y ∧ dyQ y ≤ 15872) ∧
    0 ≤ d2Q x y ∧ d2Q x y ≤ (15872 : Int) * 15872 + (15872 : Int) * 15872 ∧
    (isTransparent x y = true ↔ ((qScale * qScale : Nat) : Int) ≤ d2Q x y) ∧
    0 ≤ alphaQ d2 ∧ alphaQ d2 ≤ qScale := by
  sorry

theorem hud_geometry :
    hudMainX + hudMainW ≤ canvasW ∧ hudMainY + hudMainH ≤ canvasH ∧
    controlsY + controlsH ≤ canvasH ∧ controlsX canvasW + controlsW ≤ canvasW ∧
    (hudMainX ≤ graphX ∧ graphX + graphW ≤ hudMainX + hudMainW ∧
      hudMainY ≤ graphY ∧ graphY + graphH ≤ hudMainY + hudMainH) ∧
    2 * bannerX canvasW 100 + bannerWidth 100 ≤ canvasW ∧
    bannerY canvasH + 30 ≤ canvasH ∧ floorStripY canvasH + wallStripW ≤ canvasH ∧
    wallStripW ≤ canvasW ∧ rightStripX canvasW + wallStripW ≤ canvasW := by
  sorry

theorem learning_graph_mapping (gy gh gx gw i : Nat) (hist : Nat → Int)
    (hg : 32 ≤ gh) (hgw : 12 ≤ gw) (hi : i < historyLen) :
    graphYTop (gy : Int) ≤ graphYZero (gy : Int) (gh : Int) ∧
    (∀ v : Int, 0 ≤ v → v ≤ 100 →
      graphYTop (gy : Int) ≤ graphY95 (gy : Int) (gh : Int) ∧
      graphY95 (gy : Int) (gh : Int) ≤ graphYZero (gy : Int) (gh : Int)) ∧
    (gx + 6 ≤ historyX gx gw i ∧ historyX gx gw i ≤ gx + gw - 6) ∧
    (0 ≤ graphV hist i ∧ graphV hist i ≤ 100) ∧
    (graphYTop (gy : Int) ≤ historyY (gy : Int) (gh : Int) (graphV hist i) ∧
      historyY (gy : Int) (gh : Int) (graphV hist i) ≤ graphYZero (gy : Int) (gh : Int)) ∧
    graphLineX0 gx ≤ graphLineX1 gx gw := by
  sorry

theorem rock_geometry_and_placement (rx rr : Int) (hrr : 0 ≤ rr) (r : Nat) (hr : 18 ≤ r ∧ r ≤ 130) :
    rockBodyX rx rr = rx - rr ∧ rockShadowX rx rr = rx - rr - 3 ∧
    rockCoreX rx rr = rx - rr * 86 / 100 ∧ rockSpecX rx rr = rx - rr * 56 / 100 ∧
    0 ≤ rockBodySize rr ∧ 0 ≤ rockShadowSize rr ∧ 0 ≤ rockCoreSize rr ∧
    0 ≤ rockSpecSize rr ∧
    (18 ≤ shrinkRockRadius r ∧ shrinkRockRadius r ≤ 130) ∧
    (18 ≤ growRockRadius r ∧ growRockRadius r ≤ 130) ∧
    (18 ≤ placeRockRadius0 ∧ placeRockRadius0 ≤ 130) ∧
    middleRemoveRadius < xRemoveRadius := by
  sorry

theorem smoothing_and_lerp (a b w : Int) (hw : 0 ≤ w ∧ w ≤ 100) :
    (a ≤ b → a ≤ lerpPct a b w ∧ lerpPct a b w ≤ b) ∧
    (b ≤ a → b ≤ lerpPct a b w ∧ lerpPct a b w ≤ a) ∧
    lerpPct a b 0 = a ∧ lerpPct a b 100 = b ∧
    (∀ c : Int, a ≤ c → a ≤ smoothSim a c ∧ smoothSim a c ≤ c) ∧
    (∀ c : Int, a ≤ c → a ≤ smoothRender a c ∧ smoothRender a c ≤ c) ∧
    (∀ c : Int, a ≤ c → a ≤ smoothFps a c ∧ smoothFps a c ≤ c) ∧
    0 ≤ stirDelta 100 ∧ stirDelta 100 ≤ 100 := by
  sorry

theorem auto_graduation (enabled graduated : Bool) (mode steps r2Q10 : Nat) (h : mode < 3) :
    (shouldGraduate enabled graduated mode steps r2Q10 = true ↔
      enabled = true ∧ graduated = false ∧ mode = 0 ∧ 120000 ≤ steps ∧ 975 ≤ r2Q10) ∧
    modeAfter enabled graduated mode steps r2Q10 < 3 ∧
    (shouldGraduate enabled graduated mode steps r2Q10 = true →
      modeAfter enabled graduated mode steps r2Q10 = modeNeural) ∧
    (shouldGraduate enabled graduated mode steps r2Q10 = false →
      modeAfter enabled graduated mode steps r2Q10 = mode) ∧
    (shouldGraduate enabled graduated mode steps r2Q10 = true →
      bannerAfter enabled graduated mode steps r2Q10 5 = 300) := by
  sorry

theorem gravity_presets (p : Nat) :
    (gravX 0, gravY 0, gravScale 0) = (0, 100, 100) ∧
    (gravX 1, gravY 1, gravScale 1) = (55, 85, 100) ∧
    (gravX 2, gravY 2, gravScale 2) = (-55, 85, 100) ∧
    (gravX 3, gravY 3, gravScale 3) = (0, 0, 0) ∧
    (gravX 4, gravY 4, gravScale 4) = (0, -100, 100) ∧
    gravityPreset0 = 0 ∧ nextGravity 0 = 1 ∧ nextGravity 4 = 0 ∧ nextGravity p < 5 := by
  sorry

theorem mode_and_view_cycling (v : Nat) (m : Nat) :
    nextMode 0 = 1 ∧ nextMode 1 = 2 ∧ nextMode 2 = 0 ∧ nextMode m < 3 ∧
    toggleView 0 = 1 ∧ toggleView 1 = 0 ∧ toggleView v < 2 ∧
    toggleView (toggleView 0) = 0 ∧ toggleView (toggleView 1) = 1 := by
  sorry

theorem banner_ticks :
    bannerTicks 0 = 90 ∧ bannerTicks 1 = 120 ∧ bannerTicks 2 = 140 ∧
    bannerTicks 3 = 160 ∧ bannerTicks 4 = 180 ∧ bannerTicks 5 = 200 ∧
    bannerTicks 6 = 240 ∧ bannerTicks 7 = 300 ∧ bannerTicks 9 = 0 ∧
    tickDown 5 = 4 ∧ tickDown 0 = 0 ∧ tickDown 5 ≤ 5 ∧ (setBanner 123).2 = 123 := by
  sorry

theorem argb_packing (a lum : Nat) (ha : a < 256) (hl : lum < 256) :
    pixelOf a lum = (a <<< 24) + ((lum <<< 16) + ((lum <<< 8) + 255)) ∧
    pixelOf a lum / 16777216 = a ∧ pixelOf a lum / 65536 % 256 = lum ∧
    pixelOf a lum / 256 % 256 = lum ∧ pixelOf a lum % 256 = 255 ∧
    pixelOf a lum < 4294967296 ∧
    (255 <<< 8 ||| 255) = (255 <<< 8 + 255) ∧
    aOf 512 ≤ 255 ∧ 220 ≤ lumOf 512 ∧ lumOf 512 ≤ 255 := by
  sorry

theorem scene_presets :
    pctOf 58 canvasW = 928 ∧ pctOf 78 canvasH = 702 ∧
    pctOf 78 canvasW = 1248 ∧ pctOf 68 canvasH = 612 ∧
    pctOf 50 canvasW = 800 ∧ pctOf 78 canvasH = 702 ∧
    (18 ≤ damRock1R ∧ damRock1R ≤ 130) ∧
    (18 ≤ damRock2R ∧ damRock2R ≤ 130) ∧
    (18 ≤ twinRockR ∧ twinRockR ≤ 130) ∧
    batchCapacity numMolecules = 102048 ∧
    addRockCount 5 ≤ batchCapacity numMolecules := by
  sorry

end WaterChallenge
