/-!
# FiberWater Solution definitions
Transparent definitions shared by the twelve flagship Solution theorems.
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

end WaterChallenge
