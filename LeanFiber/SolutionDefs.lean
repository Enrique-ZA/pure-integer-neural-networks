/-!
# FiberBrain Solution definitions
Transparent definitions shared by the twelve flagship Solution theorems.
-/
namespace FiberChallenge
def m64 : Nat := 18446744073709551616

def mask64 (x : Nat) : Nat := x % m64

def signed8 (x : Nat) : Int :=
  if x % 256 < 128 then ((x % 256 : Nat) : Int) else ((x % 256 : Nat) : Int) - 256

def toWord8 (x : Int) : Nat := (x % 256).toNat

def clampI (v lo hi : Int) : Int := if v < lo then lo else if hi < v then hi else v

def clampN (v lo hi : Nat) : Nat := if v < lo then lo else if hi < v then hi else v

def intExp : List Nat :=
  [256, 226, 199, 176, 155, 137, 121, 107,
    94,  83,  73,  65,  57,  50,  44,  39,
    35,  31,  27,  24,  21,  19,  16,  14,
    13,  11,  10,   9,   8,   7,   6,   5,
     5,   4,   4,   3,   3,   2,   2,   2,
     2,   2,   1,   1,   1,   1,   1,   1,
     1,   1,   1,   1,   1,   1,   1,   1,
     1,   1,   1,   1,   1,   1,   1,   1]

def intExpAt (d : Nat) : Nat := intExp.getD d 1

def boltzmannExp (d : Int) : Nat :=
  if d ≤ 0 then 256 else if d < 64 then intExpAt d.toNat else 1

def tanh64Lut (i : Nat) : Nat := min 127 (128 * i / (i + 64))

def signMag (x : Int) (y : Nat) : Int := if 0 ≤ x then (y : Int) else -(y : Int)

def intTanh64Fast (x : Int) : Int :=
  signMag x (if x.natAbs < 512 then tanh64Lut x.natAbs else 127)

def intTanh128 (x : Int) (temp : Nat) : Int :=
  if temp = 64 then intTanh64Fast x
  else
    let t := max 1 temp
    let ax := x.natAbs
    let y := min 128 (128 * ax / (ax + t))
    signMag x y

def golden64 : Nat := 0x9E3779B97F4A7C15

def mixA : Nat := 0xBF58476D1CE4E5B9

def mixB : Nat := 0x94D049BB133111EB

def splitmix64 (x : Nat) : Nat :=
  let x0 := mask64 (golden64 + x)
  let x1 := mask64 (mixA * Nat.xor x0 (x0 >>> 30))
  let x2 := mask64 (mixB * Nat.xor x1 (x1 >>> 27))
  Nat.xor x2 (x2 >>> 31)

def byteSlice (hash : Nat) (k : Nat) : Int :=
  signed8 ((hash >>> (8 * k)) &&& 0xFF)

def gaussSum (hash : Nat) : Int :=
  byteSlice hash 0 + byteSlice hash 1 + byteSlice hash 2 + byteSlice hash 3

def intGaussianStep (hash : Nat) (scale : Int) : Int :=
  gaussSum hash * scale / 256

def minWeight : Int := -127

def maxWeight : Int := 127

def defaultMixSteps : Nat := 3

def phaseClamp : Nat := 16000

def neuronInts : Nat := 2

def neuronBytes : Nat := neuronInts * 4

def setMixSteps (n : Nat) : Nat := max 1 n

def firstOutput (size outputCount : Nat) : Nat := size - outputCount

def hiddenCount (size inputCount outputCount : Nat) : Nat :=
  firstOutput size outputCount - inputCount

def validShape (size inputCount outputCount fibers : Nat) : Prop :=
  1 ≤ inputCount ∧ 1 ≤ outputCount ∧ 2 ≤ fibers ∧ inputCount + outputCount ≤ size

def neuronOffset (base j : Nat) : Nat := 2 * (base + j)

def genomePhaseLen (size : Nat) : Nat := size

def genomeWeightLen (size fibers : Nat) : Nat := size * fibers

def rngInit (seed base : Nat) : Nat := splitmix64 (Nat.xor seed (golden64 * (base + 1)))

def mutateSeed (rng nano : Nat) : Nat := splitmix64 (Nat.xor rng nano)

def mutateThreshold (rateQ32 : Nat) : Nat := min rateQ32 4294967296

def mutHit (st thresh : Nat) : Bool := (st &&& 0xFFFFFFFF) < thresh

def gaussDelta (h : Nat) (scale : Int) (minJump : Int) : Int :=
  let d := intGaussianStep h scale
  if d = 0 then (if h &&& 1 = 0 then minJump else -minJump) else d

def smallDelta (st : Nat) : Int := if (st >>> 32) &&& 1 = 0 then 1 else -1

def phaseMutate (phase : Int) (h : Nat) : Int :=
  clampI (phase + gaussDelta h 2400 256) (-16000) 16000

def biasMutate (b : Int) (st : Nat) : Int := clampI (b + smallDelta st) (-8) 7

def fw0Mutate (w : Int) (st : Nat) : Int := clampI (w + smallDelta st) (-4) 3

def fw1Mutate (w : Int) (st : Nat) : Int := clampI (w + smallDelta st) (-4) 3

def weightMutate (w : Int) (h : Nat) : Int := clampI (w + gaussDelta h 22 4) (-127) 127

def phaseSpan : Nat := 32001

def randomPhase (st : Nat) : Int := ((st % phaseSpan : Nat) : Int) - 16000

def randomBias (st : Nat) : Int := (((st >>> 20) &&& 0xF : Nat) : Int) - 8

def randomFw0 (st : Nat) : Int := (((st >>> 24) &&& 0x7 : Nat) : Int) - 4

def randomFw1 (st : Nat) : Int := (((st >>> 28) &&& 0x7 : Nat) : Int) - 4

def randomWeight (st : Nat) : Int := -127 + (((st >>> 32) % 255 : Nat) : Int)

def smallCap (maxAbsWeight : Nat) : Nat := clampN maxAbsWeight 1 127

def smallSpan (cap : Nat) : Nat := 2 * cap + 1

def smallBias (st : Nat) : Int := (((st >>> 20) &&& 0x3 : Nat) : Int) - 2

def smallWeight (st cap : Nat) : Int := (((st >>> 32) % smallSpan cap : Nat) : Int) - cap

def inputClamp (v : Int) : Int := clampI v (-1) 1

def copiedInputs (inputCount len : Nat) : Nat := min inputCount len

def weightSpan : Nat := 255

def fiberIndex (j fibers f : Nat) : Nat := j * fibers + f

def sourceHash (seed j k : Nat) : Nat :=
  splitmix64 (Nat.xor (Nat.xor seed (golden64 * j)) ((k + 1) <<< 56))

def weightHash (seed base j k : Nat) : Nat :=
  splitmix64 (Nat.xor (Nat.xor seed (golden64 * (base + j))) ((k + 1) <<< 56))

def decodeWeight (h : Nat) : Int := minWeight + (((h >>> 40) % weightSpan : Nat) : Int)

def weightByte (h : Nat) : Nat := toWord8 (decodeWeight h)

def wMinAcc : Int := -32512

def wMaxAcc : Int := 32512

def accOfWeight (w : Int) : Int := w * 256

def accClamp (a : Int) : Int := clampI a (-32512) 32512

def weightOfAcc (a : Int) : Int := a / 256

def hidErrLen (size : Nat) : Nat := size

def outErrLen (outputCount : Nat) : Nat := outputCount

def headProbLen (maxHeadLen outputCount : Nat) : Nat := max maxHeadLen outputCount

def tau (x : Int) (temp : Nat) : Int :=
  if temp = 64 then intTanh64Fast x else intTanh128 x temp

def hiddenBiasOf (bias fw0 : Int) : Int := bias * 8 + fw0 * 2

def fieldXOf (dot hiddenBias : Int) : Int := dot / 64 + hiddenBias

def pairYOf (s0 s1 fw1 : Int) : Int := (((s0 * s1) / 128) * (fw1 * 2 + 1)) / 4

def fieldYOf (pairY bias : Int) : Int := pairY + bias * 4

def relaxField (anchor dot hiddenBias : Int) : Int :=
  (anchor * 3 + dot / 64 + hiddenBias) / 4

def basinIndex (h inputCount outputCount : Nat) : Nat := (h - inputCount) % outputCount

def basinContrib (phaseAmp ampX : Int) : Int := phaseAmp * ampX / 8192

def outScaleOf (firstOut inputCount outputCount : Nat) : Nat :=
  192 + 24 * max 1 ((firstOut - inputCount) / outputCount)

def outBiasOf (phaseAmp bias : Int) : Int := phaseAmp / 128 + bias * 4

def totalFieldOf (dot outAcc outBias : Int) : Int := dot / 64 + outAcc + outBias

def outNormQ10 (field scale : Int) : Int := field * 1024 / (field.natAbs + scale)

def argmaxAux (v : Nat → Int) : Nat → Nat
  | 0 => 0
  | i + 1 =>
    let b := argmaxAux v i
    if v i > v b then i else b

def argmax (v : Nat → Int) (outputCount : Nat) : Nat := argmaxAux v outputCount

def hebbDelta (reward srcAmp : Int) : Int :=
  let d := reward * srcAmp / 32
  if d = 0 then (if 0 < reward * srcAmp then 1 else -1) else d

def hebbWeight (w delta : Int) : Int := clampI (w + delta) (-127) 127

def hebbPhase (phase reward ampX : Int) : Int :=
  clampI (phase + (reward * ampX) / 4) (-16000) 16000

def shiftedDist (maxZ z invTemp : Int) : Int := (maxZ - z) * invTemp / 128

def headWeight (outAcc : Nat → Int) (start : Nat) (invTemp : Int) (maxZ : Int) (i : Nat) : Nat :=
  boltzmannExp (shiftedDist maxZ (outAcc (start + i)) invTemp)

def sumWeights (p : Nat → Nat) : Nat → Nat
  | 0 => 0
  | i + 1 => sumWeights p i + p i

def probQ8 (p sum : Nat) : Nat := (p <<< 8) / sum

def sampleDraw (h sum : Nat) : Nat := (h >>> 33) % sum

def rawErr (target i probQ8 : Nat) : Int := (if i = target then 256 else 0) - (probQ8 : Int)

def headErr (raw rewardQ4 : Int) : Int := clampI (raw * rewardQ4 / 16) (-512) 512

def extErr (e : Int) : Int := clampI e (-512) 512

def stEntry (prob u dot len : Int) : Int := clampI ((prob * (u - dot) * len) / 256) (-256) 256

def bpDelta (err srcAmp lrQ4 : Int) : Int := err * srcAmp * lrQ4 / 1024

def phaseFromErr (phase err lrQ4 : Int) : Int :=
  clampI (phase + err * lrQ4 / 32) (-16000) 16000

def hidErrTerm (err oldW : Int) : Int := err * oldW / 32

def derivQ7 (amp : Int) : Int :=
  let rem := 128 - amp.natAbs
  max 2 (rem * rem / 64)

def gHOf (hidErr deriv : Int) : Int := clampI (hidErr * deriv / 128) (-1024) 1024

def inputCredit (hidErr : Int) : Int := clampI hidErr (-1024) 1024

def evalInputAmp (x : Int) : Int := clampI x (-127) 127

def evalOutAcc (phaseAmp ampX : Int) : Int := basinContrib phaseAmp ampX

def outQ7 (total : Int) : Int := intTanh64Fast (total / 2)

def sourceOf (source : Nat → Nat) (j fibers k : Nat) : Nat := source (j * fibers + k)

def sliceInts (size : Nat) : Nat := size * neuronInts

end FiberChallenge
