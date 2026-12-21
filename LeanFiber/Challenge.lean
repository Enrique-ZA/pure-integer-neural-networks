/-!
# FiberBrain Comparator Challenge specification
Standalone transparent definitions and twelve flagship statements for the
FiberBrain pure-integer neural lattice suite.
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


theorem constants_and_layout (size inputCount outputCount fibers j : Nat)
    (h : validShape size inputCount outputCount fibers) :
    minWeight = -127 ∧ maxWeight = 127 ∧ defaultMixSteps = 3 ∧
    setMixSteps 0 = 1 ∧ setMixSteps 5 = 5 ∧
    firstOutput size outputCount + outputCount = size ∧
    inputCount + hiddenCount size inputCount outputCount + outputCount = size ∧
    neuronOffset j 0 = 2 * j := by
  sorry

theorem genome_shape_and_rng (seed base size fibers : Nat) :
    genomePhaseLen size = size ∧ genomeWeightLen size fibers = size * fibers ∧
    rngInit seed base < m64 ∧ mutateSeed (rngInit seed base) 7 < m64 := by
  sorry

theorem mutation (rateQ32 st h : Nat) :
    mutateThreshold rateQ32 ≤ 4294967296 ∧
    (mutHit st (mutateThreshold rateQ32) = true ↔
      st % 4294967296 < mutateThreshold rateQ32) ∧
    (-4800 ≤ gaussDelta h 2400 256 ∧ gaussDelta h 2400 256 ≤ 4800) ∧
    (-44 ≤ gaussDelta h 22 4 ∧ gaussDelta h 22 4 ≤ 44) ∧
    (smallDelta st = 1 ∨ smallDelta st = -1) ∧
    (-16000 ≤ phaseMutate 0 h ∧ phaseMutate 0 h ≤ 16000) ∧
    (-8 ≤ biasMutate 0 st ∧ biasMutate 0 st ≤ 7) ∧
    (-4 ≤ fw0Mutate 0 st ∧ fw0Mutate 0 st ≤ 3) ∧
    (-4 ≤ fw1Mutate 0 st ∧ fw1Mutate 0 st ≤ 3) ∧
    (-127 ≤ weightMutate 0 h ∧ weightMutate 0 h ≤ 127) := by
  sorry

theorem wiring_and_hashes (seed base j k size fibers f : Nat) (hj : j < size) (hf : f < fibers) :
    sourceHash seed j k < m64 ∧ weightHash seed base j k < m64 ∧
    (weightSpan : Int) = maxWeight - minWeight + 1 ∧
    (-127 ≤ decodeWeight (weightHash seed base j k) ∧
      decodeWeight (weightHash seed base j k) ≤ 127) ∧
    signed8 (weightByte (weightHash seed base j k)) =
      decodeWeight (weightHash seed base j k) ∧
    fiberIndex j fibers f < size * fibers := by
  sorry

theorem initialization_and_inputs (st maxAbs : Nat) (v : Int) :
    (-16000 ≤ randomPhase st ∧ randomPhase st ≤ 16000) ∧
    (-8 ≤ randomBias st ∧ randomBias st ≤ 7) ∧
    (-4 ≤ randomFw0 st ∧ randomFw0 st ≤ 3) ∧
    (-4 ≤ randomFw1 st ∧ randomFw1 st ≤ 3) ∧
    (-127 ≤ randomWeight st ∧ randomWeight st ≤ 127) ∧
    (1 ≤ smallCap maxAbs ∧ smallCap maxAbs ≤ 127) ∧
    smallSpan (smallCap maxAbs) ≤ 255 ∧
    (-2 ≤ smallBias st ∧ smallBias st ≤ 1) ∧
    (-(smallCap maxAbs : Int) ≤ smallWeight st (smallCap maxAbs) ∧
      smallWeight st (smallCap maxAbs) ≤ (smallCap maxAbs : Int)) ∧
    (-1 ≤ inputClamp v ∧ inputClamp v ≤ 1) ∧
    copiedInputs 5 3 ≤ 5 ∧ copiedInputs 5 3 ≤ 3 := by
  sorry

theorem weight_accumulator (w acc : Int) (hw : -127 ≤ w ∧ w ≤ 127) :
    wMinAcc = minWeight * 256 ∧ wMaxAcc = maxWeight * 256 ∧
    (wMinAcc ≤ accOfWeight w ∧ accOfWeight w ≤ wMaxAcc) ∧
    (wMinAcc ≤ accClamp acc ∧ accClamp acc ≤ wMaxAcc) ∧
    accClamp (accClamp acc) = accClamp acc ∧
    (-127 ≤ weightOfAcc (accClamp acc) ∧ weightOfAcc (accClamp acc) ≤ 127) ∧
    hidErrLen 7 = 7 ∧ outErrLen 5 = 5 ∧ headProbLen 3 5 = 5 := by
  sorry

theorem hidden_forward_pass (dot s0 s1 fw1 bias fw0 anchor : Int) (D A : Nat)
    (hd1 : -((D : Int)) ≤ dot) (hd2 : dot ≤ (D : Int))
    (hb : -8 ≤ bias ∧ bias ≤ 7) (hf0 : -4 ≤ fw0 ∧ fw0 ≤ 3)
    (h0 : -128 ≤ s0 ∧ s0 ≤ 127) (h1 : -128 ≤ s1 ∧ s1 ≤ 127)
    (hfw1 : -4 ≤ fw1 ∧ fw1 ≤ 3)
    (ha1 : -((A : Int)) ≤ anchor) (ha2 : anchor ≤ (A : Int)) :
    (-128 ≤ tau dot 64 ∧ tau dot 64 ≤ 128) ∧
    (-72 ≤ hiddenBiasOf bias fw0 ∧ hiddenBiasOf bias fw0 ≤ 62) ∧
    (-((D : Int) / 64) - 73 ≤ fieldXOf dot (hiddenBiasOf bias fw0) ∧
      fieldXOf dot (hiddenBiasOf bias fw0) ≤ (D : Int) / 64 + 62) ∧
    (-224 ≤ pairYOf s0 s1 fw1 ∧ pairYOf s0 s1 fw1 ≤ 224) ∧
    (-256 ≤ fieldYOf (pairYOf s0 s1 fw1) bias ∧
      fieldYOf (pairYOf s0 s1 fw1) bias ≤ 252) ∧
    ((-((A : Int) * 3) - ((D : Int) / 64) - 73 - 72) / 4 ≤
      relaxField anchor dot (hiddenBiasOf bias fw0) ∧
      relaxField anchor dot (hiddenBiasOf bias fw0) ≤
        ((A : Int) * 3 + (D : Int) / 64 + 62) / 4) := by
  sorry

theorem output_forward_and_basin (h inputCount outputCount : Nat) (hO : 0 < outputCount)
    (phase amp bias : Int) (hp : -16000 ≤ phase ∧ phase ≤ 16000)
    (ha : -128 ≤ amp ∧ amp ≤ 127) (hbias : -8 ≤ bias ∧ bias ≤ 7)
    (dot outAcc outBias : Int) (D A B : Nat)
    (hd1 : -((D : Int)) ≤ dot) (hd2 : dot ≤ (D : Int))
    (ha1 : -((A : Int)) ≤ outAcc) (ha2 : outAcc ≤ (A : Int))
    (hb1 : -((B : Int)) ≤ outBias) (hb2 : outBias ≤ (B : Int))
    (field scale : Int) (hs : 0 < scale) :
    basinIndex h inputCount outputCount < outputCount ∧
    (-250 ≤ basinContrib phase amp ∧ basinContrib phase amp ≤ 250) ∧
    192 ≤ outScaleOf 10 3 2 ∧
    (-125 + 4 * (-8) ≤ outBiasOf phase bias ∧ outBiasOf phase bias ≤ 125 + 4 * 7) ∧
    (-((D : Int) / 64) - 1 - (A : Int) - (B : Int) ≤ totalFieldOf dot outAcc outBias ∧
      totalFieldOf dot outAcc outBias ≤ (D : Int) / 64 + (A : Int) + (B : Int)) ∧
    (-1024 ≤ outNormQ10 field scale ∧ outNormQ10 field scale ≤ 1024) := by
  sorry

theorem plasticity_and_argmax (v : Nat → Int) (n : Nat) (hn : 0 < n)
    (reward srcAmp w delta phase ampX : Int) (R : Nat)
    (hr : -((R : Int)) ≤ reward ∧ reward ≤ (R : Int))
    (ha : -128 ≤ srcAmp ∧ srcAmp ≤ 127) :
    argmax v n < n ∧
    (-((R : Int) * 4 + 1) ≤ hebbDelta reward srcAmp ∧
      hebbDelta reward srcAmp ≤ (R : Int) * 4 + 1) ∧
    (-127 ≤ hebbWeight w delta ∧ hebbWeight w delta ≤ 127) ∧
    (-16000 ≤ hebbPhase phase reward ampX ∧ hebbPhase phase reward ampX ≤ 16000) := by
  sorry

theorem head_sampling (outAcc : Nat → Int) (start i len : Nat) (invTemp maxZ : Int)
    (p : Nat → Nat) (hp : ∀ i, 1 ≤ p i ∧ p i ≤ 256)
    (hpi : p i ≤ sumWeights p len) (hsum : 0 < sumWeights p len) (h : Nat) :
    (1 ≤ headWeight outAcc start invTemp maxZ i ∧
      headWeight outAcc start invTemp maxZ i ≤ 256) ∧
    (len ≤ sumWeights p len ∧ sumWeights p len ≤ len * 256) ∧
    probQ8 (p i) (sumWeights p len) ≤ 256 ∧
    sampleDraw h (sumWeights p len) < sumWeights p len := by
  sorry

theorem credit_and_backprop (target i probQ8 : Nat) (hprob : probQ8 ≤ 256)
    (err srcAmp lrQ4 oldW amp : Int) (L : Nat)
    (he : -512 ≤ err ∧ err ≤ 512) (ha : -128 ≤ srcAmp ∧ srcAmp ≤ 127)
    (hl : -((L : Int)) ≤ lrQ4 ∧ lrQ4 ≤ (L : Int))
    (hW : -127 ≤ oldW ∧ oldW ≤ 127) (hamp : amp.natAbs ≤ 128) :
    (-256 ≤ rawErr target i probQ8 ∧ rawErr target i probQ8 ≤ 256) ∧
    (-512 ≤ headErr err 16 ∧ headErr err 16 ≤ 512) ∧
    (-512 ≤ extErr err ∧ extErr err ≤ 512) ∧
    (-256 ≤ stEntry 1 2 3 4 ∧ stEntry 1 2 3 4 ≤ 256) ∧
    (-((L : Int) * 64) ≤ bpDelta err srcAmp lrQ4 ∧
      bpDelta err srcAmp lrQ4 ≤ (L : Int) * 64) ∧
    (-16000 ≤ phaseFromErr 0 err lrQ4 ∧ phaseFromErr 0 err lrQ4 ≤ 16000) ∧
    (-2048 ≤ hidErrTerm err oldW ∧ hidErrTerm err oldW ≤ 2048) ∧
    (2 ≤ derivQ7 amp ∧ derivQ7 amp ≤ 256) ∧
    (-1024 ≤ gHOf 5 6 ∧ gHOf 5 6 ≤ 1024) ∧
    (-1024 ≤ inputCredit 7 ∧ inputCredit 7 ≤ 1024) := by
  sorry

theorem eval_and_accessors (total x phase amp : Int) (hp : -16000 ≤ phase ∧ phase ≤ 16000)
    (ha : -128 ≤ amp ∧ amp ≤ 127)
    (source : Nat → Nat) (hsource : ∀ i, source i < 100)
    (j fibers k base size N : Nat) (hN : base + size ≤ N) :
    (-127 ≤ evalInputAmp x ∧ evalInputAmp x ≤ 127) ∧
    (-250 ≤ evalOutAcc phase amp ∧ evalOutAcc phase amp ≤ 250) ∧
    (-127 ≤ outQ7 total ∧ outQ7 total ≤ 127) ∧
    sourceOf source j fibers k < 100 ∧
    sliceInts size = 2 * size ∧ 2 * base + sliceInts size ≤ 2 * N := by
  sorry

end FiberChallenge
