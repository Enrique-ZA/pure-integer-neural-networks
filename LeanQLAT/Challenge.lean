/-!
# QLAT Comparator Challenge specification
Standalone transparent definitions and twelve flagship statements for the
QLAT quantum neuron lattice suite.
-/
namespace QLATChallenge

def m32 : Nat := 4294967296

def m64 : Nat := 18446744073709551616

def mask32 (x : Nat) : Nat := x % m32

def mask64 (x : Nat) : Nat := x % m64

def absI (x : Int) : Int := if x < 0 then -x else x

def clampI (v lo hi : Int) : Int := if v < lo then lo else if hi < v then hi else v

def signed8 (x : Nat) : Int :=
  if x % 256 < 128 then ((x % 256 : Nat) : Int) else ((x % 256 : Nat) : Int) - 256

def signed16 (x : Nat) : Int :=
  if x % 65536 < 32768 then ((x % 65536 : Nat) : Int)
  else ((x % 65536 : Nat) : Int) - 65536

def signed32 (x : Nat) : Int :=
  if x % m32 < 2147483648 then ((x % m32 : Nat) : Int)
  else ((x % m32 : Nat) : Int) - 4294967296

def signed4 (x : Nat) : Int :=
  if x % 16 < 8 then ((x % 16 : Nat) : Int) else ((x % 16 : Nat) : Int) - 16

def signed3 (x : Nat) : Int :=
  if x % 8 < 4 then ((x % 8 : Nat) : Int) else ((x % 8 : Nat) : Int) - 8

def toWord3 (x : Int) : Nat := (x % 8).toNat

def toWord4 (x : Int) : Nat := (x % 16).toNat

def toWord8 (x : Int) : Nat := (x % 256).toNat

def toWord16 (x : Int) : Nat := (x % 65536).toNat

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

def rol32 (x n : Nat) : Nat :=
  mask32 ((x <<< (n % 32)) ||| (x >>> (32 - n % 32)))

def rotr32 (x n : Nat) : Nat :=
  mask32 ((x >>> (n % 32)) ||| (x <<< (32 - n % 32)))

def not32 (x : Nat) : Nat := m32 - 1 - x

def rule110Step32 (state : Nat) : Nat :=
  let left := rotr32 state 1
  let right := rol32 state 1
  mask32 (Nat.xor state right ||| (not32 left &&& state &&& right))

def byteSlice (hash : Nat) (k : Nat) : Int :=
  signed8 ((hash >>> (8 * k)) &&& 0xFF)

def gaussSum (hash : Nat) : Int :=
  byteSlice hash 0 + byteSlice hash 1 + byteSlice hash 2 + byteSlice hash 3

def bipolarRelu (x : Int) (shift : Nat) : Int :=
  if 0 < x then x / (2 ^ shift : Int) else 0

def ampXOf (w0 : Nat) : Int := signed8 (w0 &&& 0xFF)

def ampYOf (w0 : Nat) : Int := signed8 ((w0 >>> 8) &&& 0xFF)

def phaseOf (w0 : Nat) : Int := signed16 ((w0 >>> 16) &&& 0xFFFF)

def confOf (w1 : Nat) : Nat := w1 &&& 0x3FF

def tunnelOf (w1 : Nat) : Nat := (w1 >>> 10) &&& 0x1F

def flagsOf (w1 : Nat) : Nat := (w1 >>> 15) &&& 0x7

def metaTopOf (w1 : Nat) : Nat := w1 &&& 0xFFFC0000

def packW0 (ax ay ph : Int) : Nat :=
  (toWord8 ax &&& 0xFF) ||| ((toWord8 ay &&& 0xFF) <<< 8) ||| (toWord16 ph <<< 16)

def packW1 (conf tun flags hi : Nat) : Nat :=
  (conf &&& 0x3FF) ||| ((tun &&& 0x1F) <<< 10) ||| ((flags &&& 0x7) <<< 15)
    ||| (hi <<< 18)

def biasOf (w1 : Nat) : Int := signed4 ((w1 >>> 18) &&& 0xF)

def fw0Of (w1 : Nat) : Int := signed3 ((w1 >>> 22) &&& 0x7)

def fw1Of (w1 : Nat) : Int := signed3 ((w1 >>> 25) &&& 0x7)

def wormOf (w1 : Nat) : Nat := (w1 >>> 28) &&& 0xF

def packMeta14 (bias fw0 fw1 worm : Int) : Nat :=
  toWord4 bias + toWord3 fw0 * 16 + toWord3 fw1 * 128 + toWord4 worm * 1024

def initAmpX (s2 : Nat) : Int := (((s2 >>> 32) &&& 31 : Nat) : Int) - 16

def initAmpY (s2 : Nat) : Int := (((s2 >>> 40) &&& 31 : Nat) : Int) - 16

def initFw0 (s1 : Nat) : Int :=
  let v : Int := ((s1 &&& 7 : Nat) : Int) - 3
  if v = 0 then 1 else v

def initFw1 (s1 : Nat) : Int :=
  let v : Int := (((s1 >>> 4) &&& 7 : Nat) : Int) - 3
  if v = 0 then -1 else v

def initBias (s1 : Nat) : Int := (((s1 >>> 8) &&& 7 : Nat) : Int) - 3

def initWorm (s1 : Nat) : Nat := (s1 >>> 12) &&& 0xF

def initW0 (s2 : Nat) : Nat := packW0 (initAmpX s2) (initAmpY s2) 0

def initW1 (s1 : Nat) : Nat :=
  packW1 512 0 4 (packMeta14 (initBias s1) (initFw0 s1) (initFw1 s1) (initWorm s1))

def clampPhase (p : Int) : Int := clampI p (-16000) 16000

def clampBias (b : Int) : Int := clampI b (-8) 7

def clampFw0 (w : Int) : Int := clampI w (-4) 3

def clampFw1 (w : Int) : Int := clampI w (-4) 3

def resetW0 (w0 : Nat) : Nat := w0 &&& 0xFFFF0000

def resetW1 (w1 : Nat) : Nat :=
  (w1 &&& 0xFFFC0000) ||| 512 ||| (4 <<< 15)

def magOf (fx fy : Int) : Nat := fx.natAbs + fy.natAbs

def halfStepOf (mag : Nat) : Nat := if mag ≤ 12 then 1 else 0

def confOfMag (mag : Nat) : Nat :=
  if mag ≤ 12 then mag * 42 else min 1023 (512 + (mag - 12) * 4)

def candX (fx : Int) (temp : Nat) : Int :=
  if temp = 64 then intTanh64Fast fx else intTanh128 fx temp

def candY (fy : Int) (temp : Nat) : Int :=
  if temp = 64 then intTanh64Fast fy else intTanh128 fy temp

def collapse (old cand : Int) (damp : Bool) : Int :=
  if damp then (old * 3 + cand) / 4 else cand

def dirSign (w1 : Nat) : Int := if w1 &&& 0x10000000 = 0 then 1 else -1

def tunnelAfter (acc : Nat) (reward : Int) : Nat :=
  if reward < 0 then (if 16 ≤ acc + 4 then 0 else acc + 4)
  else if 0 < acc then acc - 1 else 0

def tunneledAfter (acc : Nat) (reward : Int) : Bool :=
  reward < 0 && 16 ≤ acc + 4

def tunnelAmpY (amp dir : Int) : Int := clampI (dir * 96 + amp / 2) (-127) 127

def tunnelAmpX (amp fx : Int) : Int :=
  clampI (amp + (if 0 ≤ fx then 32 else -32)) (-127) 127

def phaseAfter (phase reward newAmpX : Int) : Int :=
  if reward = 0 then phase
  else clampI (phase + (if 0 ≤ newAmpX then 1 else -1) * (reward * 16))
    (-16000) 16000

def phaseAfterInPlace (phase reward : Int) : Int :=
  if reward = 0 then phase
  else clampI (phase + reward * 16) (-16000) 16000

def avgConf (confSum upd : Nat) : Nat := if upd = 0 then 512 else confSum / upd

def meanEnergy (avg : Nat) : Nat := 1024 - avg

def magicConst : Nat := 0x0000003254414C51

def versionConst : Nat := 2

def headerBytes : Nat := 4096

def neuronInts : Nat := 2

def neuronBytes : Nat := neuronInts * 4

def flagInitialized : Nat := 0x04

def mappedBytes (N : Nat) : Nat := headerBytes + neuronBytes * N

def neuronOffset (q : Nat) : Nat := q * neuronInts

def neuronByteOffset (q : Nat) : Nat := neuronOffset q * 4

def hdrMagic : Nat := 0

def hdrVersion : Nat := 8

def hdrNeuronCount : Nat := 12

def hdrSeed : Nat := 16

def hdrUpdates : Nat := 24

def hdrTunnels : Nat := 32

def hdrCramTemp : Nat := 40

def hdrCramBetaDiv : Nat := 44

def hdrHalfStepCount : Nat := 48

def hdrAvgConfidence : Nat := 52

def hdrMeanEnergy : Nat := 56

def headerValid (magic ver count N : Nat) : Prop :=
  magic = magicConst ∧ ver = versionConst ∧ count = N

def setCramTemp (t : Nat) : Nat := max 1 t

def setCramBetaDiv (b : Nat) : Nat := max 1 b

def initTelemetry : Nat × Nat × Nat × Nat × Nat := (0, 0, 0, 512, 0)

def fieldX (sensorX fiberAmpX bias phase fw0 : Int) : Int :=
  sensorX + (fw0 * fiberAmpX) / 8 + bias + phase / 512

def fieldY (sensorY fiberAmpY bias fw1 : Int) : Int :=
  sensorY + (fw1 * fiberAmpY) / 8 - bias / 2

def strideOf (w1 : Nat) : Nat := 17 + wormOf w1

def tunnelAfterInPlace (acc : Nat) (reward : Int) (halfStep : Nat) : Nat :=
  if reward < 0 then (if 16 ≤ acc + 4 then 0 else acc + 4)
  else if halfStep ≠ 0 then (if 16 ≤ acc + 1 then 0 else acc + 1)
  else if 0 < acc then acc - 1 else 0

def flagsAfter (halfStep tunneled : Nat) : Nat :=
  flagInitialized ||| halfStep ||| (tunneled <<< 1)

def slots (G : Nat) : Nat := 2 * G

def slotChannel (s : Nat) : Nat := s % 2

def slotOutput (O s : Nat) : Nat := s % O

def slotsPerOutput (slots O o : Nat) : Nat :=
  slots / O + if o < slots % O then 1 else 0

def normOut (raw : Int) (n : Nat) : Int := if n = 0 then 0 else raw / (127 * (n : Int))

def slotAmp (w0 : Nat) (s : Nat) : Int :=
  if slotChannel s = 0 then ampXOf w0 else ampYOf w0

def getAmp (w0 : Nat) (channel : Nat) : Int :=
  if channel = 0 then ampXOf w0 else ampYOf w0

def getMappedBytes (N : Nat) : Nat := mappedBytes N

def spanOf (rangeStart rangeEnd : Nat) : Nat := rangeEnd - rangeStart

def localToGlobal (rangeStart idx : Nat) : Nat := rangeStart + idx


theorem constants_and_file_geometry (N q : Nat) (h : q < N) :
    neuronBytes = 8 ∧ headerBytes = 4096 ∧ mappedBytes N = 4096 + 8 * N ∧
    neuronOffset q = 2 * q ∧ neuronByteOffset q + neuronBytes ≤ neuronBytes * N := by
  sorry

theorem lut_primitives (d : Int) (i : Nat) (x : Int) (temp : Nat) :
    (1 ≤ boltzmannExp d ∧ boltzmannExp d ≤ 256) ∧ tanh64Lut i ≤ 127 ∧
    (-127 ≤ intTanh64Fast x ∧ intTanh64Fast x ≤ 127) ∧
    (-128 ≤ intTanh128 x temp ∧ intTanh128 x temp ≤ 128) := by
  sorry

theorem splitmix_and_mixing (x hash : Nat) (v : Int) (sh st : Nat) :
    splitmix64 x < m64 ∧ (-512 ≤ gaussSum hash ∧ gaussSum hash ≤ 508) ∧
    (0 ≤ bipolarRelu v sh ∧ bipolarRelu v sh ≤ absI v) ∧ rule110Step32 st < m32 := by
  sorry

theorem neuron_word_layout (w0 w1 : Nat) :
    (-128 ≤ ampXOf w0 ∧ ampXOf w0 ≤ 127) ∧
    (-128 ≤ ampYOf w0 ∧ ampYOf w0 ≤ 127) ∧
    (-32768 ≤ phaseOf w0 ∧ phaseOf w0 ≤ 32767) ∧
    confOf w1 ≤ 1023 ∧ tunnelOf w1 ≤ 31 ∧ flagsOf w1 ≤ 7 ∧
    (-8 ≤ biasOf w1 ∧ biasOf w1 ≤ 7) ∧
    (-4 ≤ fw0Of w1 ∧ fw0Of w1 ≤ 3) ∧
    (-4 ≤ fw1Of w1 ∧ fw1Of w1 ≤ 3) ∧ wormOf w1 ≤ 15 ∧
    metaTopOf w1 &&& 0x3FFFF = 0 := by
  sorry

theorem initialization_and_genes (s1 s2 : Nat) (p b : Int) (w1 : Nat) :
    (-16 ≤ initAmpX s2 ∧ initAmpX s2 ≤ 15) ∧
    (-16 ≤ initAmpY s2 ∧ initAmpY s2 ≤ 15) ∧
    (-3 ≤ initFw0 s1 ∧ initFw0 s1 ≤ 4) ∧
    (-3 ≤ initFw1 s1 ∧ initFw1 s1 ≤ 4) ∧
    (-3 ≤ initBias s1 ∧ initBias s1 ≤ 4) ∧ initWorm s1 ≤ 15 ∧
    ampXOf (initW0 s2) = initAmpX s2 ∧ confOf (initW1 s1) = 512 ∧
    flagsOf (initW1 s1) = 4 ∧ biasOf (initW1 s1) = initBias s1 ∧
    wormOf (initW1 s1) = initWorm s1 ∧
    (-16000 ≤ clampPhase p ∧ clampPhase p ≤ 16000) ∧
    (-8 ≤ clampBias b ∧ clampBias b ≤ 7) ∧
    confOf (resetW1 w1) = 512 ∧ tunnelOf (resetW1 w1) = 0 ∧
    flagsOf (resetW1 w1) = 4 := by
  sorry

theorem direct_neuron_step (fx fy : Int) (temp : Nat) (old cand : Int) (damp : Bool)
    (ho : -128 ≤ old ∧ old ≤ 127) (hc : -128 ≤ cand ∧ cand ≤ 128)
    (acc : Nat) (ha : acc ≤ 31) (reward : Int) :
    (-128 ≤ candX fx temp ∧ candX fx temp ≤ 128) ∧
    (-128 ≤ candY fy temp ∧ candY fy temp ≤ 128) ∧
    (-128 ≤ collapse old cand damp ∧ collapse old cand damp ≤ 128) ∧
    halfStepOf (magOf fx fy) ≤ 1 ∧ confOfMag (magOf fx fy) ≤ 1023 ∧
    tunnelAfter acc reward ≤ 31 := by
  sorry

theorem in_place_neuron_step (sensorX fiberAmpX bias phase fw0 : Int)
    (hs : -127 ≤ sensorX ∧ sensorX ≤ 127)
    (hf : -128 ≤ fiberAmpX ∧ fiberAmpX ≤ 127)
    (hb : -8 ≤ bias ∧ bias ≤ 7)
    (hp : -16000 ≤ phase ∧ phase ≤ 16000)
    (hw : -4 ≤ fw0 ∧ fw0 ≤ 3)
    (w1 : Nat) (acc : Nat) (ha : acc ≤ 31) (reward : Int) (hstep : Nat) :
    (-231 ≤ fieldX sensorX fiberAmpX bias phase fw0 ∧
      fieldX sensorX fiberAmpX bias phase fw0 ≤ 229) ∧
    (17 ≤ strideOf w1 ∧ strideOf w1 ≤ 32) ∧
    tunnelAfterInPlace acc reward hstep ≤ 31 ∧ flagsAfter 1 1 < 8 := by
  sorry

theorem parallel_slice_telemetry (confSum upd : Nat) (h : confSum ≤ upd * 1024)
    (start rangeEnd idx : Nat) (hs : start ≤ rangeEnd)
    (hi : idx < spanOf start rangeEnd) :
    avgConf confSum upd ≤ 1024 ∧ meanEnergy (avgConf confSum upd) ≤ 1024 ∧
    spanOf start rangeEnd = rangeEnd - start ∧
    localToGlobal start idx < rangeEnd := by
  sorry

theorem population_readout (G O s w0 : Nat) (hO : 0 < O) (raw : Int) (n : Nat)
    (h : -(127 * (n : Int)) ≤ raw ∧ raw ≤ 127 * (n : Int)) :
    slots G = 2 * G ∧ (slotChannel s = 0 ∨ slotChannel s = 1) ∧
    slotOutput O s < O ∧ slotsPerOutput (slots G) O (slotOutput O s) ≤ slots G + 1 ∧
    (-1 ≤ normOut raw n ∧ normOut raw n ≤ 1) ∧
    (-128 ≤ slotAmp w0 s ∧ slotAmp w0 s ≤ 127) := by
  sorry

theorem accessors_and_telemetry (w0 N : Nat) :
    getAmp w0 0 = ampXOf w0 ∧ getAmp w0 1 = ampYOf w0 ∧
    getMappedBytes N = 4096 + 8 * N ∧ mappedBytes N = headerBytes + neuronBytes * N := by
  sorry

theorem tunneling_and_phase (acc : Nat) (ha : acc ≤ 31) (reward : Int) (phase amp fx : Int)
    (hp : -16000 ≤ phase ∧ phase ≤ 16000) (hstep : Nat) :
    tunnelAfter acc reward ≤ 31 ∧ tunnelAfterInPlace acc reward hstep ≤ 31 ∧
    (tunneledAfter acc reward = true ↔ reward < 0 ∧ 16 ≤ acc + 4) ∧
    (-127 ≤ tunnelAmpX amp fx ∧ tunnelAmpX amp fx ≤ 127) ∧
    (-127 ≤ tunnelAmpY amp (dirSign 0) ∧ tunnelAmpY amp (dirSign 0) ≤ 127) ∧
    (-16000 ≤ phaseAfter phase reward amp ∧ phaseAfter phase reward amp ≤ 16000) ∧
    (-16000 ≤ phaseAfterInPlace phase reward ∧ phaseAfterInPlace phase reward ≤ 16000) := by
  sorry

theorem persistence_and_header (N : Nat) :
    (hdrMagic, hdrVersion, hdrNeuronCount, hdrSeed, hdrUpdates, hdrTunnels,
      hdrCramTemp, hdrCramBetaDiv, hdrHalfStepCount, hdrAvgConfidence, hdrMeanEnergy)
      = (0, 8, 12, 16, 24, 32, 40, 44, 48, 52, 56) ∧
    hdrMeanEnergy < headerBytes ∧ mappedBytes N = 4096 + 8 * N ∧
    setCramTemp 0 = 1 ∧ setCramBetaDiv 0 = 1 ∧
    headerValid magicConst versionConst N N ∧ initTelemetry = (0, 0, 0, 512, 0) := by
  sorry

end QLATChallenge
