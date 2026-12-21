/-!
# QCA Comparator Challenge specification
Standalone transparent definitions and twelve flagship statements for the
QCA integer perceptron, stabilizer, strand and fibre suite.
-/
namespace QCAChallenge

def m64 : Nat := 2 ^ 64
def mask64 (x : Nat) : Nat := x % m64
def fnvInit : Nat := 1469598103934665603
def clip (lo hi v : Int) : Int := max lo (min hi v)
def clipN (lo hi v : Nat) : Nat := max lo (min hi v)
def T (l c r : Bool) : Bool := (c ^^ r) || (!l && c)
structure Neighborhood where
  l : Bool
  c : Bool
  r : Bool
def neighborhoods : List Neighborhood :=
  [⟨false, false, false⟩, ⟨false, false, true⟩,
   ⟨false, true, false⟩, ⟨false, true, true⟩,
   ⟨true, false, false⟩, ⟨true, false, true⟩,
   ⟨true, true, false⟩, ⟨true, true, true⟩]
def q (p : Int) (b : Bool) : Int := if b then p else 1 - p
def expectation (pl pc pr : Int) : Int :=
  (neighborhoods.map
    (fun n => (T n.l n.c n.r).toNat * q pl n.l * q pc n.c * q pr n.r)).foldl
    (fun a b => a + b) 0
structure Amp where
  a0 : Int
  a1 : Int
def ampNormSq (v : Amp) : Int := v.a0 * v.a0 + v.a1 * v.a1
def hadamard (v : Amp) : Amp := ⟨v.a0 + v.a1, v.a0 - v.a1⟩
def rotate (cos sin : Int) (v : Amp) : Amp :=
  ⟨cos * v.a0 - sin * v.a1, sin * v.a0 + cos * v.a1⟩
structure Eisen where
  re : Int
  im : Int
  deriving DecidableEq, Repr
def eAdd (u v : Eisen) : Eisen := ⟨u.re + v.re, u.im + v.im⟩
def eMul (u v : Eisen) : Eisen :=
  ⟨u.re * v.re - u.im * v.im, u.re * v.im + u.im * v.re - u.im * v.im⟩
def eConj (u : Eisen) : Eisen := ⟨u.re - u.im, -u.im⟩
def W3 : Eisen := ⟨0, 1⟩
def W3sq : Eisen := ⟨-1, -1⟩
def G (i j : Nat) : Eisen :=
  match i, j with
  | 0, _ => ⟨1, 0⟩
  | _, 0 => ⟨1, 0⟩
  | 1, 1 => W3
  | 1, _ => W3sq
  | _, 1 => W3sq
  | _, _ => W3
def Gdag (i j : Nat) : Eisen := eConj (G j i)
def matMul3 (A B : Nat → Nat → Eisen) (i j : Nat) : Eisen :=
  (List.range 3).foldl (fun acc k => eAdd acc (eMul (A i k) (B k j))) ⟨0, 0⟩
def feature3 (P Q Coh : List Nat) : List Nat :=
  P.map (fun p => if 512 ≤ p then 1 else 0) ++
  Q.map (fun q => if 512 ≤ q then 1 else 0) ++
  Coh.map (fun c => if 256 ≤ c then 1 else 0)
inductive Addr where
  | site : Nat → Addr
  | edge : Nat → Addr
  deriving DecidableEq, Repr
def keyOf : Addr → Nat
  | Addr.site i => 2 * i
  | Addr.edge i => 2 * i + 1
def keyAddr (k : Nat) : Addr :=
  if k % 2 = 1 then Addr.edge (k / 2) else Addr.site (k / 2)
def storedInts (N S : Nat) : Nat := 4 * N + 4 * S
def fullStatevector (N : Nat) : Nat := 2 ^ (2 * N)
def addrOfQubit (q : Nat) : Addr :=
  if q % 2 = 1 then Addr.edge (q / 2) else Addr.site (q / 2)
def qubitOfAddr : Addr → Nat := keyOf
def fiberOf (F q : Nat) : Nat := q % F
def fiberPosition (F q : Nat) : Nat := q / F
def fiberQubits (F f n : Nat) : List Nat :=
  (List.range n).filter (fun q => q % F = f)
def stateWords (N : Nat) : Nat := 6 * (2 * N)
def fullAmplitudes (N : Nat) : Nat := 2 ^ (2 * N)
def wLimit : Int := 4096
def clipW (v : Int) : Int := clip (-wLimit) wLimit v
def signed (y : Bool) : Int := if y then 1 else -1
def updateW (eta : Int) (y : Bool) (w : Int) : Int := clipW (w + eta * signed y)
def numClasses : Nat := 97
def byteToCls (b : Nat) : Nat :=
  if b = 3 then 0
  else if b = 10 then 1
  else if 32 ≤ b ∧ b ≤ 126 then 2 + (b - 32)
  else 255
def clsToByte (c : Nat) : Nat :=
  if c = 0 then 3
  else if c = 1 then 10
  else if 2 ≤ c ∧ c ≤ 96 then 32 + (c - 2)
  else 0
def validByte (b : Nat) : Prop :=
  b = 3 ∨ b = 10 ∨ (32 ≤ b ∧ b ≤ 126)
def route (C s : Nat) (A : List Nat) : Nat :=
  (A.foldl (fun h j => mask64 (Nat.xor h (0x9E3779B97F4A7C15 + j + (h <<< 6) + (h >>> 2))))
    (mask64 (Nat.xor fnvInit (0x9E3779B97F4A7C15 * s)))) % C
def suffixN (w : Nat) (xs : List Nat) : List Nat :=
  if xs.length ≤ w then xs else xs.drop (xs.length - w)
structure Pair where
  a0 : Nat
  a1 : Nat
def pairTotal (v : Pair) : Nat := v.a0 * v.a0 + v.a1 * v.a1
def prob1024 (v : Pair) : Nat :=
  if pairTotal v = 0 then 512 else 1024 * (v.a1 * v.a1) / pairTotal v
def coh1024 (v : Pair) : Nat :=
  if pairTotal v = 0 then 1024 else 2048 * (v.a0 * v.a1) / pairTotal v
def conf1024 (v : Pair) : Nat := clipN 0 1024 (1024 - coh1024 v)
def weaveMetric (a0i a1i a0j a1j confi confj e0i e1i : Nat) : Nat × Nat :=
  let wi := 1 + confi / 128
  let wj := 1 + confj / 128
  (wi * a0i + wj * a0j + e0i / 2, wi * a1i + wj * a1j + e1i / 2)
def upgradedFeatures (P E unc xor : List Nat) : List Nat := P ++ E ++ unc ++ xor
def meanConf (pairs : List (Nat × Nat)) : Nat :=
  if pairs = [] then 0
  else (pairs.foldl (fun acc p => acc + (p.1 + p.2) / 2) 0) / pairs.length
def weightFromPRNG (x : Nat) : Int := (x % 8 : Int) - 3
def sign (z : Int) : Int := if z < 0 then -1 else if z = 0 then 0 else 1
def band (edgeBias spread missing N : Nat) : Nat :=
  max 1 (edgeBias + spread / 4 + (64 * missing / N) / 4)
def stateCode (z bandv : Int) : Nat :=
  if z.natAbs ≤ bandv.natAbs then 2 else if 0 < z then 1 else 0
def xorEncode (a b N : Nat) : List Nat :=
  (List.range N).map (fun i =>
    if 6 ≤ i ∧ i < 10 then a else if 14 ≤ i ∧ i < 18 then b else 0)
def featureDim : Nat → Nat → Nat → Nat
  | 0, N, _ => 3 * N
  | 1, N, _ => 5 * N
  | _, N, F => 4 * N + F
structure Row (N : Nat) where
  r : Bool
  x : Fin N → Bool
  z : Fin N → Bool
def xorFun {N : Nat} (a b : Fin N → Bool) : Fin N → Bool :=
  fun i => xor (a i) (b i)
def dotAux {N : Nat} (a b : Fin N → Bool) : List (Fin N) → Bool
  | [] => false
  | i :: is => xor (a i && b i) (dotAux a b is)
def dot {N : Nat} (a b : Fin N → Bool) : Bool := dotAux a b (List.finRange N)
def rowsum {N : Nat} (a b : Row N) : Row N :=
  ⟨xor a.r (xor b.r (dot a.x b.z)), xorFun a.x b.x, xorFun a.z b.z⟩
def hGate {N : Nat} (q : Fin N) (a : Row N) : Row N :=
  { r := if a.x q && a.z q then !a.r else a.r
    x := fun i => if i = q then a.z q else a.x i
    z := fun i => if i = q then a.x q else a.z i }

theorem rule110_core_and_expectation (l c r : Bool) :
    T l c r = (110 : Nat).testBit (4 * l.toNat + 2 * c.toNat + r.toNat) ∧
    (T l c r).toNat =
      c.toNat + r.toNat - c.toNat * r.toNat - l.toNat * c.toNat * r.toNat ∧
    expectation l.toNat c.toNat r.toNat = (T l c r).toNat := by
  sorry

theorem complex_amplitudes_and_dft3 (v : Amp) (cos sin : Int) (h : cos * cos + sin * sin = 1) :
    ampNormSq (hadamard v) = 2 * ampNormSq v ∧
    ampNormSq (rotate cos sin v) = ampNormSq v ∧
    matMul3 G Gdag 0 0 = ⟨3, 0⟩ ∧ matMul3 G Gdag 0 1 = ⟨0, 0⟩ ∧
    matMul3 G Gdag 0 2 = ⟨0, 0⟩ ∧ matMul3 G Gdag 1 0 = ⟨0, 0⟩ ∧
    matMul3 G Gdag 1 1 = ⟨3, 0⟩ ∧ matMul3 G Gdag 1 2 = ⟨0, 0⟩ ∧
    matMul3 G Gdag 2 0 = ⟨0, 0⟩ ∧ matMul3 G Gdag 2 1 = ⟨0, 0⟩ ∧
    matMul3 G Gdag 2 2 = ⟨3, 0⟩ := by
  sorry

theorem reservoir_feature_maps (P Q Coh : List Nat) (N : Nat) (hP : P.length = N) (hQ : Q.length = N) (hC : Coh.length = N) :
    (feature3 P Q Coh).length = 3 * N := by
  sorry

theorem strand_lattice_measurement (a : Addr) (k : Nat) :
    keyOf (Addr.site k) = 2 * k ∧ keyOf (Addr.edge k) = 2 * k + 1 ∧
    keyAddr (keyOf a) = a ∧ keyOf (keyAddr k) = k := by
  sorry

theorem stabilizer_tableau (N : Nat) (q : Fin N) (a : Row N) :
    (rowsum a a).x = (fun _ => false) ∧ (rowsum a a).z = (fun _ => false) ∧
    (rowsum a a).r = dot a.x a.z ∧
    (hGate q a).x q = a.z q ∧ (hGate q a).z q = a.x q := by
  sorry

theorem fiber_lattice_layout (a : Addr) (q F f n : Nat) :
    addrOfQubit (qubitOfAddr a) = a ∧ qubitOfAddr (addrOfQubit q) = q ∧
    fiberOf F q = q % F ∧ fiberPosition F q = q / F ∧
    (q ∈ fiberQubits F f n ↔ q < n ∧ q % F = f) ∧
    (fiberQubits F f n).Nodup := by
  sorry

theorem integer_perceptron_training (eta : Int) (y : Bool) (w : Int) (heta : 0 < eta) (hy : y = true)
    (hlo : -wLimit ≤ w + eta * signed y) (hhi : w + eta * signed y ≤ wLimit) :
    (-wLimit ≤ updateW eta y w ∧ updateW eta y w ≤ wLimit) ∧
    w < updateW eta y w ∧ clipW (w + eta * signed y) = w + eta * signed y := by
  sorry

theorem byte_lm_scoring_and_update (b c C s w : Nat) (A buf : List Nat) (hC : 0 < C)
    (hb : validByte b) (hc : c < numClasses) :
    (byteToCls b < numClasses ↔ validByte b) ∧
    clsToByte (byteToCls b) = b ∧ byteToCls (clsToByte c) = c ∧
    route C s A < C ∧ (suffixN w buf).length ≤ w := by
  sorry

theorem half_step_lattice_metrics (v : Pair) (a0i a1i a0j a1j confi confj e0i e1i : Nat) :
    prob1024 v ≤ 1024 ∧ coh1024 v ≤ 1024 ∧ conf1024 v ≤ 1024 ∧
    e0i / 2 ≤ (weaveMetric a0i a1i a0j a1j confi confj e0i e1i).1 ∧
    e1i / 2 ≤ (weaveMetric a0i a1i a0j a1j confi confj e0i e1i).2 := by
  sorry

theorem quantum_fiber_neuron (x : Nat) (z bandv : Int) (eb sp mi N : Nat) :
    (-3 ≤ weightFromPRNG x ∧ weightFromPRNG x ≤ 4) ∧
    (-1 ≤ sign z ∧ sign z ≤ 1) ∧
    1 ≤ band eb sp mi N ∧ stateCode z bandv ≤ 2 := by
  sorry

theorem upgraded_reservoir_and_xor (P E unc xor : List Nat) (N F : Nat) (hP : P.length = N)
    (hE : E.length = N) (hu : unc.length = N) (hx : xor.length = N)
    (a b : Nat) (pairs : List (Nat × Nat))
    (hp : ∀ p ∈ pairs, p.1 ≤ 1024 ∧ p.2 ≤ 1024) :
    (upgradedFeatures P E unc xor).length = 4 * N ∧ meanConf pairs ≤ 1024 ∧
    (xorEncode a b N).length = N ∧ featureDim 0 N F = 3 * N ∧
    featureDim 1 N F = 5 * N ∧ featureDim 2 N F = 4 * N + F := by
  sorry

theorem memory_and_dimension_bounds (N S : Nat) (hS : S ≤ N) (hN : 3 ≤ N) :
    storedInts N S < fullStatevector N ∧ stateWords N < fullAmplitudes N := by
  sorry

end QCAChallenge
