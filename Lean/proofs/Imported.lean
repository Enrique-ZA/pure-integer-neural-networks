import proofs.Rule110
/-!
# Imported CA110 word and stem operators

Formalizes `SPREAD_64`, `word_ca`, `stem_ca`, and `INTENT_CAS` from the
imported `ca110_cross_pollinate.py` module used by the perceptron source.
-/


namespace CA110

/-- Spread one byte bit into 64-cell phase positions (`SPREAD_64`). -/
def spreadLoop (phase b : Nat) : Nat → Word → Word
  | 0, acc => acc
  | k + 1, acc =>
      let acc' := if byteBit b k then
        acc ||| (BitVec.ofNat 64 1 <<< ((phase + 8 * k) % 64))
      else acc
      spreadLoop phase b k acc'

def spreadRow (phase b : Nat) : Word :=
  spreadLoop phase b 8 (BitVec.ofNat 64 0)

/-- One byte fold of `word_ca`. -/
def wordCaStep (idx : Nat) (s : Word) (b : Nat) : Word :=
  let m1 := spreadRow (idx % 8) b
  let m2 := rotl64 (spreadRow ((idx + 3) % 8) b) 19
  let m3 := rotl64 (spreadRow ((idx + 5) % 8) b) 37
  caRepeat 2 (rotl64 s 13 ^^^ m1 ^^^ m2 ^^^ m3) ^^^ rotl64 m1 7

def wordCaAux : Nat → List Nat → Word → Word
  | _, [], s => s
  | idx, b :: bs, s => wordCaAux (idx + 1) bs (wordCaStep idx s b)

/-- Collision-free 64-cell Rule 110 state for a lowercased word run. -/
def wordCa (word : List Nat) : Word :=
  let st := wordCaAux 0 (word.take 16) (caRepeat 7 background64)
  caRepeat 4 st ^^^ rotl64 st 29

/-- Four stem-neuron receptive-field configurations. -/
def stemConfig : Nat → Nat × Nat × Nat
  | 0 => (5, 7, 19)
  | 1 => (9, 13, 29)
  | 2 => (14, 17, 37)
  | 3 => (21, 23, 43)
  | _ => (5, 7, 19)

def stemCaStep (idx : Nat) (s : Word) (b : Nat) : Word :=
  caRepeat 3 (s ^^^ spreadRow (idx % 8) b)

def stemCaAux : Nat → List Nat → Word → Word
  | _, [], s => s
  | idx, b :: bs, s => stemCaAux (idx + 1) bs (stemCaStep idx s b)

/-- Sparse Rule 110 firing pattern for a word stem and config. -/
def stemCa (stem : List Nat) (configId : Nat) : Word :=
  match stemConfig configId with
  | (seedSteps, rot1, rot2) =>
    let st := stemCaAux 0 stem (caRepeat seedSteps background64)
    let s1 := caRepeat 4 st
    let s2 := caRepeat 2 s1
    let s3 := caRepeat 3 s2
    s1 &&& rotl64 s2 rot1 &&& rotl64 s3 rot2

/-- Intent-conditioned CA table `INTENT_CAS[intent_id & 7]`. -/
def intentCasFor (id : Nat) : Word :=
  match id % 8 with
  | 0 => 0x804f3cfa87023c12#64
  | 1 => 0xe55af5965ade82d0#64
  | 2 => 0xb0d82f05f49ab577#64
  | 3 => 0xa17660ccb2ef8b55#64
  | 4 => 0xa0e3912f999e418c#64
  | 5 => 0xbd600070cc7dba4e#64
  | 6 => 0x8a8ffb40ec8f2fc0#64
  | _ => 0xb64006692b8588e4#64

theorem intentCasFor_period (id : Nat) :
    intentCasFor (id + 8) = intentCasFor id := by
  unfold intentCasFor
  simp [Nat.add_mod_right]

end CA110
