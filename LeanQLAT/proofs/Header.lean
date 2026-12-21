import proofs.Step
/-!
# QLAT constants, file geometry and header

Global constants, mapped-file geometry, header field offsets, header
validity, CRAM parameter setters and telemetry defaults, formalizing
Section 1 of `Latex/QLAT.md`.
-/

namespace QLAT

/-! ## Global constants -/

/-- Binary header magic `"QLAT2\0\0\0"`. -/
def magicConst : Nat := 0x0000003254414C51

/-- Header format version. -/
def versionConst : Nat := 2

/-- Header size in bytes. -/
def headerBytes : Nat := 4096

/-- 32-bit ints per neuron. -/
def neuronInts : Nat := 2

/-- Bytes per neuron. -/
def neuronBytes : Nat := neuronInts * 4

/-- Half-step flag. -/
def flagHalfStep : Nat := 0x01

/-- Tunneling flag. -/
def flagTunneled : Nat := 0x02

/-- Initialized flag. -/
def flagInitialized : Nat := 0x04

/-- Phase basin clamp. -/
def phaseClamp : Nat := 16000

theorem neuronBytes_eq : neuronBytes = 8 := by decide

theorem headerBytes_pos : 0 < headerBytes := by decide

theorem phaseClamp_eq : phaseClamp = 16000 := rfl

theorem flags_disjoint :
    flagHalfStep &&& flagTunneled = 0 ∧ flagHalfStep &&& flagInitialized = 0 ∧
      flagTunneled &&& flagInitialized = 0 := by decide

theorem flags_lt_eight : flagHalfStep ≤ 7 ∧ flagTunneled ≤ 7 ∧ flagInitialized ≤ 7 := by
  decide

/-! ## File geometry -/

/-- Total mapped bytes for `N` neurons: header plus 8 bytes each. -/
def mappedBytes (N : Nat) : Nat := headerBytes + neuronBytes * N

theorem mappedBytes_eq (N : Nat) : mappedBytes N = 4096 + 8 * N := by
  unfold mappedBytes headerBytes neuronBytes neuronInts
  omega

/-- Word offset of neuron `q`. -/
def neuronOffset (q : Nat) : Nat := q * neuronInts

theorem neuronOffset_eq (q : Nat) : neuronOffset q = 2 * q := by
  unfold neuronOffset neuronInts
  omega

/-- Byte offset of neuron `q` inside the neuron region. -/
def neuronByteOffset (q : Nat) : Nat := neuronOffset q * 4

theorem neuronByteOffset_eq (q : Nat) : neuronByteOffset q = 8 * q := by
  rw [neuronByteOffset, neuronOffset_eq]
  omega

theorem neuron_fits {q N : Nat} (h : q < N) :
    neuronByteOffset q + neuronBytes ≤ neuronBytes * N := by
  rw [neuronByteOffset_eq, neuronBytes_eq]
  omega

/-! ## Header offsets -/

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

theorem header_offsets :
    hdrMagic = 0 ∧ hdrVersion = 8 ∧ hdrNeuronCount = 12 ∧ hdrSeed = 16 ∧
      hdrUpdates = 24 ∧ hdrTunnels = 32 ∧ hdrCramTemp = 40 ∧
      hdrCramBetaDiv = 44 ∧ hdrHalfStepCount = 48 ∧ hdrAvgConfidence = 52 ∧
      hdrMeanEnergy = 56 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem header_offsets_lt_headerBytes :
    hdrMagic < headerBytes ∧ hdrVersion < headerBytes ∧
      hdrNeuronCount < headerBytes ∧ hdrSeed < headerBytes ∧
      hdrUpdates < headerBytes ∧ hdrTunnels < headerBytes ∧
      hdrCramTemp < headerBytes ∧ hdrCramBetaDiv < headerBytes ∧
      hdrHalfStepCount < headerBytes ∧ hdrAvgConfidence < headerBytes ∧
      hdrMeanEnergy < headerBytes := by decide

/-- A pre-existing file is reused only when magic, version and count match. -/
def headerValid (magic ver count N : Nat) : Prop :=
  magic = magicConst ∧ ver = versionConst ∧ count = N

theorem headerValid_iff (magic ver count N : Nat) :
    headerValid magic ver count N ↔
      magic = magicConst ∧ ver = versionConst ∧ count = N := Iff.rfl

theorem headerValid_self (N : Nat) : headerValid magicConst versionConst N N :=
  ⟨rfl, rfl, rfl⟩

/-! ## CRAM parameters -/

/-- Runtime setter clamps the temperature below at one. -/
def setCramTemp (t : Nat) : Nat := max 1 t

/-- Runtime setter clamps the beta divisor below at one. -/
def setCramBetaDiv (b : Nat) : Nat := max 1 b

theorem setCramTemp_pos (t : Nat) : 0 < setCramTemp t := by
  unfold setCramTemp
  omega

theorem setCramBetaDiv_pos (b : Nat) : 0 < setCramBetaDiv b := by
  unfold setCramBetaDiv
  omega

theorem setCramTemp_of_pos {t : Nat} (h : 0 < t) : setCramTemp t = t := by
  unfold setCramTemp
  exact Nat.max_eq_right (by omega)

theorem setCramBetaDiv_of_pos {b : Nat} (h : 0 < b) : setCramBetaDiv b = b := by
  unfold setCramBetaDiv
  exact Nat.max_eq_right (by omega)

/-- A stored header value is adopted only when positive. -/
def readStored (stored current : Nat) : Nat := if 0 < stored then stored else current

theorem readStored_pos {stored current : Nat} (h : 0 < current) : 0 < readStored stored current := by
  unfold readStored
  split <;> omega

theorem readStored_eq_of_pos {stored current : Nat} (h : 0 < stored) :
    readStored stored current = stored := by
  unfold readStored
  exact ite_eq_left h

/-! ## Telemetry defaults -/

/-- Telemetry after initialization: updates, tunnels, half steps, avg confidence, mean energy. -/
def initTelemetry : Nat × Nat × Nat × Nat × Nat := (0, 0, 0, 512, 0)

theorem initTelemetry_values :
    initTelemetry = (0, 0, 0, 512, 0) := rfl

end QLAT
