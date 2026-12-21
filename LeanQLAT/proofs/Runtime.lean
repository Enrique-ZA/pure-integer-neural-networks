import proofs.InPlace
/-!
# QLAT parallel slices, telemetry and population readout

Worker accumulator fold, slice index mapping, average confidence and mean
energy, and the population-code readout, formalizing Sections 7 and 8 of
`Latex/QLAT.md`.
-/

namespace QLAT

/-! ## Worker fold -/

/-- Four telemetry counters accumulated by one worker. -/
structure WorkerStat where
  upd : Nat
  tun : Nat
  hs : Nat
  conf : Nat

/-- Sum of the active workers' accumulators. -/
def sumStats : List WorkerStat → WorkerStat
  | [] => ⟨0, 0, 0, 0⟩
  | s :: rest =>
    let r := sumStats rest
    ⟨s.upd + r.upd, s.tun + r.tun, s.hs + r.hs, s.conf + r.conf⟩

theorem sumStats_upd : ∀ l : List WorkerStat, (sumStats l).upd = (l.map WorkerStat.upd).sum
  | [] => rfl
  | s :: rest => by simp [sumStats, sumStats_upd rest]

theorem sumStats_conf_le (l : List WorkerStat)
    (h : ∀ s ∈ l, s.conf ≤ s.upd * 1024) :
    (sumStats l).conf ≤ (sumStats l).upd * 1024 := by
  induction l with
  | nil => simp [sumStats]
  | cons s rest ih =>
    have hs := h s (by simp)
    have hr : ∀ t ∈ rest, t.conf ≤ t.upd * 1024 :=
      fun t ht => h t (List.mem_cons_of_mem _ ht)
    have hrest := ih hr
    simp only [sumStats]
    omega

theorem avgConf_sumStats_le (l : List WorkerStat)
    (h : ∀ s ∈ l, s.conf ≤ s.upd * 1024) :
    avgConf (sumStats l).conf (sumStats l).upd ≤ 1024 :=
  avgConf_le (sumStats_conf_le l h)

theorem meanEnergy_sumStats_le (l : List WorkerStat)
    (h : ∀ s ∈ l, s.conf ≤ s.upd * 1024) :
    meanEnergy (avgConf (sumStats l).conf (sumStats l).upd) ≤ 1024 :=
  meanEnergy_le (avgConf_sumStats_le l h)

/-! ## Slice bounds -/

/-- Number of neurons in a slice. -/
def spanOf (rangeStart rangeEnd : Nat) : Nat := rangeEnd - rangeStart

theorem spanOf_eq_zero_iff (rangeStart rangeEnd : Nat) (h : rangeStart ≤ rangeEnd) :
    spanOf rangeStart rangeEnd = 0 ↔ rangeStart = rangeEnd := by
  unfold spanOf
  omega

/-- Map a local worker index onto the requested range. -/
def localToGlobal (rangeStart idx : Nat) : Nat := rangeStart + idx

theorem localToGlobal_lt {rangeStart rangeEnd idx : Nat} (h : rangeStart ≤ rangeEnd)
    (hl : idx < spanOf rangeStart rangeEnd) :
    localToGlobal rangeStart idx < rangeEnd := by
  unfold localToGlobal spanOf at *
  omega

theorem localToGlobal_ge (rangeStart idx : Nat) : rangeStart ≤ localToGlobal rangeStart idx := by
  unfold localToGlobal
  omega

/-! ## Population readout -/

/-- Number of amplitude slots exposed by `G` neurons. -/
def slots (G : Nat) : Nat := 2 * G

/-- Neuron index of slot `s`. -/
def slotNeuron (s : Nat) : Nat := s / 2

/-- Channel of slot `s`: `0` for X, `1` for Y. -/
def slotChannel (s : Nat) : Nat := s % 2

theorem slotChannel_cases (s : Nat) : slotChannel s = 0 ∨ slotChannel s = 1 := by
  unfold slotChannel
  omega

/-- Output index a slot lands in. -/
def slotOutput (O s : Nat) : Nat := s % O

theorem slotOutput_lt (O s : Nat) (hO : 0 < O) : slotOutput O s < O :=
  Nat.mod_lt _ hO

/-- Number of slots landing in output `o`. -/
def slotsPerOutput (slots O o : Nat) : Nat :=
  slots / O + if o < slots % O then 1 else 0

theorem slotsPerOutput_le_succ (slots O o : Nat) : slotsPerOutput slots O o ≤ slots + 1 := by
  unfold slotsPerOutput
  have h := Nat.div_le_self slots O
  split <;> omega

/-- Normalized readout `raw / (127 n)`, zero when no slot contributes. -/
def normOut (raw : Int) (n : Nat) : Int := if n = 0 then 0 else raw / (127 * (n : Int))

theorem normOut_bounds (raw : Int) (n : Nat)
    (h : -(127 * (n : Int)) ≤ raw ∧ raw ≤ 127 * (n : Int)) :
    -1 ≤ normOut raw n ∧ normOut raw n ≤ 1 := by
  unfold normOut
  by_cases hn : n = 0
  · simp [hn]
  · rw [ite_eq_right hn]
    have hpos : (0 : Int) < 127 * (n : Int) := by
      have hn' : (0 : Int) < (n : Int) := Int.natCast_pos.mpr (Nat.pos_of_ne_zero hn)
      omega
    constructor
    · have hle : (-1 : Int) * (127 * (n : Int)) ≤ raw := by
        rw [Int.neg_one_mul]
        exact h.1
      exact (Int.le_ediv_iff_mul_le hpos).mpr hle
    · have h2 : raw < 1 * (127 * (n : Int)) + 127 * (n : Int) := by omega
      exact (Int.ediv_le_iff_le_mul hpos).mpr h2

/-- Amplitude of one slot from packed word 0. -/
def slotAmp (w0 : Nat) (s : Nat) : Int :=
  if slotChannel s = 0 then ampXOf w0 else ampYOf w0

theorem slotAmp_bounds (w0 s : Nat) : -128 ≤ slotAmp w0 s ∧ slotAmp w0 s ≤ 127 := by
  unfold slotAmp
  split
  · exact ampXOf_bounds w0
  · exact ampYOf_bounds w0

/-! ## Accessors and telemetry -/

/-- `getAmp(q, channel)`: X for channel `0`, Y otherwise. -/
def getAmp (w0 : Nat) (channel : Nat) : Int :=
  if channel = 0 then ampXOf w0 else ampYOf w0

theorem getAmp_zero (w0 : Nat) : getAmp w0 0 = ampXOf w0 := by
  simp [getAmp]

theorem getAmp_one (w0 : Nat) : getAmp w0 1 = ampYOf w0 := by
  simp [getAmp]

/-- Mapped byte count accessor. -/
def getMappedBytes (N : Nat) : Nat := mappedBytes N

theorem getMappedBytes_eq (N : Nat) : getMappedBytes N = 4096 + 8 * N :=
  mappedBytes_eq N

end QLAT
