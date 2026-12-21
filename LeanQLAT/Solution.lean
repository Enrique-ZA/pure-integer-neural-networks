import proofs.All
import SolutionDefs
/-!
# QLAT Solution
Twelve flagship theorems proved on top of the verification suite.
-/
namespace QLATChallenge

theorem constants_and_file_geometry (N q : Nat) (h : q < N) :
    neuronBytes = 8 ∧ headerBytes = 4096 ∧ mappedBytes N = 4096 + 8 * N ∧
    neuronOffset q = 2 * q ∧ neuronByteOffset q + neuronBytes ≤ neuronBytes * N := by
  exact ⟨QLAT.neuronBytes_eq, rfl, QLAT.mappedBytes_eq N, QLAT.neuronOffset_eq q,
    QLAT.neuron_fits h⟩

theorem lut_primitives (d : Int) (i : Nat) (x : Int) (temp : Nat) :
    (1 ≤ boltzmannExp d ∧ boltzmannExp d ≤ 256) ∧ tanh64Lut i ≤ 127 ∧
    (-127 ≤ intTanh64Fast x ∧ intTanh64Fast x ≤ 127) ∧
    (-128 ≤ intTanh128 x temp ∧ intTanh128 x temp ≤ 128) := by
  exact ⟨QLAT.boltzmannExp_bounds d, QLAT.tanh64Lut_le_127 i,
    QLAT.intTanh64Fast_bounds x, QLAT.intTanh128_bounds x temp⟩

theorem splitmix_and_mixing (x hash : Nat) (v : Int) (sh st : Nat) :
    splitmix64 x < m64 ∧ (-512 ≤ gaussSum hash ∧ gaussSum hash ≤ 508) ∧
    (0 ≤ bipolarRelu v sh ∧ bipolarRelu v sh ≤ absI v) ∧ rule110Step32 st < m32 := by
  exact ⟨QLAT.splitmix64_lt x, QLAT.gaussSum_bounds hash,
    QLAT.bipolarRelu_bounds v sh, QLAT.rule110Step32_lt st⟩

theorem neuron_word_layout (w0 w1 : Nat) :
    (-128 ≤ ampXOf w0 ∧ ampXOf w0 ≤ 127) ∧
    (-128 ≤ ampYOf w0 ∧ ampYOf w0 ≤ 127) ∧
    (-32768 ≤ phaseOf w0 ∧ phaseOf w0 ≤ 32767) ∧
    confOf w1 ≤ 1023 ∧ tunnelOf w1 ≤ 31 ∧ flagsOf w1 ≤ 7 ∧
    (-8 ≤ biasOf w1 ∧ biasOf w1 ≤ 7) ∧
    (-4 ≤ fw0Of w1 ∧ fw0Of w1 ≤ 3) ∧
    (-4 ≤ fw1Of w1 ∧ fw1Of w1 ≤ 3) ∧ wormOf w1 ≤ 15 ∧
    metaTopOf w1 &&& 0x3FFFF = 0 := by
  exact ⟨QLAT.ampXOf_bounds w0, QLAT.ampYOf_bounds w0, QLAT.phaseOf_bounds w0,
    QLAT.confOf_le w1, QLAT.tunnelOf_le w1, QLAT.flagsOf_le w1,
    QLAT.biasOf_bounds w1, QLAT.fw0Of_bounds w1, QLAT.fw1Of_bounds w1,
    QLAT.wormOf_le w1, QLAT.metaTopOf_and_low w1⟩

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
  exact ⟨QLAT.initAmpX_bounds s2, QLAT.initAmpY_bounds s2, QLAT.initFw0_bounds s1,
    QLAT.initFw1_bounds s1, QLAT.initBias_bounds s1, QLAT.initWorm_le s1,
    QLAT.initW0_ampX s2, QLAT.initW1_conf s1, QLAT.initW1_flags s1,
    QLAT.initW1_bias s1, QLAT.initW1_worm s1, QLAT.clampPhase_bounds p,
    QLAT.clampBias_bounds b, QLAT.resetW1_conf w1, QLAT.resetW1_tunnel w1,
    QLAT.resetW1_flags w1⟩

theorem direct_neuron_step (fx fy : Int) (temp : Nat) (old cand : Int) (damp : Bool)
    (ho : -128 ≤ old ∧ old ≤ 127) (hc : -128 ≤ cand ∧ cand ≤ 128)
    (acc : Nat) (ha : acc ≤ 31) (reward : Int) :
    (-128 ≤ candX fx temp ∧ candX fx temp ≤ 128) ∧
    (-128 ≤ candY fy temp ∧ candY fy temp ≤ 128) ∧
    (-128 ≤ collapse old cand damp ∧ collapse old cand damp ≤ 128) ∧
    halfStepOf (magOf fx fy) ≤ 1 ∧ confOfMag (magOf fx fy) ≤ 1023 ∧
    tunnelAfter acc reward ≤ 31 := by
  exact ⟨QLAT.candX_bounds fx temp, QLAT.candY_bounds fy temp,
    QLAT.collapse_bounds ho hc damp, QLAT.halfStepOf_le _,
    QLAT.confOfMag_le _, QLAT.tunnelAfter_le acc ha reward⟩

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
  exact ⟨QLAT.fieldX_bounds sensorX fiberAmpX bias phase fw0 hs hf hb hp hw,
    QLAT.strideOf_bounds w1, QLAT.tunnelAfterInPlace_le acc ha reward hstep,
    QLAT.flagsAfter_lt 1 1 (by decide) (by decide)⟩

theorem parallel_slice_telemetry (confSum upd : Nat) (h : confSum ≤ upd * 1024)
    (start rangeEnd idx : Nat) (hs : start ≤ rangeEnd)
    (hi : idx < spanOf start rangeEnd) :
    avgConf confSum upd ≤ 1024 ∧ meanEnergy (avgConf confSum upd) ≤ 1024 ∧
    spanOf start rangeEnd = rangeEnd - start ∧
    localToGlobal start idx < rangeEnd := by
  exact ⟨QLAT.avgConf_le h, QLAT.meanEnergy_le (QLAT.avgConf_le h), rfl,
    QLAT.localToGlobal_lt hs hi⟩

theorem population_readout (G O s w0 : Nat) (hO : 0 < O) (raw : Int) (n : Nat)
    (h : -(127 * (n : Int)) ≤ raw ∧ raw ≤ 127 * (n : Int)) :
    slots G = 2 * G ∧ (slotChannel s = 0 ∨ slotChannel s = 1) ∧
    slotOutput O s < O ∧ slotsPerOutput (slots G) O (slotOutput O s) ≤ slots G + 1 ∧
    (-1 ≤ normOut raw n ∧ normOut raw n ≤ 1) ∧
    (-128 ≤ slotAmp w0 s ∧ slotAmp w0 s ≤ 127) := by
  exact ⟨rfl, QLAT.slotChannel_cases s, QLAT.slotOutput_lt O s hO,
    QLAT.slotsPerOutput_le_succ _ _ _, QLAT.normOut_bounds raw n h,
    QLAT.slotAmp_bounds w0 s⟩

theorem accessors_and_telemetry (w0 N : Nat) :
    getAmp w0 0 = ampXOf w0 ∧ getAmp w0 1 = ampYOf w0 ∧
    getMappedBytes N = 4096 + 8 * N ∧ mappedBytes N = headerBytes + neuronBytes * N := by
  exact ⟨QLAT.getAmp_zero w0, QLAT.getAmp_one w0, QLAT.getMappedBytes_eq N, rfl⟩

theorem tunneling_and_phase (acc : Nat) (ha : acc ≤ 31) (reward : Int) (phase amp fx : Int)
    (hp : -16000 ≤ phase ∧ phase ≤ 16000) (hstep : Nat) :
    tunnelAfter acc reward ≤ 31 ∧ tunnelAfterInPlace acc reward hstep ≤ 31 ∧
    (tunneledAfter acc reward = true ↔ reward < 0 ∧ 16 ≤ acc + 4) ∧
    (-127 ≤ tunnelAmpX amp fx ∧ tunnelAmpX amp fx ≤ 127) ∧
    (-127 ≤ tunnelAmpY amp (dirSign 0) ∧ tunnelAmpY amp (dirSign 0) ≤ 127) ∧
    (-16000 ≤ phaseAfter phase reward amp ∧ phaseAfter phase reward amp ≤ 16000) ∧
    (-16000 ≤ phaseAfterInPlace phase reward ∧ phaseAfterInPlace phase reward ≤ 16000) := by
  exact ⟨QLAT.tunnelAfter_le acc ha reward, QLAT.tunnelAfterInPlace_le acc ha reward hstep,
    QLAT.tunneledAfter_iff acc reward, QLAT.tunnelAmpX_bounds amp fx,
    QLAT.tunnelAmpY_bounds amp (QLAT.dirSign 0),
    QLAT.phaseAfter_bounds phase reward amp hp,
    QLAT.phaseAfterInPlace_bounds phase reward hp⟩

theorem persistence_and_header (N : Nat) :
    (hdrMagic, hdrVersion, hdrNeuronCount, hdrSeed, hdrUpdates, hdrTunnels,
      hdrCramTemp, hdrCramBetaDiv, hdrHalfStepCount, hdrAvgConfidence, hdrMeanEnergy)
      = (0, 8, 12, 16, 24, 32, 40, 44, 48, 52, 56) ∧
    hdrMeanEnergy < headerBytes ∧ mappedBytes N = 4096 + 8 * N ∧
    setCramTemp 0 = 1 ∧ setCramBetaDiv 0 = 1 ∧
    headerValid magicConst versionConst N N ∧ initTelemetry = (0, 0, 0, 512, 0) := by
  exact ⟨rfl, by decide, QLAT.mappedBytes_eq N, rfl, rfl,
    QLAT.headerValid_self N, rfl⟩

end QLATChallenge
