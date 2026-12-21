import proofs.All
import SolutionDefs
/-!
# FiberBrain Solution
Twelve flagship theorems proved on top of the verification suite.
-/
namespace FiberChallenge

theorem constants_and_layout (size inputCount outputCount fibers j : Nat)
    (h : validShape size inputCount outputCount fibers) :
    minWeight = -127 ∧ maxWeight = 127 ∧ defaultMixSteps = 3 ∧
    setMixSteps 0 = 1 ∧ setMixSteps 5 = 5 ∧
    firstOutput size outputCount + outputCount = size ∧
    inputCount + hiddenCount size inputCount outputCount + outputCount = size ∧
    neuronOffset j 0 = 2 * j := by
  have hsize := h.2.2.2
  refine ⟨rfl, rfl, rfl, by decide, by decide,
    Fiber.firstOutput_add size outputCount (by omega),
    Fiber.hiddenCount_add (by omega), ?_⟩
  unfold neuronOffset
  omega

theorem genome_shape_and_rng (seed base size fibers : Nat) :
    genomePhaseLen size = size ∧ genomeWeightLen size fibers = size * fibers ∧
    rngInit seed base < m64 ∧ mutateSeed (rngInit seed base) 7 < m64 := by
  exact ⟨rfl, rfl, Fiber.rngInit_lt _ _, Fiber.mutateSeed_lt _ _⟩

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
  exact ⟨Fiber.mutateThreshold_le rateQ32, Fiber.mutHit_iff st _,
    Fiber.gaussDelta2400_bounds h, Fiber.gaussDelta22_bounds h, Fiber.smallDelta_cases st,
    Fiber.phaseMutate_bounds 0 h, Fiber.biasMutate_bounds 0 st, Fiber.fw0Mutate_bounds 0 st,
    Fiber.fw1Mutate_bounds 0 st, Fiber.weightMutate_bounds 0 h⟩

theorem wiring_and_hashes (seed base j k size fibers f : Nat) (hj : j < size) (hf : f < fibers) :
    sourceHash seed j k < m64 ∧ weightHash seed base j k < m64 ∧
    (weightSpan : Int) = maxWeight - minWeight + 1 ∧
    (-127 ≤ decodeWeight (weightHash seed base j k) ∧
      decodeWeight (weightHash seed base j k) ≤ 127) ∧
    signed8 (weightByte (weightHash seed base j k)) =
      decodeWeight (weightHash seed base j k) ∧
    fiberIndex j fibers f < size * fibers := by
  exact ⟨Fiber.sourceHash_lt seed j k, Fiber.weightHash_lt seed base j k,
    Fiber.weightSpan_eq, Fiber.decodeWeight_bounds _, Fiber.weightByte_roundtrip _,
    Fiber.fiberIndex_lt hj hf⟩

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
  have hc := Fiber.smallCap_bounds maxAbs
  exact ⟨Fiber.randomPhase_bounds st, Fiber.randomBias_bounds st, Fiber.randomFw0_bounds st,
    Fiber.randomFw1_bounds st, Fiber.randomWeight_bounds st, hc,
    Fiber.smallSpan_le _ hc.2, Fiber.smallBias_bounds st, Fiber.smallWeight_bounds st _,
    Fiber.inputClamp_bounds v, Fiber.copiedInputs_le 5 3, Fiber.copiedInputs_le_len 5 3⟩

theorem weight_accumulator (w acc : Int) (hw : -127 ≤ w ∧ w ≤ 127) :
    wMinAcc = minWeight * 256 ∧ wMaxAcc = maxWeight * 256 ∧
    (wMinAcc ≤ accOfWeight w ∧ accOfWeight w ≤ wMaxAcc) ∧
    (wMinAcc ≤ accClamp acc ∧ accClamp acc ≤ wMaxAcc) ∧
    accClamp (accClamp acc) = accClamp acc ∧
    (-127 ≤ weightOfAcc (accClamp acc) ∧ weightOfAcc (accClamp acc) ≤ 127) ∧
    hidErrLen 7 = 7 ∧ outErrLen 5 = 5 ∧ headProbLen 3 5 = 5 := by
  have h := Fiber.accClamp_bounds acc
  exact ⟨Fiber.wMinAcc_eq, Fiber.wMaxAcc_eq, Fiber.accOfWeight_bounds hw, h,
    Fiber.accClamp_idem acc, Fiber.weightOfAcc_bounds h, rfl, rfl, rfl⟩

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
  have hbias := Fiber.hiddenBiasOf_bounds hb hf0
  have hp := Fiber.pairYOf_bounds h0 h1 hfw1
  exact ⟨Fiber.tau_bounds dot 64, hbias, Fiber.fieldXOf_bounds hd1 hd2 hbias.1 hbias.2,
    hp, Fiber.fieldYOf_bounds hp.1 hp.2 hb,
    Fiber.relaxField_bounds ha1 ha2 hd1 hd2 hbias.1 hbias.2⟩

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
  exact ⟨Fiber.basinIndex_lt h inputCount outputCount hO,
    Fiber.basinContrib_bounds hp ha, Fiber.outScaleOf_ge 10 3 2,
    Fiber.outBiasOf_bounds hp hbias,
    Fiber.totalFieldOf_bounds hd1 hd2 ha1 ha2 hb1 hb2,
    Fiber.outNormQ10_bounds hs⟩

theorem plasticity_and_argmax (v : Nat → Int) (n : Nat) (hn : 0 < n)
    (reward srcAmp w delta phase ampX : Int) (R : Nat)
    (hr : -((R : Int)) ≤ reward ∧ reward ≤ (R : Int))
    (ha : -128 ≤ srcAmp ∧ srcAmp ≤ 127) :
    argmax v n < n ∧
    (-((R : Int) * 4 + 1) ≤ hebbDelta reward srcAmp ∧
      hebbDelta reward srcAmp ≤ (R : Int) * 4 + 1) ∧
    (-127 ≤ hebbWeight w delta ∧ hebbWeight w delta ≤ 127) ∧
    (-16000 ≤ hebbPhase phase reward ampX ∧ hebbPhase phase reward ampX ≤ 16000) := by
  have harg : argmax v n < n := by
    unfold argmax
    induction n with
    | zero => omega
    | succ n ih =>
      cases n with
      | zero => simp [argmaxAux]
      | succ k =>
        have hb : argmaxAux v (k + 1) < k + 1 := ih (by omega)
        have hstep : argmaxAux v (k + 2) =
            if v (k + 1) > v (argmaxAux v (k + 1)) then k + 1
            else argmaxAux v (k + 1) := rfl
        rw [hstep]
        split <;> omega
  exact ⟨harg, Fiber.hebbDelta_bounds hr ha,
    Fiber.hebbWeight_bounds w delta, Fiber.hebbPhase_bounds phase reward ampX⟩

theorem head_sampling (outAcc : Nat → Int) (start i len : Nat) (invTemp maxZ : Int)
    (p : Nat → Nat) (hp : ∀ i, 1 ≤ p i ∧ p i ≤ 256)
    (hpi : p i ≤ sumWeights p len) (hsum : 0 < sumWeights p len) (h : Nat) :
    (1 ≤ headWeight outAcc start invTemp maxZ i ∧
      headWeight outAcc start invTemp maxZ i ≤ 256) ∧
    (len ≤ sumWeights p len ∧ sumWeights p len ≤ len * 256) ∧
    probQ8 (p i) (sumWeights p len) ≤ 256 ∧
    sampleDraw h (sumWeights p len) < sumWeights p len := by
  have hbridge : ∀ L, sumWeights p L = Fiber.sumWeights p L := by
    intro L
    induction L with
    | zero => rfl
    | succ n ih =>
      simp only [sumWeights, Fiber.sumWeights]
      rw [ih]
  have hsumB : len ≤ sumWeights p len ∧ sumWeights p len ≤ len * 256 := by
    have h := Fiber.sumWeights_bounds p hp len
    rw [← hbridge len] at h
    exact h
  exact ⟨Fiber.headWeight_bounds outAcc start invTemp maxZ i, hsumB,
    Fiber.probQ8_le (p i) (sumWeights p len) hpi hsum,
    Fiber.sampleDraw_lt h (sumWeights p len) hsum⟩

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
  exact ⟨Fiber.rawErr_bounds target i probQ8 hprob, Fiber.headErr_bounds err 16,
    Fiber.extErr_bounds err, Fiber.stEntry_bounds 1 2 3 4,
    Fiber.bpDelta_bounds he ha hl, Fiber.phaseFromErr_bounds 0 err lrQ4,
    Fiber.hidErrTerm_bounds he hW, Fiber.derivQ7_bounds amp hamp,
    Fiber.gHOf_bounds 5 6, Fiber.inputCredit_bounds 7⟩

theorem eval_and_accessors (total x phase amp : Int) (hp : -16000 ≤ phase ∧ phase ≤ 16000)
    (ha : -128 ≤ amp ∧ amp ≤ 127)
    (source : Nat → Nat) (hsource : ∀ i, source i < 100)
    (j fibers k base size N : Nat) (hN : base + size ≤ N) :
    (-127 ≤ evalInputAmp x ∧ evalInputAmp x ≤ 127) ∧
    (-250 ≤ evalOutAcc phase amp ∧ evalOutAcc phase amp ≤ 250) ∧
    (-127 ≤ outQ7 total ∧ outQ7 total ≤ 127) ∧
    sourceOf source j fibers k < 100 ∧
    sliceInts size = 2 * size ∧ 2 * base + sliceInts size ≤ 2 * N := by
  exact ⟨Fiber.evalInputAmp_bounds x, Fiber.evalOutAcc_bounds hp ha,
    Fiber.outQ7_bounds total, Fiber.sourceOf_lt hsource,
    Fiber.sliceInts_eq size, Fiber.reset_range hN⟩

end FiberChallenge
