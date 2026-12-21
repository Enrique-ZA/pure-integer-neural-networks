import proofs.All
import SolutionDefs
/-!
# QCA Solution
Twelve flagship theorems proved on top of the verification suite.
-/
namespace QCAChallenge

theorem xor_absorb (p q : Bool) : xor p (xor p q) = q := by
  cases p <;> cases q <;> rfl

theorem rule110_core_and_expectation (l c r : Bool) :
    T l c r = (110 : Nat).testBit (4 * l.toNat + 2 * c.toNat + r.toNat) ∧
    (T l c r).toNat =
      c.toNat + r.toNat - c.toNat * r.toNat - l.toNat * c.toNat * r.toNat ∧
    expectation l.toNat c.toNat r.toNat = (T l c r).toNat := by
  refine ⟨?_, ?_, ?_⟩
  · cases l <;> cases c <;> cases r <;> rfl
  · cases l <;> cases c <;> cases r <;> rfl
  · cases l <;> cases c <;> cases r <;> decide

theorem complex_amplitudes_and_dft3 (v : Amp) (cos sin : Int) (h : cos * cos + sin * sin = 1) :
    ampNormSq (hadamard v) = 2 * ampNormSq v ∧
    ampNormSq (rotate cos sin v) = ampNormSq v ∧
    matMul3 G Gdag 0 0 = ⟨3, 0⟩ ∧ matMul3 G Gdag 0 1 = ⟨0, 0⟩ ∧
    matMul3 G Gdag 0 2 = ⟨0, 0⟩ ∧ matMul3 G Gdag 1 0 = ⟨0, 0⟩ ∧
    matMul3 G Gdag 1 1 = ⟨3, 0⟩ ∧ matMul3 G Gdag 1 2 = ⟨0, 0⟩ ∧
    matMul3 G Gdag 2 0 = ⟨0, 0⟩ ∧ matMul3 G Gdag 2 1 = ⟨0, 0⟩ ∧
    matMul3 G Gdag 2 2 = ⟨3, 0⟩ := by
  refine ⟨?_, ?_, ?_⟩
  · unfold ampNormSq hadamard
    grind
  · unfold ampNormSq rotate
    grind
  · decide

theorem reservoir_feature_maps (P Q Coh : List Nat) (N : Nat) (hP : P.length = N) (hQ : Q.length = N) (hC : Coh.length = N) :
    (feature3 P Q Coh).length = 3 * N := by
  exact QCA.feature3_length_three P Q Coh N hP hQ hC

theorem strand_lattice_measurement (a : Addr) (k : Nat) :
    keyOf (Addr.site k) = 2 * k ∧ keyOf (Addr.edge k) = 2 * k + 1 ∧
    keyAddr (keyOf a) = a ∧ keyOf (keyAddr k) = k := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rfl
  · rfl
  · cases a with
    | site i =>
      have hd : (2 * i) / 2 = i := Nat.mul_div_right i (by decide : 0 < 2)
      simp [keyAddr, keyOf, hd]
    | edge i =>
      have hm : (2 * i + 1) % 2 = 1 := by omega
      have hd : (2 * i + 1) / 2 = i := by omega
      simp [keyAddr, keyOf, hm, hd]
  · unfold keyAddr
    have hdiv : 2 * (k / 2) + k % 2 = k := Nat.div_add_mod k 2
    rcases Nat.mod_two_eq_zero_or_one k with h | h
    · rw [ite_eq_right (by omega : ¬ k % 2 = 1)]
      simp only [keyOf]
      omega
    · rw [ite_eq_left h]
      simp only [keyOf]
      omega

theorem stabilizer_tableau (N : Nat) (q : Fin N) (a : Row N) :
    (rowsum a a).x = (fun _ => false) ∧ (rowsum a a).z = (fun _ => false) ∧
    (rowsum a a).r = dot a.x a.z ∧
    (hGate q a).x q = a.z q ∧ (hGate q a).z q = a.x q := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · funext i
    simp [rowsum, xorFun]
  · funext i
    simp [rowsum, xorFun]
  · exact xor_absorb a.r (dot a.x a.z)
  · simp [hGate]
  · simp [hGate]

theorem fiber_lattice_layout (a : Addr) (q F f n : Nat) :
    addrOfQubit (qubitOfAddr a) = a ∧ qubitOfAddr (addrOfQubit q) = q ∧
    fiberOf F q = q % F ∧ fiberPosition F q = q / F ∧
    (q ∈ fiberQubits F f n ↔ q < n ∧ q % F = f) ∧
    (fiberQubits F f n).Nodup := by
  refine ⟨?_, ?_, rfl, rfl, ?_, ?_⟩
  · cases a with
    | site i =>
      have hd : (2 * i) / 2 = i := Nat.mul_div_right i (by decide : 0 < 2)
      simp [addrOfQubit, qubitOfAddr, keyOf, hd]
    | edge i =>
      have hm : (2 * i + 1) % 2 = 1 := by omega
      have hd : (2 * i + 1) / 2 = i := by omega
      simp [addrOfQubit, qubitOfAddr, keyOf, hm, hd]
  · unfold addrOfQubit qubitOfAddr
    have hdiv : 2 * (q / 2) + q % 2 = q := Nat.div_add_mod q 2
    rcases Nat.mod_two_eq_zero_or_one q with h | h
    · rw [ite_eq_right (by omega : ¬ q % 2 = 1)]
      simp only [keyOf]
      omega
    · rw [ite_eq_left h]
      simp only [keyOf]
      omega
  · exact QCA.mem_fiberQubits
  · unfold fiberQubits
    exact List.Pairwise.filter _ List.nodup_range

theorem integer_perceptron_training (eta : Int) (y : Bool) (w : Int) (heta : 0 < eta) (hy : y = true)
    (hlo : -wLimit ≤ w + eta * signed y) (hhi : w + eta * signed y ≤ wLimit) :
    (-wLimit ≤ updateW eta y w ∧ updateW eta y w ≤ wLimit) ∧
    w < updateW eta y w ∧ clipW (w + eta * signed y) = w + eta * signed y := by
  exact ⟨QCA.updateW_bounds eta y w, QCA.updateW_gt heta hy hlo hhi,
    QCA.clipW_id _ hlo hhi⟩

theorem byte_lm_scoring_and_update (b c C s w : Nat) (A buf : List Nat) (hC : 0 < C)
    (hb : validByte b) (hc : c < numClasses) :
    (byteToCls b < numClasses ↔ validByte b) ∧
    clsToByte (byteToCls b) = b ∧ byteToCls (clsToByte c) = c ∧
    route C s A < C ∧ (suffixN w buf).length ≤ w := by
  exact ⟨QCA.validByte_iff_cls_lt b, QCA.clsToByte_byteToCls b hb,
    QCA.byteToCls_clsToByte c hc, QCA.route_lt C s A hC, QCA.suffixN_length_le w buf⟩

theorem half_step_lattice_metrics (v : Pair) (a0i a1i a0j a1j confi confj e0i e1i : Nat) :
    prob1024 v ≤ 1024 ∧ coh1024 v ≤ 1024 ∧ conf1024 v ≤ 1024 ∧
    e0i / 2 ≤ (weaveMetric a0i a1i a0j a1j confi confj e0i e1i).1 ∧
    e1i / 2 ≤ (weaveMetric a0i a1i a0j a1j confi confj e0i e1i).2 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold prob1024
    by_cases h : pairTotal v = 0
    · simp [h]
    · rw [ite_eq_right (by omega : ¬ pairTotal v = 0)]
      have hle : 1024 * (v.a1 * v.a1) ≤ pairTotal v * 1024 := by
        have h1 : v.a1 * v.a1 ≤ pairTotal v := by
          unfold pairTotal
          exact Nat.le_add_left _ _
        rw [Nat.mul_comm (pairTotal v)]
        exact Nat.mul_le_mul_left _ h1
      exact Nat.div_le_of_le_mul hle
  · unfold coh1024
    by_cases h : pairTotal v = 0
    · simp [h]
    · rw [ite_eq_right (by omega : ¬ pairTotal v = 0)]
      have h2 : 2 * (v.a0 * v.a1) ≤ pairTotal v := by
        unfold pairTotal
        have hsq : (0 : Int) ≤ ((v.a0 : Int) - v.a1) ^ 2 := Int.sq_nonneg _
        grind
      have hmul : 2048 * (v.a0 * v.a1) ≤ pairTotal v * 1024 := by
        have h1024 : 2 * (v.a0 * v.a1) * 1024 ≤ pairTotal v * 1024 :=
          Nat.mul_le_mul_right 1024 h2
        calc 2048 * (v.a0 * v.a1) = (2 * 1024) * (v.a0 * v.a1) := by
              rw [show 2048 = 2 * 1024 by decide]
          _ = (2 * (v.a0 * v.a1)) * 1024 := by ac_rfl
          _ ≤ pairTotal v * 1024 := h1024
      exact Nat.div_le_of_le_mul hmul
  · unfold conf1024 clipN
    exact Nat.max_le.mpr ⟨by decide, Nat.min_le_left _ _⟩
  · dsimp [weaveMetric]
    omega
  · dsimp [weaveMetric]
    omega

theorem quantum_fiber_neuron (x : Nat) (z bandv : Int) (eb sp mi N : Nat) :
    (-3 ≤ weightFromPRNG x ∧ weightFromPRNG x ≤ 4) ∧
    (-1 ≤ sign z ∧ sign z ≤ 1) ∧
    1 ≤ band eb sp mi N ∧ stateCode z bandv ≤ 2 := by
  exact ⟨QCA.weightFromPRNG_mem x, QCA.sign_bounds z,
    QCA.band_ge_one eb sp mi N, QCA.stateCode_le_two z bandv⟩

theorem upgraded_reservoir_and_xor (P E unc xor : List Nat) (N F : Nat) (hP : P.length = N)
    (hE : E.length = N) (hu : unc.length = N) (hx : xor.length = N)
    (a b : Nat) (pairs : List (Nat × Nat))
    (hp : ∀ p ∈ pairs, p.1 ≤ 1024 ∧ p.2 ≤ 1024) :
    (upgradedFeatures P E unc xor).length = 4 * N ∧ meanConf pairs ≤ 1024 ∧
    (xorEncode a b N).length = N ∧ featureDim 0 N F = 3 * N ∧
    featureDim 1 N F = 5 * N ∧ featureDim 2 N F = 4 * N + F := by
  refine ⟨QCA.upgradedFeatures_length P E unc xor N hP hE hu hx,
    QCA.meanConf_le pairs hp, QCA.xorEncode_length a b N, ?_⟩
  exact QCA.featureDim_values N F

theorem memory_and_dimension_bounds (N S : Nat) (hS : S ≤ N) (hN : 3 ≤ N) :
    storedInts N S < fullStatevector N ∧ stateWords N < fullAmplitudes N := by
  exact ⟨QCA.storedInts_lt_full N S hS hN, QCA.stateWords_lt_full N hN⟩

end QCAChallenge
