import proofs.All
import SolutionDefs

namespace CA110Challenge

theorem class_table_and_active_bits :
    (∀ b : Nat, byteToCls b < numClasses ↔ validByte b) ∧
    (∀ b : Nat, validByte b → clsToByte (byteToCls b) = b) ∧
    (∀ c : Nat, c < numClasses → byteToCls (clsToByte c) = c) ∧
    (∀ c : Nat, c < numClasses → clsToByte c < 256) ∧
    (∀ (x : Word) (j : Nat), j ∈ activeBits x ↔ j < 64 ∧ bitAt x j = true) ∧
    (∀ x : Word, (activeBits x).Nodup) ∧
    (∀ x : Word, (activeBits x).length ≤ 64) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro b; exact CA110.validByte_iff_cls_lt b
  · intro b hb; exact CA110.clsToByte_byteToCls b hb
  · intro c hc; exact CA110.byteToCls_clsToByte c hc
  · intro c hc; exact CA110.clsToByte_lt_256 c hc
  · intro x j; exact CA110.mem_activeBits x j
  · intro x; exact CA110.activeBits_nodup x
  · intro x; exact CA110.activeBits_length_le x

theorem rule110_rotation_and_packing :
    (∀ l c r : Bool, rule l c r =
      (110 : Nat).testBit (4 * l.toNat + 2 * c.toNat + r.toNat)) ∧
    (∀ (s : Word) (i : Fin 64), cell (caStep64 s) i = caStep (cell s) i) ∧
    (∀ (s : Word) (steps : Nat),
      cell (Nat.repeat caStep64 steps s) = Nat.repeat caStep steps (cell s)) ∧
    (∀ v : Word, rotl64 v 0 = v) ∧
    (∀ v : Word, rotl64 v 64 = v) ∧
    (∀ (v : Word) (s : Nat), (rotl64 v s).rotateRight (s % 64) = v) ∧
    (∀ (a b : Nat) (x : Word), caRepeat (a + b) x = caRepeat a (caRepeat b x)) ∧
    (∀ (x y z : Word), popcount64 (x ^^^ z) ≤
      popcount64 (x ^^^ y) + popcount64 (y ^^^ z)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro l c r; exact CA110.rule_truth_table l c r
  · intro s i; exact CA110.caStep64_equiv s i
  · intro s steps; exact CA110.caStep64_iterate_equiv s steps
  · intro v; exact CA110.rotl64_zero v
  · intro v; exact CA110.rotl64_64 v
  · intro v s; exact CA110.rotl64_rotateRight_inv v s
  · intro a b x
    simp only [caRepeat_eq]
    exact CA110.caRepeat_add a b x
  · intro x y z
    simp only [popcount64_eq]
    exact CA110.popcount64_xor_triangle x y z

theorem evolve_byte_window :
    (∀ (w : Nat) (xs : List Nat), (suffixN w xs).length ≤ w) ∧
    (∀ (w : Nat) (xs : List Nat), xs.length ≤ w → suffixN w xs = xs) ∧
    (∀ xs : List Nat, suffixN 0 xs = []) ∧
    (∀ (b : Nat) (xs : List Nat) (w : Nat),
      suffixN (w + 1) (b :: xs) =
        if xs.length ≤ w then b :: xs else suffixN (w + 1) xs) ∧
    (∀ (buf : List Nat) (steps : Nat),
      evolveByteWindow buf 0 steps = caRepeat steps background64) ∧
    (∀ (buf1 buf2 : List Nat) (width steps : Nat),
      suffixN width buf1 = suffixN width buf2 →
      evolveByteWindow buf1 width steps = evolveByteWindow buf2 width steps) ∧
    (∀ id : Nat, intentCasFor (id + 8) = intentCasFor id) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro w xs; exact CA110.suffixN_length_le w xs
  · intro w xs h; exact CA110.suffixN_self_of_le w xs h
  · intro xs; exact CA110.suffixN_zero xs
  · intro b xs w; exact CA110.evolveByteWindow_cons_suffix b xs w
  · intro buf steps
    unfold evolveByteWindow
    rw [suffixN_eq, CA110.suffixN_zero]
    rfl
  · intro buf1 buf2 width steps h
    unfold evolveByteWindow
    rw [h]
  · intro id; exact CA110.intentCasFor_period id

theorem model_tensor_layout :
    (∀ (buf : List Nat) (p2 p1 u intent phi : Word),
      (computeScaleRows buf p2 p1 u intent phi).length = numScales) ∧
    (∀ (stems : List Word) (intent p1 u : Word),
      (stemRows stems intent p1 u).length = stems.length) ∧
    promptPhase [] = BitVec.ofNat 64 0 ∧
    numScales = 6 ∧ numClasses = 97 := by
  refine ⟨?_, ?_, rfl, rfl, rfl⟩
  · intro buf p2 p1 u intent phi; rfl
  · intro stems intent p1 u; simp [stemRows]

theorem column_router_range :
    (∀ (C s : Nat) (row : Word), 0 < C → route C s row < C) ∧
    (∀ (C s : Nat) (row : Word),
      route C s row = ((ca2 (row ^^^ rotl64 background64 ((s * 13 + 7) % 64))).toNat / 1024) % C) := by
  constructor
  · intro C s row hC
    unfold route
    exact Nat.mod_lt _ hC
  · intro C s row; rfl

theorem scale_and_stem_rows :
    (scaleGain true 0 = 1 ∧ scaleGain true 1 = 2 ∧ scaleGain true 2 = 3 ∧
      scaleGain true 3 = 2 ∧ scaleGain true 4 = 3 ∧ scaleGain true 5 = 4) ∧
    (scaleGain false 0 = 0 ∧ scaleGain false 1 = 0 ∧ scaleGain false 2 = 0 ∧
      scaleGain false 3 = 1 ∧ scaleGain false 4 = 2 ∧ scaleGain false 5 = 5) ∧
    stemGain true = 2 ∧ stemGain false = 4 := by
  decide

theorem score_all_bytes_readout :
    (∀ (m : Model) (C : Nat) (inside : Bool) (rows extra : List Word),
      (allScores m C inside rows extra).length = numClasses) ∧
    (∀ (m : Model) (C : Nat) (inside : Bool) (rows extra : List Word)
      (k : Nat), k < numClasses →
      (allScores m C inside rows extra)[k]? = some (scoreAt m C inside rows extra k)) ∧
    (∀ (m : Model) (C : Nat) (inside : Bool) (extra : List Word) (k : Nat),
      scoreAt m C inside [] extra k = stemScoreGains m C inside extra k) := by
  refine ⟨?_, ?_, ?_⟩
  · intro m C inside rows extra
    simp [allScores, numClasses]
  · intro m C inside rows extra k hk
    unfold allScores numClasses at *
    simp only [List.getElem?_map, List.getElem?_range hk, Option.map_some]
  · intro m C inside extra k
    simp [scoreAt, scaleScore, scaleScoreGains]

theorem perceptron_update_bounds :
    (∀ v : Int, -wLimit ≤ clampW v ∧ clampW v ≤ wLimit) ∧
    (∀ v : Int, -wLimit ≤ v → v ≤ wLimit → clampW v = v) ∧
    (∀ (m : Model) (s c : Nat) (bits : List Nat) (gold pred : Nat) (step : Int),
      (updateColumn m s c bits gold pred step).active s c = true) ∧
    (∀ (m : Model) (s c : Nat) (bits : List Nat) (gold pred : Nat) (step : Int),
      (∀ s' c' k, -wLimit ≤ m.bias s' c' k ∧ m.bias s' c' k ≤ wLimit) →
      (∀ s' c' k j, -wLimit ≤ m.weight s' c' k j ∧ m.weight s' c' k j ≤ wLimit) →
      (∀ s' c' k, -wLimit ≤ (updateColumn m s c bits gold pred step).bias s' c' k ∧
        (updateColumn m s c bits gold pred step).bias s' c' k ≤ wLimit) ∧
      (∀ s' c' k j, -wLimit ≤ (updateColumn m s c bits gold pred step).weight s' c' k j ∧
        (updateColumn m s c bits gold pred step).weight s' c' k j ≤ wLimit)) ∧
    (∀ (m : Model) (s c : Nat) (bits : List Nat) (gold pred : Nat) (step : Int),
      (updateColumn m s c bits gold pred step).bias s c gold =
        clampW (m.bias s c gold + step)) ∧
    (∀ (m : Model) (s c : Nat) (bits : List Nat) (gold pred : Nat) (step : Int)
      (hne : pred ≠ gold) (hp : pred < numClasses),
      (updateColumn m s c bits gold pred step).bias s c pred =
        clampW (m.bias s c pred - step)) ∧
    (∀ (m : Model) (s c s' c' : Nat) (bits : List Nat) (gold pred : Nat) (step : Int),
      ¬ (s' = s ∧ c' = c) →
      (updateColumn m s c bits gold pred step).bias s' c' = m.bias s' c' ∧
      (updateColumn m s c bits gold pred step).weight s' c' = m.weight s' c' ∧
      (updateColumn m s c bits gold pred step).active s' c' = m.active s' c') := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro v; exact CA110.clampW_bounds v
  · intro v hlo hhi; exact CA110.clampW_id_of_bounds v hlo hhi
  · intro m s c bits gold pred step; simp [updateColumn]
  · intro m s c bits gold pred step hB hW
    have hB' : ∀ s' c' k, -wLimit ≤ (toCA m).bias s' c' k ∧
        (toCA m).bias s' c' k ≤ wLimit := by
      intro s' c' k; rw [toCA_bias]; exact hB s' c' k
    have hW' : ∀ s' c' k j, -wLimit ≤ (toCA m).weight s' c' k j ∧
        (toCA m).weight s' c' k j ≤ wLimit := by
      intro s' c' k j; rw [toCA_weight]; exact hW s' c' k j
    have hres := CA110.updateColumn_bounds (toCA m) s c bits gold pred step hB' hW'
    constructor
    · intro s' c' k
      have h := hres.1 s' c' k
      rw [← toCA_bias (updateColumn m s c bits gold pred step) s' c' k, toCA_updateColumn]
      exact h
    · intro s' c' k j
      have h := hres.2 s' c' k j
      rw [← toCA_weight (updateColumn m s c bits gold pred step) s' c' k j, toCA_updateColumn]
      exact h
  · intro m s c bits gold pred step
    simp [updateColumn, updateBiasEntry]
  · intro m s c bits gold pred step hne hp
    have h := CA110.updateColumn_pred_bias (toCA m) s c bits gold pred step hne hp
    have h' : (updateColumn m s c bits gold pred step).bias s c pred =
        (CA110.updateColumn (toCA m) s c bits gold pred step).bias s c pred := by
      show (toCA (updateColumn m s c bits gold pred step)).bias s c pred = _
      rw [toCA_updateColumn]
    rw [h', h]
    exact (clampW_eq _).symm
  · intro m s c s' c' bits gold pred step hout
    simp [updateColumn, hout]

theorem train_pair_step_and_margin
    (row : Word) (wGold wPred : Nat → Int) (bGold bPred step : Int)
    (hstep : 0 < step)
    (hgW : ∀ i, i < 64 → row.getLsbD i = true →
      -wLimit ≤ wGold i + step ∧ wGold i + step ≤ wLimit)
    (hpW : ∀ i, i < 64 → row.getLsbD i = true →
      -wLimit ≤ wPred i - step ∧ wPred i - step ≤ wLimit)
    (hgB : -wLimit ≤ bGold + step ∧ bGold + step ≤ wLimit)
    (hpB : -wLimit ≤ bPred - step ∧ bPred - step ≤ wLimit) :
    let newGold := neuronScore row (updateWeight row wGold step) (clampW (bGold + step))
    let newPred := neuronScore row (updateWeight row wPred (-step)) (clampW (bPred - step))
    let oldGold := neuronScore row wGold bGold
    let oldPred := neuronScore row wPred bPred
    (newGold - newPred) = (oldGold - oldPred) + 2 * step * ((popcount64 row : Int) + 1) ∧
    (oldGold - oldPred) < (newGold - newPred) ∧
    (∀ g r : Int, g - r < 16 → needsMarginUpdate g r = true) ∧
    (∀ g r : Int, 16 ≤ g - r → needsMarginUpdate g r = false) := by
  dsimp only
  have hm := CA110.margin_improves_exact row wGold wPred bGold bPred step
    hstep hgW hpW hgB hpB
  dsimp only at hm
  refine ⟨?_, ?_, ?_, ?_⟩
  · simpa only [← neuronScore_eq, ← updateWeight_eq, ← clampW_eq, ← popcount64_eq] using hm.1
  · simpa only [← neuronScore_eq, ← updateWeight_eq, ← clampW_eq, ← popcount64_eq] using hm.2
  · intro g r h
    unfold needsMarginUpdate
    simp [h]
  · intro g r h
    unfold needsMarginUpdate
    have h' : ¬ (g - r < 16) := by omega
    simp [h']

theorem generate_sampling_and_stop :
    (∀ (scores : List Int) (k : Nat) (v : Int),
      (setScore scores k v).length = scores.length) ∧
    (∀ (scores : List Int) (k : Nat) (v : Int),
      getScore (setScore scores k v) k =
        if k < scores.length then v else getScore scores k) ∧
    (∀ (stepI : Nat) (scores : List Int), stepI < 10 → 0 < scores.length →
      getScore (eosMaskScore stepI scores) 0 = -10000000) ∧
    (∀ (r5 : Word) (caBias : Nat),
      2 ≤ tieClass r5 caBias ∧ tieClass r5 caBias ≤ 96) ∧
    (∀ (r5 : Word) (caBias : Nat) (scores : List Int),
      tieClass r5 caBias < scores.length →
      getScore (tieBoostScore r5 caBias scores) (tieClass r5 caBias) =
        getScore scores (tieClass r5 caBias) + 12) ∧
    (∀ b : Nat, eosStop b = true ↔ b = 3) ∧
    (∀ (seen : List Trigram) (tri : Trigram) (stepI : Nat),
      tri ∈ seen → 30 ≤ stepI → trigramStop seen tri stepI) ∧
    (∀ (seen : List Trigram) (tri : Trigram) (stepI : Nat),
      stepI < 30 → ¬ trigramStop seen tri stepI) ∧
    (∀ (st : WordState) (b : Nat), isAlnum b = true →
      advanceWordState st b = { st with cur := st.cur ++ [b] }) ∧
    (∀ (st : WordState) (b : Nat), isAlnum b = false → st.cur.isEmpty = true →
      advanceWordState st b = st) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro scores k v
    rw [setScore_eq]
    exact CA110.setScore_length scores k v
  · intro scores k v
    simpa only [setScore_eq, getScore_eq] using CA110.getScore_setScore scores k v
  · intro stepI scores h hlen
    rw [getScore_eq, eosMaskScore_eq]
    exact CA110.eosMaskScore_first stepI scores h hlen
  · intro r5 caBias
    rw [tieClass_eq]
    exact CA110.tieClass_range r5 caBias
  · intro r5 caBias scores hlen
    have hlen' : CA110.tieClass r5 caBias < scores.length := by
      rwa [← tieClass_eq]
    rw [getScore_eq, tieBoostScore_eq, tieClass_eq, getScore_eq]
    exact CA110.tieBoostScore_get r5 caBias scores hlen'
  · intro b; exact CA110.eosStop_iff b
  · intro seen tri stepI hmem hstep
    exact CA110.trigramStop_of_mem seen tri stepI hmem hstep
  · intro seen tri stepI hstep
    exact CA110.trigramStop_before_30 seen tri stepI hstep
  · intro st b h
    simp [advanceWordState, h]
  · intro st b h he
    simp [advanceWordState, h, he]

theorem training_driver_and_shuffle :
    trainEpochs = 5 ∧ rlRounds = 2 ∧ trainBudget = 220 ∧ liveBudget = 260 ∧
    biasChoices = [0, 17, 53, 97] ∧
    (∀ (n i : Nat), 0 < n → shuffleIndex n i < n) ∧
    (∀ (n i j : Nat), 0 < n → Nat.Coprime n 7919 → i < n → j < n →
      shuffleIndex n i = shuffleIndex n j → i = j) ∧
    (∀ (ok tot : Nat), ok ≤ tot → accuracyPct ok tot ≤ 100) ∧
    (∀ r : Int, rewardWithEos r true = r + 20 ∧ rewardWithEos r false = r - 15) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_⟩
  · intro n i hn; exact CA110.shuffleIndex_lt n i hn
  · intro n i j hn hcop hi hj heq
    exact CA110.shuffleIndex_injective n i j hn hcop hi hj heq
  · intro ok tot h; exact CA110.accuracyPct_le_100 ok tot h
  · intro r
    exact ⟨CA110.rewardWithEos_true r, CA110.rewardWithEos_false r⟩

theorem sparse_checkpoint_roundtrip :
    (∀ (m : SparseModel) (s c : Nat), c ∈ m.active s →
      lookupEntry (saveScale m s) c = some (m.payload s c)) ∧
    (∀ m : SparseModel, (saveSparse m).header = [numScales, m.numCols, numClasses]) ∧
    (∀ m : SparseModel, (loadSparse (saveSparse m)).numCols = m.numCols) ∧
    (∀ (m : SparseModel) (s : Nat), s < numScales →
      listGetD (saveSparse m).scales s [] = saveScale m s) ∧
    (∀ (m : SparseModel) (s : Nat), s < numScales →
      (loadSparse (saveSparse m)).active s = m.active s) ∧
    (∀ (m : SparseModel) (s c : Nat), s < numScales → c ∈ m.active s →
      (loadSparse (saveSparse m)).payload s c = m.payload s c) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro m s c hc
    unfold saveScale
    exact lookupEntry_map_of_mem_sol (fun x => m.payload s x) (m.active s) c hc
  · intro m; rfl
  · intro m
    simp [loadSparse, saveSparse, listGetD, numScales, numClasses]
  · intro m s hs; exact saveSparse_scaleEntries_sol m s hs
  · intro m s hs
    unfold loadSparse
    simp only
    rw [saveSparse_scaleEntries_sol m s hs, map_fst_saveScale_sol]
  · intro m s c hs hc
    unfold loadSparse
    simp only
    rw [saveSparse_scaleEntries_sol m s hs]
    unfold loadScale
    unfold saveScale
    rw [lookupEntry_map_of_mem_sol (fun x => m.payload s x) (m.active s) c hc]

end CA110Challenge
