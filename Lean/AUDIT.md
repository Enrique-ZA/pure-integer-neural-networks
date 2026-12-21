# CA110 Perceptron and 64-Cell Rule 110: Lean 4 Verification Audit

This audit covers the Lean 4 suite in this directory, formalizing the pure-integer
mathematics of `Latex/110CA.md` and `Source/ca110_perceptron.py` (the source tree is
not modified). Toolchain: `leanprover/lean4:v4.36.0`, pure Lean 4 core `Init`
(no Mathlib, no `Std` dependency).

| Surface | Modules | Public results |
| :--- | :--- | :--- |
| `CA110Proofs` (proof library) | 7 (`All` + 6 proof modules) | 79 theorems |
| `Solution` (flagship answers) | `Solution.lean`, `SolutionDefs.lean` | 12 flagship theorems, 23 bridge lemmas |
| `Challenge` (standalone specification) | `Challenge.lean` | 12 transparent statements with intentional Comparator placeholders |

All 11 Lean source files are at most 500 lines (largest: `proofs/Training.lean`,
473 lines); the suite totals 2,429 lines.

## 1. Source Math to Lean Mapping

| Module | Source object | Lean content |
| :--- | :--- | :--- |
| `proofs/ByteAlphabet.lean` | `BYTE_TO_CLS`, `CLS_TO_BYTE`, byte bit table | class map, validity, inverse round-trips, active-bit lists |
| `proofs/Rule110.lean` | Rule 110 transition, `ca_step_64`, `rotl64`, `BACKGROUND_64` | truth table, packed/cell equivalence, iteration, rotations, popcount |
| `proofs/Imported.lean` | `SPREAD_64`, `word_ca`, `stem_ca`, `INTENT_CAS` | concrete word/stem/intent opertors and period lemma |
| `proofs/Model.lean` | `route`, `compute_scale_rows`, `_stem_rows`, `_prompt_phase` | router range, row layout, window feeder |
| `proofs/Scoring.lean` | scale/stem gains, `score_all_bytes`, update clipping | score readout, saturating update bounds, column update |
| `proofs/Training.lean` | margin rule, word state, EOS/tie/trigram stops, shuffle, accuracy, reward, sparse checkpoint | exact margin gain, stop predicates, shuffle injectivity, save/load round-trip |

One source discrepancy is recorded: `Latex/110CA.md` line 128 says `mod 7`, while
`Source/ca110_perceptron.py` indexes the intent table with `intent_id & 7`, i.e.
`mod 8`. The formalization follows the executable source: `intentCasFor` has
exactly eight constants and proves `intentCasFor (id + 8) = intentCasFor id`.

## 2. Strict Ruleset Compliance

| Rule category | Strict requirement | Verified result |
| :--- | :--- | :--- |
| No assumptions | Zero `sorry` / `admit` outside `Challenge.lean` | 0; `Challenge.lean` carries exactly the 12 intentional placeholders |
| No assumptions | Zero custom `axiom` / `trust_me` | 0 |
| Axiom discipline | Only `propext`, `Quot.sound`, `Classical.choice` | 12/12 flagship theorems compliant (see `audit/verify_axioms.log`) |
| No shortcuts | Zero `native_decide`, `unsafe`, `partial`, `implemented_by`, `extern` | 0 |
| The words | Zero `local`, `macro_rules`, `macro`, `elab`, `syntax`, `declare_syntax_cat`, `scoped`, `set_option`, `attribute`, `noncomputable` | 0 across all 11 Lean files (`audit/strict_word_audit.json`) |

`#print axioms` for the twelve flagship theorems reports only
`propext`, `Classical.choice`, `Quot.sound`; `scale_and_stem_rows` depends on no
axioms.

## 3. Standalone Challenge and Independent Solution

- `Challenge.lean` has no `import` at all and duplicates every definition
  transparently before the twelve statements.
- `Solution.lean` imports `proofs.All` and `SolutionDefs`, never `Challenge`.
- `comparator.json` names the `Challenge` and `Solution` modules, the twelve
  `CA110Challenge.*` theorems, and the three permitted axioms.

The twelve flagship theorems are:

1. `class_table_and_active_bits`
2. `rule110_rotation_and_packing`
3. `evolve_byte_window`
4. `model_tensor_layout`
5. `column_router_range`
6. `scale_and_stem_rows`
7. `score_all_bytes_readout`
8. `perceptron_update_bounds`
9. `train_pair_step_and_margin`
10. `generate_sampling_and_stop`
11. `training_driver_and_shuffle`
12. `sparse_checkpoint_roundtrip`

## 4. Build and Verification Commands

From this directory:

```bash
python3 run_guarded.py lake build CA110Proofs Solution
python3 run_guarded.py lake env lean Verify.lean
python3 run_guarded.py lake comparator --paranoid --config comparator.json
python3 run_guarded.py lake check --paranoid
python3 check_lean_suite.py
```

On this host unprivileged `bwrap` user namespaces are denied
(`bwrap: setting up uid map: Permission denied`), so the documented
`--inadvisably-no-sandbox` fallback is used for the Comparator and `lake check`
runs. That fallback only removes the process sandbox; it does not change the
kernel replay or the five independent checkers.

## 5. File Inventory and Line Counts

| File | Lines |
| :--- | ---: |
| `Challenge.lean` | 435 |
| `Solution.lean` | 309 |
| `SolutionDefs.lean` | 452 |
| `Verify.lean` | 14 |
| `proofs/All.lean` | 6 |
| `proofs/ByteAlphabet.lean` | 127 |
| `proofs/Imported.lean` | 82 |
| `proofs/Model.lean` | 133 |
| `proofs/Rule110.lean` | 153 |
| `proofs/Scoring.lean` | 245 |
| `proofs/Training.lean` | 473 |

## 6. Negative Controls

`audit/negative_controls.log` records the controls. The lexical control feeds
active code containing `sorry`, `native_decide`, and `local macro_rules`
through the comment-stripping audit: each is detected, while the same words
inside a comment or string literal are stripped and not counted. The axiom
control prints the axioms of a `Challenge` theorem in a throwaway file outside
the project: it reports `sorryAx`, showing that the axiom audit is sensitive to
an unproved declaration, unlike the twelve `Solution` theorems.

## 7. Reproduction of This Audit

Every artifact in `audit/` is regenerated by the commands in Section 4; hashes
of all Lean sources are in `audit/hashes.json` and reproduced in Section 9.
The source guard is `sha256sum -c Latex/ca110_source.sha256` from the project
root, confirming `Latex/110CA.md` and `Source/ca110_perceptron.py` are unchanged.

## 9. Five-Kernel and Comparator Evidence

### Comparator (`Solution` judged against `Challenge`)

Command: `lake comparator --paranoid --config comparator.json`
(with `--inadvisably-no-sandbox` on this host). Exit code 0, final line
`Your solution is okay!`. Log: `audit/comparator_paranoid.log`.

| Checker / kernel | Result |
| :--- | :--- |
| `leanchecker-paranoid` (Lean paranoid kernel) | accepts the solution |
| `lean4lean` | checked 2,716 declarations, accepts |
| `nanoda` | accepts the solution |
| `con-leche --verified` | accepted 2,715 declarations, accepts |
| `con-ron --verified` | accepted 2,715 declarations, accepts |
| Lean default kernel | accepts the solution |

### Full project (`lake check --paranoid`)

Command: `lake check --paranoid` (with `--inadvisably-no-sandbox` on this host).
Exit code 0. Log: `audit/lake_check_paranoid.log`.

| Checker / kernel | Result |
| :--- | :--- |
| `leanchecker-paranoid` (Lean paranoid kernel) | accepts |
| `lean4lean` | checked 59,142 declarations, accepts |
| `nanoda` | accepts |
| `con-leche --verified` | accepted 59,140 declarations, accepts |
| `con-ron --verified` | accepted 59,140 declarations, accepts |
| Lean default kernel | accepts |

Axioms used by the exported project: `Classical.choice`, `propext`,
`Quot.sound` only.

### Hashes (SHA-256 of every Lean source)

```
9f21f5051eb3c985... Challenge.lean
de4d7a041a25c8b8... Solution.lean
0dc101928db0af56... SolutionDefs.lean
44625a77b420e5c9... Verify.lean
613a0d7a2d1c5243... proofs/All.lean
bcf56dc48d970b9d... proofs/ByteAlphabet.lean
f7a6ac71d01e7858... proofs/Imported.lean
95e7d873becd9d28... proofs/Model.lean
b45503152954fd21... proofs/Rule110.lean
a257226e7e7fa140... proofs/Scoring.lean
eebc34fc30ac6743... proofs/Training.lean
```

Full hashes are stored in `audit/hashes.json`.

### Negative control and reproduction

The negative control output is in Section 6 and `audit/negative_controls.log`;
the exact commands that reproduce every artifact are listed in Section 4.
