# Pure Integer Perceptrons And Neural Networks For Machine Learning And Artificial Intelligence

Companion archive for **Enrique Nelson** (December 2026), containing the preprint PDF, executable source implementations, and five standalone Lean 4 formal verification suites.

## Repository Contents

- `Draft.pdf` — 43-page preprint PDF.
- `Source/` — Executable implementations:
  - `ca110_xor.py`, `ca110_perceptron.py` (§2: Rule 110 cellular-automaton perceptron and byte-level language model)
  - `qca_perceptron.py` (§3: `complex`, `strand`, `fiber`, and `HalfStep` quantum CA backends and `QuantumFiberNeuron`)
  - `QuantumLattice.java` (§4: 8-byte `mmap`-backed parallel neuron lattice engine)
  - `FiberBrain.java` (§5: slot-independent multi-fiber feed-forward network with evolution and Q15→Q7 backprop)
  - `FiberWater/` (§6: `FiberWater.pde`, `FiberFluid.java`, pre-trained 193-byte `fiber_water.brain`, and `test/FiberFluidTest.java`)
  - `ProcessingBatchRenderer/` — custom Processing batch-rendering library (`src/`, `library/ProcessingBatchRenderer.jar`, `library.properties`, `build.sh`) required to run `FiberWater.pde`
- `Lean/`, `LeanQCA/`, `LeanQLAT/`, `LeanFiber/`, `LeanWater/` — five standalone Lean 4 (`v4.36.0`, pure core `Init`, no Mathlib/Std) formal verification suites (`65` Lean files, `45` `proofs/*.lean` modules, `60` flagship theorems) with `AUDIT.md`, `audit/` logs, `comparator.json`, and reproduction scripts.
- `Latex/*.sha256` — SHA-256 source-guard manifests for the five formalized primary source files.
- `LICENSE`, `CITATION.cff`, `.gitignore` — licensing and citation metadata formatted for GitHub–Zenodo archiving.

## Verification & Reproduction

### 1. Check source integrity manifests

```bash
sha256sum -c Latex/*_source.sha256
```

### 2. Verify any Lean 4 suite (requires `leanprover/lean4:v4.36.0`)

```bash
cd Lean        # or LeanQCA, LeanQLAT, LeanFiber, LeanWater
python3 run_guarded.py lake build Solution
python3 run_guarded.py lake env lean Verify.lean
python3 run_guarded.py lake comparator --paranoid --config comparator.json
python3 run_guarded.py lake check --paranoid
python3 check_*_suite.py
```

See each suite's `AUDIT.md` for exact declaration counts, negative controls, SHA-256 hashes, and host sandbox notes.

### 3. Run `FiberWater`

Install or copy `Source/ProcessingBatchRenderer/` into your Processing `libraries/` folder, then open `Source/FiberWater/FiberWater.pde` in Processing.

## License

- **Manuscript (`Draft.pdf`):** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Code, manifests, and Lean 4 suites (`Source/`, `Latex/`, `Lean*/`):** MIT License (see `LICENSE`).

## Citation

- **Preprint (CC BY 4.0):** [10.5281/zenodo.25503703](https://doi.org/10.5281/zenodo.25503703)
- **Software archive (v1.0.0, MIT):** [10.5281/zenodo.25503546](https://doi.org/10.5281/zenodo.25503546)

You can also use GitHub's **Cite this repository** button (backed by `CITATION.cff`). For citing a specific archived software release use the version-specific DOI above; for citing all versions use the Zenodo concept DOI.

## GitHub → Zenodo Archiving Checklist

Following [lenciabeltran/github_zenodo](https://github.com/lenciabeltran/github_zenodo/tree/v1.0.0):

1. Push this directory to a **public** GitHub repository (review contents first; no caches or secrets are included).
2. Confirm `LICENSE` and `CITATION.cff` appear in the repository root.
3. In Zenodo (**Profile → GitHub**), connect GitHub and **toggle the repository ON** (reload to confirm).
4. On GitHub, create and publish a new release tagged `v1.0.0` (releases created *after* enabling are archived automatically).
5. Confirm the new record under Zenodo **My uploads**, review/edit metadata if needed, and verify the published version-specific and concept DOIs.
