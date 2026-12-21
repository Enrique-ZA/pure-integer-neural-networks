#!/usr/bin/env python3
"""Score the CA110 Lean 4 verification suite against the five strict criteria.

Score (last stdout line): integer count of missing or failing obligations.
Zero means the suite satisfies every static, proof, statement, kernel, and
documentation obligation checked here.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

THEOREMS = [
    "CA110Challenge.class_table_and_active_bits",
    "CA110Challenge.rule110_rotation_and_packing",
    "CA110Challenge.evolve_byte_window",
    "CA110Challenge.model_tensor_layout",
    "CA110Challenge.column_router_range",
    "CA110Challenge.scale_and_stem_rows",
    "CA110Challenge.score_all_bytes_readout",
    "CA110Challenge.perceptron_update_bounds",
    "CA110Challenge.train_pair_step_and_margin",
    "CA110Challenge.generate_sampling_and_stop",
    "CA110Challenge.training_driver_and_shuffle",
    "CA110Challenge.sparse_checkpoint_roundtrip",
]

PERMITTED_AXIOMS = {"propext", "Quot.sound", "Classical.choice"}
FORBIDDEN = [
    "sorry", "admit", "axiom", "trust_me", "native_decide", "unsafe",
    "partial", "implemented_by", "extern", "local", "macro_rules", "macro",
    "elab", "syntax", "declare_syntax_cat", "scoped", "set_option",
    "attribute", "noncomputable",
]
WORD_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in FORBIDDEN) + r")\b")

REQUIRED_FILES = [
    "lean-toolchain",
    "lakefile.toml",
    "comparator.json",
    "Challenge.lean",
    "Solution.lean",
    "Verify.lean",
    "proofs/All.lean",
    "run_safe.sh",
    "check_lean_suite.py",
    "AUDIT.md",
    "audit/strict_word_audit.json",
    "audit/comparator_paranoid.log",
    "audit/lake_check_paranoid.log",
    "audit/verify_axioms.log",
    "audit/negative_controls.log",
    "audit/hashes.json",
]


def strip_lean(text: str) -> str:
    """Remove nested block comments, line comments, and string/char literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    depth = 0
    while i < n:
        if depth > 0:
            if text.startswith("/-", i):
                depth += 1
                i += 2
            elif text.startswith("-/", i):
                depth -= 1
                i += 2
            else:
                i += 1
            continue
        if text.startswith("/-", i):
            depth = 1
            i += 2
        elif text.startswith("--", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text[i] == '"':
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                elif text[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
        elif text[i] == "'":
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                elif text[i] == "'":
                    i += 1
                    break
                else:
                    i += 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def lean_files() -> list[Path]:
    return sorted(
        p for p in ROOT.rglob("*.lean")
        if ".lake" not in p.parts and ".safe-build" not in p.parts
    )


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def run_safe(args: list[str], timeout: int = 900) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["python3", str(ROOT / "run_guarded.py"), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def parse_axioms(text: str, name: str) -> tuple[bool, set[str]]:
    pat = re.compile(r"'?" + re.escape(name) + r"'?\s+(depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)")
    m = pat.search(text)
    if not m:
        return False, set()
    if m.group(2) is None:
        return True, set()
    ax = {x.strip() for x in m.group(2).split(",") if x.strip()}
    return True, ax


def main() -> int:
    failures: list[str] = []
    reports: dict[str, object] = {}

    # Static existence and line limits.
    for rel in REQUIRED_FILES:
        if not (ROOT / rel).exists():
            failures.append(f"missing file {rel}")

    files = lean_files()
    reports["lean_files"] = [str(p.relative_to(ROOT)) for p in files]
    for p in files:
        text = p.read_text(encoding="utf-8")
        lines = text.count("\n") + (0 if text.endswith("\n") else 1)
        if lines > 500:
            failures.append(f"line limit {p.relative_to(ROOT)}: {lines}")

    # Criterion 1/2/3 lexical audit after comment stripping.
    violations: list[str] = []
    challenge_sorry = 0
    for p in files:
        rel = str(p.relative_to(ROOT))
        stripped = strip_lean(p.read_text(encoding="utf-8"))
        hits = WORD_RE.findall(stripped)
        for h in hits:
            if rel == "Challenge.lean" and h == "sorry":
                challenge_sorry += 1
            else:
                violations.append(f"{rel}:{h}")
    reports["challenge_sorry"] = challenge_sorry
    reports["lexical_violations"] = violations
    if challenge_sorry != 12:
        failures.append(f"Challenge sorry count {challenge_sorry} != 12")
    failures.extend(f"forbidden {v}" for v in violations)
    if challenge_sorry == 12:
        n_placeholder = len(re.findall(
            r":=\s*by\s+sorry\b",
            strip_lean((ROOT / "Challenge.lean").read_text()),
        )) if (ROOT / "Challenge.lean").exists() else 0
        if n_placeholder != 12:
            failures.append(f"Challenge placeholder count {n_placeholder} != 12")

    # Standalone Challenge and independent Solution import checks.
    if (ROOT / "Challenge.lean").exists():
        ch = (ROOT / "Challenge.lean").read_text()
        imports = re.findall(r"^\s*import\s+([^\s]+)", ch, re.M)
        if any(i.startswith("proofs") or i in ("Solution", "Verify") for i in imports):
            failures.append("Challenge imports project module")
        for name in THEOREMS:
            short = name.split(".")[-1]
            if not re.search(r"\btheorem\s+" + re.escape(short) + r"\b", ch):
                failures.append(f"Challenge missing theorem {short}")
            elif not re.search(
                r"\btheorem\s+" + re.escape(short) + r"\b[\s\S]*?:=\s*by\s+sorry\b", ch
            ):
                failures.append(f"Challenge theorem not placeholder sorry: {short}")
    if (ROOT / "Solution.lean").exists():
        sol = (ROOT / "Solution.lean").read_text()
        imports = re.findall(r"^\s*import\s+([^\s]+)", sol, re.M)
        if "proofs.All" not in imports:
            failures.append("Solution does not import proofs.All")
        if "Challenge" in imports:
            failures.append("Solution imports Challenge")
    if (ROOT / "Verify.lean").exists():
        ver = (ROOT / "Verify.lean").read_text()
        for name in THEOREMS:
            if not re.search(r"^#print\s+axioms\s+" + re.escape(name) + r"\s*$", ver, re.M):
                failures.append(f"Verify missing #print axioms {name}")

    if (ROOT / "comparator.json").exists():
        try:
            cfg = json.loads((ROOT / "comparator.json").read_text())
            if cfg.get("challenge_module") != "Challenge":
                failures.append("comparator challenge_module")
            if cfg.get("solution_module") != "Solution":
                failures.append("comparator solution_module")
            names = cfg.get("theorem_names", [])
            if names != THEOREMS:
                failures.append("comparator theorem_names mismatch")
            if set(cfg.get("permitted_axioms", [])) != PERMITTED_AXIOMS:
                failures.append("comparator permitted_axioms mismatch")
        except Exception as exc:
            failures.append(f"comparator.json parse: {exc}")

    # Static suite readiness gate before invoking Lean.
    static_ok = (
        (ROOT / "lakefile.toml").exists()
        and (ROOT / "comparator.json").exists()
        and (ROOT / "Challenge.lean").exists()
        and (ROOT / "Solution.lean").exists()
        and (ROOT / "Verify.lean").exists()
        and (ROOT / "proofs/All.lean").exists()
        and challenge_sorry == 12
        and not violations
        and not any(f.startswith("line limit") for f in failures)
    )

    build_ok = False
    comparator_ok = False
    check_ok = False
    axiom_ok = False

    if static_ok:
        b = run_safe(["lake", "build", "CA110Proofs", "Solution"])
        reports["build_rc"] = b.returncode
        reports["build_tail"] = (b.stdout + b.stderr)[-4000:]
        if b.returncode != 0:
            failures.append("lake build failed")
        else:
            build_ok = True

    solution_hits = 0
    if build_ok:
        sol = (ROOT / "Solution.lean").read_text()
        for name in THEOREMS:
            short = name.split(".")[-1]
            if re.search(r"\btheorem\s+" + re.escape(short) + r"\b", sol):
                solution_hits += 1
            else:
                failures.append(f"Solution missing theorem {short}")
        if solution_hits < 12:
            build_ok_for_all = False
        else:
            build_ok_for_all = True
    else:
        build_ok_for_all = False
        failures.extend(f"Solution theorem unproved (no build): {n}" for n in THEOREMS)

    if build_ok_for_all:
        v = run_safe(["lake", "env", "lean", "Verify.lean"])
        reports["verify_rc"] = v.returncode
        reports["verify_output"] = (v.stdout + v.stderr)[-8000:]
        if v.returncode != 0:
            failures.append("Verify.lean failed")
        else:
            all_ax = True
            for name in THEOREMS:
                found, ax = parse_axioms(v.stdout + v.stderr, name)
                if not found:
                    failures.append(f"axis output missing {name}")
                    all_ax = False
                elif not ax <= PERMITTED_AXIOMS:
                    failures.append(f"bad axioms {name}: {sorted(ax)}")
                    all_ax = False
            axiom_ok = all_ax

        cmp_args = ["lake", "comparator", "--paranoid", "--config", "comparator.json"]
        c = run_safe(cmp_args, timeout=1200)
        cmp_log = (c.stdout or "") + (c.stderr or "")
        if c.returncode != 0 and ("bwrap" in cmp_log or "uid map" in cmp_log or "sandbox" in cmp_log.lower()):
            c = run_safe(
                ["lake", "comparator", "--paranoid", "--config", "comparator.json", "--inadvisably-no-sandbox"],
                timeout=1200,
            )
            cmp_log = (c.stdout or "") + (c.stderr or "")
        reports["comparator_rc"] = c.returncode
        reports["comparator_tail"] = cmp_log[-6000:]
        if c.returncode != 0 or "Your solution is okay!" not in cmp_log:
            failures.append("comparator failed")
        else:
            comparator_ok = True

        chk_args = ["lake", "check", "--paranoid"]
        k = run_safe(chk_args, timeout=1800)
        chk_log = (k.stdout or "") + (k.stderr or "")
        if k.returncode != 0 and ("bwrap" in chk_log or "uid map" in chk_log or "sandbox" in chk_log.lower()):
            k = run_safe(["lake", "check", "--paranoid", "--inadvisably-no-sandbox"], timeout=1800)
            chk_log = (k.stdout or "") + (k.stderr or "")
        reports["check_rc"] = k.returncode
        reports["check_tail"] = chk_log[-6000:]
        if k.returncode != 0:
            failures.append("lake check failed")
        else:
            check_ok = True

    # Audit documentation and artifact evidence.
    audit = (ROOT / "AUDIT.md").read_text(encoding="utf-8") if (ROOT / "AUDIT.md").exists() else ""
    if audit:
        required_audit = [
            "## 9",
            "leanchecker-paranoid",
            "nanoda",
            "lean4lean",
            "con-leche",
            "con-ron",
            "negative control",
            "reproduction",
        ]
        low = audit.lower()
        for token in required_audit:
            if token.lower() not in low:
                failures.append(f"AUDIT.md missing {token!r}")
    for rel in REQUIRED_FILES:
        if rel.startswith("audit/") and (ROOT / rel).exists():
            if (ROOT / rel).stat().st_size == 0:
                failures.append(f"empty audit file {rel}")
    hp = ROOT / "audit/hashes.json"
    if hp.exists():
        try:
            hdata = json.loads(hp.read_text())
            hashes = hdata.get("files", {})
            for p in files:
                rel = str(p.relative_to(ROOT))
                if rel not in hashes:
                    failures.append(f"hashes.json missing {rel}")
                elif hashes[rel] != sha256(p):
                    failures.append(f"hashes.json stale {rel}")
        except Exception as exc:
            failures.append(f"hashes.json parse: {exc}")

    reports["static_ok"] = static_ok
    reports["build_ok"] = build_ok
    reports["solution_hits"] = solution_hits
    reports["axiom_ok"] = axiom_ok
    reports["comparator_ok"] = comparator_ok
    reports["check_ok"] = check_ok
    reports["failures"] = failures
    reports["score"] = len(failures)

    try:
        (ROOT / ".safe-build" / "check_report.json").parent.mkdir(exist_ok=True)
        (ROOT / ".safe-build" / "check_report.json").write_text(json.dumps(reports, indent=2) + "\n")
    except OSError:
        pass

    for f in failures:
        print(f)
    print(f"lean_files={len(files)} solution_hits={solution_hits} score={len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
