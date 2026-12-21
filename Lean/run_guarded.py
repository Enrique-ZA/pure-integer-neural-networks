#!/usr/bin/env python3
"""Run one command through run_safe.sh and wait for the transient service to finish."""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UNIT = "ym-lean-verify.service"


def unit_prop(name: str) -> str:
    p = subprocess.run(
        ["systemctl", "--user", "show", UNIT, "--property", name, "--value"],
        capture_output=True,
        text=True,
    )
    return p.stdout.strip()


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: run_guarded.py PROGRAM [ARGUMENT ...]", file=sys.stderr)
        return 2
    log = ROOT / ".safe-build" / "build.log"
    log.parent.mkdir(exist_ok=True)
    if log.exists():
        log.write_text("")
    launch = subprocess.run(
        ["bash", str(ROOT / "run_safe.sh"), *sys.argv[1:]],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    sys.stdout.write(launch.stdout)
    sys.stderr.write(launch.stderr)
    if launch.returncode != 0:
        return launch.returncode
    if "no duplicate started" in launch.stdout:
        print("safe runner refused launch: another unit is active", file=sys.stderr)
        return 3
    state = ""
    sub = ""
    deadline = time.time() + 1800
    while time.time() < deadline:
        state = unit_prop("ActiveState")
        sub = unit_prop("SubState")
        if state in ("inactive", "failed") or (state == "active" and sub == "exited"):
            break
        time.sleep(0.1)
    else:
        print("timed out waiting for safe verification unit", file=sys.stderr)
        return 124
    result = unit_prop("Result")
    status = unit_prop("ExecMainStatus")
    if log.exists():
        sys.stdout.write(log.read_text(errors="replace"))
        sys.stdout.flush()
    print(f"unit state={state} sub={sub} result={result} status={status}")
    return int(status) if status.lstrip("-").isdigit() else 1


if __name__ == "__main__":
    sys.exit(main())
