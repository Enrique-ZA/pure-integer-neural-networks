#!/usr/bin/env bash
# Detached verification with an aggregate 13 GiB memory cap, including children.
set -euo pipefail
ym_lean_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ym_unit=ym-lean-verify.service
ym_audits="$ym_lean_root/.safe-build"
mkdir -p -- "$ym_audits"
exec 9>"$ym_audits/launch.lock"
flock -n 9 || { printf 'Another YM verification launch is in progress.\n'; exit 0; }
if [[ $# == 0 ]]; then
  printf 'Usage: run_safe.sh PROGRAM [ARGUMENT ...]\n' >&2
  exit 2
fi
ym_state=$(systemctl --user show "$ym_unit" --property=ActiveState --value)
ym_pid=$(systemctl --user show "$ym_unit" --property=MainPID --value)
ym_substate=$(systemctl --user show "$ym_unit" --property=SubState --value)
if [[ "$ym_pid" =~ ^[1-9][0-9]*$ || "$ym_state" == activating || "$ym_state" == deactivating ||
      ( "$ym_state" == active && "$ym_substate" != exited ) ]]; then
  printf 'YM verification already active (PID %s, state %s); no duplicate started.\n' "$ym_pid" "$ym_state"
  exit 0
fi
if [[ $(systemctl --user show "$ym_unit" --property=LoadState --value) == loaded ]]; then
  systemctl --user stop "$ym_unit"
  systemctl --user reset-failed "$ym_unit" 2>/dev/null || true
fi
nohup systemd-run --user --unit="$ym_unit" --remain-after-exit \
  --working-directory="$ym_lean_root" \
  --property=MemoryHigh=12884901888 \
  --property=MemoryMax=13958643712 \
  --property=MemorySwapMax=0 \
  --property=OOMPolicy=stop \
  --property=TasksMax=64 \
  --property=Nice=10 \
  --property="StandardOutput=append:$ym_audits/build.log" \
  --property="StandardError=append:$ym_audits/build.log" \
  --setenv="PATH=$PATH" \
  --setenv=LEAN_NUM_THREADS=1 \
  "$@" > "$ym_audits/launch.log" 2>&1 < /dev/null 9>&- &
ym_launch_pid=$!
wait "$ym_launch_pid"
systemctl --user show "$ym_unit" --property=ActiveState --property=SubState \
  --property=MainPID --property=MemoryHigh --property=MemoryMax --property=MemorySwapMax \
  --property=TasksMax --property=Result --property=ExecMainStatus \
  > "$ym_audits/runtime.properties"
cat -- "$ym_audits/runtime.properties"
printf 'Build log: %s/build.log\n' "$ym_audits"
