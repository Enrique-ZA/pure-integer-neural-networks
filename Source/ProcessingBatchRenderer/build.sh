#!/usr/bin/env bash
#
# Builds ProcessingBatchRenderer.jar and optionally installs the library into
# the Processing sketchbook.
#
# Usage:
#   ./build.sh                 build only
#   ./build.sh --install       build and copy into ~/sketchbook/libraries
#   PROCESSING_CORE=/path/to/core.jar ./build.sh
#
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"

find_core() {
  if [[ -n "${PROCESSING_CORE:-}" ]]; then
    echo "$PROCESSING_CORE"
    return
  fi

  local candidates=()
  # Processing 4.3+ manual install
  [[ -f "$HOME/processing-4.3/core/library/core.jar" ]] && \
    candidates+=("$HOME/processing-4.3/core/library/core.jar")
  # Snap install (stable) - resources/core/library is what the CLI compiles against
  while IFS= read -r jar; do
    candidates+=("$jar")
  done < <(find /snap/processing/current/opt/processing/lib/app/resources/core/library \
              -maxdepth 1 -name 'core-*.jar' 2>/dev/null | sort -V)

  if [[ ${#candidates[@]} -eq 0 ]]; then
    echo "ERROR: could not locate core.jar. Set PROCESSING_CORE." >&2
    exit 1
  fi
  # Prefer the newest available core (last entry sorted by version).
  printf '%s\n' "${candidates[@]}" | sort -V | tail -n 1
}

core="$(find_core)"
if [[ ! -f "$core" ]]; then
  echo "ERROR: Processing core jar not found at $core" >&2
  exit 1
fi

echo "Using Processing core: $core"
rm -rf build
mkdir -p build/classes library

javac --release 17 -Xlint:all -cp "$core" \
  -d build/classes \
  src/batchrenderer/*.java

jar --create --file library/ProcessingBatchRenderer.jar \
  -C build/classes .

echo "Built: $here/library/ProcessingBatchRenderer.jar"

if [[ "${1:-}" == "--install" ]]; then
  dest="$HOME/sketchbook/libraries/ProcessingBatchRenderer"
  mkdir -p "$dest/library"
  cp library/ProcessingBatchRenderer.jar "$dest/library/"
  cp library.properties "$dest/"
  echo "Installed to: $dest"
fi
