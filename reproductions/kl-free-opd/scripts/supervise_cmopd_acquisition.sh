#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$SCRIPT_DIR/../work/inputs/c-mopd"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"
original_session="${CMOPD_ASSET_SESSION:-}"
max_retries=3

ready() {
    python3 -B - <<'PY'
import json
from pathlib import Path

path = Path("manifest.json")
if not path.is_file():
    raise SystemExit(1)
items = json.loads(path.read_text())
files_ready = all(
    row["verified_sha256"]
    and (asset := Path(row["local_path"])).is_file()
    and asset.stat().st_size == row["bytes"]
    for row in items
)
raise SystemExit(0 if items and files_ready else 1)
PY
}

printf '%s Waiting for the original acquisition session\n' "$(date --iso-8601=seconds)"
while [[ -n "$original_session" ]] && tmux has-session -t "=$original_session" 2>/dev/null; do
    sleep 20
done
for (( attempt=1; attempt<=max_retries; attempt++ )); do
    if ready; then break; fi
    printf '%s Resuming pinned acquisition, attempt %d/%d\n' "$(date --iso-8601=seconds)" "$attempt" "$max_retries"
    if python3 -B "$SCRIPT_DIR/acquire_cmopd_inputs.py" >> acquire.log 2>&1; then break; fi
    sleep "$((attempt * 15))"
done

if ready; then
    printf '%s All original assets verified\n' "$(date --iso-8601=seconds)"
    exit 0
fi
printf '%s Acquisition incomplete after %d resumptions. See acquire.log.\n' "$(date --iso-8601=seconds)" "$max_retries" >&2
exit 1
