#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REVISION=98f57414ac6e1e9d8141f1a01cae8d4a0f23f21e
REPOSITORY=https://github.com/LeapLabTHU/KL-Free-OPD.git
UPSTREAM="$ROOT/upstream"
PATCH="$ROOT/patches/upstream-eval.patch"

if [[ ! -e "$UPSTREAM" ]]; then
    # Fetch the exact revision instead of depending on the current upstream branch.
    git clone --no-checkout --filter=blob:none "$REPOSITORY" "$UPSTREAM"
    git -C "$UPSTREAM" fetch --no-tags origin "$REVISION"
    git -C "$UPSTREAM" checkout --detach "$REVISION"
fi

if [[ ! -e "$UPSTREAM/.git" || $(git -C "$UPSTREAM" rev-parse HEAD) != "$REVISION" ]]; then
    printf 'Expected the upstream checkout at revision %s in %s\n' "$REVISION" "$UPSTREAM" >&2
    exit 1
fi

if git -C "$UPSTREAM" apply --reverse --check --unidiff-zero "$PATCH" 2>/dev/null; then
    printf 'Upstream evaluator already configured at %s\n' "$REVISION"
else
    git -C "$UPSTREAM" apply --check --unidiff-zero "$PATCH"
    git -C "$UPSTREAM" apply --unidiff-zero "$PATCH"
    printf 'Configured upstream evaluator at %s\n' "$REVISION"
fi
