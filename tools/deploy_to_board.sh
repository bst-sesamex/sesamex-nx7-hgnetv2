#!/usr/bin/env bash
# Push runtime and model packages to an A2000 board over the host's
# authenticated SSH configuration, then build the legacy native demo.
#
# Usage:
#   bash tools/deploy_to_board.sh <board-host> [a2000u|a2000l]
#
# The SSH host must already have a trusted key in known_hosts and a working
# public-key configuration. This helper never accepts or stores a password and
# never disables host-key verification.
set -euo pipefail

BOARD=${1:?usage: deploy_to_board.sh <board-host> [chip]}
CHIP=${2:-}
BOARD_USER=${BOARD_USER:-root}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
REMOTE=/userdata/nx7100-hgnetv2
SSH_TARGET="${BOARD_USER}@${BOARD}"

run_ssh() {
    ssh "$SSH_TARGET" "$@"
}

if [ -z "$CHIP" ]; then
    CHIP=$(run_ssh "grep -qi a2000l /proc/device-tree/compatible /proc/device-tree/model 2>/dev/null && echo a2000l || echo a2000u")
fi
case "$CHIP" in
    a2000u|a2000l) ;;
    *) echo "unsupported chip: $CHIP" >&2; exit 2 ;;
esac

echo "[deploy] board=$SSH_TARGET chip=$CHIP -> $REMOTE"
run_ssh "rm -rf '$REMOTE' && mkdir -p '$REMOTE/model/$CHIP' '$REMOTE/runtime' '$REMOTE/test_data'"

model_archive=$(mktemp "${TMPDIR:-/tmp}/hgnetv2_models_${CHIP}.XXXXXX.tgz")
runtime_archive=$(mktemp "${TMPDIR:-/tmp}/hgnetv2_runtime.XXXXXX.tgz")
trap 'rm -f "$model_archive" "$runtime_archive"' EXIT

tar czf "$model_archive" -C "$REPO/model/$CHIP" .
scp "$model_archive" "$SSH_TARGET:/tmp/hgnetv2_models_${CHIP}.tgz"
run_ssh "tar xzf /tmp/hgnetv2_models_${CHIP}.tgz -C '$REMOTE/model/$CHIP' && rm /tmp/hgnetv2_models_${CHIP}.tgz"

tar czf "$runtime_archive" -C "$REPO" runtime test_data
scp "$runtime_archive" "$SSH_TARGET:/tmp/hgnetv2_runtime.tgz"
run_ssh "tar xzf /tmp/hgnetv2_runtime.tgz -C '$REMOTE' && rm /tmp/hgnetv2_runtime.tgz"

# Native build + smoke test for the legacy demo.
run_ssh "cd '$REMOTE/runtime/cpp' && bash build.sh > /tmp/hgnetv2_build.log 2>&1 && tail -2 /tmp/hgnetv2_build.log"
echo "[deploy] done. On the board:"
echo "  cd $REMOTE/runtime/cpp && sh run_demo.sh $CHIP"
