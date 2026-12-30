#!/usr/bin/env bash
# Start an ISOLATED eaRS server for ASR baseline runs (history/german-asr-baseline-phase0.md).
#
# usage: scripts/asr_baseline_server.sh <state-dir> <port> [ears server run args...]
#   e.g. scripts/asr_baseline_server.sh /tmp/asrbase/env/main 18775 --engine parakeet-rs \
#          --parakeet-rs-model ~/Models/parakeet-rs/nemotron-3.5-asr-streaming-0.6b-onnx --max-sessions 8
#
# Config, state (pid file), data and the Moonshine/HF_HOME cache live under <state-dir>,
# so the user's own server (default port 8765) and configs are never touched.
# EARS_BIN overrides the binary (default target/release/ears).
set -euo pipefail
if [ $# -lt 2 ]; then
    sed -n '2,10p' "$0"
    exit 2
fi
E=$1
PORT=$2
shift 2
if [ "$PORT" = "8765" ]; then
    echo "refusing port 8765 (the regular eaRS server)" >&2
    exit 2
fi
BIN=${EARS_BIN:-$(cd "$(dirname "$0")/.." && pwd)/target/release/ears}
mkdir -p "$E/cfg" "$E/state" "$E/data" "$E/run"
export XDG_CONFIG_HOME=$E/cfg XDG_STATE_HOME=$E/state XDG_DATA_HOME=$E/data
export HF_HOME=${HF_HOME_OVERRIDE:-$E/hf}
export ORT_DYLIB_PATH=${ORT_DYLIB_PATH:-/opt/homebrew/opt/onnxruntime/lib/libonnxruntime.dylib}
cd "$E/run"
exec "$BIN" server run --bind "127.0.0.1:$PORT" "$@"
