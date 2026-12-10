#!/usr/bin/env bash
# Run after installing Emscripten per upstream build instructions.
# Use a reviewed sherpa-onnx checkout with build-wasm-simd-web.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SHERPA="$(cd "${1:?usage: scripts/build-wasm.sh /path/to/sherpa-onnx}" && pwd)"
cd "$SHERPA"
git rev-parse HEAD
bash build-wasm-simd-web.sh
DEST="$ROOT/docs/runtime"
mkdir -p "$DEST"
cp build-wasm-simd-web/install/bin/wasm/web/sherpa-onnx-wasm-web.{js,wasm} "$DEST/"
cp wasm/asr/sherpa-onnx-asr.js "$DEST/"
cp LICENSE "$DEST/SHERPA-LICENSE"
git rev-parse HEAD > "$DEST/SHERPA-REVISION"
(cd "$DEST" && sha256sum sherpa-onnx-* > SHA256SUMS)
echo "Serve docs via localhost; select local INT8 model files."
