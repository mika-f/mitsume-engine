#!/usr/bin/env bash
# Builds the engine for iOS and generates MitsumeProbe.xcodeproj.
# Usage: MITSUME_NANO_MODEL=<dir> tools/ios-keyboard-probe/build.sh
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../.. && pwd)
export IPHONEOS_DEPLOYMENT_TARGET=26.0
cargo build --release -p mitsume-ggml --lib --target aarch64-apple-ios --target-dir "$root/target/iosdev"
cargo build --release -p mitsume-ggml --lib --target aarch64-apple-ios-sim --target-dir "$root/target/iossim"
mkdir -p build/model
for file in config.json vocab.json lexicon.dict english.dat model.safetensors; do
  cp -c "${MITSUME_NANO_MODEL:?}/$file" build/model/ 2>/dev/null || cp "$MITSUME_NANO_MODEL/$file" build/model/
done
xcodegen generate
