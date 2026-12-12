#!/bin/bash
# Builds the C library for Apple silicon Macs as build/MitsumeEngineFFI.xcframework (static library, mitsume.h and a
# module map), for Swift packages to use as a binary target: `import MitsumeEngineFFI`.
#
# Usage: scripts/build-apple.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export MACOSX_DEPLOYMENT_TARGET=14.0
# Panic messages name their source files: without this Mac's paths (the user's name and folders), which would
# otherwise be in every app the library is linked into.
sysroot=$(rustc --print sysroot)
RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }--remap-path-prefix=$PWD=/mitsume-engine"
RUSTFLAGS+=" --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"
RUSTFLAGS+=" --remap-path-prefix=$sysroot/lib/rustlib/src/rust=/rust"
export RUSTFLAGS
cargo build --release -p mitsume-ffi --target aarch64-apple-darwin

headers=build/xcframework-headers
rm -rf "$headers" build/MitsumeEngineFFI.xcframework
mkdir -p "$headers"
cp crates/mitsume-ffi/include/mitsume.h "$headers/"
cat > "$headers/module.modulemap" <<'EOF'
module MitsumeEngineFFI {
    header "mitsume.h"
    export *
}
EOF
xcodebuild -create-xcframework -library target/aarch64-apple-darwin/release/libmitsume_ffi.a \
    -headers "$headers" -output build/MitsumeEngineFFI.xcframework >/dev/null
echo "built build/MitsumeEngineFFI.xcframework"
