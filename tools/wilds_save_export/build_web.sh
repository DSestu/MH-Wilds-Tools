#!/usr/bin/env bash
# Rebuild the browser version of the save reader into the web interface.
# Needs a C linker, clang for wasm32, `rustup target add wasm32-unknown-unknown`, and the wasm-bindgen CLI in the
# version Cargo.lock has for wasm-bindgen.
# With nix: nix shell nixpkgs#gcc nixpkgs#llvmPackages.clang-unwrapped nixpkgs#llvm nixpkgs#wasm-bindgen-cli -c ./build_web.sh
set -euo pipefail
cd "$(dirname "$0")"
cargo build --release --locked --lib --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --out-name save_reader \
  --out-dir ../../src/MH_Wilds_tools/web/save_reader \
  "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/wilds_save_export.wasm"
