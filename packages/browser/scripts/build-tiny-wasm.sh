#!/bin/sh
# Offline build. Requires rustc with wasm32-unknown-unknown already installed.
# Both bridges link dkaraush/tinyasr (Apache-2.0) from the same verified copy.
set -eu
export LC_ALL=C

case ${1:-} in
    tinyasr|tinylid) target=$1; shift ;;
    *) exit 2 ;;
esac
if [ "$#" -ne 2 ] || [ ! -f "$1/src/lib.rs" ]; then
    echo "Usage: sh build-$target.sh /path/to/tinyasr /path/to/$target.wasm" >&2
    exit 2
fi
case $2 in
    *.wasm) ;;
    *) echo "Output path must end in .wasm" >&2; exit 2 ;;
esac
if [ -L "$2" ] || { [ -e "$2" ] && [ ! -f "$2" ]; }; then
    echo "Expected a regular output file" >&2
    exit 2
fi

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$@"
    else
        shasum -a 256 "$@"
    fi
}

# The old GPL revision has the same src/ tree. Check LICENSE independently.
revision=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
license=cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30
source_manifest=47d35f0e606e414104a9d249dba99cc15c35fc46922544ad4a499fce8c7102c8
# eaRS changes only the optional TinyPar test fixture path (see vendor/tinyasr/PROVENANCE.md).
ears_manifest=cc9c4e0200e0ad13fb20b35b0c18424876f0eef8bd55366fc7207cf114113a2b
if [ -L "$1/src" ] || [ -L "$1/LICENSE" ] || [ ! -f "$1/LICENSE" ]; then
    echo "Expected src/ and LICENSE from dkaraush/tinyasr $revision." >&2
    exit 1
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/ears-$target.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 1' HUP INT TERM
cp -RP "$1/src" "$work/src"
cp "$1/LICENSE" "$work/LICENSE"
cp "$(dirname "$0")/build-$target.rs" "$work/bridge.rs"
if [ "$target" = tinyasr ]; then
    node "$(dirname "$0")/generate-tinyasr.mjs" --rust > "$work/catalog.rs"
fi

(
    cd "$work"
    find src \( ! -type f ! -type d \) -o -name '*[!a-z_0-9.]*' > invalid
    if [ -s invalid ]; then
        echo "Expected only regular TinyASR source files" >&2
        exit 1
    fi
    find src -type f -print > files
    sort -o files files
    while IFS= read -r file; do
        sha256 "$file"
    done < files > manifest
    actual=$(sha256 manifest | cut -d ' ' -f 1)
    if [ "$(sha256 LICENSE | cut -d ' ' -f 1)" != "$license" ] || \
       { [ "$actual" != "$source_manifest" ] && [ "$actual" != "$ears_manifest" ]; }; then
        echo "TinyASR source or LICENSE mismatch. Use dkaraush/tinyasr $revision." >&2
        exit 1
    fi

    # No Cargo scripts, dependency resolution or WASI. Full LTO drops unused code.
    set -- --edition 2024 --target wasm32-unknown-unknown -C target-feature=+simd128 \
        -C opt-level=3 -C codegen-units=1 -C panic=abort
    rustc "$@" --crate-name tinyasr --crate-type rlib --cfg 'feature="std"' \
        -C embed-bitcode=yes src/lib.rs
    rustc "$@" --crate-name "ears_$target" --crate-type cdylib \
        -C lto=fat -C strip=symbols --extern tinyasr=libtinyasr.rlib \
        bridge.rs -o "$target.wasm"
)
mv "$work/$target.wasm" "$2"
sha256 "$2"
