#!/bin/sh
# Local-only detector build. See build-tiny-wasm.sh for the upstream pins.
exec sh "$(dirname "$0")/build-tiny-wasm.sh" tinylid "$@"
