set positional-arguments

# Display help
help:
    just -l

# === Build ===

# Debug build
build:
    cargo build

# Release build
build-release:
    cargo build --release

# Check compilation without building
check:
    cargo check --all-features

# Cohere Redux integration tests; no model download.
test-cohere-redux:
    cargo test --locked --no-default-features --features cohere-redux --lib server::
    uv run --python 3.12 --script tools/cohere-redux-sidecar/redux.py --self-test

# Ordinary builds select the pinned repaired runtime through Cargo's local patch.
check-moonshine-vendor:
    CARGO_BUILD_JOBS=2 cargo check --locked --features moonshine

test-moonshine-vendor:
    CARGO_BUILD_JOBS=2 cargo test --locked --features moonshine --test moonshine_vendor_contract --test moonshine_build_support
    CARGO_BUILD_JOBS=2 cargo test --locked --features moonshine --lib server::moonshine
    uv run --no-project python -m unittest discover -s scripts -p test_moonshine_runtime_install.py
    cd packages/browser && bun test tests/runtime.test.js

# Offline, explicit-model segmentation A/B; never changes live settings.
compare-moonshine-segmentation model wav profile="current":
    cargo run --locked --features moonshine --example moonshine-segmentation-compare -- --model "$1" --wav "$2" --profile "$3"

# Keep qualification builds separate from a binary pinned by a live recipe.
qualify-moonshine-segmentation:
    CARGO_TARGET_DIR=target/segmentation-qualification CARGO_BUILD_JOBS=2 cargo check --locked --features moonshine --example moonshine-segmentation-compare
    CARGO_TARGET_DIR=target/segmentation-qualification CARGO_BUILD_JOBS=2 cargo test --locked --features moonshine --example moonshine-segmentation-compare
    CARGO_TARGET_DIR=target/segmentation-qualification CARGO_BUILD_JOBS=2 cargo build --locked --release --features moonshine --example moonshine-segmentation-compare

# Optional management pairing/auth: synthetic HTTPS only, no models or microphone.
management-test:
    cargo check --locked --all-targets
    cargo test --locked --lib management:: -- --test-threads=2
    cargo test --locked --bin ears management_cli::
    cargo test --locked --test management_cli

# eaRS companion UI unit tests
ui-test:
    cargo test -p ears-ui --locked

# Approved r3 geometry/interactions plus shared wake-intent and identity seams
ui-settings-receiver-test:
    cargo check --all-targets --features client-vad --locked
    cargo test -p ears-ui --locked
    cargo test --lib --features client-vad --locked wake_settings
    cargo test --lib --features client-vad --locked config_edit
    cargo test --lib --features client-vad --locked dictation::engine::recognizer_tests
    cargo test --test wake_toggle_cli --features client-vad --locked

# Headless font/CLI contract checks; no engine, event loop or native windows
ui-presentation-check:
    cargo build --locked -p ears-ui
    bash scripts/check_overlay_presentation.sh target/debug/ears-ui

# macOS synthetic native animation and reduced-motion regression
ui-preview-test:
    apps/ears-ui/scripts/check-parametric-preview.sh

# macOS native pointer routing; build first, use an unlocked desktop with existing event permission
ui-input-test binary="target/debug/ears-ui":
    swift scripts/probe_overlay_hit_test.swift "{{binary}}"
    swift scripts/probe_overlay_hit_test.swift "{{binary}}" --click-through
    swift scripts/probe_overlay_hit_test.swift "{{binary}}" --expanded
    swift scripts/probe_overlay_hit_test.swift "{{binary}}" --word
    swift scripts/probe_overlay_hit_test.swift "{{binary}}" --word --floating
    swift scripts/probe_overlay_hit_test.swift "{{binary}}" --word --floating --click-through

# Read-only numeric motion observation of an OWNED synthetic preview; never posts input
ui-cursor-motion-probe pid seconds="7":
    swift scripts/probe_preview_motion.swift "$1" "$2"

ui-cursor-motion-check before after hz="60":
    bun scripts/check_preview_motion.ts "$1" "$2" "$3"

ui-cursor-motion-test: ui-test
    bun test scripts/check_preview_motion.test.ts

# === Code Quality ===

# Format code
fmt:
    cargo fmt -- --config imports_granularity=Item

# Auto-fix lint warnings
fix *args:
    cargo clippy --fix --all-features --tests --allow-dirty "$@"

# Run linter
clippy:
    cargo clippy --all-features --tests "$@"

# Alias for clippy
lint:
    just clippy

# === Desktop candidates (no publication or implicit app launch) ===

# Uses an immutable git archive, never dirty/shared Cargo changes
# Example: just desktop-build <full-commit> /absolute/new/output
desktop-build revision out jobs="2":
    bun scripts/release/build.ts --source-commit "$1" --out "$2" --jobs "$3"

desktop-runtime platform out:
    bun scripts/release/runtime.ts --platform "$1" --out "$2"

desktop-policy-test:
    bun test scripts/release
    cargo check --locked --manifest-path tools/desktop-installer/Cargo.toml
    cargo test --locked --manifest-path tools/desktop-installer/Cargo.toml -- --nocapture

# Apple Keychain profile stays local; this does not publish the resulting DMG
desktop-macos-package bin runtime revision out profile:
    bun scripts/release/macos.ts --bin-dir "$1" --ort-archive "$2" --source-commit "$3" --out "$4" --notary-profile "$5"

desktop-macos-install app trusted_cdhash:
    bash scripts/release/install-macos.sh --app "$1" --app-cdhash "$2"

desktop-macos-rollback:
    bash scripts/release/install-macos.sh --rollback

desktop-macos-uninstall:
    bash scripts/release/install-macos.sh --uninstall

# === Legacy source/CLI installation (not the desktop release workflow) ===

install:
    #!/usr/bin/env bash
    set -euo pipefail
    
    echo "eaRS Smart Installation"
    echo "======================="
    echo ""
    
    # Show active toolchain if rustup is available
    if command -v rustup &>/dev/null; then
        rustup show active-toolchain
    else
        echo "rustup not found, checking cargo..."
        cargo --version || { echo "Error: cargo not found"; exit 1; }
    fi
    
    # Detect OS
    OS_TYPE="unknown"
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        OS_TYPE="linux"
        echo "Detected OS: Linux"
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        OS_TYPE="macos"
        echo "Detected OS: macOS"
    elif [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" ]]; then
        OS_TYPE="windows"
        echo "Detected OS: Windows"
    else
        echo "Warning: Unknown OS type: $OSTYPE"
    fi
    
    # For Linux, detect distribution and set environment variables
    if [[ "$OS_TYPE" == "linux" ]]; then
        # Check if Arch Linux
        if command -v pacman &>/dev/null; then
            echo "Detected: Arch Linux"
            IS_ARCH=true
        else
            IS_ARCH=false
        fi
        
        # Check if Wayland/Hyprland is running
        if [[ "${XDG_SESSION_TYPE:-}" == "wayland" ]] || [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
            echo "Detected: Wayland session"
            IS_WAYLAND=true
        else
            IS_WAYLAND=false
        fi
        
        # Set CUDA environment variables if on Arch Linux with NVIDIA
        if [[ "$IS_ARCH" == true ]] && command -v nvidia-smi &>/dev/null; then
            echo "Detected: NVIDIA GPU on Arch Linux"
            echo "Setting CUDA environment variables..."
            export PATH=/opt/cuda/bin:$PATH
            export CUDA_ROOT=/opt/cuda
            
            # Auto-detect GPU compute capability
            GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
            echo "GPU: $GPU_NAME"
            
            case "$GPU_NAME" in
                *"RTX 40"*|*"RTX 4"*)
                    export CMAKE_CUDA_ARCHITECTURES=89
                    echo "CUDA architecture: 8.9 (Ada Lovelace)"
                    ;;
                *"RTX 30"*|*"RTX 3"*)
                    export CMAKE_CUDA_ARCHITECTURES=86
                    echo "CUDA architecture: 8.6 (Ampere)"
                    ;;
                *"RTX 20"*|*"RTX 2"*|*"GTX 16"*)
                    export CMAKE_CUDA_ARCHITECTURES=75
                    echo "CUDA architecture: 7.5 (Turing)"
                    ;;
                *)
                    echo "Using default CUDA architecture"
                    ;;
            esac
        fi
        
        # Set Wayland/Hyprland environment variables if needed
        if [[ "$IS_WAYLAND" == true ]]; then
            echo "Setting Wayland-compatible environment variables..."
            export WEBKIT_DISABLE_DMABUF_RENDERER=1
            export GDK_BACKEND=x11
            export WEBKIT_DISABLE_COMPOSITING_MODE=0
            export WEBKIT_ENABLE_MEDIA_STREAM=1
        fi
        
    fi
    
    echo ""
    echo "Fetching dependencies..."
    cargo fetch
    
    echo ""
    echo "Ready to install. Run 'just install-ears' for interactive installation."
    echo "Or use specific install commands:"
    echo "  - just install-ears-cuda    (NVIDIA GPU)"
    echo "  - just install-ears-metal   (macOS Apple Silicon)"
    echo "  - just install-ears-default (CPU only)"

# Check and install system dependencies
check-deps:
    #!/usr/bin/env bash
    set -euo pipefail
    
    echo "Checking system dependencies..."
    
    # Detect OS
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux: kaudio links the system Opus library through pkg-config.
        if ! pkg-config --exists opus 2>/dev/null; then
            echo "⚠ libopus development files not found (Debian: libopus-dev, Fedora: opus-devel, Arch: opus)"
            exit 1
        fi
        echo "✓ Linux build dependencies found"
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS: kaudio's opus dependency should use Homebrew's libopus. If opus is
        # missing, audiopus_sys falls back to its bundled Opus CMake project,
        # which fails with CMake 4 because that upstream project still declares
        # an ancient cmake_minimum_required version.
        if ! command -v brew &> /dev/null; then
            echo "⚠ Homebrew not found. Please install Homebrew, then run: brew install pkg-config opus cmake"
            exit 1
        fi
        missing=()
        for dep in pkg-config opus cmake; do
            if ! brew list "$dep" &> /dev/null; then
                missing+=("$dep")
            fi
        done
        if ((${#missing[@]} > 0)); then
            echo "Installing macOS build dependencies: ${missing[*]}"
            brew install "${missing[@]}"
        else
            echo "✓ macOS build dependencies already installed"
        fi
    elif [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" ]]; then
        echo "✓ Windows detected - no extra system libraries required"
    else
        echo "⚠ Unsupported OS: $OSTYPE"
        exit 1
    fi
    
    echo "✓ All system dependencies checked"

# Run `cargo nextest` since it's faster than `cargo test`, though including
# --no-fail-fast is important to ensure all tests are run.
#
# Run `cargo install cargo-nextest` if you don't have it installed.
test:
    cargo nextest run --no-fail-fast

# Install ears with all features and auto-detected acceleration
install-all:
    #!/usr/bin/env bash
    set -euo pipefail
    
    # First check dependencies
    just check-deps
    
    echo "eaRS Full Installation (All Features)"
    echo "======================================"
    echo ""
    
    # Detect compatible acceleration
    ACCEL_FEATURE=""
    
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux: Check for GPU
        if command -v nvidia-smi &>/dev/null; then
            echo "✓ NVIDIA GPU detected"
            ACCEL_FEATURE="nvidia"
            
            # Set CUDA environment variables for Arch
            if command -v pacman &>/dev/null; then
                export PATH=/opt/cuda/bin:$PATH
                export CUDA_ROOT=/opt/cuda
                
                GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 2>/dev/null || echo "unknown")
                if [[ "$GPU_NAME" != "unknown" ]]; then
                    echo "GPU: $GPU_NAME"
                    case "$GPU_NAME" in
                        *"RTX 40"*|*"RTX 4"*)
                            export CMAKE_CUDA_ARCHITECTURES=89
                            echo "CUDA architecture: 8.9 (Ada Lovelace)"
                            ;;
                        *"RTX 30"*|*"RTX 3"*)
                            export CMAKE_CUDA_ARCHITECTURES=86
                            echo "CUDA architecture: 8.6 (Ampere)"
                            ;;
                        *"RTX 20"*|*"RTX 2"*|*"GTX 16"*)
                            export CMAKE_CUDA_ARCHITECTURES=75
                            echo "CUDA architecture: 7.5 (Turing)"
                            ;;
                    esac
                fi
            fi
        elif lspci 2>/dev/null | grep -i amd | grep -iq vga; then
            echo "✓ AMD GPU detected"
            ACCEL_FEATURE="amd"
        else
            echo "ℹ No GPU acceleration detected, using CPU"
        fi
        
        # Set Wayland environment variables if running Wayland
        if [[ "${XDG_SESSION_TYPE:-}" == "wayland" ]] || [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
            echo "✓ Wayland session detected"
            export WEBKIT_DISABLE_DMABUF_RENDERER=1
            export GDK_BACKEND=x11
            export WEBKIT_DISABLE_COMPOSITING_MODE=0
            export WEBKIT_ENABLE_MEDIA_STREAM=1
        fi
        
        
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS: Check for Apple Silicon
        if [[ $(uname -m) == "arm64" ]]; then
            echo "✓ Apple Silicon detected"
            ACCEL_FEATURE="apple"
        else
            echo "ℹ Intel Mac detected, using CPU"
        fi
        
    elif [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" ]]; then
        # Windows: Check for NVIDIA or suggest DirectML
        if command -v nvidia-smi &>/dev/null; then
            echo "✓ NVIDIA GPU detected"
            ACCEL_FEATURE="nvidia"
        else
            echo "ℹ Using DirectML (Windows GPU acceleration)"
            ACCEL_FEATURE="directml"
        fi
    fi
    
    # Moonshine publishes native bundles for Apple Silicon and Linux x86_64/arm64.
    # Avoid breaking existing install-all on unqualified targets (notably Intel Mac).
    MOONSHINE_SUPPORTED=false
    case "$OSTYPE:$(uname -m)" in
        darwin*:arm64|linux-gnu*:x86_64|linux-gnu*:aarch64|linux-gnu*:arm64) MOONSHINE_SUPPORTED=true ;;
        *) echo "ℹ Moonshine is unavailable for this install-all target; skipping it" ;;
    esac

    # cargo install otherwise builds in a temporary directory; retain the SDK
    # where the Linux runtime helper can find it. Respect an explicit target dir.
    if [[ "$MOONSHINE_SUPPORTED" == true ]]; then
        export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
    fi

    # Build feature list with all supported engines and hooks
    FEATURES=("tinyasr" "parakeet-rs" "transcribe-cpp" "hooks")
    if [[ "$MOONSHINE_SUPPORTED" == true ]]; then FEATURES+=("moonshine"); fi

    if [[ -n "$ACCEL_FEATURE" ]]; then
        FEATURES=("$ACCEL_FEATURE" "${FEATURES[@]}")
    fi
    
    FEATURE_STRING=$(IFS=,; echo "${FEATURES[*]}")
    
    echo ""
    echo "Installing with features: $FEATURE_STRING"
    echo ""
    
    # Allow user to confirm or override
    read -rp "Proceed with installation? [Y/n/custom]: " choice
    case "${choice:-y}" in
        [Yy]|"")
            cargo install --locked --path . --force --features "$FEATURE_STRING"
            ;;
        [Cc]*)
            echo ""
            echo "Available acceleration options:"
            echo "  1) nvidia    (CUDA)"
            echo "  2) apple     (Metal/CoreML)"
            echo "  3) amd       (ROCm)"
            echo "  4) directml  (Windows)"
            echo "  5) none      (CPU only)"
            read -rp "Select acceleration [1-5]: " accel_choice
            
            case "${accel_choice:-1}" in
                1) ACCEL_FEATURE="nvidia" ;;
                2) ACCEL_FEATURE="apple" ;;
                3) ACCEL_FEATURE="amd" ;;
                4) ACCEL_FEATURE="directml" ;;
                5) ACCEL_FEATURE="" ;;
                *) echo "Invalid choice, using auto-detected"; ;;
            esac
            
            FEATURES=("tinyasr" "parakeet-rs" "transcribe-cpp" "hooks")
            if [[ "$MOONSHINE_SUPPORTED" == true ]]; then FEATURES+=("moonshine"); fi
            if [[ -n "$ACCEL_FEATURE" ]]; then
                FEATURES=("$ACCEL_FEATURE" "${FEATURES[@]}")
            fi
            FEATURE_STRING=$(IFS=,; echo "${FEATURES[*]}")
            
            echo "Installing with features: $FEATURE_STRING"
            cargo install --locked --path . --force --features "$FEATURE_STRING"
            ;;
        *)
            echo "Installation cancelled"
            exit 0
            ;;
    esac

    # On Linux the Moonshine SDK needs its shared libraries beside the binary;
    # the helper is a no-op on macOS.
    if [[ "$MOONSHINE_SUPPORTED" == true ]]; then
        bash ./scripts/install-moonshine-runtime.sh
    fi

    # Companion UI (skipped gracefully when only a headless build is possible)
    if command -v ears-ui >/dev/null 2>&1 || [[ "$OSTYPE" == "darwin"* ]] || [[ -n "${DISPLAY:-}" ]] || [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
        just install-ui
    else
        echo "ℹ No desktop session detected, skipping ears-ui (run 'just install-ui' later)"
    fi

    echo ""
    echo "✓ Installation complete!"
    echo "Installed binaries: ears, ears-server, ears-dictation, ears-ui"

# Install the ears-ui companion app (dictation island, tray, settings; macOS/Win no extra deps, Linux needs Wayland/X11; first GPUI build is slow)
install-ui:
    #!/usr/bin/env bash
    set -euo pipefail

    echo "Installing ears-ui (GPUI companion UI)…"
    cargo install --locked --path apps/ears-ui --force
    echo "✓ ears-ui installed."
    echo "  On macOS, grant the binary Accessibility + Input Monitoring (typing)" 
    echo "  and Microphone (capture) under System Settings → Privacy & Security."
    echo "  Run it with: ears-ui [--settings] [--no-overlay]"

# Install ears with interactive feature selection (checks dependencies first)
install-ears:
    #!/usr/bin/env bash
    set -euo pipefail
    
    # First check dependencies
    just check-deps
    
    # Detect OS and set environment variables
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Check if Arch Linux with NVIDIA
        if command -v pacman &>/dev/null && command -v nvidia-smi &>/dev/null; then
            echo "Setting CUDA environment variables for Arch Linux..."
            export PATH=/opt/cuda/bin:$PATH
            export CUDA_ROOT=/opt/cuda
            
            # Auto-detect GPU compute capability
            GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 2>/dev/null || echo "unknown")
            if [[ "$GPU_NAME" != "unknown" ]]; then
                case "$GPU_NAME" in
                    *"RTX 40"*|*"RTX 4"*)
                        export CMAKE_CUDA_ARCHITECTURES=89
                        ;;
                    *"RTX 30"*|*"RTX 3"*)
                        export CMAKE_CUDA_ARCHITECTURES=86
                        ;;
                    *"RTX 20"*|*"RTX 2"*|*"GTX 16"*)
                        export CMAKE_CUDA_ARCHITECTURES=75
                        ;;
                esac
            fi
        fi
        
        # Set Wayland environment variables if running Wayland
        if [[ "${XDG_SESSION_TYPE:-}" == "wayland" ]] || [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
            echo "Setting Wayland-compatible environment variables..."
            export WEBKIT_DISABLE_DMABUF_RENDERER=1
            export GDK_BACKEND=x11
            export WEBKIT_DISABLE_COMPOSITING_MODE=0
            export WEBKIT_ENABLE_MEDIA_STREAM=1
        fi
        
    fi
    
    # Run the interactive install script
    ./scripts/install-ears.sh

# Install ears with specific features (e.g., just install-ears-features "nvidia,parakeet-rs")
# Available features: nvidia, apple, amd, directml, tinyasr, parakeet-rs, transcribe-cpp, moonshine, hooks
# Combine multiple features with commas: "nvidia,parakeet-rs" or "apple,parakeet-rs,transcribe-cpp,hooks"
install-ears-features features:
    #!/usr/bin/env bash
    set -euo pipefail
    
    # First check dependencies
    just check-deps
    
    # Detect OS and set environment variables
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Check if Arch Linux with NVIDIA
        if command -v pacman &>/dev/null && command -v nvidia-smi &>/dev/null; then
            export PATH=/opt/cuda/bin:$PATH
            export CUDA_ROOT=/opt/cuda
            
            GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 2>/dev/null || echo "unknown")
            if [[ "$GPU_NAME" != "unknown" ]]; then
                case "$GPU_NAME" in
                    *"RTX 40"*|*"RTX 4"*) export CMAKE_CUDA_ARCHITECTURES=89 ;;
                    *"RTX 30"*|*"RTX 3"*) export CMAKE_CUDA_ARCHITECTURES=86 ;;
                    *"RTX 20"*|*"RTX 2"*|*"GTX 16"*) export CMAKE_CUDA_ARCHITECTURES=75 ;;
                esac
            fi
        fi
        
        # Set Wayland environment variables if running Wayland
        if [[ "${XDG_SESSION_TYPE:-}" == "wayland" ]] || [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
            export WEBKIT_DISABLE_DMABUF_RENDERER=1
            export GDK_BACKEND=x11
            export WEBKIT_DISABLE_COMPOSITING_MODE=0
            export WEBKIT_ENABLE_MEDIA_STREAM=1
        fi
        
    fi
    
    cargo install --locked --path . --force --features {{features}}
    case ",{{features}}," in
        *,moonshine,*) bash ./scripts/install-moonshine-runtime.sh ;;
    esac

# Install ears with default features (CPU TinyASR and Parakeet)
install-ears-default:
    #!/usr/bin/env bash
    set -euo pipefail
    
    just check-deps
    
    # Set Linux-specific environment variables
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        if [[ "${XDG_SESSION_TYPE:-}" == "wayland" ]] || [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
            export WEBKIT_DISABLE_DMABUF_RENDERER=1
            export GDK_BACKEND=x11
            export WEBKIT_DISABLE_COMPOSITING_MODE=0
            export WEBKIT_ENABLE_MEDIA_STREAM=1
        fi
    fi
    
    cargo install --locked --path . --force

# Install ears with Metal acceleration (macOS)
install-ears-metal:
    #!/usr/bin/env bash
    set -euo pipefail
    
    just check-deps
    cargo install --locked --path . --force --features apple

# Install ears with CUDA acceleration (NVIDIA)
install-ears-cuda:
    #!/usr/bin/env bash
    set -euo pipefail
    
    just check-deps
    
    # Set CUDA environment variables for Arch Linux
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        if command -v pacman &>/dev/null && command -v nvidia-smi &>/dev/null; then
            export PATH=/opt/cuda/bin:$PATH
            export CUDA_ROOT=/opt/cuda
            
            GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 2>/dev/null || echo "unknown")
            if [[ "$GPU_NAME" != "unknown" ]]; then
                case "$GPU_NAME" in
                    *"RTX 40"*|*"RTX 4"*) export CMAKE_CUDA_ARCHITECTURES=89 ;;
                    *"RTX 30"*|*"RTX 3"*) export CMAKE_CUDA_ARCHITECTURES=86 ;;
                    *"RTX 20"*|*"RTX 2"*|*"GTX 16"*) export CMAKE_CUDA_ARCHITECTURES=75 ;;
                esac
            fi
        fi
        
        if [[ "${XDG_SESSION_TYPE:-}" == "wayland" ]] || [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
            export WEBKIT_DISABLE_DMABUF_RENDERER=1
            export GDK_BACKEND=x11
            export WEBKIT_DISABLE_COMPOSITING_MODE=0
            export WEBKIT_ENABLE_MEDIA_STREAM=1
        fi
        
    fi
    
    cargo install --locked --path . --force --features nvidia

# Install ears with CUDA-accelerated parakeet-rs Nemotron
# (kept under the old recipe name for compatibility)
install-ears-cuda-parakeet:
    #!/usr/bin/env bash
    set -euo pipefail
    
    just check-deps
    
    # Set Linux-specific environment variables
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        if command -v pacman &>/dev/null && command -v nvidia-smi &>/dev/null; then
            export PATH=/opt/cuda/bin:$PATH
            export CUDA_ROOT=/opt/cuda
            
            GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 2>/dev/null || echo "unknown")
            if [[ "$GPU_NAME" != "unknown" ]]; then
                case "$GPU_NAME" in
                    *"RTX 40"*|*"RTX 4"*) export CMAKE_CUDA_ARCHITECTURES=89 ;;
                    *"RTX 30"*|*"RTX 3"*) export CMAKE_CUDA_ARCHITECTURES=86 ;;
                    *"RTX 20"*|*"RTX 2"*|*"GTX 16"*) export CMAKE_CUDA_ARCHITECTURES=75 ;;
                esac
            fi
        fi
        
        if [[ "${XDG_SESSION_TYPE:-}" == "wayland" ]] || [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
            export WEBKIT_DISABLE_DMABUF_RENDERER=1
            export GDK_BACKEND=x11
            export WEBKIT_DISABLE_COMPOSITING_MODE=0
            export WEBKIT_ENABLE_MEDIA_STREAM=1
        fi
        
    fi
    
    cargo install --locked --path . --force --features nvidia,parakeet-rs

# Install ears with parakeet-rs Nemotron streaming engine
# (kept under the old recipe name for compatibility)
install-ears-parakeet:
    #!/usr/bin/env bash
    set -euo pipefail
    
    just check-deps
    
    # Set Linux-specific environment variables
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        if command -v pacman &>/dev/null && command -v nvidia-smi &>/dev/null; then
            export PATH=/opt/cuda/bin:$PATH
            export CUDA_ROOT=/opt/cuda
            
            GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 2>/dev/null || echo "unknown")
            if [[ "$GPU_NAME" != "unknown" ]]; then
                case "$GPU_NAME" in
                    *"RTX 40"*|*"RTX 4"*) export CMAKE_CUDA_ARCHITECTURES=89 ;;
                    *"RTX 30"*|*"RTX 3"*) export CMAKE_CUDA_ARCHITECTURES=86 ;;
                    *"RTX 20"*|*"RTX 2"*|*"GTX 16"*) export CMAKE_CUDA_ARCHITECTURES=75 ;;
                esac
            fi
        fi
        
        if [[ "${XDG_SESSION_TYPE:-}" == "wayland" ]] || [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
            export WEBKIT_DISABLE_DMABUF_RENDERER=1
            export GDK_BACKEND=x11
            export WEBKIT_DISABLE_COMPOSITING_MODE=0
            export WEBKIT_ENABLE_MEDIA_STREAM=1
        fi
        
    fi
    
    cargo install --locked --path . --force --features parakeet-rs

# === Voxtral Realtime sidecar (tools/voxtral-sidecar, docs/voxtral.md) ===

# Python env for the sidecar; macOS arm64 gets the MLX backend
voxtral-sidecar-install:
    uv sync --locked --project tools/voxtral-sidecar --extra mlx --extra vllm

# Explicit model install (about 6 GB into the HF cache); serve never downloads
voxtral-sidecar-fetch-model:
    uv run --locked --project tools/voxtral-sidecar ears-voxtral-sidecar fetch-model

# Is the pinned model installed? Never downloads.
voxtral-sidecar-check-model:
    HF_HUB_OFFLINE=1 uv run --locked --project tools/voxtral-sidecar ears-voxtral-sidecar check-model

# Run a sidecar by hand, e.g. `just voxtral-sidecar-serve unix:/tmp/vx/s.sock`
voxtral-sidecar-serve listen *args:
    HF_HUB_OFFLINE=1 uv run --locked --project tools/voxtral-sidecar ears-voxtral-sidecar serve --listen "{{listen}}" {{args}}

# Protocol + vLLM adapter tests (fake backends; no model, no network)
voxtral-sidecar-test:
    cd tools/voxtral-sidecar && uv run --locked pytest -q

# Rust engine tests: fake sidecar, real WebSocket path, spawned Python sidecar
voxtral-engine-test: voxtral-sidecar-test
    CARGO_BUILD_JOBS=2 cargo check --locked --features voxtral
    CARGO_BUILD_JOBS=2 cargo check --locked --no-default-features --features voxtral
    EARS_VOXTRAL_SIDECAR_BIN="$PWD/tools/voxtral-sidecar/.venv/bin/ears-voxtral-sidecar" CARGO_BUILD_JOBS=2 cargo test --locked --features voxtral --lib server::voxtral

# === Offline ModernBERT adapter experiment (not connected to dictation) ===

modernbert-proof-train data="../slopbert/dataset_example.csv":
    uv run --locked --project experiments/modernbert-hotswap --no-dev experiments/modernbert-hotswap/train_demo.py --data "{{data}}" --steps 4

modernbert-proof-test:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked --project experiments/modernbert-hotswap --no-dev python -m unittest discover -s experiments/modernbert-hotswap -p 'test_*.py' -v

modernbert-proof-bench:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked --project experiments/modernbert-hotswap --no-dev experiments/modernbert-hotswap/bench_swaps.py

# Synthetic voice-intent proof (remote generator only; local training/inference)
modernbert-intent-generate:
    uv run --locked --project experiments/modernbert-hotswap --no-dev experiments/modernbert-hotswap/generate_intent.py

modernbert-intent-train:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked --project experiments/modernbert-hotswap --no-dev experiments/modernbert-hotswap/train_intent.py

modernbert-intent-eval:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked --project experiments/modernbert-hotswap --no-dev experiments/modernbert-hotswap/eval_intent.py

modernbert-intent-compare-all:
    #!/usr/bin/env bash
    set -euo pipefail
    for name in intent_adapter intent_ettin32 intent_ettin68 intent_minilm33_tuned intent_minilm33; do
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked --project experiments/modernbert-hotswap --no-dev \
            experiments/modernbert-hotswap/compare_intent.py \
            --adapter "experiments/modernbert-hotswap/artifacts/$name" \
            --output "experiments/modernbert-hotswap/artifacts/compare-$name.json"
    done

modernbert-dgemma-eval:
    uv run --locked --project experiments/modernbert-hotswap --no-dev experiments/modernbert-hotswap/compare_dgemma.py

modernbert-sys1-eval:
    uv run --locked --project experiments/modernbert-hotswap --no-dev experiments/modernbert-hotswap/compare_sys1.py

modernbert-clm-eval:
    uv run --locked --project experiments/modernbert-hotswap --no-dev experiments/modernbert-hotswap/compare_clm.py

# Bounded speaker-gate software proof; no microphone/model inference.
test-speaker-gate:
    cargo nextest run --no-fail-fast -p eaRS --lib --no-default-features -E 'test(speaker_gate::) | test(dictation::) | test(config::)'

# Compile the optional prepared-voqx adapter without running/loading a model.
check-speaker-gate:
    cargo check -p eaRS --no-default-features
    cargo check -p eaRS --no-default-features --features speaker-voqx
    cargo check -p eaRS --no-default-features --features speaker-fastdiar

# Deterministic phrase/window provider and exact-resampling contracts; no model/microphone.
test-speaker-fastdiar:
    cargo test --locked --no-default-features --features speaker-fastdiar --lib speaker_gate
    cargo test --locked --no-default-features --features speaker-fastdiar --test speaker_gate_fastdiar

# Generated signals only. Caller supplies a compatible ORT_DYLIB_PATH.
test-speaker-fastdiar-model model:
    VOQX_FASTDIAR_MODEL="{{model}}" cargo test --locked --no-default-features --features speaker-fastdiar --test speaker_gate_fastdiar -- --ignored

# Stage a private catalog and separate wake/stop releases; no installation or activation.
wake-pack source out +heads:
    bun scripts/release/wake-pack.ts "$@"

test-wake-pack:
    bun test scripts/release/wake-pack.test.ts

# Metadata-only live wake/history clock links and read-only endpoint report.
test-wake-timing:
    cargo check --locked --all-targets --features client-vad,speaker-fastdiar
    cargo test --locked --features client-vad,speaker-fastdiar --lib dictation::audio_history
    cargo test --locked --features client-vad,speaker-fastdiar --lib dictation::wake
    cargo test --locked --features client-vad,speaker-fastdiar --lib wake_started_utterance_drops_the_phrase
    bun test tools/wake-timing.test.mjs

# Native wake annotation/config/CLI contracts; generated signals only, no microphone.
test-speaker-local:
    cargo check --locked --all-targets --features client-vad,speaker-fastdiar
    cargo test --locked --features client-vad,speaker-fastdiar --lib dictation::wake
    cargo test --locked --features client-vad,speaker-fastdiar --bin ears speaker_cli::
    cargo test --locked --features client-vad,speaker-fastdiar --test wake_speaker_local
    cargo test --locked --features client-vad,speaker-fastdiar --test speaker_gate_fastdiar

# Explicit local graph and trusted ORT_DYLIB_PATH; recognition-only synthetic registry.
test-speaker-local-model model:
    VOQX_FASTDIAR_MODEL="{{model}}" cargo test --locked --features client-vad,speaker-fastdiar --test wake_speaker_local -- --ignored

# Exact shared-capture span through the persistent speaker worker and real CPU graph.
# No default ASR/server features, microphone, private recordings or filtering required.
test-speaker-worker-model model:
    VOQX_FASTDIAR_MODEL="{{model}}" cargo test --locked --no-default-features --features client-vad,speaker-fastdiar --lib real_cpu_worker_annotates_the_exact_shared_capture_span -- --ignored

# Client-side VAD mechanism; no microphone or model required.
test-client-vad:
    cargo check --locked --all-targets --features client-vad
    cargo test --locked --lib --features client-vad

# Explicit-artifact CPU smoke test; caller supplies ORT_DYLIB_PATH.
test-client-vad-model model:
    EARS_TEST_VAD_MODEL="{{model}}" cargo test --locked --lib --features client-vad silero_silence_reset_and_bad_frames -- --ignored

# Read-only offline segmentation preview; no recordings are changed.
preview-client-vad model audio:
    cargo run --locked --example client_vad_segments --features client-vad -- "{{model}}" "{{audio}}"

# Capture inactivity, client loopback WS and ordered server finalization.
# Native acoustic probes stay opt-in; this never opens the microphone.
test-auto-pause:
    cargo check --locked --all-targets --features client-vad,moonshine,parakeet-rs
    cargo test --locked --lib --features client-vad,moonshine,parakeet-rs
    cargo test --locked -p ears-ui --features ears/client-vad,ears/moonshine,ears/parakeet-rs

# Private decision-trace envelope, privacy admission and exact request bytes.
test-command-traces:
    bun test scripts/command_trace.test.ts

# === Maintenance ===

# Clean build artifacts
clean:
    cargo clean

# Update dependencies
update:
    cargo update

# Generate documentation
docs:
    cargo doc --no-deps --open
