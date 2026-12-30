# Installing eaRS on Omarchy (Arch Linux)

This guide is specifically for building eaRS on Arch Linux with NVIDIA CUDA support.

## Prerequisites

- Arch Linux (omarchy)
- NVIDIA GPU with drivers installed
- `yay` AUR helper

## Quick Install

Run the automated install script:

```bash
./scripts/install-omarchy.sh
```

This script will:
1. Install CUDA toolkit (if needed)
2. Install cmake (if needed)
3. Detect your GPU and set appropriate CUDA architecture
4. Build eaRS with CUDA support
5. Install binaries to `/usr/local/bin/`

## Manual Installation

If you prefer to install manually:

### 1. Install Dependencies

```bash
# Install CUDA toolkit
sudo pacman -S cuda cmake
```

### 2. Set Environment Variables

```bash
export PATH=/opt/cuda/bin:$PATH
export CUDA_ROOT=/opt/cuda

# Optional: Set CUDA architecture for your GPU
# RTX 40 series (Ada Lovelace):
export CMAKE_CUDA_ARCHITECTURES=89

# RTX 30 series (Ampere):
export CMAKE_CUDA_ARCHITECTURES=86

# RTX 20 series / GTX 16 series (Turing):
export CMAKE_CUDA_ARCHITECTURES=75
```

### 3. Build

```bash
cargo build --release --features cuda
```

### 4. Install

```bash
sudo cp target/release/ears /usr/local/bin/
sudo cp target/release/ears-server /usr/local/bin/
sudo cp target/release/ears-dictation /usr/local/bin/
```

## Troubleshooting

### "nvcc not found" Error

Make sure CUDA is in your PATH:
```bash
export PATH=/opt/cuda/bin:$PATH
which nvcc  # Should show /opt/cuda/bin/nvcc
```

### "Unsupported gpu architecture" Error

This means your GPU architecture isn't compatible with the default settings. Set the correct architecture:

```bash
# Check your GPU compute capability at: https://developer.nvidia.com/cuda-gpus
export CMAKE_CUDA_ARCHITECTURES=<your_compute_capability>
```

### Build Environment Persistence

To make these environment variables permanent, add them to your `~/.bashrc` or `~/.zshrc`:

```bash
echo 'export PATH=/opt/cuda/bin:$PATH' >> ~/.bashrc
echo 'export CUDA_ROOT=/opt/cuda' >> ~/.bashrc
```

## Usage

After installation, you can use eaRS:

```bash
# Basic usage
ears

# Run the WebSocket server
ears-server

# Run dictation mode
ears-dictation
```

For more information, see the main [README.md](../README.md).
