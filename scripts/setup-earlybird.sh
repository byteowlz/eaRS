#!/bin/bash
# Explicit, one-time installation into a fresh user-selected directory.
set -euo pipefail
umask 077
if [[ $# != 1 || $1 != /* || -e $1 || -L $1 ]]; then
    echo "Usage: bash scripts/setup-earlybird.sh <new absolute directory>" >&2
    exit 2
fi
root=$1
revision=b24d6bd6b92ab2a0ef31e438b775662d495c0860
url="https://huggingface.co/sahilmahendrakar/Earlybird-29M/resolve/$revision"
mkdir -p "$(dirname "$root")"
mkdir "$root" "$root/model"
uv venv --python 3.12 "$root/venv"
uv pip install --only-binary :all: --python "$root/venv/bin/python" \
    torch==2.16.0 transformers==5.27.1 numpy==2.5.5 safetensors==0.8.0
for file in earlybird.py earlybird.safetensors config.json generation_config.json \
    tokenizer.json tokenizer_config.json LICENSE NOTICE; do
    curl -fsSL --proto '=https' --retry 2 --max-time 120 \
        "$url/$file" --output "$root/model/$file"
done
echo "Installed local Earlybird assets under $root"
