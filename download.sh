#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${SCRIPT_DIR}/models"
URL="https://hf-mirror.com/bartowski/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-IQ4_XS.gguf"

mkdir -p "$MODEL_DIR"
aria2c -x 16 -s 16 -k 1M -d "$MODEL_DIR" "$URL"