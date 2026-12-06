$ErrorActionPreference = "Stop"

$ModelDir = Join-Path $PSScriptRoot "models"
$Url = "https://hf-mirror.com/bartowski/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-IQ4_XS.gguf"

New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
aria2c -x 16 -s 16 -k 1M -d $ModelDir $Url