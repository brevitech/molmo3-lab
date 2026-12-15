# Build patched llama-mtmd-cli (ggml-org/llama.cpp @ 4fc4ec554 + patches/molmo3-port.patch) on Windows.
# Requires: git, cmake, and Visual Studio C++ Build Tools (plus CUDA Toolkit if building with -DGGML_CUDA=ON).
param(
    [string]$CMakeArgs = "-DGGML_NATIVE=ON"
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$TargetDir = Join-Path $RootDir "llama.cpp-molmo3"
$ModelsDir = Join-Path $RootDir "models"
$PatchUrl = "https://huggingface.co/brevitech/molmo3-4b-gguf/resolve/main/patches/molmo3-port.patch"
$PatchFile = Join-Path $ModelsDir "molmo3-port.patch"

New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null
if (-not (Test-Path $PatchFile)) {
    Write-Host "==> Downloading molmo3-port.patch from brevitech/molmo3-4b-gguf..."
    Invoke-WebRequest -Uri $PatchUrl -OutFile $PatchFile
}

if (-not (Test-Path $TargetDir)) {
    Write-Host "==> Cloning ggml-org/llama.cpp..."
    git clone --filter=blob:none https://github.com/ggml-org/llama.cpp $TargetDir
}

Push-Location $TargetDir
git checkout 4fc4ec554
git -c user.name="molmo3-lab" -c user.email="builder@localhost" am $PatchFile

Write-Host "==> Building llama-mtmd-cli ($CMakeArgs)..."
cmake -B build $CMakeArgs.Split(" ")
cmake --build build --config Release --target llama-mtmd-cli -j
Pop-Location

Write-Host ""
Write-Host "Done! Binary built inside $TargetDir\build\bin\Release\llama-mtmd-cli.exe"
Write-Host "MOLMO3 LAB detects it automatically, or set `$env:MOLMO3_LLAMA_MTMD_CLI."
