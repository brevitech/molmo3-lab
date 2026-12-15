# Cross-platform installer for Windows (PowerShell)
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RootDir

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv..."
    irm https://astral.sh/uv/install.ps1 | iex
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

Write-Host "==> Creating Python 3.12 virtual environment..."
uv venv .venv --python 3.12

Write-Host "==> Installing Python dependencies..."
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

if ((Get-Command npm -ErrorAction SilentlyContinue) -and (Test-Path "$RootDir\frontend\package.json")) {
    Write-Host "==> Building frontend static assets..."
    Push-Location "$RootDir\frontend"
    npm install
    npm run build
    Pop-Location
} elseif (-not (Test-Path "$RootDir\frontend\dist")) {
    Write-Warning "npm not found and prebuilt frontend\dist is missing."
} else {
    Write-Host "==> Using prebuilt frontend\dist assets (npm not required)."
}

Write-Host ""
Write-Host "Installation complete! Launch MOLMO3 LAB with:"
Write-Host "  .\scripts\run.bat"
Write-Host ""
Write-Host "Note for Windows GGUF backend:"
Write-Host "  Run powershell -ExecutionPolicy Bypass -File scripts\setup_llamacpp.ps1 to compile patched llama-mtmd-cli."
