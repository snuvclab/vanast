# Install Vanast on Windows. Everything goes into this folder: uv in .uv, Python and the packages in .venv.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:UV_UNMANAGED_INSTALL = "$PSScriptRoot\.uv"
$env:UV_PYTHON_INSTALL_DIR = "$PSScriptRoot\.uv\python"
if (-not (Test-Path .uv\uv.exe)) { Invoke-RestMethod https://astral.sh/uv/0.14.0/install.ps1 | Invoke-Expression }
.uv\uv.exe sync --locked
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Installed. Try: .venv\Scripts\python inference.py --help"
