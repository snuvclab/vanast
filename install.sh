#!/bin/sh
# Install Vanast on Linux or macOS. Everything goes into this folder: uv in .uv, Python and the packages in .venv.
set -eu
cd "$(dirname "$0")"
export UV_PYTHON_INSTALL_DIR="$PWD/.uv/python"
[ -x .uv/uv ] || curl -LsSf https://astral.sh/uv/0.14.0/install.sh | UV_UNMANAGED_INSTALL="$PWD/.uv" sh
.uv/uv sync --locked
echo "Installed. Try: .venv/bin/python inference.py --help"
