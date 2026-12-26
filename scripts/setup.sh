#!/usr/bin/env bash
# One-time setup for Linux Mint / Ubuntu. Run from the repository root:  bash scripts/setup.sh
set -euo pipefail

cd "$(dirname "$0")/.."

if ! python3 -c "import venv, ensurepip" >/dev/null 2>&1; then
  echo "python3-venv is missing. Run:  sudo apt install python3-venv"
  exit 1
fi

python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e "./engine[dev]"
python scripts/download_model.py || true

echo
echo "Setup finished. Activate the environment in each new terminal with:"
echo "  source .venv/bin/activate"
echo "Then run:  python scripts/check_env.py"
if ! id -nG "$USER" | grep -qw video; then
  echo
  echo "Note: your user is not in the 'video' group. If the camera will not open, run:"
  echo "  sudo usermod -aG video \$USER   (then log out and back in)"
fi
