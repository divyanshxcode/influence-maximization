#!/bin/zsh
cd "$(dirname "$0")" || exit 1
export PYTHONDONTWRITEBYTECODE=1
echo "Loading your GLIE-GT model. Keep this window open while running experiments."
exec ../BTP_Phase1_Package/.venv_mac/bin/python server.py
