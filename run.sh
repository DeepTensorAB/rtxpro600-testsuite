#!/usr/bin/env bash
set -e

echo "=== Installing requirements ==="
pip install -r "$(dirname "$0")/requirements.txt"

echo ""
echo "=== Running RTX Pro 6000 Test Suite ==="
python "$(dirname "$0")/rtx_pro_6000_test.py"
