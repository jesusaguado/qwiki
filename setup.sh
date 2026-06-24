#!/bin/bash
#
# qwiki installation script
# Supports any system with Python 3 and curl.
#

set -e

echo "qwiki Installation"
echo "=================="

# Step 1: Check pipx
echo ""
echo "Step 1: Checking pipx..."
if ! command -v pipx &>/dev/null; then
    echo "  ERROR: pipx not found. Install it first (https://pipx.pypa.io) and re-run."
    exit 1
fi
echo "  pipx found"

# Step 2: Ensure PATH includes ~/.local/bin
echo ""
echo "Step 2: Checking PATH..."
if ! echo "$PATH" | grep -q "$HOME/.local/bin"; then
    echo "  Adding ~/.local/bin to PATH..."
    pipx ensurepath
    echo ""
    echo "  NOTE: Restart your terminal for PATH changes to take effect, then re-run."
    exit 0
else
    echo "  PATH OK"
fi

# Step 3: Check Ollama
echo ""
echo "Step 3: Checking Ollama..."
if ! command -v ollama &>/dev/null; then
    echo "  ERROR: Ollama not found. Install it first (https://ollama.com/download) and re-run."
    exit 1
fi
echo "  Ollama found"

# Step 4: Install qwiki
echo ""
echo "Step 4: Installing qwiki..."
if pipx list | grep -q "package qwiki"; then
    pipx uninstall qwiki
fi
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pipx install -e "$PROJECT_DIR"
echo "  qwiki installed"

# Step 5: Verify
echo ""
echo "Step 5: Verifying..."
if command -v qwiki &>/dev/null; then
    echo "  qwiki available at: $(which qwiki)"
else
    echo "  ERROR: qwiki not found in PATH. Try restarting your terminal."
    exit 1
fi

echo ""
qwiki --version

echo ""
echo "Done. Next steps:"
echo "  ./setup-db.sh       # bootstrap PostgreSQL via Docker"
echo "  qwiki config show   # check configuration"
echo "  qwiki create        # build the index"
echo "  qwiki --help"
echo ""
