#!/bin/bash
#
# qwiki installation script for Arch Linux
#

set -e

echo ""
echo "=========================================="
echo "  qwiki Installation Script"
echo "=========================================="
echo ""

# Check if running on Arch Linux
if ! command -v pacman &> /dev/null; then
    echo "❌ Error: This script is for Arch Linux only"
    exit 1
fi

# Step 1: Install pipx
echo "📦 Step 1: Checking pipx..."
if ! command -v pipx &> /dev/null; then
    echo "   pipx not found. Installing..."
    sudo pacman -S --noconfirm python-pipx
    echo "   ✓ pipx installed"
else
    echo "   ✓ pipx already installed"
fi

# Step 2: Ensure PATH is set up
echo ""
echo "🔧 Step 2: Setting up PATH..."
if ! echo $PATH | grep -q "$HOME/.local/bin"; then
    echo "   Adding ~/.local/bin to PATH..."
    pipx ensurepath
    echo ""
    echo "   ⚠️  IMPORTANT: You need to restart your terminal for PATH changes to take effect!"
    echo "   After restarting, run this script again."
    exit 0
else
    echo "   ✓ PATH is already configured"
fi

# Step 3: Install qwiki
echo ""
echo "🚀 Step 3: Installing qwiki..."
if pipx list | grep -q "package qwiki"; then
    echo "   qwiki already installed. Reinstalling..."
    pipx uninstall qwiki
fi

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pipx install -e "$PROJECT_DIR"
echo "   ✓ qwiki installed"

# Step 4: Verify installation
echo ""
echo "✅ Step 4: Verifying installation..."
if command -v qwiki &> /dev/null; then
    echo "   ✓ qwiki command is available"
    QWIKI_PATH=$(which qwiki)
    echo "   Location: $QWIKI_PATH"
else
    echo "   ❌ qwiki command not found in PATH"
    echo "   Try running: source ~/.bashrc (or restart terminal)"
    exit 1
fi

# Step 5: Show version
echo ""
qwiki --version

# Success!
echo ""
echo "=========================================="
echo "  ✅ Installation Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo ""
echo "  1. Verify configuration:"
echo "     qwiki config"
echo ""
echo "  2. Create the index:"
echo "     qwiki create"
echo ""
echo "  3. Search for documents:"
echo "     qwiki query \"your search term\""
echo ""
echo "  4. Get help:"
echo "     qwiki --help"
echo ""
echo "For detailed documentation, see INSTALL.md"
echo ""
