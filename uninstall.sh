#!/usr/bin/env bash
# Unveil - remove the Linux install.
#   bash uninstall.sh          remove the program, its Python environment and launchers
#   bash uninstall.sh --all    also remove settings, queue, looks, thumbnails and logs
# Your photos, cleaned files and their _cleaned_history files are never touched.
set -euo pipefail
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
APP="$DATA/unveil"
CFG="${XDG_CONFIG_HOME:-$HOME/.config}/ir-hotpixel-cleaner"

rm -f "$HOME/.local/bin/unveil" "$HOME/.local/bin/unveil-self-test" "$DATA/applications/unveil.desktop" "$DATA/icons/hicolor/256x256/apps/unveil.png"
# ir-hotpixel-fix is shared with the old IR Hotpixel Cleaner: only remove ours
if [[ -f "$HOME/.local/bin/ir-hotpixel-fix" ]] && grep -q "$APP" "$HOME/.local/bin/ir-hotpixel-fix"; then
    rm -f "$HOME/.local/bin/ir-hotpixel-fix"
fi
command -v update-desktop-database >/dev/null && update-desktop-database "$DATA/applications" 2>/dev/null || true
if [[ -d "$APP" ]]; then
    rm -rf "$APP"
    echo "Removed $APP"
fi
if [[ "${1:-}" == "--all" ]]; then
    rm -rf "$CFG"
    echo "Removed settings, looks and logs ($CFG)"
else
    echo "Settings, looks and logs kept in $CFG (run with --all to remove them too)."
fi
echo "Unveil has been removed."
