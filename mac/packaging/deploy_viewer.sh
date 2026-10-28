#!/bin/bash
# Deploy the native helper with only the runtime plugins this viewer uses.
# Qt 6.11 -no-plugins leaves -qmldir scanning enabled but skips qt.conf creation:
# https://github.com/qt/qtbase/blob/v6.11.0/src/tools/macdeployqt/macdeployqt/main.cpp
set -euo pipefail
[ "$#" -eq 4 ] || { echo "usage: deploy_viewer.sh QT_MACOS BUILT_APP HELPER_APP QML_DIR" >&2; exit 2; }
QT="$1"; BUILT="$2"; VIEWER="$3"; QML="$4"
case "$VIEWER" in
    */Contents/Helpers/HoloTablet.app) ;;
    *) echo "deploy_viewer: destination must be Contents/Helpers/HoloTablet.app" >&2; exit 2 ;;
esac
[ -d "$BUILT/Contents" ] || { echo "deploy_viewer: built native app missing: $BUILT" >&2; exit 1; }
mkdir -p "$(dirname "$VIEWER")"
rm -rf "$VIEWER"
ditto "$BUILT" "$VIEWER"
# Never retain SDK-wide or previously deployed plugins from either bundle.
rm -rf "$VIEWER/Contents/PlugIns"
extra=()
for plugin in platforms/libqcocoa.dylib platforms/libqoffscreen.dylib tls/libqsecuretransportbackend.dylib; do
    [ -f "$QT/plugins/$plugin" ] || { echo "deploy_viewer: Qt SDK missing $plugin" >&2; exit 1; }
    mkdir -p "$VIEWER/Contents/PlugIns/$(dirname "$plugin")"
    ditto "$QT/plugins/$plugin" "$VIEWER/Contents/PlugIns/$plugin"
    extra+=("-executable=$VIEWER/Contents/PlugIns/$plugin")
done
mkdir -p "$VIEWER/Contents/Resources"
cat > "$VIEWER/Contents/Resources/qt.conf" <<'EOF'
[Paths]
Plugins = PlugIns
Imports = Resources/qml
QmlImports = Resources/qml
EOF
# Broad plugin deployment adds SQL drivers after QML introduces QtSql; their
# ODBC/Postgres/Mimer dependencies are not needed by this viewer. QML plugins
# and each explicit plugin's linked frameworks are still deployed by Qt.
"$QT/bin/macdeployqt" "$VIEWER" "-qmldir=$QML" -no-plugins -no-codesign -always-overwrite "${extra[@]}"
