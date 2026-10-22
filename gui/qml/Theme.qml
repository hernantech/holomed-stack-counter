pragma Singleton
import QtQuick

// Graphite neutrals, warm white text, one accent (scrub teal) used only for live / selected / on.
QtObject {
    readonly property color bg: "#18191b"
    readonly property color surface: "#202225"
    readonly property color raised: "#2a2c30"
    readonly property color line: "#2e3136"
    readonly property color text: "#ecece9"
    readonly property color muted: "#9a9da3"
    readonly property color faint: "#686b71"
    readonly property color accent: "#3fb6a8"
}
