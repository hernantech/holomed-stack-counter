import QtQuick
import QtQuick.Controls.Basic

// A text field. C++ reads `text` when a button is pressed and sets it from the saved settings.
TextField {
    id: f

    implicitHeight: 44
    color: Theme.text
    placeholderTextColor: Theme.faint
    selectionColor: Theme.accent
    font.pixelSize: 16
    leftPadding: 12
    rightPadding: 12
    background: Rectangle {
        id: bg
        radius: 8
        color: Theme.surface
        border.color: Theme.line
        states: State { name: "focus"; when: f.activeFocus; PropertyChanges { target: bg; border.color: Theme.accent } }
    }
}
