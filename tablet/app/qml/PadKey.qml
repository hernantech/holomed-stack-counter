import QtQuick

// A key of the note's number pad: round, 88 px (a gloved fingertip), bright text.
Chip {
    fontPx: 34
    implicitWidth: 88
    implicitHeight: 88
    fill: Theme.surface
    active: true
    activeBorder: Theme.faint
}
