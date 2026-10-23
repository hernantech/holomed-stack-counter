import QtQuick
import QtQuick.Controls

// A small option button (one of a row); `active` is set from Python.
Button {
    id: b
    property bool active: false

    hoverEnabled: true
    implicitHeight: 26
    leftPadding: 10
    rightPadding: 10
    contentItem: Text {
        id: label
        text: b.text
        color: Theme.muted
        font.pixelSize: 12
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        states: [
            State { name: "active"; when: b.active; PropertyChanges { target: label; color: Theme.text } },
            State { name: "hover"; when: b.hovered; PropertyChanges { target: label; color: Theme.text } }
        ]
    }
    background: Rectangle {
        id: bg
        radius: 13
        color: "transparent"
        border.color: Theme.line
        states: [
            State { name: "active"; when: b.active; PropertyChanges { target: bg; color: Theme.raised; border.color: Theme.faint } },
            State { name: "hover"; when: b.hovered; PropertyChanges { target: bg; border.color: Theme.faint } }
        ]
        Rectangle { anchors.fill: parent; radius: 13; color: "transparent"; border.color: Theme.accent; border.width: 1; visible: b.visualFocus }
    }
}
