import QtQuick
import QtQuick.Controls.Basic

// One segment of a segmented control; `active` is set from C++.
Button {
    id: b
    property bool active: false

    hoverEnabled: true
    implicitHeight: 40
    leftPadding: 16
    rightPadding: 16
    contentItem: Text {
        id: label
        text: b.text
        color: Theme.muted
        font.weight: Font.Medium
        font.pixelSize: 15
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        states: [
            State { name: "active"; when: b.active; PropertyChanges { target: label; color: Theme.text } },
            State { name: "hover"; when: b.hovered; PropertyChanges { target: label; color: Theme.text } }
        ]
    }
    background: Rectangle {
        id: bg
        radius: 7
        color: "transparent"
        states: [
            State { name: "active"; when: b.active; PropertyChanges { target: bg; color: Theme.raised } },
            State { name: "hover"; when: b.hovered; PropertyChanges { target: bg; color: Theme.surface } }
        ]
        Rectangle { anchors.fill: parent; radius: 7; color: "transparent"; border.color: Theme.accent; border.width: 1; visible: b.visualFocus }
    }
}
