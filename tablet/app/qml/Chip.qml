import QtQuick
import QtQuick.Controls.Basic

// A small option button (one of a row); `active` is set from C++.
Button {
    id: b
    property bool active: false
    property int fontPx: 14
    property color fill: "transparent"                // a backing for a chip over the video

    hoverEnabled: true
    implicitHeight: 36
    leftPadding: 10
    rightPadding: 10
    contentItem: Text {
        id: label
        text: b.text
        color: Theme.muted
        font.pixelSize: b.fontPx
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        states: [
            State { name: "active"; when: b.active; PropertyChanges { target: label; color: Theme.text } },
            State { name: "hover"; when: b.hovered; PropertyChanges { target: label; color: Theme.text } }
        ]
    }
    background: Rectangle {
        id: bg
        radius: b.height / 2                           // a pill at any height (18 at the default 36)
        color: b.fill
        border.color: Theme.line
        states: [
            State { name: "active"; when: b.active; PropertyChanges { target: bg; color: Theme.raised; border.color: Theme.faint } },
            State { name: "hover"; when: b.hovered; PropertyChanges { target: bg; border.color: Theme.faint } }
        ]
        Rectangle { anchors.fill: parent; radius: b.height / 2; color: "transparent"; border.color: Theme.accent; border.width: 1; visible: b.visualFocus }
    }
}
