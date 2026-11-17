import QtQuick
import QtQuick.Controls.Basic

// A tab with an underline when selected.
TabButton {
    id: tb

    hoverEnabled: true
    implicitHeight: 48
    leftPadding: 0
    rightPadding: 0
    width: 72
    contentItem: Text {
        id: label
        text: tb.text
        color: Theme.muted
        font.pixelSize: 16
        horizontalAlignment: Text.AlignLeft
        verticalAlignment: Text.AlignVCenter
        states: [
            State { name: "on"; when: tb.checked; PropertyChanges { target: label; color: Theme.text; font.weight: Font.DemiBold } },
            State { name: "hover"; when: tb.hovered; PropertyChanges { target: label; color: Theme.text } }
        ]
    }
    background: Rectangle {
        color: "transparent"
        Rectangle {
            id: bar
            anchors.bottom: parent.bottom
            width: 28
            height: 2
            radius: 1
            color: "transparent"
            states: State { name: "on"; when: tb.checked; PropertyChanges { target: bar; color: Theme.accent } }
        }
    }
}
