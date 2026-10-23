import QtQuick
import QtQuick.Controls.Basic

// An on / off switch. C++ sets `checked` and listens for `toggled`.
Switch {
    id: sw

    implicitHeight: 40
    spacing: 8
    contentItem: Text {
        text: sw.text
        color: Theme.text
        font.pixelSize: 15
        leftPadding: 46
        verticalAlignment: Text.AlignVCenter
    }
    indicator: Rectangle {
        id: track
        anchors.verticalCenter: parent.verticalCenter
        anchors.left: parent.left
        implicitWidth: 38
        implicitHeight: 22
        radius: 11
        color: Theme.raised
        border.color: Theme.faint
        states: State {
            name: "on"; when: sw.checked
            PropertyChanges { target: track; color: Theme.accent; border.color: Theme.accent }
            PropertyChanges { target: knob; x: 19; color: "#0c1f1c" }
        }
        Rectangle {
            id: knob
            x: 3
            y: 3
            width: 16
            height: 16
            radius: 8
            color: Theme.muted
            Behavior on x { NumberAnimation { duration: 110 } }
        }
        Rectangle { anchors.fill: parent; anchors.margins: -3; radius: 14; color: "transparent"; border.color: Theme.accent; border.width: 1; visible: sw.visualFocus }
    }
}
