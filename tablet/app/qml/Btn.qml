import QtQuick
import QtQuick.Controls.Basic

// A quiet outlined button.
Button {
    property bool plainText: false
    property int fontPx: 0                            // 0: the default size
    id: b

    hoverEnabled: true
    implicitHeight: 44
    leftPadding: 18
    rightPadding: 18
    contentItem: Text {
        text: b.text
        textFormat: b.plainText ? Text.PlainText : Text.AutoText
        color: Theme.text
        font.weight: Font.Medium
        font.pixelSize: b.fontPx > 0 ? b.fontPx : 14
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
    }
    background: Rectangle {
        id: bg
        radius: 8
        color: "transparent"
        border.color: Theme.faint
        states: [
            State { name: "down"; when: b.down; PropertyChanges { target: bg; color: Theme.raised } },
            State { name: "hover"; when: b.hovered; PropertyChanges { target: bg; color: Theme.surface; border.color: Theme.muted } }
        ]
        Rectangle { anchors.fill: parent; radius: 8; color: "transparent"; border.color: Theme.accent; border.width: 2; visible: b.visualFocus }
    }
}
