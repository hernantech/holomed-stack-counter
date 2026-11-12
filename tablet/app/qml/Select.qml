import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import QtQuick.Shapes

// A drop-down list. C++ sets `currentIndex` and listens for `activated`. Rows come from a model with the roles optLabel,
// optOk (can be picked), optTint (label colour), optNote and optNoteVisible (a small second line), optActive (the running one).
ComboBox {
    property bool plainText: false
    id: cb

    textRole: "optLabel"
    hoverEnabled: true
    implicitHeight: 44
    leftPadding: 12
    rightPadding: 34

    contentItem: Text {
        text: cb.displayText
        textFormat: cb.plainText ? Text.PlainText : Text.AutoText
        color: Theme.text
        font.pixelSize: 16
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }
    indicator: Shape {                      // drawn, not a "▾" glyph: Android's fonts have none (an empty box)
        anchors.verticalCenter: parent.verticalCenter
        anchors.right: parent.right
        anchors.rightMargin: 14
        width: 9
        height: 5
        ShapePath {
            strokeColor: "transparent"
            fillColor: Theme.muted
            startX: 0; startY: 0
            PathLine { x: 9; y: 0 }
            PathLine { x: 4.5; y: 5 }
            PathLine { x: 0; y: 0 }
        }
    }
    background: Rectangle {
        id: bg
        radius: 8
        color: Theme.surface
        border.color: Theme.line
        states: [
            State { name: "open"; when: cb.popup.visible; PropertyChanges { target: bg; border.color: Theme.accent } },
            State { name: "hover"; when: cb.hovered; PropertyChanges { target: bg; border.color: Theme.faint } }
        ]
        Rectangle { anchors.fill: parent; radius: 8; color: "transparent"; border.color: Theme.accent; border.width: 1; visible: cb.visualFocus }
    }

    delegate: ItemDelegate {
        id: d
        width: cb.width - 8
        enabled: optOk
        hoverEnabled: true
        leftPadding: 10
        rightPadding: 10
        topPadding: 7
        bottomPadding: 7
        contentItem: RowLayout {
            spacing: 10
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2
                Text { text: optLabel; textFormat: cb.plainText ? Text.PlainText : Text.AutoText; color: optTint; font.pixelSize: 14; elide: Text.ElideRight; Layout.fillWidth: true }
                Text { visible: optNoteVisible; text: optNote; textFormat: cb.plainText ? Text.PlainText : Text.AutoText; color: Theme.faint; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
            }
            Rectangle { visible: optActive; Layout.preferredWidth: 8; Layout.preferredHeight: 8; radius: 4; color: Theme.accent; Layout.alignment: Qt.AlignVCenter }
        }
        background: Rectangle {
            id: dbg
            radius: 6
            color: "transparent"
            states: State { name: "hover"; when: d.hovered; PropertyChanges { target: dbg; color: Theme.raised } }
        }
    }

    popup: Popup {
        y: cb.height + 4
        width: cb.width
        padding: 4
        contentItem: ListView {
            clip: true
            implicitHeight: contentHeight
            model: cb.delegateModel
            currentIndex: cb.highlightedIndex
        }
        background: Rectangle { radius: 10; color: Theme.surface; border.color: Theme.line }
    }
}
