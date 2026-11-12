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

    // The list is capped to the room the window really has, so a long one scrolls (a ListView as tall as its rows has nothing to
    // flick, and the rows below the window edge could not be reached). Short lists keep their natural height.
    popup: Popup {
        id: pop
        property real roomBelow: 0          // px free under / over the control, less a margin; measured as the popup opens (fit())
        property real roomAbove: 0
        property bool openUp: false
        readonly property real gapY: 4      // between the control and the popup
        readonly property real windowGap: 24    // kept clear of the window edge (home indicator, rounded corners)
        readonly property real rowMin: 30       // no row is shorter: the list opens upward only if even this many rows do not fit below

        function fit() {
            const top = cb.mapToItem(null, 0, 0).y             // the control's top in the window, wherever its panel is scrolled to
            roomBelow = Math.max(0, cb.Window.height - top - cb.height - gapY - windowGap)
            roomAbove = Math.max(0, top - gapY - windowGap)
            openUp = cb.count * rowMin + topPadding + bottomPadding > roomBelow && roomAbove > roomBelow
        }

        onAboutToShow: fit()

        y: openUp ? -height - gapY : cb.height + gapY
        width: cb.width
        height: Math.min(contentItem.implicitHeight + topPadding + bottomPadding, openUp ? roomAbove : roomBelow)
        padding: 4
        topMargin: 8                        // backstop: Popup slides itself back inside the window if the room changed while it was open
        bottomMargin: 8
        contentItem: ListView {
            clip: true
            interactive: true
            boundsBehavior: Flickable.StopAtBounds
            implicitHeight: contentHeight
            model: cb.delegateModel
            currentIndex: cb.highlightedIndex      // on opening this is the picked row: the list scrolls it into view by itself
            ScrollIndicator.vertical: ScrollIndicator { }
        }
        background: Rectangle { radius: 10; color: Theme.surface; border.color: Theme.line }
    }
}
