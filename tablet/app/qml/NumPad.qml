import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts

// The number pad of an island note (Note mode): a sheet over the video, on the side away from the island. Keys are 88 px
// (a gloved fingertip). Declarative only: every key is found by objectName and handled in Backend (padKey, padSend ...).
Rectangle {
    id: pad
    visible: backend.ui.padVisible
    width: 316
    anchors.top: parent.top
    anchors.bottom: parent.bottom
    anchors.topMargin: backend.ui.bannerTop + 68        // under the chips (and the banner when counts are not fresh)
    anchors.bottomMargin: 12
    x: backend.ui.padOnRight ? parent.width - width - 12 : 12
    radius: 14
    color: "#f2202225"
    border.color: Theme.faint

    MouseArea { anchors.fill: parent }                  // the sheet takes its touches: none reach the video below

    Flickable {                                         // a short tablet scrolls the sheet
        anchors.fill: parent
        anchors.margins: 16
        contentWidth: width
        contentHeight: padColumn.implicitHeight
        clip: true
        boundsBehavior: Flickable.StopAtBounds

        ColumnLayout {
            id: padColumn
            width: parent.width
            spacing: 10

            Text {
                text: backend.ui.padTitle
                textFormat: Text.PlainText
                color: Theme.muted
                font.pixelSize: 16
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
            Rectangle {                                 // the readout
                Layout.fillWidth: true
                Layout.preferredHeight: 96
                radius: 12
                color: Theme.bg
                border.color: Theme.line
                Text {
                    anchors.centerIn: parent
                    text: backend.ui.padReadout
                    color: Theme.text
                    font.pixelSize: 64
                    font.weight: Font.DemiBold
                }
                Text {
                    visible: !backend.ui.padReadout
                    anchors.centerIn: parent
                    text: "Type a number"
                    color: Theme.faint
                    font.pixelSize: 18
                }
            }
            GridLayout {
                columns: 3
                rowSpacing: 10
                columnSpacing: 10
                Layout.alignment: Qt.AlignHCenter
                PadKey { objectName: "padKey7"; text: "7" }
                PadKey { objectName: "padKey8"; text: "8" }
                PadKey { objectName: "padKey9"; text: "9" }
                PadKey { objectName: "padKey4"; text: "4" }
                PadKey { objectName: "padKey5"; text: "5" }
                PadKey { objectName: "padKey6"; text: "6" }
                PadKey { objectName: "padKey1"; text: "1" }
                PadKey { objectName: "padKey2"; text: "2" }
                PadKey { objectName: "padKey3"; text: "3" }
                PadKey { objectName: "padClear"; text: "Clear"; fontPx: 18 }
                PadKey { objectName: "padKey0"; text: "0" }
                PadKey { objectName: "padCancel"; text: "Cancel"; fontPx: 18 }
            }
            Chip {                                      // Send: apart from the digits, wide, in the accent
                objectName: "padSend"
                text: "Send"
                fontPx: 26
                implicitHeight: 88
                Layout.fillWidth: true
                enabled: backend.ui.padCanSend
                active: backend.ui.padCanSend
                activeBorder: Theme.accent
                activeText: Theme.accent
                fill: Theme.surface
            }
            Btn {                                       // the island has a note: drop it
                objectName: "padRemove"
                visible: backend.ui.padHasNote
                text: "Remove note"
                Layout.fillWidth: true
                implicitHeight: 56
            }
        }
    }
}
