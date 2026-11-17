import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts

// The action sheet's confirm (the same ui.actionSheet* text) for the tablet's own actions, shown over the video where the
// Pencil is: Clear marks in draw mode. The Count tab's own sheet stays for the server's actions. Buttons are 88 px.
Rectangle {
    visible: backend.ui.actionSheetVisible && backend.ui.actionSheetOnVideo
    anchors.horizontalCenter: parent.horizontalCenter
    anchors.verticalCenter: parent.verticalCenter
    width: 420
    height: confirmColumn.implicitHeight + 32
    radius: 14
    color: "#f2202225"
    border.color: Theme.faint

    MouseArea { anchors.fill: parent }                  // the sheet takes its touches: none reach the video below

    ColumnLayout {
        id: confirmColumn
        anchors.fill: parent
        anchors.margins: 16
        spacing: 12
        Heading { text: backend.ui.actionSheetTitle; textFormat: Text.PlainText; font.pixelSize: 22 }
        Text { text: backend.ui.actionSheetText; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 17; wrapMode: Text.Wrap; Layout.fillWidth: true }
        RowLayout {
            spacing: 12
            Layout.fillWidth: true
            Btn { objectName: "videoActionSend"; text: backend.ui.actionSendLabel; implicitHeight: 88; fontPx: 22; Layout.fillWidth: true }
            Btn { objectName: "videoActionCancel"; text: "Cancel"; implicitHeight: 88; fontPx: 22; Layout.fillWidth: true }
        }
    }
}
