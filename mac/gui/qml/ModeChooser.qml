import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts

// Declarative startup only. Python connects the buttons and launches a fresh
// process; this screen does not import the local counter or check model files.
ApplicationWindow {
    width: 660
    height: 500
    minimumWidth: 560
    minimumHeight: 420
    visible: true
    title: "Holomed Stack Counter"
    color: Theme.bg

    ScrollView {
        id: page
        anchors.fill: parent
        anchors.margins: 32
        contentWidth: availableWidth

        ColumnLayout {
            width: page.availableWidth
            spacing: 16

            Text { text: "Holomed Stack Counter"; color: Theme.text; font.pixelSize: 24; font.weight: Font.DemiBold }
            Text { text: "Choose where counting runs."; color: Theme.muted; font.pixelSize: 15; Layout.fillWidth: true }
            Divider {}
            Btn { objectName: "connectRemote"; text: "Connect to server"; Layout.fillWidth: true }
            Text { text: "View video and counts from a Jetson or H100 server. Pair in the connection screen. No local model download is needed."; color: Theme.muted; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
            Btn { objectName: "runLocal"; text: "Run locally"; Layout.fillWidth: true }
            Text { text: "Use this Mac for counting. Local model setup opens if the required models are missing."; color: Theme.muted; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
            Text { text: launcher.error; color: "#e5736a"; font.pixelSize: 13; wrapMode: Text.WrapAnywhere; Layout.fillWidth: true }
        }
    }
}
