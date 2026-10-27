import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import HoloGui 1.0

// First-run screen, shown instead of main.qml while the weights the app needs are missing. Declarative only, like main.qml:
// every text and row comes from Python (qt_app.Setup, the `setup` context property) and the buttons are connected on the
// Python side by objectName.
ApplicationWindow {
    width: 860
    height: 820
    minimumWidth: 680
    minimumHeight: 760
    visible: true
    title: "Stack counter: model setup"
    color: Theme.bg

    palette {
        window: Theme.bg
        windowText: Theme.text
        base: Theme.surface
        text: Theme.text
        button: Theme.surface
        buttonText: Theme.text
        highlight: Theme.accent
        highlightedText: "#0c1f1c"
        mid: Theme.line
        placeholderText: Theme.faint
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 32
        spacing: 14

        Text { text: "Setting up models"; color: Theme.text; font.pixelSize: 22; font.weight: Font.DemiBold }
        Text { text: setup.intro; color: Theme.muted; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }

        Divider { Layout.topMargin: 4 }
        Heading { text: "Data folder" }
        TextEdit {
            text: setup.rootPath
            readOnly: true
            selectByMouse: true
            color: Theme.text
            selectionColor: Theme.accent
            selectedTextColor: "#0c1f1c"
            font.pixelSize: 13
            wrapMode: TextEdit.WrapAnywhere
            Layout.fillWidth: true
        }

        Heading { text: setup.missingTitle; Layout.topMargin: 6 }
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 6
            Repeater {
                model: setup.missingModel
                delegate: RowLayout {
                    Layout.fillWidth: true
                    spacing: 16
                    Text { text: label; color: Theme.text; font.pixelSize: 13; Layout.preferredWidth: 270 }
                    Text { text: path; color: Theme.faint; font.pixelSize: 12; elide: Text.ElideMiddle; Layout.fillWidth: true }
                }
            }
        }

        Divider { Layout.topMargin: 4 }
        Heading { text: "Download and install" }
        Text { text: setup.sourcesNote; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
        Rectangle {
            Layout.fillWidth: true
            implicitHeight: cmd.implicitHeight + 20
            radius: 8
            color: Theme.surface
            border.color: Theme.line
            TextEdit {
                id: cmd
                anchors.fill: parent
                anchors.margins: 10
                text: setup.command
                readOnly: true
                selectByMouse: true
                color: Theme.text
                selectionColor: Theme.accent
                selectedTextColor: "#0c1f1c"
                font.pixelSize: 13
                wrapMode: TextEdit.WrapAnywhere
            }
        }
        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            Btn { objectName: "btnFetch"; text: setup.fetchText; enabled: setup.fetchEnabled; opacity: setup.fetchOpacity }
            Btn { objectName: "btnCopy"; text: "Copy command" }
            Btn { objectName: "btnOpen"; text: "Open data folder" }
            Btn { objectName: "btnCheck"; text: "Check again" }
            Item { Layout.fillWidth: true }
            Btn { objectName: "btnQuit"; text: "Quit" }
        }
        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            Rectangle { Layout.preferredWidth: 8; Layout.preferredHeight: 8; radius: 4; color: setup.statusTint }
            Text { text: setup.statusText; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
        }
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 120
            radius: 8
            color: Theme.surface
            border.color: Theme.line
            opacity: setup.logOpacity
            Text {
                anchors.fill: parent
                anchors.margins: 10
                text: setup.logText
                color: Theme.muted
                font.pixelSize: 12
                wrapMode: Text.WrapAnywhere
                verticalAlignment: Text.AlignBottom
                clip: true
            }
        }
    }
}
