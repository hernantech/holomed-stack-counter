import QtQuick
import QtQuick.Layouts

// A label on the left, its value on the right; one row per model entry (roles label, value, tint).
ColumnLayout {
    id: kv
    property var model

    Layout.fillWidth: true
    spacing: 7
    Repeater {
        model: kv.model
        delegate: RowLayout {
            Layout.fillWidth: true
            spacing: 16
            Text { text: label; color: Theme.muted; font.pixelSize: 13; Layout.alignment: Qt.AlignTop }
            Text { text: value; color: tint; font.pixelSize: 13; horizontalAlignment: Text.AlignRight; wrapMode: Text.Wrap; Layout.fillWidth: true }
        }
    }
}
