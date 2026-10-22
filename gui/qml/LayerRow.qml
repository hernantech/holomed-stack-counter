import QtQuick
import QtQuick.Layouts

// A layer you can show or hide: a colour key, its name and what it draws, and the switch (named by toggleName).
RowLayout {
    id: row
    property alias toggleName: tg.objectName
    property string title: ""
    property string subtitle: ""
    property color keyA: "transparent"
    property color keyB: "transparent"
    property int keyRadius: 5

    Layout.fillWidth: true
    spacing: 12
    Item {
        Layout.preferredWidth: 26
        Layout.preferredHeight: 20
        Layout.alignment: Qt.AlignTop
        Rectangle { x: 0; y: 3; width: 10; height: 10; radius: row.keyRadius; color: row.keyA }
        Rectangle { x: 14; y: 3; width: 10; height: 10; radius: row.keyRadius; color: row.keyB }
    }
    ColumnLayout {
        Layout.fillWidth: true
        spacing: 2
        Text { text: row.title; color: Theme.text; font.pixelSize: 14 }
        Text { text: row.subtitle; color: Theme.muted; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
    }
    Toggle { id: tg; Layout.alignment: Qt.AlignTop }
}
