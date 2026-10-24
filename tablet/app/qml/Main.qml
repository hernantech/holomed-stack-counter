import QtQuick
import QtQuick.Controls.Basic

// The window. Everything is in MainView (also rendered offscreen by the desktop --snapshot test).
ApplicationWindow {
    width: 1366
    height: 1024
    visible: true
    title: "Stack counter"
    color: Theme.bg

    MainView {
        objectName: "mainView"
        anchors.fill: parent
    }
}
