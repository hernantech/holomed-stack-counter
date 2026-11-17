import QtQuick
import QtQuick.Layouts
import QtQuick.Shapes

// One estimate timeline of the Stats tab. StatsView (C++) computes every rectangle, label and the line for this item's size;
// this only draws them: rectangles under the line (plot, grid, the shaded gaps), the line, rectangles over it (dots, bars,
// markers), then the text. The gaps in the line are in the data: nothing is drawn across them.
Item {
    id: root
    property QtObject chart
    property string areaName: ""

    Layout.fillWidth: true
    Layout.preferredHeight: 210

    Item {
        id: area
        objectName: root.areaName
        anchors.fill: parent
        Repeater {
            model: root.chart ? root.chart.back : null
            delegate: Rectangle {
                x: model.x
                y: model.y
                width: model.w
                height: model.h
                color: model.color
                radius: model.radius
                border.width: model.bw
                border.color: model.bc
            }
        }
        Shape {
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: Theme.text
                strokeWidth: 3
                fillColor: "transparent"
                joinStyle: ShapePath.RoundJoin
                capStyle: ShapePath.FlatCap
                PathMultiline { paths: root.chart ? root.chart.paths : [] }
            }
        }
        Repeater {
            model: root.chart ? root.chart.front : null
            delegate: Rectangle {
                x: model.x
                y: model.y
                width: model.w
                height: model.h
                color: model.color
                radius: model.radius
                border.width: model.bw
                border.color: model.bc
            }
        }
        Repeater {
            model: root.chart ? root.chart.labels : null
            delegate: Text {
                x: model.x
                y: model.y
                width: model.w
                text: model.text
                textFormat: Text.PlainText
                color: model.color
                font.pixelSize: model.px
                horizontalAlignment: model.align
                elide: Text.ElideRight
            }
        }
    }
}
