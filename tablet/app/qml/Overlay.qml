import QtQuick
import QtQuick.Shapes

// The labels over the video, in the video's own rectangle (C++ computes every coordinate, colour and size):
// density heatmaps, outlines (instances, CoLSR boxes, stacks), the heads' points, then the tags on top.
Item {
    clip: true

    Repeater {
        model: backend.heatModel
        delegate: Image {
            x: model.x
            y: model.y
            width: model.w
            height: model.h
            source: model.src
            smooth: true
            cache: false
        }
    }

    Repeater {
        model: backend.shapesModel
        delegate: Shape {
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: model.color
                strokeWidth: model.width
                fillColor: "transparent"
                joinStyle: ShapePath.RoundJoin
                capStyle: ShapePath.RoundCap
                PathMultiline { paths: model.paths }
            }
        }
    }

    Repeater {
        model: backend.dotsModel
        delegate: Rectangle {
            x: model.x
            y: model.y
            width: model.d
            height: model.d
            radius: model.r
            color: model.fill
            border.color: model.border
            border.width: model.borderWidth
        }
    }

    Repeater {
        model: backend.tagsModel
        delegate: Rectangle {
            x: model.x
            y: model.y
            width: model.w
            height: model.h
            radius: model.radius
            color: model.bg
            border.color: model.color
            border.width: model.bw
            Text {
                anchors.centerIn: parent
                text: model.text
                color: model.textColor
                font.pixelSize: model.fontSize
                font.weight: model.weight
            }
        }
    }
}
