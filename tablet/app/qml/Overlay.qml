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
                strokeStyle: model.style
                dashPattern: [3, 2]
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
            visible: backend.ui.notGlance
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
                font.strikeout: model.struck
            }
        }
    }

    // a count that changed: its outline and tag light up once and fade (created fresh for each change, C++ clears them)
    Repeater {
        model: backend.pulseModel
        delegate: Item {
            anchors.fill: parent
            NumberAnimation on opacity { from: 1; to: 0; duration: 900; easing.type: Easing.OutCubic }
            Shape {
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: model.color
                    strokeWidth: model.width
                    fillColor: "transparent"
                    joinStyle: ShapePath.RoundJoin
                    PathMultiline { paths: model.paths }
                }
            }
            Rectangle {
                x: model.x
                y: model.y
                width: model.w
                height: model.h
                radius: model.radius
                color: "transparent"
                border.color: model.color
                border.width: 3
                NumberAnimation on scale { from: 1.0; to: 1.6; duration: 900; easing.type: Easing.OutCubic }
            }
        }
    }

    // Glance mode: one big digit per stack, its name and state below, readable across the room
    Repeater {
        model: backend.glanceModel
        delegate: Rectangle {
            visible: backend.ui.glance
            x: model.x
            y: model.y
            width: model.w
            height: model.h
            radius: 18
            color: "#d918191b"
            border.color: model.color
            border.width: 4
            Column {
                anchors.centerIn: parent
                spacing: 2
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: model.digits
                    color: model.textColor
                    font.pixelSize: model.digitPx
                    font.weight: Font.Medium
                    font.strikeout: model.struck
                }
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: model.line
                    color: model.color
                    font.pixelSize: model.linePx
                    font.weight: Font.DemiBold
                }
            }
        }
    }
}
