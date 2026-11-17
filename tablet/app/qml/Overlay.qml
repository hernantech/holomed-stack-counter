import QtQuick
import QtQuick.Shapes

// The labels over the video, in the video's own rectangle (C++ computes every coordinate, colour and size):
// density heatmaps, outlines (CoLSR boxes, stack status, then instrument classes), the heads' points and tags.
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

    // Points and outlines share one stacking context; tags stay above all geometry.
    Item {
        id: displayGeometry
        anchors.fill: parent
        Repeater {
            model: backend.shapesModel
            delegate: Shape {
                z: backend.ui.legacyLayersVisible ? 0 : model.drawOrder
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
                z: backend.ui.legacyLayersVisible ? 0 : model.drawOrder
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
    }

    // The operators' freehand ink: over the outlines, under the pills; shown in every mode, Glance too.
    Repeater {
        model: backend.inkModel
        delegate: Shape {
            anchors.fill: parent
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
                textFormat: backend.ui.legacyLayersVisible ? Text.AutoText : Text.PlainText
                color: model.textColor
                font.pixelSize: model.fontSize
                font.weight: model.weight
                font.strikeout: model.struck
            }
        }
    }

    // A changed count tag lights up once and fades. Class contours retain their colors throughout.
    Repeater {
        model: backend.pulseModel
        delegate: Item {
            anchors.fill: parent
            NumberAnimation on opacity { from: 1; to: 0; duration: 900; easing.type: Easing.OutCubic }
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
                    textFormat: backend.ui.legacyLayersVisible ? Text.AutoText : Text.PlainText
                    color: model.textColor
                    font.pixelSize: model.digitPx
                    font.weight: Font.Medium
                    font.strikeout: model.struck
                }
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: model.line
                    textFormat: backend.ui.legacyLayersVisible ? Text.AutoText : Text.PlainText
                    color: model.color
                    font.pixelSize: model.linePx
                    font.weight: Font.DemiBold
                }
            }
        }
    }
}
