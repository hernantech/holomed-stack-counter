import QtQuick
import QtQuick.Shapes
import HoloTablet

// The stroke layer over the video, on in circle mode (the 20x PTZ camera) and note mode (a tap on an island): a C++ item takes
// one stroke (CircleCapture). In circle mode its points are drawn live and the region that was sent is outlined dashed until it
// fades. Nothing here decides anything: Backend maps the stroke to the source frame and sends it.
CircleCapture {
    id: capture
    visible: backend.ui.strokeLayerOn

    Shape {                                             // the stroke as it is drawn
        visible: backend.ui.circleOn || backend.ui.drawModeOn
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeColor: Theme.accent
            strokeWidth: backend.ui.drawModeOn ? 3 : 4
            fillColor: "transparent"
            joinStyle: ShapePath.RoundJoin
            capStyle: ShapePath.RoundCap
            PathPolyline { path: capture.stroke }
        }
    }

    Shape {                                             // the fitted region, dashed; fades out
        anchors.fill: parent
        opacity: capture.boxOpacity
        preferredRendererType: Shape.CurveRenderer
        Behavior on opacity { NumberAnimation { duration: 450; easing.type: Easing.OutQuad } }
        ShapePath {
            strokeColor: "#ffffff"
            strokeWidth: 3
            strokeStyle: ShapePath.DashLine
            dashPattern: [4, 3]
            fillColor: "transparent"
            joinStyle: ShapePath.MiterJoin
            PathPolyline { path: capture.box }
        }
    }
}
