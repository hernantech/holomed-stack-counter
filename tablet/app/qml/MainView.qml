import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import HoloTablet

// Declarative only: no script. Texts, colours and rows come from C++ (backend.ui and the models); every control's
// signal is connected on the C++ side by objectName (Backend::bind).
Item {
    id: view

    Rectangle { anchors.fill: parent; color: Theme.bg }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ------------------------------------------------------------------ header
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 68
            color: Theme.bg
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: Theme.line }
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 20
                anchors.rightMargin: 20
                spacing: 14

                Text { text: "Stack counter"; color: Theme.text; font.pixelSize: 19; font.weight: Font.DemiBold }
                Pane {
                    padding: 3
                    background: Rectangle { color: Theme.surface; radius: 10; border.color: Theme.line }
                    contentItem: RowLayout {
                        spacing: 2
                        Seg { objectName: "pwRun"; text: "Run" }
                        Seg { objectName: "pwPause"; text: "Pause" }
                        Seg { objectName: "pwOff"; text: "Off" }
                    }
                }
                Text { visible: backend.ui.powerVisible; text: backend.ui.powerText; color: backend.ui.powerTint; font.pixelSize: 14; elide: Text.ElideRight; Layout.maximumWidth: 260 }
                Item { Layout.fillWidth: true }
                Rectangle { Layout.preferredWidth: 9; Layout.preferredHeight: 9; radius: 5; color: backend.ui.statusTint }
                Text { text: backend.ui.statusText; color: Theme.muted; font.pixelSize: 14; elide: Text.ElideRight; Layout.maximumWidth: 300 }
                Toggle { objectName: "tgCounter"; text: "Counter" }
                Btn { objectName: "btnGlance"; text: "Glance" }
                Rectangle { visible: backend.ui.recOn; Layout.preferredWidth: 9; Layout.preferredHeight: 9; radius: 5; color: backend.ui.recTint }
                Text { visible: backend.ui.recOn; text: backend.ui.recStatus; color: Theme.muted; font.pixelSize: 14 }
                Btn { objectName: "btnRec"; text: backend.ui.recText }
            }
        }

        // ------------------------------------------------------------------ video + panel
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.margins: 14
            spacing: 18

            Rectangle {
                id: viewport
                objectName: "viewport"
                Layout.fillWidth: true
                Layout.fillHeight: true
                color: "black"
                radius: 8
                clip: true
                // video + labels zoom and pan together; C++ keeps the picture covering the viewport and redraws the labels
                // at a constant on-screen size when a pinch ends
                Item {
                    id: zoomRoot
                    objectName: "zoomRoot"
                    width: viewport.width
                    height: viewport.height
                    VideoItem { objectName: "video"; anchors.fill: parent }
                    Overlay { x: backend.ui.ovX; y: backend.ui.ovY; width: backend.ui.ovW; height: backend.ui.ovH }
                }
                // the video's own gestures are off in a video mode (circle, note, draw): the mode takes the touches instead
                PinchHandler {
                    objectName: "pinch"
                    enabled: backend.ui.videoModeOff
                    target: zoomRoot
                    rotationAxis.enabled: false
                    scaleAxis.minimum: 1
                    scaleAxis.maximum: 8
                }
                DragHandler { objectName: "pan"; target: zoomRoot; enabled: backend.ui.panEnabled }
                WheelHandler { enabled: backend.ui.videoModeOff; target: zoomRoot; property: "scale" }
                TapHandler { objectName: "zoomTap"; enabled: backend.ui.videoModeOff }
                Rectangle {                                     // the takeover: counts that are not fresh say so
                    visible: backend.ui.bannerVisible
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    height: 56
                    color: "#e618191b"
                    border.color: backend.ui.bannerTint
                    border.width: 2
                    Text {
                        anchors.centerIn: parent
                        text: backend.ui.bannerText
                        color: backend.ui.bannerTint
                        font.pixelSize: 22
                        font.weight: Font.DemiBold
                    }
                }
                Column {
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.topMargin: backend.ui.bannerTop
                    anchors.leftMargin: 8
                    anchors.rightMargin: 8
                    spacing: 6
                    Repeater {
                        model: backend.bannersModel
                        delegate: Rectangle {
                            required property string text
                            required property color tint
                            required property color bg
                            width: parent.width
                            height: bannerText.implicitHeight + 20
                            color: bg
                            border.color: tint
                            radius: 8
                            Text { id: bannerText; anchors.fill: parent; anchors.margins: 10; text: parent.text; color: parent.tint; textFormat: Text.PlainText; font.pixelSize: 18; wrapMode: Text.Wrap }
                        }
                    }
                }
                Text {
                    visible: backend.ui.glance
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.bottom: parent.bottom
                    anchors.bottomMargin: 14
                    text: "Estimates · tap anywhere for the controls"
                    color: Theme.muted
                    font.pixelSize: 18
                }
                Circle { objectName: "circle"; anchors.fill: parent }       // circle and note modes: the stroke layer, under the chips
                NumPad {}                                       // note mode: the number pad, on the side away from the island
                VideoConfirm {}                                 // draw mode: Clear marks asks here
                Flow {                                          // chips, 56 px for a Pencil tip or a finger; not in Glance. Right to left,
                    visible: backend.ui.notGlance               // so a narrow tablet wraps the row instead of running off the video
                    layoutDirection: Qt.RightToLeft
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: 12
                    anchors.topMargin: backend.ui.bannerTop + 4  // under the "counts are not fresh" banner (the camera moving pauses them)
                    spacing: 8
                    Chip { objectName: "btnZoomIn"; text: "+"; implicitWidth: 56; implicitHeight: 56; fontPx: 28; fill: "#99000000" }
                    Chip { objectName: "btnZoomReset"; visible: backend.ui.zoomed; text: backend.ui.zoomText; implicitHeight: 56; fontPx: 16; fill: "#99000000" }
                    Chip { objectName: "btnZoomOut"; visible: backend.ui.zoomed; text: "−"; implicitWidth: 56; implicitHeight: 56; fontPx: 28; fill: "#99000000" }
                    Chip { objectName: "btnInkClear"; visible: backend.ui.drawModeOn; text: "Clear"; implicitHeight: 56; fontPx: 16; fill: "#99000000" }
                    Chip { objectName: "btnInkUndo"; visible: backend.ui.drawModeOn; text: "Undo"; implicitHeight: 56; fontPx: 16; fill: "#99000000" }
                    Chip {
                        objectName: "btnDraw"                  // freehand ink: draw on the picture, shared with every tablet
                        visible: backend.ui.inkVisible
                        active: backend.ui.drawModeOn
                        activeBorder: Theme.accent
                        activeText: Theme.accent
                        text: "Draw"
                        implicitHeight: 56
                        fontPx: 16
                        fill: "#99000000"
                    }
                    Chip {
                        objectName: "btnNote"                  // island notes: tap an island, type a number
                        visible: backend.ui.noteVisible
                        active: backend.ui.noteModeOn
                        activeBorder: Theme.accent
                        activeText: Theme.accent
                        text: "Note"
                        implicitHeight: 56
                        fontPx: 16
                        fill: "#99000000"
                    }
                    Chip {
                        objectName: "btnCircle"
                        visible: backend.ui.circleVisible
                        active: backend.ui.circleOn
                        activeBorder: Theme.accent
                        activeText: Theme.accent
                        text: "Circle"
                        implicitHeight: 56
                        fontPx: 16
                        fill: "#99000000"
                    }
                    Chip { objectName: "btnPtzBack"; visible: backend.ui.ptzBackVisible; text: "Back"; implicitHeight: 56; fontPx: 16; fill: "#99000000" }
                    Chip { objectName: "btnPtzStop"; visible: backend.ui.ptzStopVisible; text: "Stop"; implicitHeight: 56; fontPx: 16; fill: "#99000000" }
                    Rectangle {                                 // 20x PTZ: what the camera is doing, in a word
                        visible: backend.ui.ptzStatusVisible
                        width: ptzStatus.implicitWidth + 32
                        height: 56
                        radius: 28
                        color: "#99000000"
                        border.color: Theme.line
                        Text { id: ptzStatus; anchors.centerIn: parent; text: backend.ui.ptzStatusText; textFormat: Text.PlainText; color: backend.ui.ptzStatusTint; font.pixelSize: 16 }
                    }
                    Rectangle {                                 // note and draw mode: what to do, or how many marks there are
                        visible: backend.ui.modeHintVisible
                        width: modeHint.implicitWidth + 32
                        height: 56
                        radius: 28
                        color: "#99000000"
                        border.color: Theme.line
                        Text { id: modeHint; anchors.centerIn: parent; text: backend.ui.modeHintText; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 16 }
                    }
                }
                Text {
                    visible: backend.ui.noVideo
                    anchors.centerIn: parent
                    text: backend.ui.videoNote
                    color: Theme.faint
                    font.pixelSize: 16
                }
            }

            ColumnLayout {
                visible: backend.ui.notGlance
                Layout.fillWidth: false
                Layout.preferredWidth: backend.stats.ui.open ? Math.min(560, view.width * 0.5) : 360     // the Stats tab is wider: it holds charts and lists
                Layout.maximumWidth: backend.stats.ui.open ? Math.min(560, view.width * 0.5) : 360
                Layout.fillHeight: true
                spacing: 0

                TabBar {
                    id: tabs
                    objectName: "tabs"
                    Layout.fillWidth: true
                    background: Rectangle { color: "transparent"; Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: Theme.line } }
                    TabBtn { objectName: "tabCount"; text: "Count" }
                    TabBtn { objectName: "tabLayers"; text: "Layers" }
                    TabBtn { objectName: "tabConnect"; text: "Connect" }
                    TabBtn { objectName: "tabSystem"; text: "System" }
                    TabBtn { objectName: "tabStats"; text: "Stats" }
                }

                StackLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    currentIndex: tabs.currentIndex

                    // ---------------------------------------------------------- Count
                    ScrollView {
                        id: countPage
                        clip: true
                        contentWidth: availableWidth
                        ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                        ColumnLayout {
                            width: countPage.availableWidth
                            spacing: 24
                            Item { Layout.preferredHeight: 4 }
                            ColumnLayout {
                                visible: backend.ui.gHeadlineVisible
                                Layout.fillWidth: true
                                spacing: 4
                                RowLayout {
                                    Layout.fillWidth: true
                                    Text { text: backend.ui.gHeadlineLabel; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 16; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                    Text { text: backend.ui.gHeadlineValue; textFormat: Text.PlainText; color: backend.ui.gHeadlineTint; font.pixelSize: 24; font.weight: Font.DemiBold }
                                }
                                Text { text: backend.ui.gHeadlineNote; visible: backend.ui.gHeadlineNote; textFormat: Text.PlainText; color: backend.ui.gHeadlineTint; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                Layout.maximumWidth: countPage.availableWidth
                                Heading { text: "Estimated counts"; Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight }
                                Chip { objectName: "btnDetails"; text: "Details" }
                            }
                            Text { text: "A decision aid: the two-person count is the record."; color: Theme.faint; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            Text { visible: backend.ui.emptyVisible; text: backend.ui.emptyNote; color: Theme.muted; font.pixelSize: 16; Layout.fillWidth: true; wrapMode: Text.Wrap }
                            ColumnLayout {
                                visible: backend.ui.headlineVisible
                                Layout.fillWidth: true
                                spacing: 6
                                Text { text: backend.ui.headlineLabel; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 18; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                Text { text: backend.ui.headlineValue; textFormat: Text.PlainText; color: backend.ui.headlineTint; font.strikeout: backend.ui.headlineStruck; font.pixelSize: 40; font.weight: Font.DemiBold; Layout.fillWidth: true }
                                Text { text: backend.ui.headlineNote; visible: backend.ui.headlineNote; textFormat: Text.PlainText; color: backend.ui.headlineTint; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            }
                            ColumnLayout {                                  // TOTAL over the islands' counts (TrayVision), above them
                                visible: backend.ui.totalVisible
                                Layout.fillWidth: true
                                spacing: 6
                                Text { text: "TOTAL"; color: Theme.muted; font.pixelSize: 18; font.weight: Font.DemiBold; font.letterSpacing: 1.5; Layout.fillWidth: true }
                                Text { text: backend.ui.totalValue; textFormat: Text.PlainText; color: backend.ui.totalTint; font.strikeout: backend.ui.totalStruck; font.pixelSize: 40; font.weight: Font.DemiBold; Layout.fillWidth: true }
                                Text { text: backend.ui.totalNote; visible: backend.ui.totalNote; textFormat: Text.PlainText; color: backend.ui.totalTint; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            }
                            Repeater {
                                model: backend.stacksModel
                                delegate: RowLayout {
                                    Layout.fillWidth: true
                                    Layout.maximumWidth: countPage.availableWidth
                                    spacing: 16
                                    Text {
                                        text: number
                                        textFormat: backend.ui.legacyLayersVisible ? Text.AutoText : Text.PlainText
                                        color: numberTint
                                        font.pixelSize: 88
                                        font.weight: Font.Normal
                                        font.strikeout: struck
                                        SequentialAnimation on scale {
                                            running: pulse
                                            NumberAnimation { to: 1.18; duration: 150; easing.type: Easing.OutQuad }
                                            NumberAnimation { to: 1.0; duration: 450; easing.type: Easing.InOutQuad }
                                        }
                                    }
                                    ColumnLayout {
                                        Layout.fillWidth: true
                                        Layout.minimumWidth: 0
                                        Layout.alignment: Qt.AlignVCenter
                                        spacing: 5
                                        Text { text: title; textFormat: backend.ui.legacyLayersVisible ? Text.AutoText : Text.PlainText; color: Theme.text; font.pixelSize: 20; font.weight: Font.DemiBold }
                                        Text { visible: backend.ui.showDetails; text: detail; textFormat: backend.ui.legacyLayersVisible ? Text.AutoText : Text.PlainText; color: Theme.muted; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                        Pane {
                                            visible: noteVisible
                                            padding: 0
                                            leftPadding: 10
                                            rightPadding: 10
                                            topPadding: 4
                                            bottomPadding: 4
                                            background: Rectangle { radius: 12; color: noteBg }
                                            contentItem: Text { text: note; textFormat: backend.ui.legacyLayersVisible ? Text.AutoText : Text.PlainText; color: noteTint; font.pixelSize: 14; wrapMode: Text.Wrap }
                                            Layout.fillWidth: true
                                            Layout.minimumWidth: 0
                                        }
                                        Pane {
                                            visible: rangeVisible
                                            padding: 0
                                            leftPadding: 10
                                            rightPadding: 10
                                            topPadding: 4
                                            bottomPadding: 4
                                            background: Rectangle { radius: 12; color: "#3a3123" }
                                            contentItem: Text { text: rangeNote; color: "#e0a84a"; font.pixelSize: 14; wrapMode: Text.Wrap }
                                            Layout.fillWidth: true
                                            Layout.minimumWidth: 0
                                        }
                                    }
                                }
                            }
                            Flow {
                                visible: backend.ui.act0Visible
                                Layout.fillWidth: true
                                spacing: 8
                                Btn { objectName: "actBtn0"; plainText: true; visible: backend.ui.act0Visible; text: backend.ui.act0Label; enabled: backend.ui.act0Enabled }
                                Btn { objectName: "actBtn1"; plainText: true; visible: backend.ui.act1Visible; text: backend.ui.act1Label; enabled: backend.ui.act1Enabled }
                                Btn { objectName: "actBtn2"; plainText: true; visible: backend.ui.act2Visible; text: backend.ui.act2Label; enabled: backend.ui.act2Enabled }
                                Btn { objectName: "actBtn3"; plainText: true; visible: backend.ui.act3Visible; text: backend.ui.act3Label; enabled: backend.ui.act3Enabled }
                                Btn { objectName: "actBtn4"; plainText: true; visible: backend.ui.act4Visible; text: backend.ui.act4Label; enabled: backend.ui.act4Enabled }
                                Btn { objectName: "actBtn5"; plainText: true; visible: backend.ui.act5Visible; text: backend.ui.act5Label; enabled: backend.ui.act5Enabled }
                            }
                            Flow {
                                visible: backend.ui.gAct0Visible
                                Layout.fillWidth: true
                                spacing: 8
                                Btn { objectName: "gActBtn0"; plainText: true; visible: backend.ui.gAct0Visible; text: backend.ui.gAct0Label; enabled: backend.ui.gAct0Enabled }
                                Btn { objectName: "gActBtn1"; plainText: true; visible: backend.ui.gAct1Visible; text: backend.ui.gAct1Label; enabled: backend.ui.gAct1Enabled }
                                Btn { objectName: "gActBtn2"; plainText: true; visible: backend.ui.gAct2Visible; text: backend.ui.gAct2Label; enabled: backend.ui.gAct2Enabled }
                                Btn { objectName: "gActBtn3"; plainText: true; visible: backend.ui.gAct3Visible; text: backend.ui.gAct3Label; enabled: backend.ui.gAct3Enabled }
                            }
                            ColumnLayout {
                                visible: backend.ui.actionSheetVisible && !backend.ui.actionSheetOnVideo
                                Layout.fillWidth: true
                                spacing: 10
                                Heading { text: backend.ui.actionSheetTitle; textFormat: Text.PlainText }
                                Text { text: backend.ui.actionSheetText; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                Field { objectName: "actionField"; visible: backend.ui.actionFieldVisible; placeholderText: backend.ui.actionFieldHint; maximumLength: backend.ui.actionFieldMax; Layout.fillWidth: true }
                                Select { objectName: "actionChoice"; plainText: true; visible: backend.ui.actionChoiceVisible; model: backend.actionChoices; Layout.fillWidth: true }
                                RowLayout {
                                    spacing: 8
                                    Btn { objectName: "actionSend"; text: backend.ui.actionSendLabel }
                                    Btn { objectName: "actionCancel"; text: "Cancel" }
                                }
                            }
                            ColumnLayout {                                  // the operators' notes, newest first (H100 viewer link)
                                visible: backend.ui.notesListVisible
                                Layout.fillWidth: true
                                spacing: 8
                                Heading { text: "Notes" }
                                Repeater {
                                    model: backend.notesModel
                                    delegate: ColumnLayout {
                                        Layout.fillWidth: true
                                        Layout.rightMargin: 12                      // clear of the scroll bar
                                        spacing: 1
                                        RowLayout {
                                            Layout.fillWidth: true
                                            spacing: 8
                                            Text { text: time; color: Theme.faint; font.pixelSize: 13 }
                                            Text { text: title; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 15; elide: Text.ElideRight; Layout.fillWidth: true; Layout.minimumWidth: 0 }
                                            Text { text: value; color: cleared ? Theme.muted : Theme.accent; font.pixelSize: 18; font.weight: Font.DemiBold }
                                        }
                                        Text { text: detail; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 13; elide: Text.ElideRight; Layout.fillWidth: true }
                                    }
                                }
                            }
                            Divider {}
                            Text { text: backend.ui.updateText; color: backend.ui.updateTint; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
                        }
                    }

                    // ---------------------------------------------------------- Layers
                    ScrollView {
                        id: layersPage
                        clip: true
                        contentWidth: availableWidth
                        ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                        ColumnLayout {
                            width: layersPage.availableWidth
                            spacing: 18
                            Item { Layout.preferredHeight: 4 }
                            LayerRow { toggleName: "tgMasks"; title: "Segmentation"; subtitle: "Find the instruments and stacks. Off idles the server's models."; keyA: Theme.accent; keyB: "#e5736a" }
                            LayerRow { toggleName: "tgOverlay"; title: "Overlay"; subtitle: "Instrument outlines, stack status and counts"; keyA: "#3fb6a8"; keyB: "#6a7076" }
                            LayerRow { visible: backend.ui.legacyLayersVisible; toggleName: "tgInstances"; title: "Instruments"; subtitle: "Class-colored outlines and instrument names"; keyA: "#2896ff"; keyB: "#aa6ee6" }
                            LayerRow { visible: backend.ui.legacyLayersVisible; toggleName: "tgBoxes"; title: "Rings"; subtitle: "CoLSR boxes: cyan = a ring, grey = weak"; keyA: "#00ffff"; keyB: "#6e6e6e"; keyRadius: 1 }
                            LayerRow { visible: backend.ui.legacyLayersVisible; toggleName: "tgPoints"; title: "Points"; subtitle: "Where each head places an instrument"; keyA: "#ff8c00"; keyB: "#ff00ff" }
                            LayerRow { visible: backend.ui.legacyLayersVisible; toggleName: "tgHeat"; title: "Density"; subtitle: "The counter's density map"; keyA: "#fca50a"; keyB: "#56106e" }
                            ColumnLayout {
                                visible: backend.ui.dispLayersVisible
                                Layout.fillWidth: true
                                spacing: 18
                                LayerRow { visible: backend.ui.dispLayer0Visible; toggleName: "dispLayer0"; plainText: true; title: backend.ui.dispLayer0Title; subtitle: backend.ui.dispLayer0Note; keyA: Theme.accent; keyB: "transparent" }
                                LayerRow { visible: backend.ui.dispLayer1Visible; toggleName: "dispLayer1"; plainText: true; title: backend.ui.dispLayer1Title; subtitle: backend.ui.dispLayer1Note; keyA: Theme.accent; keyB: "transparent" }
                                LayerRow { visible: backend.ui.dispLayer2Visible; toggleName: "dispLayer2"; plainText: true; title: backend.ui.dispLayer2Title; subtitle: backend.ui.dispLayer2Note; keyA: Theme.accent; keyB: "transparent" }
                                LayerRow { visible: backend.ui.dispLayer3Visible; toggleName: "dispLayer3"; plainText: true; title: backend.ui.dispLayer3Title; subtitle: backend.ui.dispLayer3Note; keyA: Theme.accent; keyB: "transparent" }
                                LayerRow { visible: backend.ui.dispLayer4Visible; toggleName: "dispLayer4"; plainText: true; title: backend.ui.dispLayer4Title; subtitle: backend.ui.dispLayer4Note; keyA: Theme.accent; keyB: "transparent" }
                                LayerRow { visible: backend.ui.dispLayer5Visible; toggleName: "dispLayer5"; plainText: true; title: backend.ui.dispLayer5Title; subtitle: backend.ui.dispLayer5Note; keyA: Theme.accent; keyB: "transparent" }
                                LayerRow { visible: backend.ui.dispLayer6Visible; toggleName: "dispLayer6"; plainText: true; title: backend.ui.dispLayer6Title; subtitle: backend.ui.dispLayer6Note; keyA: Theme.accent; keyB: "transparent" }
                                LayerRow { visible: backend.ui.dispLayer7Visible; toggleName: "dispLayer7"; plainText: true; title: backend.ui.dispLayer7Title; subtitle: backend.ui.dispLayer7Note; keyA: Theme.accent; keyB: "transparent" }
                            }
                            LayerRow { toggleName: "tgAutoGlance"; title: "Glance mode when idle"; subtitle: "After 20 s without a touch: big counts readable from across the room. A tap brings the controls back."; keyA: Theme.accent; keyB: "transparent" }
                            Heading { visible: backend.ui.legacyLayersVisible; text: "Points: minimum confidence" }
                            Flow {
                                visible: backend.ui.legacyLayersVisible
                                Layout.fillWidth: true
                                spacing: 8
                                Chip { objectName: "pChip0"; text: "0.05" }
                                Chip { objectName: "pChip1"; text: "0.1" }
                                Chip { objectName: "pChip2"; text: "0.2" }
                                Chip { objectName: "pChip3"; text: "0.3" }
                                Chip { objectName: "pChip4"; text: "0.5" }
                            }
                            ColumnLayout {                                  // 20x PTZ circle mode: how long the camera takes
                                visible: backend.ui.ptzSettingsVisible
                                Layout.fillWidth: true
                                spacing: 8
                                Heading { text: "Circle zoom time" }
                                Flow {
                                    Layout.fillWidth: true
                                    spacing: 8
                                    Chip { objectName: "ptzDur0"; visible: backend.ui.ptzDur0Visible; text: backend.ui.ptzDur0Label }
                                    Chip { objectName: "ptzDur1"; visible: backend.ui.ptzDur1Visible; text: backend.ui.ptzDur1Label }
                                    Chip { objectName: "ptzDur2"; visible: backend.ui.ptzDur2Visible; text: backend.ui.ptzDur2Label }
                                }
                                Text { text: "How long the 20x camera takes to centre and zoom on a circled region. Slower is gentler."; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            }
                            Heading { text: "Camera"; visible: backend.ui.legacyCameraVisible }
                            Pane {
                                visible: backend.ui.legacyCameraVisible
                                padding: 3
                                background: Rectangle { color: Theme.surface; radius: 10; border.color: Theme.line }
                                contentItem: RowLayout {
                                    spacing: 2
                                    Seg { objectName: "segCam102"; text: "Wide view" }
                                    Seg { objectName: "segCam129"; text: "Zoom" }
                                }
                            }
                            ColumnLayout {
                                visible: backend.ui.portalVisible
                                Layout.fillWidth: true
                                spacing: 12
                                Heading { text: "View feed (this device)" }
                                Flow { Layout.fillWidth: true; spacing: 5
                                    Seg { objectName: "viewRealSense"; text: "RealSense" }
                                    Seg { objectName: "viewPtz5x"; text: "PTZ 5x" }
                                    Seg { objectName: "viewPtz20x"; text: "PTZ 20x" }
                                }
                                Heading { text: "RealSense setup (on the Jetson)" }
                                Flow { Layout.fillWidth: true; spacing: 5
                                    Seg { objectName: "sourceUsb"; text: "USB"; active: backend.ui.sourceSetupUsb }
                                    Seg { objectName: "sourceRtsp"; text: "RTSP camera"; active: backend.ui.sourceSetupRtsp }
                                }
                                ColumnLayout {
                                    visible: backend.ui.sourceSetupUsb
                                    Layout.fillWidth: true
                                    Field { objectName: "sourceSerial"; placeholderText: "USB serial (blank: first device)"; maximumLength: 128; Layout.fillWidth: true; inputMethodHints: Qt.ImhNoAutoUppercase | Qt.ImhNoPredictiveText }
                                    Text { text: "Color profile: width, height, fps. Blank uses 1280 × 720 at 30 fps."; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Field { objectName: "sourceWidth"; placeholderText: "1280"; maximumLength: 4; Layout.fillWidth: true; inputMethodHints: Qt.ImhDigitsOnly }
                                        Field { objectName: "sourceHeight"; placeholderText: "720"; maximumLength: 4; Layout.fillWidth: true; inputMethodHints: Qt.ImhDigitsOnly }
                                        Field { objectName: "sourceFps"; placeholderText: "30 fps"; maximumLength: 3; Layout.fillWidth: true; inputMethodHints: Qt.ImhDigitsOnly }
                                    }
                                }
                                ColumnLayout {
                                    visible: backend.ui.sourceSetupRtsp
                                    Layout.fillWidth: true
                                    Field { objectName: "sourceUrl"; placeholderText: "rtsp://user:password@camera/live"; maximumLength: 4096; echoMode: TextInput.Password; Layout.fillWidth: true; inputMethodHints: Qt.ImhNoAutoUppercase | Qt.ImhNoPredictiveText | Qt.ImhSensitiveData }
                                    Text { text: "Enter a full RTSP URL, including credentials when needed. The URL is saved privately on the Jetson."; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                }
                                Btn { objectName: "saveRealSense"; text: "Save / apply RealSense"; enabled: backend.ui.sourceSetupEnabled }
                                Text { text: backend.ui.sourceSetupStatus; color: backend.ui.sourceSetupTint; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                Text { text: "Saving keeps your current view and forwarding choices. Select RealSense as the priority feed to activate it. An active RealSense feed reconnects when saved."; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                Divider {}
                                Heading { text: "Forwarding (all viewers)" }
                                Flow { Layout.fillWidth: true; spacing: 5
                                    Seg { objectName: "modeSingle"; text: "Single" }
                                    Seg { objectName: "modePriority"; text: "Priority + previews" }
                                    Seg { objectName: "modeAll"; text: "All feeds" }
                                }
                                Text { text: "Each choice applies globally. Switching your view does not change forwarding or inference."; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                Heading { text: "Priority feed" }
                                Flow { Layout.fillWidth: true; spacing: 5
                                    Seg { objectName: "priorityRealSense"; text: "RealSense" }
                                    Seg { objectName: "priorityPtz5x"; text: "PTZ 5x" }
                                    Seg { objectName: "priorityPtz20x"; text: "PTZ 20x" }
                                }
                                Heading { text: "Primary uplink quality" }
                                Flow { Layout.fillWidth: true; spacing: 5
                                    Seg { objectName: "primaryNative"; text: "Native source" }
                                    Seg { objectName: "primary1080p"; text: "1080p · 12 fps" }
                                    Seg { objectName: "primary720p"; text: "720p · 10 fps" }
                                }
                                Heading { text: "Preview uplink quality" }
                                Flow { Layout.fillWidth: true; spacing: 5
                                    Seg { objectName: "preview720p"; text: "720p · 10 fps" }
                                    Seg { objectName: "preview480p"; text: "480p · 8 fps" }
                                }
                                Heading { text: "Cloud inference feeds" }
                                Toggle { objectName: "inferRealSense"; text: "RealSense" }
                                Toggle { objectName: "inferPtz5x"; text: "PTZ 5x" }
                                Toggle { objectName: "inferPtz20x"; text: "PTZ 20x" }
                                Text { text: backend.ui.portalStatus; color: backend.ui.portalStatusTint; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                Text { text: backend.ui.portalFeeds; color: Theme.muted; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            }
                            Btn { objectName: "btnSnap"; text: "Snapshot on the server" }
                        }
                    }

                    // ---------------------------------------------------------- Connect
                    ScrollView {
                        id: connectPage
                        clip: true
                        contentWidth: availableWidth
                        ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                        ColumnLayout {
                            width: connectPage.availableWidth
                            spacing: 14
                            Item { Layout.preferredHeight: 4 }
                            Heading { text: "Recent servers" }
                            Select { objectName: "serverSelect"; model: backend.serversModel; displayText: "Pick a server"; Layout.fillWidth: true }
                            Heading { text: "Server" }
                            Text { text: "The Mac app started with --tablet, or the Jetson: Wi-Fi, Tailscale, or USB (adb reverse / USB network)."; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            Field { objectName: "hostField"; placeholderText: "Address, e.g. 192.168.1.20"; Layout.fillWidth: true; inputMethodHints: Qt.ImhNoAutoUppercase | Qt.ImhNoPredictiveText | Qt.ImhUrlCharactersOnly }
                            Field { objectName: "portField"; placeholderText: "Port (8770)"; Layout.fillWidth: true; inputMethodHints: Qt.ImhDigitsOnly }
                            Field { objectName: "codeField"; placeholderText: "Pairing code (first time only)"; Layout.fillWidth: true; inputMethodHints: Qt.ImhDigitsOnly }
                            RowLayout {
                                spacing: 10
                                Btn { objectName: "btnConnect"; text: backend.ui.connectText }
                                Btn { objectName: "btnForget"; text: "Forget pairing" }
                            }
                            LayerRow { toggleName: "tgBackground"; title: "Keep running in the background"; subtitle: "Stays connected when you switch apps: the video pauses, the counts keep coming. Close the app to stop. When reopened it reconnects to the last server."; keyA: Theme.accent; keyB: "transparent" }
                            RowLayout {
                                spacing: 8
                                Rectangle { Layout.preferredWidth: 9; Layout.preferredHeight: 9; radius: 5; color: backend.ui.linkTint }
                                Text { text: backend.ui.linkText; color: Theme.muted; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            }
                            Text { text: backend.ui.pairedNote; visible: backend.ui.pairedNote; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            Text { text: backend.ui.fingerprint; visible: backend.ui.fingerprint; color: Theme.faint; font.pixelSize: 12; font.family: backend.ui.monoFamily; wrapMode: Text.WrapAnywhere; Layout.fillWidth: true }
                        }
                    }

                    // ---------------------------------------------------------- System
                    ScrollView {
                        id: systemPage
                        clip: true
                        contentWidth: availableWidth
                        ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                        ColumnLayout {
                            width: systemPage.availableWidth
                            spacing: 16
                            Item { Layout.preferredHeight: 4 }
                            ColumnLayout {
                                visible: backend.ui.workersVisible
                                Layout.fillWidth: true
                                spacing: 8
                                Heading { text: "Worker" }
                                Select { objectName: "selWorker"; plainText: true; model: backend.workerOptions; Layout.fillWidth: true }
                                Text { text: "Changes the models on offer for every viewer."; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            }
                            ColumnLayout {
                                visible: backend.ui.modelsVisible
                                Layout.fillWidth: true
                                spacing: 8
                                Heading { text: "Mask model" }
                                Select { objectName: "selMask"; model: backend.maskOptions; Layout.fillWidth: true }
                                Text { text: backend.ui.maskNote; color: backend.ui.maskNoteTint; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                ColumnLayout {
                                    visible: backend.ui.sam3PromptVisible
                                    Layout.fillWidth: true
                                    spacing: 8
                                    Heading { text: "SAM 3.1 text prompt" }
                                    Field { objectName: "sam3Prompt"; placeholderText: "surgical instrument"; maximumLength: 256; Layout.fillWidth: true; inputMethodHints: Qt.ImhNoAutoUppercase }
                                    Btn { objectName: "applySam3Prompt"; text: "Apply prompt" }
                                    Text { text: backend.ui.sam3PromptNote; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                }
                                Item { Layout.preferredHeight: 6 }
                                Heading { text: "Counter" }
                                Select { objectName: "selCounter"; model: backend.counterOptions; Layout.fillWidth: true }
                                Text { text: backend.ui.counterNote; visible: backend.ui.counterNote; color: Theme.faint; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                Item { Layout.preferredHeight: 6 }
                                Heading { text: "Counter device" }
                                Select { objectName: "selDevice"; model: backend.deviceOptions; Layout.fillWidth: true }
                                Text { text: backend.ui.deviceNote; color: backend.ui.deviceNoteTint; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                Divider { Layout.topMargin: 6 }
                            }
                            Heading { text: "Link" }
                            KV { model: backend.linkRows }
                            Divider {}
                            Heading { text: "Server" }
                            KV { model: backend.serverRows }
                        }
                    }

                    // ---------------------------------------------------------- Stats
                    StatsPage {}
                }
            }
        }

        // ------------------------------------------------------------------ footer
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 40
            color: Theme.bg
            Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: Theme.line }
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 20
                anchors.rightMargin: 20
                spacing: 10
                Text { text: backend.ui.sourceName; color: Theme.text; font.pixelSize: 14 }
                Text { text: backend.ui.sourceDetail; color: Theme.faint; font.pixelSize: 14 }
                Item { Layout.fillWidth: true }
                Text { text: backend.ui.toast; color: backend.ui.toastTint; font.pixelSize: 14; elide: Text.ElideMiddle; Layout.maximumWidth: 520 }
                Text { text: backend.ui.updateText; color: backend.ui.updateTint; font.pixelSize: 14 }
            }
        }
    }
}
