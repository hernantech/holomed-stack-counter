import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import HoloGui 1.0

// Declarative only: no script. Rows, texts, colours and plots come from Python (qt_app.py / qt_view.py), and every control's
// signal is connected on the Python side by objectName (Backend.bind).
ApplicationWindow {
    width: 1440
    height: 880
    minimumWidth: 1040
    minimumHeight: 640
    visible: true
    title: "Stack counter"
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

    Shortcut { objectName: "scSnap"; sequence: "Ctrl+S" }
    Shortcut { objectName: "scRec"; sequence: "Ctrl+R" }
    Shortcut { objectName: "scPause"; sequence: "Ctrl+P" }
    Shortcut { objectName: "scOff"; sequence: "Ctrl+Shift+P" }
    Shortcut { objectName: "scCam1"; sequence: "Ctrl+1" }
    Shortcut { objectName: "scCam2"; sequence: "Ctrl+2" }

    FileDialog {
        objectName: "fileDlg"
        title: "Open a video"
        nameFilters: ["Video (*.mp4 *.mov *.mkv *.avi *.m4v)", "All files (*)"]
    }
    FolderDialog { objectName: "folderDlg"; title: "Open a folder of frames" }
    Dialog {
        objectName: "pathDlg"
        title: "Open a video or a folder of frames"
        modal: true
        anchors.centerIn: Overlay.overlay
        width: 520
        standardButtons: Dialog.Open | Dialog.Cancel
        contentItem: TextField { objectName: "pathField"; placeholderText: "/path/to/video.mp4 or /path/to/frames"; selectByMouse: true }
    }
    Menu {
        objectName: "fileMenu"
        MenuItem { objectName: "miVideo"; text: "Open video…" }
        MenuItem { objectName: "miFolder"; text: "Open folder of frames…" }
        MenuItem { objectName: "miPath"; text: "Open path…" }
    }

    header: Rectangle {
        height: 60
        color: Theme.bg
        Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: Theme.line }
        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 20
            anchors.rightMargin: 20
            spacing: 18

            Text { text: "Stack counter"; color: Theme.text; font.pixelSize: 17; font.weight: Font.DemiBold }
            Pane {
                padding: 3
                background: Rectangle { color: Theme.surface; radius: 10; border.color: Theme.line }
                contentItem: RowLayout {
                    spacing: 2
                    Seg { objectName: "segCam102"; text: "Wide view" }
                    Seg { objectName: "segCam129"; text: "Zoom" }
                    Seg { objectName: "segFile"; text: "File" }
                }
            }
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
            Text { visible: backend.powerVisible; text: backend.powerText; color: backend.powerTint; font.pixelSize: 13; elide: Text.ElideRight; Layout.maximumWidth: 300 }
            Item { Layout.fillWidth: true }
            Rectangle { Layout.preferredWidth: 8; Layout.preferredHeight: 8; radius: 4; color: backend.statusTint }
            Text { text: backend.statusText; color: Theme.muted; font.pixelSize: 13 }
            Item { Layout.preferredWidth: 6 }
            Toggle { objectName: "tgCounter"; text: "Counter" }
            Btn { objectName: "btnSnap"; text: "Snapshot" }
            Rectangle { visible: backend.recOn; Layout.preferredWidth: 8; Layout.preferredHeight: 8; radius: 4; color: backend.recTint; Layout.leftMargin: 6 }
            Text { visible: backend.recOn; text: backend.recStatus; color: Theme.muted; font.pixelSize: 13 }
            Btn { objectName: "btnRec"; text: backend.recText }
        }
    }

    footer: Rectangle {
        height: 36
        color: Theme.bg
        Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: Theme.line }
        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 20
            anchors.rightMargin: 20
            spacing: 10
            Text { text: backend.sourceName; color: Theme.text; font.pixelSize: 13 }
            Text { text: backend.sourceDetail; color: Theme.faint; font.pixelSize: 13 }
            Item { Layout.fillWidth: true }
            Text { text: backend.modelText; color: backend.modelTint; font.pixelSize: 13; elide: Text.ElideRight; Layout.maximumWidth: 460 }
            Text { text: backend.toast; color: Theme.muted; font.pixelSize: 13; elide: Text.ElideMiddle; Layout.maximumWidth: 420 }
            Text { text: backend.updateText; color: backend.updateTint; font.pixelSize: 13 }
        }
    }

    RowLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 24

        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            color: "black"
            radius: 8
            clip: true
            FrameItem { objectName: "frame"; anchors.fill: parent }
        }

        ColumnLayout {
            Layout.fillWidth: false
            Layout.minimumWidth: 380
            Layout.preferredWidth: 380
            Layout.maximumWidth: 380
            Layout.fillHeight: true
            spacing: 0

            TabBar {
                id: tabs
                Layout.fillWidth: true
                background: Rectangle { color: "transparent"; Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: Theme.line } }
                TabBtn { objectName: "tabCount"; text: "Count" }
                TabBtn { objectName: "tabLayers"; text: "Layers" }
                TabBtn { objectName: "tabModels"; text: "Models" }
                TabBtn { objectName: "tabRecord"; text: "Record" }
                TabBtn { objectName: "tabSystem"; text: "System" }
            }

            StackLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                currentIndex: tabs.currentIndex

                // ---------------------------------------------------------------- Count
                ScrollView {
                    id: countPage
                    clip: true
                    contentWidth: availableWidth
                    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                    ColumnLayout {
                        width: countPage.availableWidth
                        spacing: 24
                        Item { Layout.preferredHeight: 0 }

                        Text { visible: backend.emptyVisible; text: backend.emptyNote; color: Theme.muted; font.pixelSize: 15; Layout.fillWidth: true; wrapMode: Text.Wrap }
                        Repeater {
                            model: backend.stacksModel
                            delegate: ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 14
                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 20
                                    Text { text: number; color: numberTint; font.pixelSize: 80; font.weight: Font.ExtraLight }
                                    ColumnLayout {
                                        Layout.fillWidth: true
                                        Layout.alignment: Qt.AlignVCenter
                                        spacing: 4
                                        Text { text: title; color: Theme.text; font.pixelSize: 16; font.weight: Font.DemiBold }
                                        Text { text: detail; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                        Pane {
                                            visible: noteVisible
                                            padding: 0
                                            leftPadding: 10
                                            rightPadding: 10
                                            topPadding: 3
                                            bottomPadding: 3
                                            background: Rectangle { radius: 11; color: noteBg }
                                            contentItem: Text { text: note; color: noteTint; font.pixelSize: 12 }
                                        }
                                    }
                                }
                                Flow {
                                    Layout.fillWidth: true
                                    spacing: 7
                                    Repeater {
                                        model: ringCount
                                        delegate: Rectangle { width: 13; height: 13; radius: 7; color: "transparent"; border.color: ringTint; border.width: 2 }
                                    }
                                }
                            }
                        }

                        Divider {}
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 10
                            Heading { text: "Last update" }
                            KV { model: backend.updateModel }
                        }
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 10
                            Heading { text: "What the counter used" }
                            KV { model: backend.evidenceModel }
                            Text { visible: backend.classesVisible; text: backend.classesNote; color: Theme.faint; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
                        }
                        Item { Layout.preferredHeight: 8 }
                    }
                }

                // ---------------------------------------------------------------- Layers
                ScrollView {
                    id: layersPage
                    clip: true
                    contentWidth: availableWidth
                    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                    ColumnLayout {
                        width: layersPage.availableWidth
                        spacing: 20
                        Item { Layout.preferredHeight: 0 }

                        LayerRow { toggleName: "tgMasks"; title: "Segmentation"; subtitle: "Finds the instruments in each frame. Counting needs it." }
                        LayerRow { toggleName: "tgOverlay"; title: "Overlay"; subtitle: "Draws results on the video." }
                        Divider {}
                        LayerRow { toggleName: "tgInstances"; title: "Instrument outlines"; subtitle: "Every instrument found, coloured by type."; keyA: "#7fa8e8"; keyB: "#9bd0a8" }
                        LayerRow { toggleName: "tgBoxes"; title: "Ring boxes"; subtitle: "Cyan where the counter finds a finger ring, grey where it is less sure."; keyA: "#00e5ff"; keyB: "#6e6e6e"; keyRadius: 2 }
                        LayerRow { toggleName: "tgPoints"; title: "Instance points"; subtitle: "Orange: Quinn heads. Magenta: Quentin heads. Filled: from a ring box. Hollow: recovered along the stack."; keyA: "#ff8c00"; keyB: "#ff00ff" }
                        RowLayout {
                            Layout.fillWidth: true
                            Layout.leftMargin: 38
                            spacing: 6
                            Text { text: "Show points above"; color: Theme.muted; font.pixelSize: 12; Layout.rightMargin: 4 }
                            Chip { objectName: "pChip0"; text: "0.05" }
                            Chip { objectName: "pChip1"; text: "0.1" }
                            Chip { objectName: "pChip2"; text: "0.2" }
                            Chip { objectName: "pChip3"; text: "0.3" }
                            Chip { objectName: "pChip4"; text: "0.5" }
                            Item { Layout.fillWidth: true }
                        }
                        LayerRow { toggleName: "tgHeat"; title: "Density heatmap"; subtitle: "Where the heads place instruments. It adds up to the count."; keyA: "#e8602f"; keyB: "#7a1f6d" }
                        Item { Layout.preferredHeight: 8 }
                    }
                }

                // ---------------------------------------------------------------- Models
                ScrollView {
                    id: modelsPage
                    clip: true
                    contentWidth: availableWidth
                    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                    ColumnLayout {
                        width: modelsPage.availableWidth
                        spacing: 24
                        Item { Layout.preferredHeight: 0 }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            Heading { text: "Mask model" }
                            Text { text: "Finds the instruments that are grouped into stacks. Switching keeps the video running."; color: Theme.muted; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            Select { objectName: "selMask"; Layout.fillWidth: true; model: backend.maskOptions }
                            Text { text: backend.maskNote; color: backend.maskNoteTint; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
                        }
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            Heading { text: "Counter heads" }
                            Text { text: "Which of the six heads are averaged. All six always run, so switching is instant."; color: Theme.muted; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            Select { objectName: "selCounter"; Layout.fillWidth: true; model: backend.counterOptions }
                            Text { text: backend.counterNote; color: Theme.faint; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
                        }
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            Heading { text: "Counter device" }
                            Text { text: "Where the counter runs. Apple GPU runs CoLSR on the GPU, about twice as fast; the heads stay on the processor. Switching reloads the counter in a few seconds."; color: Theme.muted; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            Select { objectName: "selDevice"; Layout.fillWidth: true; model: backend.deviceOptions }
                            Text { text: backend.deviceNote; color: backend.deviceNoteTint; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
                        }
                        Divider {}
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 10
                            Heading { text: "Running now" }
                            KV { model: backend.runtimeModel }
                        }
                        Item { Layout.preferredHeight: 8 }
                    }
                }

                // ---------------------------------------------------------------- Record
                ScrollView {
                    id: recordPage
                    clip: true
                    contentWidth: availableWidth
                    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                    ColumnLayout {
                        width: recordPage.availableWidth
                        spacing: 24
                        Item { Layout.preferredHeight: 0 }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 12
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 10
                                Heading { text: "Recording"; Layout.fillWidth: true }
                                Rectangle { visible: backend.recOn; Layout.preferredWidth: 8; Layout.preferredHeight: 8; radius: 4; color: backend.recTint }
                                Btn { objectName: "btnRec2"; text: backend.recText }
                            }
                            Text { text: backend.recNote; color: backend.recNoteTint; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            KV { model: backend.recordModel }
                        }
                        Divider {}
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 20
                            Heading { text: "What to record" }
                            LayerRow { toggleName: "tgRecRaw"; title: "Camera stream"; subtitle: "The 4K video exactly as the camera sends it, copied by the same ffmpeg that decodes it: no re-encoding, about one percent of a core. For a video file or a folder, the input is the raw." }
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 12
                                Item { Layout.preferredWidth: 26; Layout.preferredHeight: 20; Layout.alignment: Qt.AlignTop }
                                ColumnLayout {
                                    Layout.fillWidth: true
                                    spacing: 2
                                    Text { text: "Labels"; color: Theme.text; font.pixelSize: 14 }
                                    Text { text: "Always on: every count update as data in labels.jsonl, keyed to the raw frames. Stack outlines, counts, ring boxes, instance points, density maps, instruments, and which models ran."; color: Theme.muted; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                }
                                Text { text: "always"; color: Theme.faint; font.pixelSize: 12; Layout.alignment: Qt.AlignTop; Layout.topMargin: 4 }
                            }
                            LayerRow { toggleName: "tgRecVideo"; title: "Labelled video"; subtitle: "The overlay burnt into an H.264 file, as this window shows it. Off by default: render_labels.py can make it later from the raw and the labels, at any size or rate." }
                            RowLayout {
                                Layout.fillWidth: true
                                Layout.leftMargin: 38
                                spacing: 6
                                Text { text: "Resolution"; color: Theme.muted; font.pixelSize: 12; Layout.rightMargin: 4 }
                                Chip { objectName: "rChip0"; text: "1080p" }
                                Chip { objectName: "rChip1"; text: "720p" }
                                Chip { objectName: "rChip2"; text: "540p" }
                                Item { Layout.fillWidth: true }
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                Layout.leftMargin: 38
                                spacing: 6
                                Text { text: "Frame rate"; color: Theme.muted; font.pixelSize: 12; Layout.rightMargin: 4 }
                                Chip { objectName: "fChip0"; text: backend.recSourceFps }
                                Chip { objectName: "fChip1"; text: "24" }
                                Chip { objectName: "fChip2"; text: "30" }
                                Item { Layout.fillWidth: true }
                            }
                            Text { text: "Changes apply to the next recording. Starting or stopping the camera copy restarts the camera's decoder: the video pauses for a moment. 24 and 30 repeat frames from a 20 fps camera."; color: Theme.faint; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
                        }
                        Divider {}
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 10
                            Heading { text: "Files" }
                            Text { text: backend.recFiles; color: Theme.muted; font.pixelSize: 12; wrapMode: Text.WrapAnywhere; Layout.fillWidth: true }
                            Btn { objectName: "btnReveal"; text: "Show in Finder" }
                        }
                        Item { Layout.preferredHeight: 8 }
                    }
                }

                // ---------------------------------------------------------------- System
                ScrollView {
                    id: systemPage
                    clip: true
                    contentWidth: availableWidth
                    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                    ColumnLayout {
                        width: systemPage.availableWidth
                        spacing: 24
                        Item { Layout.preferredHeight: 0 }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 10
                            Heading { text: "Resources" }
                            KV { model: backend.resourcesModel }
                        }
                        ColumnLayout {
                            visible: backend.tabletVisible
                            Layout.fillWidth: true
                            spacing: 10
                            Heading { text: "Tablet link" }
                            KV { model: backend.tabletModel }
                        }
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 14
                            Heading { text: "Last two minutes" }
                            SparklineItem { objectName: "spCpu"; Layout.fillWidth: true; Layout.preferredHeight: 56 }
                            SparklineItem { objectName: "spRam"; Layout.fillWidth: true; Layout.preferredHeight: 56 }
                            SparklineItem { objectName: "spMcpu"; Layout.fillWidth: true; Layout.preferredHeight: 56 }
                            SparklineItem { objectName: "spGpu"; Layout.fillWidth: true; Layout.preferredHeight: 56 }
                            Text { text: "A line marks each time a count started."; color: Theme.faint; font.pixelSize: 12; Layout.fillWidth: true; wrapMode: Text.Wrap }
                        }
                        Divider {}
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 10
                            Heading { text: "Forward to clients" }
                            Text {
                                text: "Serve each camera once to other apps (on this Mac, the tablet server, VLC, a machine on Tailscale) through a bundled relay. This app then reads its camera through the relay too, so the tunnel carries one session per camera whatever the number of readers. The camera login never leaves this Mac; clients use the generated login shown in the URLs."
                                color: Theme.muted; font.pixelSize: 12; Layout.fillWidth: true; wrapMode: Text.Wrap
                            }
                            RowLayout {
                                spacing: 12
                                Toggle { objectName: "tgRelay"; text: "Forward to clients" }
                                Pane {
                                    padding: 3
                                    background: Rectangle { color: Theme.surface; radius: 10; border.color: Theme.line }
                                    contentItem: RowLayout {
                                        spacing: 2
                                        Seg { objectName: "rbLocal"; text: "This Mac only" }
                                        Seg { objectName: "rbTailscale"; text: "Tailscale" }
                                        Seg { objectName: "rbAll"; text: "Every interface" }
                                    }
                                }
                                Text { text: "Port"; color: Theme.muted; font.pixelSize: 13 }
                                TextField { objectName: "relayPort"; placeholderText: "8560"; Layout.preferredWidth: 84; selectByMouse: true }
                                Item { Layout.fillWidth: true }
                            }
                            Text { text: backend.relayStatus; color: backend.relayTint; font.pixelSize: 13; Layout.fillWidth: true; wrapMode: Text.Wrap }
                            RowLayout {
                                visible: backend.relayOn; spacing: 10
                                Text { text: "cam102"; color: Theme.muted; font.pixelSize: 12; Layout.preferredWidth: 90 }
                                Text { text: backend.relayUrl0; color: Theme.text; font.pixelSize: 12; elide: Text.ElideMiddle; Layout.fillWidth: true }
                                Text { text: backend.relayNote0; color: Theme.muted; font.pixelSize: 12 }
                                Btn { objectName: "cpRelay0"; text: "Copy" }
                            }
                            RowLayout {
                                visible: backend.relayOn; spacing: 10
                                Text { text: "cam102 preview"; color: Theme.muted; font.pixelSize: 12; Layout.preferredWidth: 90 }
                                Text { text: backend.relayUrl1; color: Theme.text; font.pixelSize: 12; elide: Text.ElideMiddle; Layout.fillWidth: true }
                                Text { text: backend.relayNote1; color: Theme.muted; font.pixelSize: 12 }
                                Btn { objectName: "cpRelay1"; text: "Copy" }
                            }
                            RowLayout {
                                visible: backend.relayOn; spacing: 10
                                Text { text: "cam129"; color: Theme.muted; font.pixelSize: 12; Layout.preferredWidth: 90 }
                                Text { text: backend.relayUrl2; color: Theme.text; font.pixelSize: 12; elide: Text.ElideMiddle; Layout.fillWidth: true }
                                Text { text: backend.relayNote2; color: Theme.muted; font.pixelSize: 12 }
                                Btn { objectName: "cpRelay2"; text: "Copy" }
                            }
                            RowLayout {
                                visible: backend.relayOn; spacing: 10
                                Text { text: "cam129 preview"; color: Theme.muted; font.pixelSize: 12; Layout.preferredWidth: 90 }
                                Text { text: backend.relayUrl3; color: Theme.text; font.pixelSize: 12; elide: Text.ElideMiddle; Layout.fillWidth: true }
                                Text { text: backend.relayNote3; color: Theme.muted; font.pixelSize: 12 }
                                Btn { objectName: "cpRelay3"; text: "Copy" }
                            }
                            Text {
                                visible: backend.relayOn
                                text: "The main paths are the 4K HEVC streams counting uses; the previews are the cameras' 704x576 sub-streams. A path is pulled from its camera only while someone reads it."
                                color: Theme.faint; font.pixelSize: 12; Layout.fillWidth: true; wrapMode: Text.Wrap
                            }
                        }
                        Item { Layout.preferredHeight: 8 }
                    }
                }
            }
        }
    }
}
