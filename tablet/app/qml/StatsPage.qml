import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts

// The Stats tab: what this tablet has observed and done, as estimates (never as a count record). One scrolling page of sections,
// the event list last. Declarative only: texts, models and geometry come from backend.stats (StatsView, C++); every control is
// found by objectName (st...) and connected there.
ScrollView {
    id: page
    objectName: "stPage"
    clip: true
    contentWidth: availableWidth
    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff

    ColumnLayout {
        width: page.availableWidth - 12                    // clear of the scroll bar
        spacing: 12

        Item { Layout.preferredHeight: 2 }
        Text { text: "Model estimates as this tablet received them. The two-person count is the record."; color: Theme.faint; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }

        // ---------------------------------------------------------------- the surgery session
        Heading { text: "Surgery session"; font.pixelSize: 16 }
        Text { text: backend.stats.ui.sessionLine; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 15; wrapMode: Text.Wrap; Layout.fillWidth: true }
        Text { visible: backend.stats.ui.autoEndVisible; text: backend.stats.ui.autoEndText; textFormat: Text.PlainText; color: "#e0a84a"; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
        ColumnLayout {
            visible: backend.stats.ui.resumeVisible
            Layout.fillWidth: true
            spacing: 8
            Text { text: backend.stats.ui.resumeText; textFormat: Text.PlainText; color: "#e0a84a"; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
            RowLayout {
                spacing: 8
                Btn { objectName: "stResume"; text: "Resume it" }
                Btn { objectName: "stEndOld"; text: "End it" }
            }
        }
        Field { objectName: "stLabel"; visible: backend.stats.ui.sessionNone; placeholderText: "Label: room or procedure, no patient data"; maximumLength: 80; Layout.fillWidth: true }
        RowLayout {
            spacing: 8
            Btn { objectName: "stStart"; visible: backend.stats.ui.sessionNone; text: "Start session" }
            Btn { objectName: "stEnd"; visible: backend.stats.ui.sessionOpen; text: "End session" }
        }
        Text { text: backend.stats.ui.sessionHint; color: Theme.faint; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
        Flow {
            visible: backend.stats.ui.sessionOpen
            Layout.fillWidth: true
            spacing: 8
            Chip { objectName: "stPtInitial"; text: "Initial count"; implicitHeight: 44; fontPx: 15 }
            Chip { objectName: "stPtClosure"; text: "Cavity closure"; implicitHeight: 44; fontPx: 15 }
            Chip { objectName: "stPtFinal"; text: "Final count"; implicitHeight: 44; fontPx: 15 }
            Chip { objectName: "stPtOther"; text: "Other count"; implicitHeight: 44; fontPx: 15 }
        }
        Field { objectName: "stPtLabel"; visible: backend.stats.ui.sessionOpen; placeholderText: "Name for Other count (optional)"; maximumLength: 60; Layout.fillWidth: true }
        ColumnLayout {
            visible: backend.stats.ui.confirmVisible
            Layout.fillWidth: true
            spacing: 8
            Text { text: backend.stats.ui.confirmTitle; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
            Field { objectName: "stManual"; placeholderText: "Manual total, if the team counted one"; maximumLength: 4; Layout.fillWidth: true; inputMethodHints: Qt.ImhDigitsOnly }
            Field { objectName: "stNote"; placeholderText: "Discrepancy note (no patient data)"; maximumLength: 200; Layout.fillWidth: true }
            Btn { objectName: "stConfirm"; text: "Count confirmed" }
        }
        Divider {}

        // ---------------------------------------------------------------- what to look at
        Select { objectName: "stView"; plainText: true; model: backend.stats.views; Layout.fillWidth: true }
        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            Select { objectName: "stFeed"; visible: backend.stats.ui.feedsVisible; plainText: true; model: backend.stats.feeds; Layout.fillWidth: true }
            Item { Layout.fillWidth: true; visible: !backend.stats.ui.feedsVisible }
            Pane {
                padding: 3
                background: Rectangle { color: Theme.surface; radius: 10; border.color: Theme.line }
                contentItem: RowLayout {
                    spacing: 2
                    Seg { objectName: "stRange0"; text: "15 min" }
                    Seg { objectName: "stRange1"; text: "1 h" }
                    Seg { objectName: "stRange2"; text: "24 h" }
                }
            }
        }

        // ---------------------------------------------------------------- (a) latest estimates
        Heading { text: "Latest estimates"; font.pixelSize: 16 }
        Text { text: backend.stats.ui.estHead; visible: text !== ""; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
        Text { visible: backend.stats.ui.estTierVisible; text: backend.stats.ui.estTierLine; textFormat: Text.PlainText; color: "#e0a84a"; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
        Text { text: backend.stats.ui.estAge; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
        RowLayout {
            visible: backend.stats.ui.estTotalVisible
            Layout.fillWidth: true
            spacing: 10
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 1
                Text { text: "TOTAL (subtotal of readable estimates)"; color: Theme.text; font.pixelSize: 15; font.weight: Font.DemiBold; wrapMode: Text.Wrap; Layout.fillWidth: true }
                Text { text: backend.stats.ui.estTotalNote; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
            }
            Text { text: backend.stats.ui.estTotalValue; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 26; font.weight: Font.DemiBold }
        }
        Repeater {
            model: backend.stats.estimates
            delegate: RowLayout {
                id: estRow
                required property string title
                required property string value
                required property string word
                required property string age
                Layout.fillWidth: true
                spacing: 10
                Text { text: estRow.title; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 15; elide: Text.ElideRight; Layout.fillWidth: true; Layout.minimumWidth: 0 }
                Text { text: estRow.value; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 22; font.weight: Font.DemiBold; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                Text { text: estRow.word; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 14; Layout.preferredWidth: 64 }
                Text { text: estRow.age; textFormat: Text.PlainText; color: Theme.faint; font.pixelSize: 13; Layout.preferredWidth: 52; horizontalAlignment: Text.AlignRight }
            }
        }

        // ---------------------------------------------------------------- (b) estimate history
        Heading { text: "Estimate history"; font.pixelSize: 16 }
        Text { visible: backend.stats.ui.historyEmpty; text: "No estimate in this range yet."; color: Theme.muted; font.pixelSize: 14; Layout.fillWidth: true }
        Text { visible: backend.stats.ui.trayVisible; text: backend.stats.ui.trayTitle; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 13; Layout.fillWidth: true }
        StatsChart { visible: backend.stats.ui.trayVisible; chart: backend.stats.trayChart; areaName: "stTrayArea" }
        Text { visible: backend.stats.ui.needleVisible; text: backend.stats.ui.needleTitle; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 13; Layout.fillWidth: true }
        StatsChart { visible: backend.stats.ui.needleVisible; chart: backend.stats.needleChart; areaName: "stNeedleArea"; Layout.preferredHeight: 170 }
        Text { text: backend.stats.ui.legend; textFormat: Text.PlainText; color: Theme.faint; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }

        // ---------------------------------------------------------------- (c) observed estimate changes
        Heading { text: "Observed estimate changes"; font.pixelSize: 16 }
        Text { text: backend.stats.ui.changesNote; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
        Repeater {
            model: backend.stats.changes
            delegate: ColumnLayout {
                id: chRow
                required property string time
                required property string what
                required property string span
                Layout.fillWidth: true
                spacing: 1
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 10
                    Text { text: chRow.time; color: Theme.faint; font.pixelSize: 13 }
                    Text { text: chRow.what; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 16; elide: Text.ElideRight; Layout.fillWidth: true; Layout.minimumWidth: 0 }
                }
                Text { text: chRow.span; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
            }
        }

        // ---------------------------------------------------------------- (d) check / unread burden
        Heading { text: "To check or unread"; font.pixelSize: 16 }
        Text { text: backend.stats.ui.burdenText; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 15; wrapMode: Text.Wrap; Layout.fillWidth: true }

        // ---------------------------------------------------------------- count points of the session
        Heading { text: "Count points"; font.pixelSize: 16 }
        Text { text: backend.stats.ui.pointsNote; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
        Repeater {
            model: backend.stats.points
            delegate: ColumnLayout {
                id: ptRow
                required property string head
                required property string line1
                required property string line2
                required property string line3
                Layout.fillWidth: true
                spacing: 2
                Text { text: ptRow.head; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 15; font.weight: Font.DemiBold; Layout.fillWidth: true }
                Text { text: ptRow.line1; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                Text { text: ptRow.line2; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
                Text { text: ptRow.line3; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
            }
        }

        // ---------------------------------------------------------------- (e) operator notes beside the model
        Heading { text: "Operator notes and the model's estimate"; font.pixelSize: 16 }
        Text { text: backend.stats.ui.notesNote; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
        Repeater {
            model: backend.stats.notes
            delegate: ColumnLayout {
                id: noteRow
                required property string head
                required property string body
                Layout.fillWidth: true
                spacing: 1
                Text { text: noteRow.head; textFormat: Text.PlainText; color: Theme.faint; font.pixelSize: 12; elide: Text.ElideRight; Layout.fillWidth: true }
                Text { text: noteRow.body; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
            }
        }

        // ---------------------------------------------------------------- (f) availability
        Heading { text: "Observation availability"; font.pixelSize: 16 }
        Text { text: backend.stats.ui.availText; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 15; wrapMode: Text.Wrap; Layout.fillWidth: true }
        Text { text: backend.stats.ui.availBreak; visible: text !== ""; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }

        // ---------------------------------------------------------------- (g) needle observations
        ColumnLayout {
            visible: backend.stats.ui.needlesVisible
            Layout.fillWidth: true
            spacing: 8
            Heading { text: "Needle observations"; font.pixelSize: 16 }
            Text { text: backend.stats.ui.needlesNote; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
            Repeater {
                model: backend.stats.needles
                delegate: ColumnLayout {
                    id: needleRow
                    required property string head
                    required property string body
                    Layout.fillWidth: true
                    spacing: 1
                    Text { text: needleRow.head; textFormat: Text.PlainText; color: Theme.faint; font.pixelSize: 12; Layout.fillWidth: true }
                    Text { text: needleRow.body; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
                }
            }
        }

        // ---------------------------------------------------------------- diagnostics, the data, the events
        Heading { text: "Diagnostics"; font.pixelSize: 14; color: Theme.muted }
        Text { text: backend.stats.ui.diagText; textFormat: Text.PlainText; color: Theme.faint; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
        Text { text: backend.stats.ui.storageText; textFormat: Text.PlainText; color: Theme.faint; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
        RowLayout {
            spacing: 8
            Btn { objectName: "stExport"; text: "Export CSV" }
            Btn { objectName: "stClear"; visible: !backend.stats.ui.clearAsk; text: "Clear" }
        }
        ColumnLayout {
            visible: backend.stats.ui.clearAsk
            Layout.fillWidth: true
            spacing: 8
            Text { text: "Delete all stored stats on this tablet: estimates, events, sessions and count points?"; color: Theme.text; font.pixelSize: 14; wrapMode: Text.Wrap; Layout.fillWidth: true }
            RowLayout {
                spacing: 8
                Btn { objectName: "stClearYes"; text: "Delete" }
                Btn { objectName: "stClearNo"; text: "Cancel" }
            }
        }
        Divider {}
        Heading { text: "Events"; font.pixelSize: 16 }
        Flow {
            Layout.fillWidth: true
            spacing: 8
            Chip { objectName: "stFilter0"; text: "All"; implicitHeight: 40 }
            Chip { objectName: "stFilter1"; text: "Counts"; implicitHeight: 40 }
            Chip { objectName: "stFilter2"; text: "Camera"; implicitHeight: 40 }
            Chip { objectName: "stFilter3"; text: "Notes"; implicitHeight: 40 }
            Chip { objectName: "stFilter4"; text: "Link"; implicitHeight: 40 }
        }
        Text { text: backend.stats.ui.eventsNote; textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 13; Layout.fillWidth: true }
        ListView {                                                   // the event list: a C++ model, newest first, 30 rows and "Show more" up to 500
            Layout.fillWidth: true
            Layout.preferredHeight: contentHeight
            interactive: false
            cacheBuffer: 100000                                       // all the rows shown are in the page: it is the page that scrolls
            model: backend.stats.events
            delegate: RowLayout {
                id: evRow
                required property string time
                required property string word
                required property string detail
                required property color tint
                width: ListView.view.width
                spacing: 10
                Text { text: evRow.time; color: Theme.faint; font.pixelSize: 13; Layout.alignment: Qt.AlignTop; Layout.preferredWidth: 62 }
                Text { text: evRow.word; textFormat: Text.PlainText; color: evRow.tint; font.pixelSize: 13; font.weight: Font.DemiBold; Layout.alignment: Qt.AlignTop; Layout.preferredWidth: 100 }
                Text { text: evRow.detail; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true; Layout.minimumWidth: 0; bottomPadding: 6 }
            }
        }
        Btn { objectName: "stMore"; visible: backend.stats.ui.moreVisible; text: backend.stats.ui.moreText }
        Item { Layout.preferredHeight: 16 }
    }
}
