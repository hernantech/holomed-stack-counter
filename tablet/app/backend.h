// The app's logic. QML holds no JavaScript (the mac/gui rule): it binds to `backend.ui.*` (a QQmlPropertyMap) and to the
// list models here, and every control is found by objectName in bind() and connected from C++.
//
// Threads: the link (TLS socket, framing) and the video decoder's input run on m_linkThread; decoded frames land in a
// one-slot FrameSlot that the render thread reads; everything else is on the GUI thread.
#pragma once

#include "analytics.h"
#include "estimates.h"
#include "display.h"
#include "frames.h"
#include "ink.h"
#include "notes.h"
#include "ptz.h"
#include "statsview.h"

#include <QHash>
#include <QDateTime>
#include <QJsonObject>
#include <QObject>
#include <QPointF>
#include <QPointer>
#include <QPolygonF>
#include <QSettings>
#include <QSize>
#include <QThread>
#include <atomic>
#include <memory>

class CircleCapture;
class LinkClient;
class Overlay;
class PenInput;
class QQmlPropertyMap;
class QTimer;
class RowsModel;
class VideoDecoder;
class VideoItem;

class Backend : public QObject {
    Q_OBJECT
    Q_PROPERTY(QObject *ui READ ui CONSTANT)
    Q_PROPERTY(QObject *workerOptions READ workerOptions CONSTANT)
    Q_PROPERTY(QObject *actionChoices READ actionChoices CONSTANT)
    Q_PROPERTY(QObject *bannersModel READ bannersModel CONSTANT)
    Q_PROPERTY(QObject *stacksModel READ stacksModel CONSTANT)
    Q_PROPERTY(QObject *linkRows READ linkRows CONSTANT)
    Q_PROPERTY(QObject *serverRows READ serverRows CONSTANT)
    Q_PROPERTY(QObject *shapesModel READ shapesModel CONSTANT)
    Q_PROPERTY(QObject *dotsModel READ dotsModel CONSTANT)
    Q_PROPERTY(QObject *heatModel READ heatModel CONSTANT)
    Q_PROPERTY(QObject *tagsModel READ tagsModel CONSTANT)
    Q_PROPERTY(QObject *serversModel READ serversModel CONSTANT)
    Q_PROPERTY(QObject *maskOptions READ maskOptions CONSTANT)
    Q_PROPERTY(QObject *counterOptions READ counterOptions CONSTANT)
    Q_PROPERTY(QObject *deviceOptions READ deviceOptions CONSTANT)
    Q_PROPERTY(QObject *glanceModel READ glanceModel CONSTANT)
    Q_PROPERTY(QObject *pulseModel READ pulseModel CONSTANT)
    Q_PROPERTY(QObject *notesModel READ notesModel CONSTANT)
    Q_PROPERTY(QObject *inkModel READ inkModel CONSTANT)
    Q_PROPERTY(QObject *stats READ stats CONSTANT)           // the Stats tab (statsview.h)

public:
    void replay(const QJsonArray &messages);
    void loadState(const QJsonObject &st) { applyState(st); }   // tests: show a saved server state, no link
    explicit Backend(QObject *parent = nullptr);
    ~Backend() override;

    QObject *ui() const;
    QObject *workerOptions() const;
    QObject *actionChoices() const;
    QObject *bannersModel() const;
    QObject *stacksModel() const;
    QObject *linkRows() const;
    QObject *serverRows() const;
    QObject *shapesModel() const;
    QObject *dotsModel() const;
    QObject *heatModel() const;
    QObject *tagsModel() const;
    QObject *serversModel() const;
    QObject *maskOptions() const;
    QObject *counterOptions() const;
    QObject *deviceOptions() const;
    QObject *glanceModel() const;
    QObject *pulseModel() const;
    QObject *notesModel() const;
    QObject *inkModel() const;
    QObject *stats() const { return m_statsView; }
    Overlay *overlay() const { return m_overlay; }

    // Find the controls (objectName) under root and connect them. Call once after the QML is loaded.
    void bind(QObject *root);
    // At start: connect to host:port if given, else back to the last server if the app was connected when it was closed.
    void start(const QString &host, int port, const QString &code);
    // Connect to a server: the token saved for host:port, else the pairing code.
    void connectServer(const QString &host, int port, const QString &code);
    // byUser: the Disconnect button (the app then stays disconnected at the next start); else a pause (background, no keep-alive)
    void disconnectServer(bool byUser = true);
    void setGlance(bool on);                                 // Glance mode (also the --glance test option)
    // Zoom by `factor` (the scale stays within 1 to 8) with the picture point under `anchor` (viewport coordinates) held in
    // place; the labels are redrawn at the new zoom as after a pinch. The zoom chips and the Pencil's double tap use it.
    void zoomStep(double factor, const QPointF &anchor);
    // The Apple Pencil's double tap (iOS): zoom 1x -> 2x -> 4x -> 1x about where the Pencil last touched the video, else the
    // centre of the viewport. Not in Glance (it shows the whole tray).
    void pencilDoubleTap();
    // The 20x PTZ camera (cmd op "ptz"): do = "circle" (extra: box, duration_s, seq), "back" or "stop". The feed is always ptz20x.
    void sendPtz(const QString &what, const QVariantMap &extra = {});
    // The video's modes: "" (pinch, pan and tap are the picture's), "circle" (one stroke around a region for the 20x PTZ,
    // circlecapture.h), "note" (a tap on an island opens the number pad) or "draw" (freehand ink). One at a time, shown as
    // ui.videoMode; while one is on the video's own gestures are off. A mode that cannot be on now is refused, and one that stops
    // being available (Glance, another feed, the link lost, the server turning the feature off) is left by itself.
    void setVideoMode(const QString &mode);

    quint64 framesShown() const { return m_frames; }
    quint64 labelsSeen() const { return m_labels; }

signals:
    void labelsArrived();

private slots:
    void onLinkStatus(const QString &state, const QString &detail);
    void onCertificate(const QString &fp);
    void onPaired(const QString &token, const QString &fp, const QString &server);
    void onMessage(const QJsonObject &m);
    void onFrame();
    void onVideoRect();
    void onStats();
    void onAppState(Qt::ApplicationState s);

protected:
    bool eventFilter(QObject *obj, QEvent *ev) override;     // any touch / Pencil press / key: the idle clock, and out of Glance mode

private:
    int command(const QString &op, const QVariantMap &args = {});    // the command id; 0 when nothing was sent (no link)
    void onLabels(const QJsonObject &m);
    void applyDisplay();
    void notifyBanners();
    void pressAction(bool global, int i);
    void sendAction(const disp::Action &a, bool global, const QVariant &value);
    void closeActionSheet();
    void submitAction();
    void refreshCounts(const QList<int> &pulse = {});
    QString tierNow() const;
    QString obsTier(QString *reason) const;                  // the Stats tab's tier: fresh | stale | paused | ptz | lost | off | wait
    void statsOnState(const QJsonObject &prev, const QJsonObject &st);    // model / power / feed changes and the notes, for the Stats collector
    void statsLinkSample();                                  // one link sample (every 5 s)
    void videoOn(bool on);
    void back();                                            // Android Back: one step back, never quit
    void updateKeepAlive();
    void resetDisplayKeepAlive();
    void rememberServer();
    void refreshServers();
    void pickServer(int i);
    void pickWorker(int i);
    void pickModel(const QString &kind, int i);   // kind: mask | counter | device -> the server's mask_model / counter / device
    void clampZoom();
    QPointF viewportCentre() const;                         // the centre of the video viewport, in its own coordinates
    void resetZoom();
    void applyState(const QJsonObject &st);
    void applyPortal(const QJsonObject &st);
    void applyPtz(const QJsonObject &st);                   // the optional state.ptz record -> ui.ptz*
    void applyNotes(const QJsonObject &st);                 // the optional state.notes record (island notes)
    void applyInk(const QJsonObject &st);                   // the optional state.ink record (freehand ink)
    QString viewFeed() const;                               // the feed this tablet shows: ptz5x, ptz20x, realsense ...
    void updatePtzUi();                                     // what the circle controls show; then updateVideoModes()
    void updateVideoModes();                                // which modes are available now; leaves the one that is not
    bool modeAvailable(const QString &mode) const;
    int ptzDuration() const;                                // the zoom time to send: the saved choice, as the server's list allows
    void updatePanUi();                                     // the pan gesture: zoomed in and not in circle mode
    void onCircleStarted();                                 // a stroke began: which server frame is on screen
    void onCaptureStroke(const QPolygonF &stroke);          // the stroke layer reported a stroke or a tap: for the mode that is on
    void onCircleStroke(const QPolygonF &stroke);           // circle mode: box, command, dashed outline
    void noteTap(const QPolygonF &tap);                     // note mode: the island under the tap -> the number pad
    void openNotePad(const QString &row);
    void closeNotePad();
    void padKey(int digit);
    void padSend(bool remove);                              // Send (the typed number) or Remove note (null)
    void updatePadUi();
    void updateModeHint();                                  // the small status pill for note and draw mode
    // Draw mode: strokes go to the server one command at a time (add, undo and clear in the order they were made); a stroke
    // stays drawn here until the server's own ink shows it.
    struct InkJob {
        enum State { Queued, Sent, Confirmed };
        QString what;                                       // add | undo | clear
        QString feed;                                       // the feed it was drawn on
        QList<QList<QPointF>> strokes;                      // add: each 0..1 of the source frame, as ink::prepare gives them
        qint64 seq = -1;
        State state = Queued;
        int cmd = 0;                                        // the id of the command while Sent
        qint64 rev = 0;                                     // the server's ink revision when it was sent
        qint64 doneAt = 0;                                  // when it was Confirmed (ms since epoch)
    };
    void onInkStroke(const QPolygonF &stroke);              // draw mode: a stroke ended -> source coordinates -> a queued add
    void queueInk(const QString &what, const QList<QList<QPointF>> &strokes = {});
    void pumpInk();                                         // send the next queued job when none is in flight
    bool inkReply(int id, bool ok);                         // a reply to the job in flight? (true: it was ours)
    void refreshInkLayer();                                 // the server's strokes plus the ones not confirmed yet -> the overlay
    void dropInkJobs();                                     // the link or the picture is gone: nothing queued survives
    void askClearInk();                                     // Clear: the confirm sheet, then a clear job
    bool inkFeedOk() const;                                 // state.ink belongs to the feed this tablet shows
    QString inkFeed() const;
    const disp::Row *rowById(const QString &id) const;
    QString noteOfRow(const QString &id) const;             // the operator note the row's outlines carry, "" for none
    bool padRowValid();                                     // the open pad's row is in the display (or went missing only a moment ago)
    // A point of the video's viewport (screen px) <-> the source frame (0..1 on both axes), through the tablet's own zoom and
    // pan (zoomRoot) and the picture's rectangle in it (the frame the labels use: ovX / ovY / ovW / ovH). Unclamped.
    QPointF viewToSource(const QPointF &p) const;
    QString rowAtView(const QPointF &p) const;              // the display row a point of the video's viewport means ("" for none)
    QPointF sourceToView(const QPointF &uv) const;
    void setUi(const QString &k, const QVariant &v);
    void toast(const QString &text, const char *tint = nullptr);
    void on(const char *name, const char *signal, std::function<void()> fn);
    bool checked(const char *name) const;
    QString text(const char *name) const;
    QString serverKey() const { return QStringLiteral("servers/%1_%2").arg(m_host).arg(m_port); }

    QThread m_linkThread;
    LinkClient *m_link = nullptr;
    std::unique_ptr<VideoDecoder> m_dec;
    FrameSlot m_slot;
    QPointer<VideoItem> m_video;
    QPointer<QObject> m_zoomRoot;
    QPointer<CircleCapture> m_circle;                       // the stroke layer over the video (circlecapture.h)
    QTimer *m_boxTimer;                                     // the dashed region fades 2 s after it was sent
    QString m_videoMode;                                    // "", circle, note or draw (ui.videoMode)
    bool m_noteEligible = false;                            // notes on, the display has row-linked shapes, online, not Glance
    QString m_padRow, m_padFeed, m_padDigits;               // the open number pad: the row, the feed it was opened on, the typed digits
    bool m_padHadNote = false;
    bool m_padFresh = false;
    qint64 m_rowsSeenMs = 0;                                // when the display last had row-linked shapes (a display can blink out for a frame)
    qint64 m_padMissingMs = 0;                              // since when the open pad's row has been missing from the display (0: it is there)
    bool m_drawEligible = false;                            // ink on, the ink is for the feed shown, online, not Glance
    QList<InkJob> m_inkJobs;                                // in the order made; Confirmed ones wait for the server's ink to show them
    QTimer *m_inkTimer = nullptr;                           // drops Confirmed jobs the server's ink never replaced
    QTimer *m_inkWatchdog = nullptr;                        // a command nobody answered must not stall the queue behind it
    bool m_actionLocal = false;                             // the action sheet holds one of the tablet's own confirms (Clear ink)                                // the pad opened with an existing note: the first digit replaces it
    bool m_ptzEligible = false;                             // the 20x feed is shown, PTZ enabled, online, not Glance
    qint64 m_strokeSeq = -1;                                // the server frame on screen when the stroke began
    PenInput *m_pen = nullptr;                              // iOS / Android: the Pencil as a finger (peninput.h)
    bool m_clamping = false;
    QQmlPropertyMap *m_ui;
    Overlay *m_overlay;
    RowsModel *m_stacks, *m_linkRows, *m_serverRows, *m_servers, *m_maskOpts, *m_counterOpts, *m_deviceOpts;
    QStringList m_recent;                                   // "host:port", most recent first (settings servers/recent)
    bool m_background = true;                               // keep running in the background (settings app/background)
    bool m_inBackground = false;
    QString m_keepText;
    // the estimates (tablet/UX.md): the latest labels record, when it came, the stacks' names, the freshness tier
    dispcore::NotifyOnce m_notified;
    disp::Display m_display, m_globalDisplay;
    QString m_displayFeed;
    QString m_displayModel;
    QHash<QString, bool> m_layerOverride;
    RowsModel *m_banners;
    RowsModel *m_notesList;                                 // the Count tab's list of recent notes
    RowsModel *m_actionChoices;
    RowsModel *m_workerOpts;
    QString m_actionId, m_actionModel;
    disp::Action m_presentedAction;
    QJsonValue m_actionFeed;
    bool m_actionGlobal = false;
    int m_actionChoice = -1;
    QJsonObject m_labelsRec;
    QDateTime m_labelsAt;
    QHash<int, QString> m_names;
    QHash<int, int> m_prevShown;
    QString m_tier = QStringLiteral("fresh");
    bool m_showDetails = false;
    bool m_glance = false;
    bool m_autoGlance = true;
    qint64 m_lastInputMs = 0;
    QHash<QString, QPointer<QObject>> m_controls;
    QJsonObject m_state;
    ptz::Camera m_ptz;                                      // state.ptz.ptz20x
    notes::State m_notes;                                   // state.notes: present only on an H100 viewer link
    ink::State m_ink;                                       // state.ink: likewise
    QSettings m_settings;
    QTimer *m_statsTimer;
    Analytics *m_analytics = nullptr;                       // the Stats collector (analytics.h)
    StatsView *m_statsView = nullptr;                       // what the Stats tab shows of it
    std::atomic<quint64> m_decResets{0};                    // decoder resets this app asked for (a new connection, the video back on)
    qint64 m_rttMs = -1;                                    // the last ping's round trip, -1 before the first
    int m_statTicks = 0;
    qint64 m_sampleMono = 0;                                // the last link sample: when, and the counters then
    quint64 m_sampleDec = 0, m_sampleRx = 0, m_sampleVideo = 0, m_sampleShown = 0, m_sampleLost = 0;
    QString m_prevLinkState;
    bool m_everOnline = false;
    QHash<QString, QString> m_statsSeen;                    // what state last said: models, power, feed (for the change events)

    QString m_host;
    int m_port = 8770;
    QString m_linkState = QStringLiteral("offline");
    QString m_codec;
    QString m_decoderName;
    QString m_decProblem;                                   // the decoder's last problem sentence, toasted once
    QSize m_videoSize, m_frameSize{1920, 1080};
    bool m_sourceSetupInitialized = false;
    bool m_replaying = false;
    bool m_wantConnected = false;
    bool m_resumeOnActive = false;
    std::atomic<bool> m_framePending{false};
    quint64 m_frames = 0, m_labels = 0;
    quint64 m_lastDecoded = 0, m_lastRx = 0, m_lastFrames = 0;
    int m_cmdId = 0;
    qint64 m_toastAt = 0;
};
