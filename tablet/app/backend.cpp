#include "backend.h"

#include "circlecapture.h"
#include "islandtotal.h"
#include "linkclient.h"
#include "observe.h"
#include "overlay.h"
#include "peninput.h"
#include "platform.h"
#include "rowsmodel.h"
#include "videodecoder.h"
#include "videoitem.h"
#include "viewmodel.h"

#include <QDateTime>
#include <QDebug>
#include <QEvent>
#include <QFontDatabase>
#include <QGuiApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QInputMethod>
#include <QKeyEvent>
#include <QQmlPropertyMap>
#include <QQuickItem>
#include <QTimer>
#include <algorithm>
#include <cmath>

namespace {

// Connects any QML signal (by its SIGNAL() signature) to a C++ function, without a line of script in the QML.
class Relay : public QObject {
    Q_OBJECT
public:
    Relay(std::function<void()> fn, QObject *parent) : QObject(parent), m_fn(std::move(fn)) {}
public slots:
    void fire() { m_fn(); }
private:
    std::function<void()> m_fn;
};

class IntRelay : public QObject {
    Q_OBJECT
public:
    IntRelay(std::function<void(int)> fn, QObject *parent) : QObject(parent), m_fn(std::move(fn)) {}
public slots:
    void fire(int i) { m_fn(i); }
private:
    std::function<void(int)> m_fn;
};

constexpr double kZoomChip = 1.5;                // one press of the + / - chips
constexpr double kCircleMinPx = 24;              // a stroke whose bounding box is smaller than this on screen is a tap
constexpr double kTapPx = 24;                    // note mode: a stroke whose bounding box is smaller than this on screen is a tap
constexpr qint64 kBlinkMs = 1500;                // a display that is missing for less than this is a blink (a state message
                                                 // clears it for a frame when the model names differ), not a change
constexpr int kStatsTab = 4;                     // the Stats tab's index in the side panel's tab bar
constexpr int kCircleBoxMs = 2000;               // the dashed region stays this long unless the camera starts moving first

const char *const kMinp[] = {"0.05", "0.1", "0.2", "0.3", "0.5"};

class UiMap : public QQmlPropertyMap {          // the (non-deprecated) derived-type constructor
public:
    explicit UiMap(QObject *parent) : QQmlPropertyMap(this, parent) {}
};

QVariantMap kv(const QString &label, const QString &value, const char *tint = vm::TEXT)
{
    return {{QStringLiteral("label"), label}, {QStringLiteral("value"), value}, {QStringLiteral("tint"), QString::fromLatin1(tint)}};
}

// The Stats tab's words for one of this tablet's own commands: its category (counts camera notes link) and a short summary.
std::pair<QString, QString> cmdInfo(const QString &op, const QVariantMap &a)
{
    auto S = [](const char *s) { return QString::fromLatin1(s); };
    if (op == QLatin1String("ptz")) {
        QString what = a.value(S("do")).toString();
        if (what == QLatin1String("circle"))
            what += QStringLiteral(" (%1 s)").arg(a.value(S("duration_s")).toInt());
        return {S("camera"), what};
    }
    if (op == QLatin1String("annotate"))
        return {S("notes"), QStringLiteral("island %1 %2").arg(a.value(S("island")).toString(),
                                                              a.value(S("value")).isValid() && !a.value(S("value")).isNull()
                                                                  ? QStringLiteral("= %1").arg(a.value(S("value")).toInt()) : QStringLiteral("cleared"))};
    if (op == QLatin1String("ink")) {
        const QString what = a.value(S("do")).toString();
        return {S("notes"), what == QLatin1String("add") ? QStringLiteral("add (%1 stroke)").arg(a.value(S("strokes")).toList().size()) : what};
    }
    if (op == QLatin1String("action"))
        return {S("counts"), a.value(S("id")).toString() + (a.contains(S("value")) ? QStringLiteral(" = ") + a.value(S("value")).toString() : QString())};
    if (op == QLatin1String("power"))
        return {S("counts"), a.value(S("state")).toString()};
    if (op == QLatin1String("source") || op == QLatin1String("portal") || op == QLatin1String("configure_source"))
        return {S("camera"), op == QLatin1String("source") ? a.value(S("kind")).toString() : QString()};
    if (op == QLatin1String("record") || op == QLatin1String("snapshot") || op == QLatin1String("video"))
        return {S("link"), QString()};
    QStringList kv;
    for (auto it = a.cbegin(); it != a.cend(); ++it)
        if (it.value().typeId() != QMetaType::QVariantList && it.value().typeId() != QMetaType::QString)
            kv << it.key() + QLatin1Char('=') + it.value().toString();
        else if (it.value().typeId() == QMetaType::QString && it.key() != QLatin1String("text"))
            kv << it.key() + QLatin1Char('=') + it.value().toString();
    return {S("counts"), kv.join(QLatin1Char(' '))};
}

} // namespace

Backend::Backend(QObject *parent)
    : QObject(parent),
      m_boxTimer(new QTimer(this)),
      m_ui(new UiMap(this)),
      m_overlay(new Overlay(this)),
      m_stacks(new RowsModel({"number", "numberTint", "struck", "title", "detail", "note", "noteTint", "noteBg", "noteVisible",
                              "rangeNote", "rangeVisible", "pulse"}, this)),
      m_linkRows(new RowsModel({"label", "value", "tint"}, this)),
      m_serverRows(new RowsModel({"label", "value", "tint"}, this)),
      m_servers(new RowsModel({"optLabel", "optOk", "optTint", "optNote", "optNoteVisible", "optActive"}, this)),
      m_maskOpts(new RowsModel({"optLabel", "optOk", "optTint", "optNote", "optNoteVisible", "optActive"}, this)),
      m_counterOpts(new RowsModel({"optLabel", "optOk", "optTint", "optNote", "optNoteVisible", "optActive"}, this)),
      m_deviceOpts(new RowsModel({"optLabel", "optOk", "optTint", "optNote", "optNoteVisible", "optActive"}, this)),
      m_banners(new RowsModel({"text", "tint", "bg"}, this)),
      m_notesList(new RowsModel({"time", "title", "value", "cleared", "detail"}, this)),
      m_actionChoices(new RowsModel({"optLabel", "optOk", "optTint", "optNote", "optNoteVisible", "optActive"}, this)),
      m_workerOpts(new RowsModel({"optLabel", "optOk", "optTint", "optNote", "optNoteVisible", "optActive"}, this)),
      m_statsTimer(new QTimer(this))
{
    // defaults for every ui key the QML binds to
    const QVariantMap c = vm::chrome({});
    for (auto it = c.cbegin(); it != c.cend(); ++it)
        m_ui->insert(it.key(), it.value());
    m_ui->insert(QStringLiteral("statusText"), QStringLiteral("Not connected"));
    m_ui->insert(QStringLiteral("emptyNote"), QStringLiteral("Connect to a server in the Connect tab."));
    m_ui->insert(QStringLiteral("emptyVisible"), true);
    for (const char *k : {"maskNote", "counterNote", "deviceNote"})
        m_ui->insert(QString::fromLatin1(k), QString());
    m_ui->insert(QStringLiteral("maskNoteTint"), QString::fromLatin1(vm::FAINT));
    m_ui->insert(QStringLiteral("deviceNoteTint"), QString::fromLatin1(vm::FAINT));
    m_ui->insert(QStringLiteral("modelsVisible"), false);
    m_ui->insert(QStringLiteral("workersVisible"), false);
    m_ui->insert(QStringLiteral("sam3PromptVisible"), false);
    m_ui->insert(QStringLiteral("sam3PromptNote"), QString());
    m_ui->insert(QStringLiteral("portalVisible"), false);
    m_ui->insert(QStringLiteral("legacyCameraVisible"), true);
    m_ui->insert(QStringLiteral("portalStatus"), QString());
    m_ui->insert(QStringLiteral("portalFeeds"), QString());
    m_ui->insert(QStringLiteral("portalStatusTint"), QString::fromLatin1(vm::MUTED));
    m_ui->insert(QStringLiteral("sourceSetupUsb"), true);
    m_ui->insert(QStringLiteral("sourceSetupRtsp"), false);
    m_ui->insert(QStringLiteral("sourceSetupEnabled"), false);
    m_ui->insert(QStringLiteral("sourceSetupStatus"), QStringLiteral("RealSense is not configured"));
    m_ui->insert(QStringLiteral("sourceSetupTint"), QString::fromLatin1(vm::MUTED));
    m_ui->insert(QStringLiteral("toast"), QString());
    m_ui->insert(QStringLiteral("toastTint"), QString::fromLatin1(vm::MUTED));
    m_ui->insert(QStringLiteral("linkText"), QStringLiteral("Not connected"));
    m_ui->insert(QStringLiteral("linkTint"), QString::fromLatin1(vm::FAINT));
    m_ui->insert(QStringLiteral("connectText"), QStringLiteral("Connect"));
    m_ui->insert(QStringLiteral("online"), false);
    m_ui->insert(QStringLiteral("hasVideo"), false);
    m_ui->insert(QStringLiteral("noVideo"), true);
    m_ui->insert(QStringLiteral("videoNote"), QStringLiteral("Not connected"));
    m_ui->insert(QStringLiteral("fingerprint"), QString());
    m_ui->insert(QStringLiteral("pairedNote"), QString());
    m_ui->insert(QStringLiteral("serverName"), QString());
    m_ui->insert(QStringLiteral("zoomed"), false);
    m_ui->insert(QStringLiteral("bannerVisible"), false);
    m_ui->insert(QStringLiteral("bannerText"), QString());
    m_ui->insert(QStringLiteral("bannerTint"), QString::fromLatin1(vm::MUTED));
    m_ui->insert(QStringLiteral("showDetails"), false);
    m_ui->insert(QStringLiteral("glance"), false);
    m_ui->insert(QStringLiteral("notGlance"), true);
    m_ui->insert(QStringLiteral("zoomText"), QStringLiteral("1×"));
    m_ui->insert(QStringLiteral("totalVisible"), false);                  // TOTAL over TrayVision's island rows
    m_ui->insert(QStringLiteral("totalValue"), QString());
    m_ui->insert(QStringLiteral("totalNote"), QString());
    m_ui->insert(QStringLiteral("totalTint"), QString::fromLatin1(vm::TEXT));
    m_ui->insert(QStringLiteral("totalStruck"), false);
    m_ui->insert(QStringLiteral("ptzEnabled"), false);                    // the 20x PTZ camera (state.ptz.ptz20x), absent on old servers
    m_ui->insert(QStringLiteral("ptzState"), QString());
    m_ui->insert(QStringLiteral("ptzBackSaved"), false);
    m_ui->insert(QStringLiteral("ptzMsg"), QString());
    m_ui->insert(QStringLiteral("ptzDurations"), QVariantList());
    m_ui->insert(QStringLiteral("circleVisible"), false);                 // circle mode: the chip, the mode, the pan gesture
    m_ui->insert(QStringLiteral("videoMode"), QString());                  // "", circle, note or draw: one at a time
    m_ui->insert(QStringLiteral("videoModeOff"), true);                    // no mode: the picture's own pinch, pan and tap
    m_ui->insert(QStringLiteral("circleOn"), false);
    m_ui->insert(QStringLiteral("panEnabled"), false);
    for (const char *k : {"ptzBackVisible", "ptzStopVisible", "ptzStatusVisible", "ptzSettingsVisible", "ptzDur0Visible", "ptzDur1Visible", "ptzDur2Visible"})
        m_ui->insert(QString::fromLatin1(k), false);
    m_ui->insert(QStringLiteral("ptzStatusText"), QString());
    m_ui->insert(QStringLiteral("ptzStatusTint"), QString::fromLatin1(vm::TEXT));
    for (const char *k : {"ptzDur0Label", "ptzDur1Label", "ptzDur2Label"})
        m_ui->insert(QString::fromLatin1(k), QString());
    m_ui->insert(QStringLiteral("notesOn"), false);                       // island notes and ink (H100 viewer link only)
    m_ui->insert(QStringLiteral("inkOn"), false);
    m_ui->insert(QStringLiteral("inkVisible"), false);                    // the Draw chip, the mode, Undo and Clear
    m_ui->insert(QStringLiteral("drawModeOn"), false);
    m_ui->insert(QStringLiteral("actionSendLabel"), QStringLiteral("Send"));
    m_ui->insert(QStringLiteral("actionSheetOnVideo"), false);             // the sheet is the tablet's own: shown over the video
    m_ui->insert(QStringLiteral("notesListVisible"), false);              // the Count tab's list of recent notes
    m_ui->insert(QStringLiteral("noteVisible"), false);                   // the Note chip, the mode, the number pad
    m_ui->insert(QStringLiteral("noteModeOn"), false);
    m_ui->insert(QStringLiteral("strokeLayerOn"), false);                 // the stroke layer over the video (circle and note modes)
    m_ui->insert(QStringLiteral("padVisible"), false);
    m_ui->insert(QStringLiteral("padOnRight"), true);
    m_ui->insert(QStringLiteral("padHasNote"), false);
    m_ui->insert(QStringLiteral("padCanSend"), false);
    m_ui->insert(QStringLiteral("padTitle"), QString());
    m_ui->insert(QStringLiteral("padReadout"), QString());
    m_ui->insert(QStringLiteral("modeHintVisible"), false);               // a small status pill for note and draw mode
    m_ui->insert(QStringLiteral("modeHintText"), QString());
    for (const char *k : {"ovX", "ovY", "ovW", "ovH"})
        m_ui->insert(QLatin1String(k), 0.0);
#ifdef Q_OS_DARWIN
    m_ui->insert(QStringLiteral("monoFamily"), QStringLiteral("Menlo"));          // as before on the Mac and the iPad
#else
    m_ui->insert(QStringLiteral("monoFamily"), QFontDatabase::systemFont(QFontDatabase::FixedFont).family());
#endif

    m_analytics = new Analytics({}, this);
    m_statsView = new StatsView(m_analytics, this);
    connect(m_statsView, &StatsView::toast, this, [this](const QString &text, bool bad) { toast(text, bad ? vm::BAD : vm::ACCENT); });
    m_dec = createVideoDecoder();
    m_decoderName = m_dec->name();
    m_dec->onFrame = [this](FramePtr f) {                   // the decoder's thread
        m_slot.put(std::move(f));
        if (!m_framePending.exchange(true))
            QMetaObject::invokeMethod(this, &Backend::onFrame, Qt::QueuedConnection);
    };

    m_link = new LinkClient;
    m_link->moveToThread(&m_linkThread);
    connect(&m_linkThread, &QThread::finished, m_link, &QObject::deleteLater);
    VideoDecoder *dec = m_dec.get();
    std::atomic<quint64> *resets = &m_decResets;
    m_link->onWelcome = [dec, resets](const QJsonObject &w) {        // the link thread, before this connection's first video
        const QJsonObject v = w.value(QStringLiteral("video")).toObject();
        dec->reset();
        ++*resets;
        dec->open(v.value(QStringLiteral("codec")).toString(QStringLiteral("h264")),
                  QSize(v.value(QStringLiteral("w")).toInt(), v.value(QStringLiteral("h")).toInt()));
    };
    m_link->onVideo = [dec](const QByteArray &au, quint32 seq, qint64 pts, bool key) { dec->decode(au, seq, pts, key); };
    connect(m_link, &LinkClient::status, this, &Backend::onLinkStatus);
    connect(m_link, &LinkClient::certificate, this, &Backend::onCertificate);
    connect(m_link, &LinkClient::paired, this, &Backend::onPaired);
    connect(m_link, &LinkClient::message, this, &Backend::onMessage);
    m_linkThread.setObjectName(QStringLiteral("link"));
    m_linkThread.start();

    connect(m_statsTimer, &QTimer::timeout, this, &Backend::onStats);
    m_statsTimer->start(1000);
    m_inkTimer = new QTimer(this);
    m_inkTimer->setSingleShot(true);
    connect(m_inkTimer, &QTimer::timeout, this, [this] {          // a confirmed stroke the server's ink did not replace in time
        m_inkJobs.erase(std::remove_if(m_inkJobs.begin(), m_inkJobs.end(), [](const InkJob &j) { return j.state == InkJob::Confirmed; }), m_inkJobs.end());
        refreshInkLayer();
    });
    m_inkWatchdog = new QTimer(this);
    m_inkWatchdog->setSingleShot(true);
    connect(m_inkWatchdog, &QTimer::timeout, this, [this] {      // the server answers within a second; 8 s is a lost command
        const auto sent = [](const InkJob &j) { return j.state == InkJob::Sent; };
        if (std::any_of(m_inkJobs.cbegin(), m_inkJobs.cend(), sent)) {
            m_inkJobs.erase(std::remove_if(m_inkJobs.begin(), m_inkJobs.end(), sent), m_inkJobs.end());
            toast(QStringLiteral("The server did not answer a drawing command"), vm::WARN);
            refreshInkLayer();
            pumpInk();
        }
    });
    m_boxTimer->setSingleShot(true);
    connect(m_boxTimer, &QTimer::timeout, this, [this] { if (m_circle) m_circle->hideBox(); });
    connect(qGuiApp, &QGuiApplication::applicationStateChanged, this, &Backend::onAppState);

    m_host = m_settings.value(QStringLiteral("last/host")).toString();
    m_port = m_settings.value(QStringLiteral("last/port"), 8770).toInt();
    m_recent = m_settings.value(QStringLiteral("servers/recent")).toStringList();
    m_background = m_settings.value(QStringLiteral("app/background"), true).toBool();
    m_autoGlance = m_settings.value(QStringLiteral("ui/autoGlance"), true).toBool();
    m_lastInputMs = QDateTime::currentMSecsSinceEpoch();
    refreshServers();
    closeActionSheet();
    applyDisplay();
}

Backend::~Backend()
{
    m_analytics->shutdown();
    QMetaObject::invokeMethod(m_link, &LinkClient::close, Qt::BlockingQueuedConnection);
    m_linkThread.quit();
    m_linkThread.wait();
    m_dec.reset();
}

QObject *Backend::ui() const { return m_ui; }
QObject *Backend::workerOptions() const { return m_workerOpts; }
QObject *Backend::actionChoices() const { return m_actionChoices; }
QObject *Backend::bannersModel() const { return m_banners; }
QObject *Backend::stacksModel() const { return m_stacks; }
QObject *Backend::linkRows() const { return m_linkRows; }
QObject *Backend::serverRows() const { return m_serverRows; }
QObject *Backend::shapesModel() const { return m_overlay->shapes(); }
QObject *Backend::dotsModel() const { return m_overlay->dots(); }
QObject *Backend::heatModel() const { return m_overlay->heat(); }
QObject *Backend::tagsModel() const { return m_overlay->tags(); }
QObject *Backend::serversModel() const { return m_servers; }
QObject *Backend::maskOptions() const { return m_maskOpts; }
QObject *Backend::counterOptions() const { return m_counterOpts; }
QObject *Backend::deviceOptions() const { return m_deviceOpts; }
QObject *Backend::glanceModel() const { return m_overlay->glance(); }
QObject *Backend::pulseModel() const { return m_overlay->pulses(); }
QObject *Backend::notesModel() const { return m_notesList; }
QObject *Backend::inkModel() const { return m_overlay->inkLayer(); }

void Backend::setUi(const QString &k, const QVariant &v)
{
    if (m_ui->value(k) != v)
        m_ui->insert(k, v);
}

void Backend::toast(const QString &text, const char *tint)
{
    setUi(QStringLiteral("toast"), text);
    setUi(QStringLiteral("toastTint"), QString::fromLatin1(tint ? tint : vm::MUTED));
    m_toastAt = QDateTime::currentMSecsSinceEpoch();
}

// ---------------------------------------------------------------------- controls
void Backend::on(const char *name, const char *signal, std::function<void()> fn)
{
    QObject *o = m_controls.value(QLatin1String(name));
    if (!o) {
        qWarning("Backend: no control named %s", name);
        return;
    }
    QObject::connect(o, signal, new Relay(std::move(fn), this), SLOT(fire()));
}

bool Backend::checked(const char *name) const
{
    QObject *o = m_controls.value(QLatin1String(name));
    return o && o->property("checked").toBool();
}

QString Backend::text(const char *name) const
{
    QObject *o = m_controls.value(QLatin1String(name));
    return o ? o->property("text").toString().trimmed() : QString();
}

void Backend::bind(QObject *root)
{
    m_controls.clear();
    if (!root->objectName().isEmpty())
        m_controls.insert(root->objectName(), root);
    for (QObject *o : root->findChildren<QObject *>())
        if (!o->objectName().isEmpty())
            m_controls.insert(o->objectName(), o);

    m_video = qobject_cast<VideoItem *>(m_controls.value(QStringLiteral("video")));
    if (m_video) {
        m_video->setSlot(&m_slot);
        connect(m_video, &VideoItem::videoRectChanged, this, &Backend::onVideoRect);
        onVideoRect();
    }

    m_zoomRoot = m_controls.value(QStringLiteral("zoomRoot"));
    if (m_zoomRoot) {
        for (const char *sig : {SIGNAL(scaleChanged()), SIGNAL(xChanged()), SIGNAL(yChanged())})
            QObject::connect(m_zoomRoot, sig, new Relay([this] { clampZoom(); }, this), SLOT(fire()));
    }
    if (QObject *pinch = m_controls.value(QStringLiteral("pinch")))         // a pinch ended: crisp labels at the new zoom
        QObject::connect(pinch, SIGNAL(activeChanged()), new Relay([this, pinch] {
            if (!pinch->property("active").toBool() && m_zoomRoot)
                m_overlay->setZoom(m_zoomRoot->property("scale").toDouble());
        }, this), SLOT(fire()));
    if (QObject *tap = m_controls.value(QStringLiteral("zoomTap")))
        QObject::connect(tap, SIGNAL(doubleTapped(QEventPoint,Qt::MouseButton)), new Relay([this] { resetZoom(); }, this), SLOT(fire()));
    on("btnZoomReset", SIGNAL(clicked()), [this] { resetZoom(); });
    on("btnZoomIn", SIGNAL(clicked()), [this] { zoomStep(kZoomChip, viewportCentre()); });
    on("btnZoomOut", SIGNAL(clicked()), [this] { zoomStep(1.0 / kZoomChip, viewportCentre()); });
    on("btnCircle", SIGNAL(clicked()), [this] { setVideoMode(m_videoMode == QLatin1String("circle") ? QString() : QStringLiteral("circle")); });
    on("btnNote", SIGNAL(clicked()), [this] { setVideoMode(m_videoMode == QLatin1String("note") ? QString() : QStringLiteral("note")); });
    for (int i = 0; i < 10; ++i) {                                          // the number pad of a note
        const QString name = QStringLiteral("padKey%1").arg(i);
        on(name.toLatin1().constData(), SIGNAL(clicked()), [this, i] { padKey(i); });
    }
    on("btnDraw", SIGNAL(clicked()), [this] { setVideoMode(m_videoMode == QLatin1String("draw") ? QString() : QStringLiteral("draw")); });
    on("btnInkUndo", SIGNAL(clicked()), [this] { queueInk(QStringLiteral("undo")); });
    on("btnInkClear", SIGNAL(clicked()), [this] { askClearInk(); });
    on("padClear", SIGNAL(clicked()), [this] { m_padDigits.clear(); m_padFresh = false; updatePadUi(); });
    on("padSend", SIGNAL(clicked()), [this] { padSend(false); });
    on("padRemove", SIGNAL(clicked()), [this] { padSend(true); });
    on("padCancel", SIGNAL(clicked()), [this] { closeNotePad(); });
    on("btnPtzBack", SIGNAL(clicked()), [this] { sendPtz(QStringLiteral("back")); });
    on("btnPtzStop", SIGNAL(clicked()), [this] { sendPtz(QStringLiteral("stop")); });
    for (int i = 0; i < 3; ++i) {                                           // the zoom time: a setting, kept like the others
        const QString name = QStringLiteral("ptzDur%1").arg(i);
        on(name.toLatin1().constData(), SIGNAL(clicked()), [this, i] {
            const QList<int> choices = ptz::durationChoices(m_ptz);
            if (i >= choices.size())
                return;
            m_settings.setValue(QStringLiteral("ptz/duration_s"), choices[i]);
            updatePtzUi();
        });
    }
    on("btnDetails", SIGNAL(clicked()), [this] {
        m_showDetails = !m_showDetails;
        setUi(QStringLiteral("showDetails"), m_showDetails);
        if (QObject *o = m_controls.value(QStringLiteral("btnDetails")))
            o->setProperty("active", m_showDetails);
    });
    on("btnGlance", SIGNAL(clicked()), [this] { setGlance(true); });
    on("tgAutoGlance", SIGNAL(toggled()), [this] {
        m_autoGlance = checked("tgAutoGlance");
        m_settings.setValue(QStringLiteral("ui/autoGlance"), m_autoGlance);
    });
    if (QObject *o = m_controls.value(QStringLiteral("tgAutoGlance")))
        o->setProperty("checked", m_autoGlance);
    qGuiApp->installEventFilter(this);
#if defined(Q_OS_IOS) || defined(Q_OS_ANDROID)
    // The Pencil / S Pen acts as a finger. Installed after this filter, so it runs first (last installed, first called):
    // the mouse events it makes then pass through eventFilter() like a finger's press.
    if (!m_pen) {
        m_pen = new PenInput(this);
        m_pen->setViewport(qobject_cast<QQuickItem *>(m_controls.value(QStringLiteral("viewport"))));    // palm rejection
        qGuiApp->installEventFilter(m_pen);
    }
#endif
    m_circle = qobject_cast<CircleCapture *>(m_controls.value(QStringLiteral("circle")));
    if (m_circle) {
        m_circle->setPen(m_pen);                                            // null on the desktop: the item sees stylus mouse events itself
        connect(m_circle, &CircleCapture::strokeStarted, this, &Backend::onCircleStarted);
        connect(m_circle, &CircleCapture::strokeFinished, this, &Backend::onCaptureStroke);
    }

    on("pwRun", SIGNAL(clicked()), [this] { command(QStringLiteral("power"), {{QStringLiteral("state"), QStringLiteral("running")}}); });
    on("pwPause", SIGNAL(clicked()), [this] { command(QStringLiteral("power"), {{QStringLiteral("state"), QStringLiteral("paused")}}); });
    on("pwOff", SIGNAL(clicked()), [this] { command(QStringLiteral("power"), {{QStringLiteral("state"), QStringLiteral("off")}}); });
    const std::pair<const char *, const char *> toggles[] = {{"tgCounter", "counter"}, {"tgMasks", "masks"}, {"tgOverlay", "overlay"},
                                                             {"tgInstances", "instances"}, {"tgBoxes", "boxes"}, {"tgPoints", "points"},
                                                             {"tgHeat", "heat"}};
    for (const auto &[name, key] : toggles) {
        const char *n = name, *k = key;
        on(n, SIGNAL(toggled()), [this, n, k] { command(QStringLiteral("toggle"), {{QLatin1String(k), checked(n)}}); });
    }
    static QByteArray chipNames[5];
    for (int i = 0; i < 5; ++i) {
        chipNames[i] = QByteArray("pChip") + QByteArray::number(i);
        const double v = QString::fromLatin1(kMinp[i]).toDouble();
        on(chipNames[i].constData(), SIGNAL(clicked()), [this, v] { command(QStringLiteral("toggle"), {{QStringLiteral("minp"), v}}); });
    }
    on("btnRec", SIGNAL(clicked()), [this] {
        command(QStringLiteral("record"), {{QStringLiteral("on"), !m_ui->value(QStringLiteral("recOn")).toBool()}});
    });
    on("btnSnap", SIGNAL(clicked()), [this] { command(QStringLiteral("snapshot")); });
    on("segCam102", SIGNAL(clicked()), [this] { command(QStringLiteral("source"), {{QStringLiteral("kind"), QStringLiteral("cam102")}}); });
    on("segCam129", SIGNAL(clicked()), [this] { command(QStringLiteral("source"), {{QStringLiteral("kind"), QStringLiteral("cam129")}}); });
    // All portal commands are handled in C++; QML remains declarative.
    struct PortalChoice { const char *name; const char *field; const char *value; };
    const PortalChoice choices[] = {
        {"viewRealSense", "source", "realsense"}, {"viewPtz5x", "source", "ptz5x"}, {"viewPtz20x", "source", "ptz20x"},
        {"modeSingle", "mode", "single"}, {"modePriority", "mode", "priority"}, {"modeAll", "mode", "all"},
        {"priorityRealSense", "priority_feed", "realsense"}, {"priorityPtz5x", "priority_feed", "ptz5x"}, {"priorityPtz20x", "priority_feed", "ptz20x"},
        {"primaryNative", "primary_profile", "native"}, {"primary1080p", "primary_profile", "1080p"}, {"primary720p", "primary_profile", "720p"},
        {"preview720p", "preview_profile", "720p"}, {"preview480p", "preview_profile", "480p"}
    };
    for (const auto &choice : choices) {
        const QString field = QString::fromLatin1(choice.field), value = QString::fromLatin1(choice.value);
        on(choice.name, SIGNAL(clicked()), [this, field, value] {
            if (field == QLatin1String("source"))
                command(QStringLiteral("source"), {{QStringLiteral("kind"), value}});
            else
                command(QStringLiteral("portal"), {{field, value}});
        });
    }
    on("sourceUsb", SIGNAL(clicked()), [this] {
        m_sourceSetupInitialized = true;
        setUi(QStringLiteral("sourceSetupUsb"), true);
        setUi(QStringLiteral("sourceSetupRtsp"), false);
    });
    on("sourceRtsp", SIGNAL(clicked()), [this] {
        m_sourceSetupInitialized = true;
        setUi(QStringLiteral("sourceSetupUsb"), false);
        setUi(QStringLiteral("sourceSetupRtsp"), true);
    });
    on("saveRealSense", SIGNAL(clicked()), [this] {
        const bool usb = m_ui->value(QStringLiteral("sourceSetupUsb")).toBool();
        QVariantMap args{{QStringLiteral("feed_id"), QStringLiteral("realsense")},
                         {QStringLiteral("type"), usb ? QStringLiteral("usb") : QStringLiteral("rtsp")}};
        if (usb) {
            args.insert(QStringLiteral("serial"), text("sourceSerial").trimmed());
            const QString width = text("sourceWidth"), height = text("sourceHeight"), fps = text("sourceFps");
            for (const auto &[field, value] : {std::pair{QStringLiteral("width"), width},
                                             std::pair{QStringLiteral("height"), height},
                                             std::pair{QStringLiteral("fps"), fps}}) {
                if (value.trimmed().isEmpty()) continue;
                bool valid = false;
                const int number = value.toInt(&valid);
                if (!valid) { toast(QStringLiteral("USB width, height and fps must be whole numbers"), vm::BAD); return; }
                args.insert(field, number);
            }
        } else {
            args.insert(QStringLiteral("url"), text("sourceUrl").trimmed());
        }
        command(QStringLiteral("configure_source"), args);
        // Credentials are sent to the Jetson, never saved in the tablet settings.
        if (m_linkState == QLatin1String("online"))
            if (QObject *field = m_controls.value(QStringLiteral("sourceUrl"))) field->setProperty("text", QString());
    });
    for (const auto &[name, feed] : {std::pair{"inferRealSense", "realsense"}, std::pair{"inferPtz5x", "ptz5x"}, std::pair{"inferPtz20x", "ptz20x"}}) {
        const char *control = name;
        const QString fid = QString::fromLatin1(feed);
        on(control, SIGNAL(toggled()), [this, control, fid] {
            auto policy = m_state.value(QStringLiteral("portal")).toObject().value(QStringLiteral("policy")).toObject();
            QVariantList feeds = policy.value(QStringLiteral("inference_feeds")).toArray().toVariantList();
            feeds.removeAll(fid);
            if (checked(control)) feeds.append(fid);
            command(QStringLiteral("portal"), {{QStringLiteral("inference_feeds"), feeds}});
            applyPortal(m_state); // Keep switches on applied state until the server confirms.
        });
    }
    for (int i = 0; i < 8; ++i) {
        const QString name = QStringLiteral("dispLayer%1").arg(i);
        on(name.toLatin1().constData(), SIGNAL(toggled()), [this, name, i] {
            if (i >= m_display.layers.size()) return;
            QObject *control = m_controls.value(name);
            if (!control) return;
            m_layerOverride.insert(m_display.layers[i].id, control->property("checked").toBool());
            applyDisplay();
        });
    }
    for (int i = 0; i < 6; ++i) {
        const QString name = QStringLiteral("actBtn%1").arg(i);
        on(name.toLatin1().constData(), SIGNAL(clicked()), [this, i] { pressAction(false, i); });
    }
    for (int i = 0; i < 4; ++i) {
        const QString name = QStringLiteral("gActBtn%1").arg(i);
        on(name.toLatin1().constData(), SIGNAL(clicked()), [this, i] { pressAction(true, i); });
    }
    on("actionSend", SIGNAL(clicked()), [this] { submitAction(); });
    on("actionCancel", SIGNAL(clicked()), [this] { closeActionSheet(); });
    on("videoActionSend", SIGNAL(clicked()), [this] { submitAction(); });        // the same confirm, over the video (Clear marks)
    on("videoActionCancel", SIGNAL(clicked()), [this] { closeActionSheet(); });
    on("actionField", SIGNAL(accepted()), [this] { submitAction(); });
    if (QObject *o = m_controls.value(QStringLiteral("actionChoice")))
        QObject::connect(o, SIGNAL(activated(int)), new IntRelay([this](int i) { m_actionChoice = i; }, this), SLOT(fire(int)));
    on("btnConnect", SIGNAL(clicked()), [this] {
        if (m_wantConnected)
            disconnectServer();
        else
            connectServer(text("hostField"), text("portField").toInt(), text("codeField"));
    });
    on("btnForget", SIGNAL(clicked()), [this] {
        if (m_host.isEmpty())
            return;
        m_settings.remove(serverKey());
        toast(QStringLiteral("Forgot the pairing with %1. Enter a new code to pair again.").arg(m_host));
        setUi(QStringLiteral("pairedNote"), QString());
    });
    on("tgBackground", SIGNAL(toggled()), [this] {
        m_background = checked("tgBackground");
        m_settings.setValue(QStringLiteral("app/background"), m_background);
        updateKeepAlive();
    });
    if (QObject *o = m_controls.value(QStringLiteral("tgBackground")))
        o->setProperty("checked", m_background);
    if (QObject *o = m_controls.value(QStringLiteral("serverSelect")))
        QObject::connect(o, SIGNAL(activated(int)), new IntRelay([this](int i) { pickServer(i); }, this), SLOT(fire(int)));
    for (const auto &[name, kind] : {std::pair{"selMask", "mask"}, std::pair{"selCounter", "counter"}, std::pair{"selDevice", "device"}}) {
        const QString k = QString::fromLatin1(kind);
        if (QObject *o = m_controls.value(QString::fromLatin1(name)))
            QObject::connect(o, SIGNAL(activated(int)), new IntRelay([this, k](int i) { pickModel(k, i); }, this), SLOT(fire(int)));
    }
    if (QObject *o = m_controls.value(QStringLiteral("selWorker")))
        QObject::connect(o, SIGNAL(activated(int)), new IntRelay([this](int i) { pickWorker(i); }, this), SLOT(fire(int)));
    on("applySam3Prompt", SIGNAL(clicked()), [this] {
        if (!m_ui->value(QStringLiteral("sam3PromptVisible")).toBool())
            return;
        const QString prompt = text("sam3Prompt");
        if (prompt.isEmpty() || prompt.toUcs4().size() > 256) {
            toast(QStringLiteral("Enter a prompt of 1–256 characters"), vm::WARN);
            return;
        }
        command(QStringLiteral("sam3_prompt"), {{QStringLiteral("text"), prompt}});
    });
    m_statsView->bind(root);
    if (QObject *o = m_controls.value(QStringLiteral("tabs"))) {        // the tab shown last time
        o->setProperty("currentIndex", m_settings.value(QStringLiteral("ui/tab"), 0).toInt());
        m_statsView->setOpen(o->property("currentIndex").toInt() == kStatsTab);
        QObject::connect(o, SIGNAL(currentIndexChanged()), new Relay([this, o] {
            m_settings.setValue(QStringLiteral("ui/tab"), o->property("currentIndex").toInt());
            m_statsView->setOpen(o->property("currentIndex").toInt() == kStatsTab);
        }, this), SLOT(fire()));
    }
    if (QObject *o = m_controls.value(QStringLiteral("hostField")))
        o->setProperty("text", m_host);
    if (QObject *o = m_controls.value(QStringLiteral("portField")))
        o->setProperty("text", QString::number(m_port));
    if (!m_host.isEmpty() && m_settings.contains(serverKey() + QStringLiteral("/token")))
        setUi(QStringLiteral("pairedNote"), QStringLiteral("Paired with %1 (%2)").arg(m_host,
                                                         m_settings.value(serverKey() + QStringLiteral("/server")).toString()));
}

void Backend::start(const QString &host, int port, const QString &code)
{
    if (!host.isEmpty()) {
        connectServer(host, port, code);
        return;
    }
    // reopened: back to the server it was connected to when it was closed (unless Disconnect was pressed)
    if (m_settings.value(QStringLiteral("last/autoConnect")).toBool() && !m_host.isEmpty()
        && m_settings.contains(serverKey() + QStringLiteral("/token")))
        connectServer(m_host, m_port, QString());
}

int Backend::command(const QString &op, const QVariantMap &args)
{
    const QVariantMap msg{{QStringLiteral("t"), QStringLiteral("cmd")}, {QStringLiteral("id"), m_cmdId + 1},
                          {QStringLiteral("op"), op}, {QStringLiteral("args"), args}};
    const auto [cat, summary] = cmdInfo(op, args);
    m_analytics->touch();
    if (m_linkState != QLatin1String("online")) {
        m_analytics->command(0, op, summary, cat, false);
        if (m_replaying)                                     // --replay never sends: print what a live link would
            qInfo().noquote() << "replay: would send" << QJsonDocument(QJsonObject::fromVariantMap(msg)).toJson(QJsonDocument::Compact);
        toast(QStringLiteral("Not connected to a server"), vm::WARN);
        return 0;
    }
    ++m_cmdId;
    m_analytics->command(m_cmdId, op, summary, cat, true);
    QMetaObject::invokeMethod(m_link, "send", Qt::QueuedConnection, Q_ARG(QVariantMap, msg));
    return m_cmdId;
}

// ---------------------------------------------------------------------- the link
void Backend::connectServer(const QString &host, int port, const QString &code)
{
    m_replaying = false;
    if (host.isEmpty() || port <= 0) {
        toast(QStringLiteral("Enter the server's address and port"), vm::WARN);
        return;
    }
    m_host = host;
    m_port = port;
    m_analytics->setServer(host, QString());
    m_sourceSetupInitialized = false;
    if (QObject *o = m_controls.value(QStringLiteral("hostField")))      // show what we connect to (also when started with --connect)
        o->setProperty("text", host);
    if (QObject *o = m_controls.value(QStringLiteral("portField")))
        o->setProperty("text", QString::number(port));
    m_settings.setValue(QStringLiteral("last/host"), host);
    m_settings.setValue(QStringLiteral("last/port"), port);
    const QString token = m_settings.value(serverKey() + QStringLiteral("/token")).toString();
    const QString pin = m_settings.value(serverKey() + QStringLiteral("/fingerprint")).toString();
    const QString digits = QString(code).remove(QLatin1Char(' '));
    if (token.isEmpty() && digits.size() != 6) {
        toast(QStringLiteral("First time: enter the 6-digit pairing code the server shows"), vm::WARN);
        return;
    }
    QVariantMap target{{QStringLiteral("host"), host}, {QStringLiteral("port"), port}, {QStringLiteral("device"), platform::deviceModel()},
                       {QStringLiteral("name"), platform::deviceName()}};
    if (const QVariantMap decode = platform::videoDecodeLimits(); !decode.isEmpty())
        target.insert(QStringLiteral("decode"), decode);
    if (!token.isEmpty()) {
        target.insert(QStringLiteral("token"), token);
        target.insert(QStringLiteral("fingerprint"), pin);
    } else {
        target.insert(QStringLiteral("code"), digits);
    }
    m_wantConnected = true;
    m_settings.setValue(QStringLiteral("last/autoConnect"), true);
    rememberServer();
    setUi(QStringLiteral("connectText"), QStringLiteral("Disconnect"));
    QMetaObject::invokeMethod(m_link, "open", Qt::QueuedConnection, Q_ARG(QVariantMap, target));
}

void Backend::disconnectServer(bool byUser)
{
    m_wantConnected = false;
    if (byUser)
        m_settings.setValue(QStringLiteral("last/autoConnect"), false);
    updateKeepAlive();
    setUi(QStringLiteral("connectText"), QStringLiteral("Connect"));
    QMetaObject::invokeMethod(m_link, &LinkClient::close, Qt::QueuedConnection);
}

void Backend::onLinkStatus(const QString &state, const QString &detail)
{
    if (state != m_prevLinkState) {                      // the Stats tab's link events: connect, reconnect, lost, disconnect, error
        if (state == QLatin1String("online")) {
            m_analytics->event(QStringLiteral("link"), m_everOnline ? QStringLiteral("reconnect") : QStringLiteral("connect"),
                               detail + (m_host.isEmpty() ? QString() : QStringLiteral(" (%1)").arg(m_host)));
            m_everOnline = true;
        } else if (m_prevLinkState == QLatin1String("online")) {
            m_analytics->event(QStringLiteral("link"), state == QLatin1String("offline") ? QStringLiteral("disconnect") : QStringLiteral("lost"), detail);
        } else if (state == QLatin1String("error")) {
            m_analytics->event(QStringLiteral("link"), QStringLiteral("error"), detail);
        }
        m_prevLinkState = state;
    }
    m_linkState = state;
    const char *tint = state == QLatin1String("online") ? vm::ACCENT : state == QLatin1String("connecting") ? vm::WARN
                       : state == QLatin1String("error") ? vm::BAD : vm::FAINT;
    setUi(QStringLiteral("linkText"), detail);
    setUi(QStringLiteral("linkTint"), QString::fromLatin1(tint));
    setUi(QStringLiteral("online"), state == QLatin1String("online"));
    setUi(QStringLiteral("videoNote"), state == QLatin1String("online") ? QStringLiteral("Waiting for video…") : detail);
    if (state == QLatin1String("error")) {
        m_wantConnected = false;
        setUi(QStringLiteral("connectText"), QStringLiteral("Connect"));
        toast(detail, vm::BAD);
    }
    updateKeepAlive();
    refreshServers();
    updatePtzUi();
    if (state != QLatin1String("online")) {
        dropInkJobs();                                   // nothing drawn here is queued past a lost link
        m_globalDisplay = {};
        setUi(QStringLiteral("statusText"), detail);
        setUi(QStringLiteral("statusTint"), QString::fromLatin1(tint));
        platform::keepScreenOn(false);
        if (!m_wantConnected) {                          // Disconnect: nothing left on screen
            m_display = {};
            resetDisplayKeepAlive();
            m_displayFeed.clear();
            m_overlay->clear();
            m_labelsRec = {};
            m_labelsAt = {};
            if (m_video)
                m_video->clearVideo();
            setUi(QStringLiteral("hasVideo"), false);
            setUi(QStringLiteral("noVideo"), true);
        }                                                // a lost link keeps the last counts, greyed, with the banner
        refreshCounts();
    } else {
        platform::keepScreenOn(true);
    }
}

void Backend::onCertificate(const QString &fp)
{
    setUi(QStringLiteral("fingerprint"), fp.left(23) + QStringLiteral("…"));
}

void Backend::onPaired(const QString &token, const QString &fp, const QString &server)
{
    m_settings.setValue(serverKey() + QStringLiteral("/token"), token);
    m_settings.setValue(serverKey() + QStringLiteral("/fingerprint"), fp);
    m_settings.setValue(serverKey() + QStringLiteral("/server"), server);
    m_settings.sync();
    m_analytics->setServer(m_host, server);
    m_analytics->event(QStringLiteral("link"), QStringLiteral("paired"), QStringLiteral("Paired with %1 (%2)").arg(server, m_host));
    if (QObject *o = m_controls.value(QStringLiteral("codeField")))
        o->setProperty("text", QString());
    setUi(QStringLiteral("pairedNote"), QStringLiteral("Paired with %1 (%2)").arg(m_host, server));
    toast(QStringLiteral("Paired with %1. Check the fingerprint matches the one the server shows: %2…").arg(server, fp.left(23)), vm::ACCENT);
}

void Backend::replay(const QJsonArray &messages)
{
    m_replaying = true;
    setUi(QStringLiteral("videoNote"), QString());
    for (const auto &message : messages)
        if (message.isObject()) onMessage(message.toObject());
}

void Backend::onMessage(const QJsonObject &m)
{
    const QString t = m.value(QStringLiteral("t")).toString();
    if (t == QLatin1String("welcome")) {
        const QJsonObject v = m.value(QStringLiteral("video")).toObject(), fr = m.value(QStringLiteral("frame")).toObject();
        m_codec = v.value(QStringLiteral("codec")).toString();
        m_videoSize = QSize(v.value(QStringLiteral("w")).toInt(), v.value(QStringLiteral("h")).toInt());
        m_frameSize = QSize(fr.value(QStringLiteral("w")).toInt(1920), fr.value(QStringLiteral("h")).toInt(1080));
        m_decoderName = m_dec->name();                        // opened for this stream on the link thread before this message
        // A stream bigger than this tablet decodes: a server without the smaller-stream option sent the native one anyway.
        const QVariantList lim = platform::videoDecodeLimits().value(m_codec).toList();
        if (lim.size() == 2 && !m_videoSize.isEmpty()) {
            const int W = lim[0].toInt(), H = lim[1].toInt(), w = m_videoSize.width(), h = m_videoSize.height();
            if (!((w <= W && h <= H) || (w <= H && h <= W)))
                toast(QStringLiteral("This tablet decodes %1 up to %2×%3; the server sends %4×%5 and has no smaller stream for it")
                          .arg(m_codec == QLatin1String("hevc") ? QStringLiteral("HEVC") : QStringLiteral("H.264"))
                          .arg(W).arg(H).arg(w).arg(h), vm::BAD);
        }
        setUi(QStringLiteral("serverName"), m.value(QStringLiteral("server")).toString());
        m_analytics->setServer(m_host, m.value(QStringLiteral("server")).toString());
        if (m_video) {
            m_video->setColor(v.value(QStringLiteral("matrix")).toString(), v.value(QStringLiteral("range")).toString());
            m_video->setFrameSize(m_videoSize);
        }
        onVideoRect();
        if (m_inBackground)                                   // reconnected while in the background: counts only
            QTimer::singleShot(0, this, [this] { videoOn(false); });
    } else if (t == QLatin1String("state")) {
        applyState(m);
        notifyBanners();
    } else if (t == QLatin1String("labels")) {
        ++m_labels;
        onLabels(m);
        notifyBanners();
        emit labelsArrived();
        QStringList counts;
        if (m_display.present && m_display.headline.present)
            counts << m_display.headline.label + QLatin1Char(' ') + m_display.headline.value;
        if (!m_display.present) for (const auto &v : m.value(QStringLiteral("stacks")).toArray()) {
            const QJsonObject x = v.toObject();
            if (!x.value(QStringLiteral("skipped")).toBool() && x.value(QStringLiteral("shown")).isDouble())
                counts << QStringLiteral("stack %1: %2").arg(x.value(QStringLiteral("track")).toInt()).arg(x.value(QStringLiteral("shown")).toInt());
        }
        const QString text = m_ui->value(QStringLiteral("serverName")).toString()
                             + (counts.isEmpty() ? QString() : QStringLiteral(" · ") + counts.join(QStringLiteral(", ")));
        if (text != m_keepText) {
            m_keepText = text;
            platform::keepAliveText(text);
        }
    } else if (t == QLatin1String("reply")) {
        const bool ok = m.value(QStringLiteral("ok")).toBool();
        const bool stroke = inkReply(m.value(QStringLiteral("id")).toInt(), ok);    // a stroke's own feedback is the stroke: no toast for it
        m_analytics->reply(m.value(QStringLiteral("id")).toInt(), ok,
                           ok ? m.value(QStringLiteral("message")).toString() : m.value(QStringLiteral("error")).toString(m.value(QStringLiteral("msg")).toString()));
        if (!ok)
            toast(m.value(QStringLiteral("error")).toString(m.value(QStringLiteral("msg")).toString()), vm::BAD);
        else if (!stroke) {
            if (m.value(QStringLiteral("message")).isString())
                toast(m.value(QStringLiteral("message")).toString(), vm::ACCENT);
            else if (m.value(QStringLiteral("pending")).toBool())
                toast(QStringLiteral("Request accepted; applying on the server…"), vm::WARN);
            else if (m.contains(QStringLiteral("snapshot")))
                toast(QStringLiteral("Snapshot saved on the server"), vm::ACCENT);
        }
    } else if (t == QLatin1String("pong")) {              // the answer to the link's ping: its round trip, for the Stats tab
        const qint64 at = qint64(m.value(QStringLiteral("at")).toDouble(-1));
        if (at > 0)
            m_rttMs = std::max<qint64>(0, QDateTime::currentMSecsSinceEpoch() - at);
    } else if (t == QLatin1String("event") || t == QLatin1String("error")) {
        toast(m.value(QStringLiteral("error")).toString(m.value(QStringLiteral("type")).toString()), t == QLatin1String("error") ? vm::BAD : vm::MUTED);
    }
}

void Backend::applyState(const QJsonObject &st)
{
    m_globalDisplay = disp::parse(st.value(QStringLiteral("display")), true);
    const QJsonObject previousMask = m_state.value(QStringLiteral("models")).toObject().value(QStringLiteral("mask")).toObject();
    const bool changedFeed = m_state.value(QStringLiteral("feed_id")) != st.value(QStringLiteral("feed_id"));
    const QString selectedMask = st.value(QStringLiteral("models")).toObject().value(QStringLiteral("mask")).toObject()
        .value(QStringLiteral("selected")).toString();
    if (m_display.present && (changedFeed || (!selectedMask.isEmpty()
        && selectedMask != m_labelsRec.value(QStringLiteral("mask_model")).toString()))) {
        m_display = {};
        resetDisplayKeepAlive();
        m_displayFeed.clear();
        m_labelsRec = {};
        m_labelsAt = {};
        m_overlay->clear();
    }
    if (changedFeed)
        setVideoMode(QString());                         // a mode belongs to the picture it was entered on
    const QJsonObject prevState = m_state;
    m_state = st;
    const QVariantMap c = vm::chrome(st);
    for (auto it = c.cbegin(); it != c.cend(); ++it)
        setUi(it.key(), it.value());
    applyPortal(st);
    applyPtz(st);
    applyNotes(st);
    applyInk(st);
    statsOnState(prevState, st);
    refreshCounts();
    const QString empty = vm::emptyNote(st);
    setUi(QStringLiteral("emptyNote"), empty);
    setUi(QStringLiteral("emptyVisible"), !empty.isEmpty() && !m_display.present);
    m_serverRows->setRows(vm::serverRows(st));
    m_maskOpts->setRows(vm::modelOptions(st, QStringLiteral("mask")));
    m_counterOpts->setRows(vm::modelOptions(st, QStringLiteral("counter")));
    m_deviceOpts->setRows(vm::modelOptions(st, QStringLiteral("device")));
    for (const auto &[name, kind] : {std::pair{"selMask", "mask"}, std::pair{"selCounter", "counter"}, std::pair{"selDevice", "device"}}) {
        QObject *o = m_controls.value(QString::fromLatin1(name));
        const int i = vm::modelSelected(st, QString::fromLatin1(kind));
        if (o && o->property("currentIndex").toInt() != i)
            o->setProperty("currentIndex", i);            // the selection (what runs may still be loading: see the note)
    }
    const QVariantMap mn = vm::modelNotes(st);
    for (auto it = mn.cbegin(); it != mn.cend(); ++it)
        setUi(it.key(), it.value());
    // An experimental taxonomy does not inherit the legacy counting controls.
    for (const char *name : {"tgCounter", "selDevice"})
        if (QObject *control = m_controls.value(QString::fromLatin1(name)))
            control->setProperty("enabled", mn.value(QStringLiteral("counterSupported")).toBool());
    setUi(QStringLiteral("modelsVisible"), m_maskOpts->count() > 0);
    const QJsonObject mask = st.value(QStringLiteral("models")).toObject().value(QStringLiteral("mask")).toObject();
    const bool promptVisible = mask.value(QStringLiteral("selected")).toString() == QLatin1String("sam31")
                               && mask.value(QStringLiteral("prompt_supported")).toBool();
    const QString appliedPrompt = mask.value(QStringLiteral("prompt")).toString();
    const QString desiredPrompt = st.value(QStringLiteral("desired")).toObject().value(QStringLiteral("sam3_prompt")).toString(appliedPrompt);
    setUi(QStringLiteral("sam3PromptVisible"), promptVisible);
    setUi(QStringLiteral("sam3PromptNote"), appliedPrompt.isEmpty() ? QStringLiteral("Waiting for applied prompt") :
          (desiredPrompt != appliedPrompt ? QStringLiteral("Applying: %1 · Applied: %2").arg(desiredPrompt, appliedPrompt) :
                                           QStringLiteral("Applied: %1").arg(appliedPrompt)));
    if (QObject *field = m_controls.value(QStringLiteral("sam3Prompt"))) {
        if (promptVisible && (changedFeed || !previousMask.value(QStringLiteral("prompt_supported")).toBool()
            || (!field->property("activeFocus").toBool() && previousMask.value(QStringLiteral("prompt")).toString() != appliedPrompt)))
            field->setProperty("text", desiredPrompt);
    }
    const QVariantMap w = vm::widgetState(st);
    for (auto it = w.cbegin(); it != w.cend(); ++it) {
        QObject *o = m_controls.value(it.key());
        if (!o)
            continue;
        const char *prop = o->metaObject()->indexOfProperty("active") >= 0 ? "active" : "checked";
        if (o->property(prop) != it.value())
            o->setProperty(prop, it.value());
    }
    const QJsonObject tg = st.value(QStringLiteral("toggles")).toObject();
    OverlayOptions o;
    o.overlay = tg.value(QStringLiteral("overlay")).toBool(true) && tg.value(QStringLiteral("masks")).toBool(true);
    o.instances = tg.value(QStringLiteral("instances")).toBool(true);
    o.boxes = tg.value(QStringLiteral("boxes")).toBool(true);
    o.points = tg.value(QStringLiteral("points")).toBool(true);
    o.heat = tg.value(QStringLiteral("heat")).toBool(false);
    o.minp = tg.value(QStringLiteral("minp")).toDouble(0.2);
    m_overlay->setOptions(o);
    updateVideoModes();                                  // the overlay was just rebuilt: do the display's rows still have shapes
}

void Backend::applyPortal(const QJsonObject &st)
{
    const auto portal = st.value(QStringLiteral("portal")).toObject();
    const auto workers = disp::workers(portal);
    m_workerOpts->setRows(disp::workerRows(workers));
    setUi(QStringLiteral("workersVisible"), !workers.isEmpty());
    int selectedWorker = -1;
    for (int i = 0; i < workers.size(); ++i)
        if (workers[i].state == QLatin1String("active") || workers[i].state == QLatin1String("lost")) { selectedWorker = i; break; }
    if (QObject *o = m_controls.value(QStringLiteral("selWorker")))
        o->setProperty("currentIndex", selectedWorker);
    const auto policy = portal.value(QStringLiteral("policy")).toObject();
    const bool present = !portal.isEmpty(), pending = portal.value(QStringLiteral("pending")).toBool();
    setUi(QStringLiteral("portalVisible"), present);
    setUi(QStringLiteral("legacyCameraVisible"), !present);
    setUi(QStringLiteral("sourceSetupEnabled"), present && !pending);
    const QString error = portal.value(QStringLiteral("error")).toString();
    QString status = QStringLiteral("Applied: %1 · priority %2 · primary %3 · preview %4")
        .arg(policy.value(QStringLiteral("mode")).toString(), policy.value(QStringLiteral("priority_feed")).toString(),
             policy.value(QStringLiteral("primary_profile")).toString(), policy.value(QStringLiteral("preview_profile")).toString());
    if (pending) status += QStringLiteral(" · Applying requested policy…");
    if (!error.isEmpty()) status += QStringLiteral(" · Error: ") + error;
    setUi(QStringLiteral("portalStatus"), status);
    setUi(QStringLiteral("portalStatusTint"), QString::fromLatin1(!error.isEmpty() ? vm::BAD : pending ? vm::WARN : vm::MUTED));
    QStringList descriptions;
    QHash<QString, bool> configured, forwarded;
    for (const auto &item : portal.value(QStringLiteral("feeds")).toArray()) {
        const auto feed = item.toObject();
        const QString fid = feed.value(QStringLiteral("id")).toString();
        configured[fid] = feed.value(QStringLiteral("configured")).toBool();
        forwarded[fid] = feed.value(QStringLiteral("forwarded")).toBool();
        if (fid == QLatin1String("realsense")) {
            const auto setup = feed.value(QStringLiteral("source_config")).toObject();
            if (!m_sourceSetupInitialized && setup.value(QStringLiteral("configured")).toBool()) {
                m_sourceSetupInitialized = true;
                const bool usb = setup.value(QStringLiteral("type")).toString() == QLatin1String("usb");
                setUi(QStringLiteral("sourceSetupUsb"), usb);
                setUi(QStringLiteral("sourceSetupRtsp"), !usb);
                for (const auto &[control, field] : {std::pair{"sourceSerial", "serial"}, std::pair{"sourceWidth", "width"},
                                                    std::pair{"sourceHeight", "height"}, std::pair{"sourceFps", "fps"}}) {
                    if (QObject *o = m_controls.value(QString::fromLatin1(control)))
                        o->setProperty("text", setup.value(QString::fromLatin1(field)).toVariant().toString());
                }
            }
            QString setupStatus = QStringLiteral("Jetson: %1 · %2 · %3")
                .arg(setup.value(QStringLiteral("type")).toString(QStringLiteral("unconfigured")),
                     setup.value(QStringLiteral("endpoint")).toString(),
                     setup.value(QStringLiteral("status")).toString());
            const QString setupError = feed.value(QStringLiteral("error")).toString();
            if (!setupError.isEmpty()) setupStatus += QStringLiteral(" · ") + setupError;
            setUi(QStringLiteral("sourceSetupStatus"), setupStatus);
            setUi(QStringLiteral("sourceSetupTint"), QString::fromLatin1(!setupError.isEmpty() ? vm::BAD :
                setup.value(QStringLiteral("pending")).toBool() ? vm::WARN : vm::MUTED));
        }
        const auto source = feed.value(QStringLiteral("source")).toObject(), video = feed.value(QStringLiteral("video")).toObject();
        QString line = QStringLiteral("%1: source %2×%3, forwarded %4×%5 at %6 fps (%7)")
            .arg(feed.value(QStringLiteral("label")).toString(fid)).arg(source.value(QStringLiteral("width")).toInt())
            .arg(source.value(QStringLiteral("height")).toInt()).arg(video.value(QStringLiteral("w")).toInt())
            .arg(video.value(QStringLiteral("h")).toInt()).arg(video.value(QStringLiteral("fps")).toDouble())
            .arg(feed.value(QStringLiteral("status")).toString());
        const QString feedError = feed.value(QStringLiteral("error")).toString();
        if (!feedError.isEmpty()) line += QStringLiteral(" · ") + feedError;
        descriptions << line;
    }
    setUi(QStringLiteral("portalFeeds"), descriptions.join(QLatin1Char('\n')));
    const auto inference = policy.value(QStringLiteral("inference_feeds")).toArray();
    const QString selected = viewFeed();
    struct Choice { const char *name; const char *field; const char *value; };
    const Choice choices[] = {
        {"viewRealSense", "view", "realsense"}, {"viewPtz5x", "view", "ptz5x"}, {"viewPtz20x", "view", "ptz20x"},
        {"modeSingle", "mode", "single"}, {"modePriority", "mode", "priority"}, {"modeAll", "mode", "all"},
        {"priorityRealSense", "priority_feed", "realsense"}, {"priorityPtz5x", "priority_feed", "ptz5x"}, {"priorityPtz20x", "priority_feed", "ptz20x"},
        {"primaryNative", "primary_profile", "native"}, {"primary1080p", "primary_profile", "1080p"}, {"primary720p", "primary_profile", "720p"},
        {"preview720p", "preview_profile", "720p"}, {"preview480p", "preview_profile", "480p"}
    };
    for (const auto &choice : choices) {
        if (QObject *o = m_controls.value(QString::fromLatin1(choice.name))) {
            const QString field = QString::fromLatin1(choice.field), value = QString::fromLatin1(choice.value);
            const bool view = field == QLatin1String("view");
            o->setProperty("active", view ? selected == value : policy.value(field).toString() == value);
            o->setProperty("enabled", present && (view || !pending));
        }
    }
    for (const auto &[name, feed] : {std::pair{"inferRealSense", "realsense"}, std::pair{"inferPtz5x", "ptz5x"}, std::pair{"inferPtz20x", "ptz20x"}}) {
        const QString fid = QString::fromLatin1(feed);
        if (QObject *o = m_controls.value(QString::fromLatin1(name))) {
            o->setProperty("checked", inference.contains(fid));
            o->setProperty("enabled", present && !pending && configured.value(fid) && forwarded.value(fid));
        }
    }
}

QString Backend::viewFeed() const
{
    QString selected = m_state.value(QStringLiteral("feed_id")).toString(
        m_state.value(QStringLiteral("source")).toObject().value(QStringLiteral("kind")).toString());
    if (selected == QLatin1String("cam102")) selected = QStringLiteral("ptz5x");
    if (selected == QLatin1String("cam129")) selected = QStringLiteral("ptz20x");
    return selected;
}

// The optional state.ptz record. Old servers never send it: everything stays at the defaults then.
void Backend::applyPtz(const QJsonObject &st)
{
    const ptz::Camera prev = m_ptz;
    m_ptz = ptz::parse(st, ptz::feedId());
    if (prev.present && m_ptz.present && prev.state != m_ptz.state)
        m_analytics->event(QStringLiteral("camera"), QStringLiteral("ptz"), QStringLiteral("%1: %2 \u2192 %3%4").arg(ptz::feedId(), prev.state, m_ptz.state,
                           m_ptz.msg.isEmpty() ? QString() : QStringLiteral(" (%1)").arg(m_ptz.msg)), ptz::feedId());
    setUi(QStringLiteral("ptzEnabled"), m_ptz.present && m_ptz.enabled);
    setUi(QStringLiteral("ptzState"), m_ptz.state);
    setUi(QStringLiteral("ptzBackSaved"), m_ptz.backSaved);
    setUi(QStringLiteral("ptzMsg"), m_ptz.msg);
    QVariantList durations;
    for (int d : m_ptz.durations)
        durations.append(d);
    setUi(QStringLiteral("ptzDurations"), durations);
    if (m_ptz.state == QLatin1String("moving") && prev.state != QLatin1String("moving")) {   // the camera took the region: the outline has done its job
        m_boxTimer->stop();
        if (m_circle)
            m_circle->hideBox();
    }
    updatePtzUi();
}

// The optional state.notes and state.ink records: absent on every link but the H100's viewer link, then nothing is offered.
void Backend::applyNotes(const QJsonObject &st)
{
    m_notes = notes::parse(st);
    setUi(QStringLiteral("notesOn"), m_notes.present && m_notes.on);
    const bool listed = m_notes.present && m_notes.on && !m_notes.recent.isEmpty();
    m_notesList->setRows(listed ? notes::listRows(m_notes) : QList<QVariantMap>());
    setUi(QStringLiteral("notesListVisible"), listed);
}

void Backend::applyInk(const QJsonObject &st)
{
    const qint64 prevRev = m_ink.rev;
    m_ink = ink::parse(st);
    setUi(QStringLiteral("inkOn"), m_ink.present && m_ink.on);
    if (m_ink.rev != prevRev) {                          // the server's ink moved on: the strokes it confirmed are in it now
        m_inkJobs.erase(std::remove_if(m_inkJobs.begin(), m_inkJobs.end(), [](const InkJob &j) { return j.state == InkJob::Confirmed; }), m_inkJobs.end());
    }
    refreshInkLayer();
    updateModeHint();
}

QString Backend::inkFeed() const
{
    return m_ink.feed.isEmpty() ? viewFeed() : m_ink.feed;
}

bool Backend::inkFeedOk() const
{
    const QString shown = viewFeed();
    return m_ink.feed.isEmpty() || shown.isEmpty() || m_ink.feed == shown;
}

void Backend::refreshInkLayer()
{
    QList<ink::Stroke> all;
    if (m_ink.present && m_ink.on && inkFeedOk())
        all = m_ink.strokes;
    for (const InkJob &j : std::as_const(m_inkJobs))
        if (j.what == QLatin1String("add") && j.feed == inkFeed())
            for (const auto &pts : j.strokes) {
                ink::Stroke s;
                s.id = QStringLiteral("local");
                s.color = QStringLiteral("accent");
                s.pts = pts;
                all.append(s);
            }
    m_overlay->setInk(all);
}

void Backend::sendPtz(const QString &what, const QVariantMap &extra)
{
    QVariantMap args{{QStringLiteral("feed"), ptz::feedId()}, {QStringLiteral("do"), what}};
    for (auto it = extra.cbegin(); it != extra.cend(); ++it)
        args.insert(it.key(), it.value());
    command(QStringLiteral("ptz"), args);
}

void Backend::updatePtzUi()
{
    const bool online = m_linkState == QLatin1String("online") || m_replaying;
    m_ptzEligible = online && !m_glance && m_ptz.present && m_ptz.enabled && viewFeed() == ptz::feedId();
    setUi(QStringLiteral("circleVisible"), m_ptzEligible);
    updateVideoModes();
    setUi(QStringLiteral("ptzBackVisible"), m_ptzEligible && ptz::canBack(m_ptz));
    setUi(QStringLiteral("ptzStopVisible"), m_ptzEligible && ptz::canStop(m_ptz));
    // a word for the state; in circle mode with nothing else to say, how to use it
    QString word = ptz::statusWord(m_ptz);
    const char *tint = vm::TEXT;
    if (ptz::isError(m_ptz))
        tint = vm::BAD;
    else if (m_ptz.state == QLatin1String("zoomed"))
        tint = vm::ACCENT;
    else if (m_ptz.state == QLatin1String("idle") && !word.isEmpty())
        tint = vm::WARN;                                                    // the server's last word, e.g. it lost the region
    if (word.isEmpty() && m_videoMode == QLatin1String("circle"))
        word = QStringLiteral("Draw around a region"), tint = vm::MUTED;
    setUi(QStringLiteral("ptzStatusVisible"), m_ptzEligible && !word.isEmpty());
    setUi(QStringLiteral("ptzStatusText"), word);
    setUi(QStringLiteral("ptzStatusTint"), QString::fromLatin1(tint));
    // the zoom-time setting: 4, 8, 15 s, limited to the server's list
    const bool offered = m_ptz.present && m_ptz.enabled;
    setUi(QStringLiteral("ptzSettingsVisible"), offered);
    const QList<int> choices = offered ? ptz::durationChoices(m_ptz) : QList<int>();
    const int chosen = ptzDuration();
    for (int i = 0; i < 3; ++i) {
        setUi(QStringLiteral("ptzDur%1Visible").arg(i), i < choices.size());
        setUi(QStringLiteral("ptzDur%1Label").arg(i), i < choices.size() ? QStringLiteral("%1 s").arg(choices[i]) : QString());
        if (QObject *o = m_controls.value(QStringLiteral("ptzDur%1").arg(i)))
            o->setProperty("active", i < choices.size() && choices[i] == chosen);
    }
}

int Backend::ptzDuration() const
{
    const int saved = m_settings.value(QStringLiteral("ptz/duration_s"), ptz::kDefaultDuration).toInt();
    return ptz::pickDuration(saved, ptz::durationChoices(m_ptz));
}

void Backend::updatePanUi()
{
    setUi(QStringLiteral("panEnabled"), m_ui->value(QStringLiteral("zoomed")).toBool() && m_videoMode.isEmpty());
}

bool Backend::modeAvailable(const QString &mode) const
{
    if (mode == QLatin1String("circle"))
        return m_ptzEligible;
    if (mode == QLatin1String("note"))
        return m_noteEligible;
    if (mode == QLatin1String("draw"))
        return m_drawEligible;
    return false;
}

void Backend::updateVideoModes()
{
    const bool online = m_linkState == QLatin1String("online") || m_replaying;
    const qint64 now = QDateTime::currentMSecsSinceEpoch();
    if (m_overlay->hasRowTargets())
        m_rowsSeenMs = now;
    const bool rows = m_rowsSeenMs && now - m_rowsSeenMs < kBlinkMs;     // row-linked shapes now, or a moment ago
    m_noteEligible = online && !m_glance && m_notes.present && m_notes.on && rows;
    setUi(QStringLiteral("noteVisible"), m_noteEligible);
    m_drawEligible = online && !m_glance && m_ink.present && m_ink.on && inkFeedOk();
    setUi(QStringLiteral("inkVisible"), m_drawEligible);
    if (!m_videoMode.isEmpty() && !modeAvailable(m_videoMode))
        setVideoMode(QString());
}

void Backend::setVideoMode(const QString &mode)
{
    if (mode == m_videoMode)
        return;
    if (!mode.isEmpty() && !modeAvailable(mode))
        return;
    const QString old = m_videoMode;
    m_videoMode = mode;
    if (old == QLatin1String("circle")) {                                    // what the mode left on screen goes with it
        m_boxTimer->stop();
        if (m_circle) {
            m_circle->cancel();
            m_circle->hideBox();
        }
    } else if (old == QLatin1String("note")) {
        closeNotePad();
    } else if (old == QLatin1String("draw") && m_actionLocal) {
        closeActionSheet();                                                  // the Clear confirm goes with the mode
    }
    if (m_circle) {
        m_circle->cancel();
        m_circle->setTapMode(mode == QLatin1String("note"));
    }
    setUi(QStringLiteral("videoMode"), mode);
    setUi(QStringLiteral("videoModeOff"), mode.isEmpty());
    setUi(QStringLiteral("circleOn"), mode == QLatin1String("circle"));
    setUi(QStringLiteral("noteModeOn"), mode == QLatin1String("note"));
    setUi(QStringLiteral("drawModeOn"), mode == QLatin1String("draw"));
    setUi(QStringLiteral("strokeLayerOn"), !mode.isEmpty());
    updatePanUi();
    updateModeHint();
    updatePtzUi();                                                           // the status word says how to use circle mode
}

void Backend::updateModeHint()
{
    QString text;
    if (m_videoMode == QLatin1String("note"))
        text = QStringLiteral("Tap an island to note its count");
    else if (m_videoMode == QLatin1String("draw"))
        text = m_ink.strokes.isEmpty() ? QStringLiteral("Draw on the picture") : ink::hint(m_ink);
    setUi(QStringLiteral("modeHintVisible"), !text.isEmpty());
    setUi(QStringLiteral("modeHintText"), text);
}

// ---------------------------------------------------------------------- island notes
const disp::Row *Backend::rowById(const QString &id) const
{
    for (const disp::Row &r : m_display.rows)
        if (r.id == id)
            return &r;
    return nullptr;
}

QString Backend::noteOfRow(const QString &id) const
{
    for (const disp::Shape &s : m_display.shapes)
        if (s.row == id && !s.note.isEmpty())
            return s.note;
    return {};
}

bool Backend::padRowValid()
{
    if (rowById(m_padRow)) {
        m_padMissingMs = 0;
        return true;
    }
    const qint64 now = QDateTime::currentMSecsSinceEpoch();
    if (!m_padMissingMs)
        m_padMissingMs = now;
    return now - m_padMissingMs < kBlinkMs;
}

void Backend::noteTap(const QPolygonF &tap)
{
    const QRectF b = ptz::bounds(tap);
    if (std::max(b.width(), b.height()) >= kTapPx)
        return;                                          // a drag, not a tap
    const QString row = rowAtView(b.center());
    if (row.isEmpty() || !rowById(row)) {
        toast(QStringLiteral("Tap inside an island"), vm::WARN);
        return;
    }
    openNotePad(row);
}

void Backend::openNotePad(const QString &row)
{
    const disp::Row *r = rowById(row);
    if (!r)
        return;
    m_padRow = row;
    m_padFeed = m_displayFeed;
    const QString had = noteOfRow(row);                  // an island that has a note opens with it, and can drop it
    m_padHadNote = !had.isEmpty();
    m_padFresh = m_padHadNote;
    m_padDigits = had;
    // the pad goes to the side of the video away from the island
    bool right = true;
    auto *z = qobject_cast<QQuickItem *>(m_zoomRoot.data());
    QQuickItem *vp = z ? z->parentItem() : nullptr;
    const QRectF vr = m_video ? m_video->videoRect() : QRectF();
    const QRectF where = m_overlay->rowBounds(row);
    if (vp && !vr.isEmpty() && !where.isEmpty())
        right = z->mapToItem(vp, vr.topLeft() + where.center()).x() < vp->width() / 2;
    setUi(QStringLiteral("padOnRight"), right);
    setUi(QStringLiteral("padTitle"), notes::padTitle(r->title, r->value));
    setUi(QStringLiteral("padHasNote"), m_padHadNote);
    updatePadUi();
    setUi(QStringLiteral("padVisible"), true);
}

void Backend::closeNotePad()
{
    m_padRow.clear();
    m_padFeed.clear();
    m_padDigits.clear();
    m_padHadNote = false;
    m_padFresh = false;
    m_padMissingMs = 0;
    setUi(QStringLiteral("padVisible"), false);
    setUi(QStringLiteral("padTitle"), QString());
    setUi(QStringLiteral("padHasNote"), false);
    updatePadUi();
}

void Backend::updatePadUi()
{
    setUi(QStringLiteral("padReadout"), m_padDigits);
    setUi(QStringLiteral("padCanSend"), !m_padRow.isEmpty() && !m_padDigits.isEmpty());
}

void Backend::padKey(int digit)
{
    if (m_padRow.isEmpty() || digit < 0 || digit > 9)
        return;
    QString n = m_padFresh || m_padDigits == QLatin1String("0") ? QString() : m_padDigits;    // typing over a note replaces it; no leading zero
    n += QChar('0' + digit);
    if (n.toInt() > m_notes.max)
        return;                                          // 0 to 999 (or what the server says)
    m_padDigits = n;
    m_padFresh = false;
    updatePadUi();
}

void Backend::padSend(bool remove)
{
    if (m_padRow.isEmpty())
        return;
    if (!remove && m_padDigits.isEmpty()) {
        toast(QStringLiteral("Type a number first"), vm::WARN);
        return;
    }
    const QString feed = m_padFeed;                      // the feed the operator tapped on
    if (!padRowValid() || feed.isEmpty() || (!m_displayFeed.isEmpty() && m_displayFeed != feed)) {     // the picture changed under the pad
        closeNotePad();
        return;
    }
    const double seq = m_labelsRec.value(QStringLiteral("seq")).toDouble(-1);
    command(QStringLiteral("annotate"), notes::annotateArgs(feed, m_padRow, remove ? QVariant() : QVariant(m_padDigits.toInt()),
                                                            seq >= 0 ? qint64(seq) : -1));
    closeNotePad();                                      // no pill until the server's record carries the note
}

QPointF Backend::viewToSource(const QPointF &p) const
{
    auto *z = qobject_cast<QQuickItem *>(m_zoomRoot.data());
    QQuickItem *vp = z ? z->parentItem() : nullptr;
    const QRectF r = m_video ? m_video->videoRect() : QRectF();
    if (!vp || r.isEmpty())
        return {};
    const QPointF q = z->mapFromItem(vp, p);             // undo the tablet's own zoom and pan: the overlay's unzoomed frame
    return {(q.x() - r.x()) / r.width(), (q.y() - r.y()) / r.height()};
}

QPointF Backend::sourceToView(const QPointF &uv) const
{
    auto *z = qobject_cast<QQuickItem *>(m_zoomRoot.data());
    QQuickItem *vp = z ? z->parentItem() : nullptr;
    const QRectF r = m_video ? m_video->videoRect() : QRectF();
    if (!vp || r.isEmpty())
        return {};
    return z->mapToItem(vp, QPointF(r.x() + uv.x() * r.width(), r.y() + uv.y() * r.height()));
}

QString Backend::rowAtView(const QPointF &p) const
{
    auto *z = qobject_cast<QQuickItem *>(m_zoomRoot.data());
    QQuickItem *vp = z ? z->parentItem() : nullptr;
    const QRectF r = m_video ? m_video->videoRect() : QRectF();
    if (!vp || r.isEmpty())
        return {};
    // the overlay sits on the picture's rectangle inside zoomRoot: its own coordinates are zoomRoot's minus the rectangle's corner
    return m_overlay->rowAt(z->mapFromItem(vp, p) - r.topLeft(), z->scale());
}

void Backend::onCircleStarted()
{
    const FramePtr f = m_slot.latest();                  // the newest decoded frame: the one on screen, or the next
    m_strokeSeq = f && f->seq ? qint64(f->seq) : -1;     // 0: the decoder could not tell
}

void Backend::onCaptureStroke(const QPolygonF &stroke)
{
    if (m_videoMode == QLatin1String("circle"))
        onCircleStroke(stroke);
    else if (m_videoMode == QLatin1String("note"))
        noteTap(stroke);
    else if (m_videoMode == QLatin1String("draw"))
        onInkStroke(stroke);
}

void Backend::onCircleStroke(const QPolygonF &stroke)
{
    if (m_videoMode != QLatin1String("circle") || !m_ptzEligible)
        return;
    const QRectF b = ptz::bounds(stroke);                // viewport px
    if (std::max(b.width(), b.height()) < kCircleMinPx)
        return;                                          // a tap, not a loop
    const QRectF vr = m_video ? m_video->videoRect() : QRectF();
    if (vr.isEmpty())
        return;
    // the stroke's box on the source frame (0..1), the part that lies on the picture
    const QRectF raw = QRectF(viewToSource(b.topLeft()), viewToSource(b.bottomRight())).normalized();
    const QRectF on = raw.intersected(QRectF(0, 0, 1, 1));
    if (on.width() <= 0 || on.height() <= 0)
        return;                                          // drawn beside the picture
    const QRectF box = ptz::fitToFrame(on);
    QPolygonF outline;                                   // the region as the viewer sees it now, closed (the stroke layer fills the viewport)
    for (const QPointF &c : {box.topLeft(), box.topRight(), box.bottomRight(), box.bottomLeft(), box.topLeft()})
        outline << sourceToView(c);
    if (m_circle)
        m_circle->showBox(outline);
    m_boxTimer->start(kCircleBoxMs);
    auto r4 = [](double v) { return std::round(v * 10000) / 10000; };
    QVariantMap extra{{QStringLiteral("box"), QVariantList{r4(box.left()), r4(box.top()), r4(box.right()), r4(box.bottom())}},
                      {QStringLiteral("duration_s"), ptzDuration()}};
    if (m_strokeSeq >= 0)
        extra.insert(QStringLiteral("seq"), m_strokeSeq);
    sendPtz(QStringLiteral("circle"), extra);
}

// ---------------------------------------------------------------------- freehand ink
void Backend::onInkStroke(const QPolygonF &stroke)
{
    if (m_videoMode != QLatin1String("draw") || !m_drawEligible)
        return;
    // View -> source frame, through the tablet's own zoom and pan. The part of the stroke on the picture is kept; what lies on
    // the black bars beside it is not (each piece on the picture is a stroke of its own).
    QList<QList<QPointF>> strokes;
    QPolygonF run;
    auto flush = [&] {
        const QList<QPointF> p = ink::prepare(run);
        if (!p.isEmpty())
            strokes.append(p);
        run.clear();
    };
    for (const QPointF &v : stroke) {
        const QPointF s = viewToSource(v);
        if (s.x() < 0 || s.x() > 1 || s.y() < 0 || s.y() > 1)
            flush();
        else
            run << s;
    }
    flush();
    for (int i = 0; i < strokes.size(); i += ink::kCmdStrokes)
        queueInk(QStringLiteral("add"), strokes.mid(i, ink::kCmdStrokes));
}

void Backend::queueInk(const QString &what, const QList<QList<QPointF>> &strokes)
{
    if (what == QLatin1String("add") && strokes.isEmpty())
        return;
    InkJob j;
    j.what = what;
    j.strokes = strokes;
    j.feed = inkFeed();                                  // the picture it was drawn on, whatever the tablet shows when it is sent
    j.seq = m_strokeSeq >= 0 ? m_strokeSeq : qint64(m_labelsRec.value(QStringLiteral("seq")).toDouble(-1));
    m_inkJobs.append(j);
    refreshInkLayer();                                   // a stroke stays on screen from the moment the pen lifts
    pumpInk();
}

void Backend::pumpInk()
{
    for (const InkJob &j : std::as_const(m_inkJobs))
        if (j.state == InkJob::Sent)
            return;                                      // one in flight at a time
    for (int i = 0; i < m_inkJobs.size(); ++i) {
        InkJob &j = m_inkJobs[i];
        if (j.state != InkJob::Queued)
            continue;
        const QVariantMap args = j.what == QLatin1String("add") ? ink::addArgs(j.feed, j.strokes, j.seq) : ink::doArgs(j.feed, j.what);
        const int id = command(QStringLiteral("ink"), args);
        if (id) {
            j.state = InkJob::Sent;
            j.cmd = id;
            j.rev = m_ink.rev;
            m_inkWatchdog->start(8000);
        } else if (m_replaying) {                        // --replay: nothing answers; a stroke stays as drawn
            if (j.what == QLatin1String("add")) {
                j.state = InkJob::Confirmed;
                j.doneAt = QDateTime::currentMSecsSinceEpoch();
            } else {
                m_inkJobs.removeAt(i--);
            }
            continue;
        } else {                                         // no link: the stroke is lost (command() said so)
            dropInkJobs();
        }
        return;
    }
}

bool Backend::inkReply(int id, bool ok)
{
    for (int i = 0; i < m_inkJobs.size(); ++i) {
        InkJob &j = m_inkJobs[i];
        if (j.state != InkJob::Sent || j.cmd != id)
            continue;
        const bool add = j.what == QLatin1String("add");
        m_inkWatchdog->stop();
        if (!ok || !add || m_ink.rev != j.rev) {         // refused; or an undo / clear; or the server's ink has already moved on
            m_inkJobs.removeAt(i);
        } else {
            j.state = InkJob::Confirmed;                 // drawn here until the server's ink shows it (its next state, a push at once)
            j.doneAt = QDateTime::currentMSecsSinceEpoch();
            m_inkTimer->start(2000);
        }
        refreshInkLayer();
        pumpInk();
        return add && ok;
    }
    return false;
}

void Backend::dropInkJobs()
{
    m_inkJobs.clear();
    m_inkTimer->stop();
    m_inkWatchdog->stop();
    refreshInkLayer();
}

void Backend::askClearInk()
{
    if (m_ink.strokes.isEmpty()) {
        toast(QStringLiteral("No marks to clear"), vm::MUTED);
        return;
    }
    closeActionSheet();
    m_actionLocal = true;                                // the action sheet's own confirm pattern, for the tablet's own action
    m_actionId = QStringLiteral("ink.clear");
    setUi(QStringLiteral("actionSheetTitle"), QStringLiteral("Clear marks"));
    setUi(QStringLiteral("actionSheetText"), QStringLiteral("Remove all %1 marks on this view, including those drawn on other tablets?").arg(m_ink.strokes.size()));
    setUi(QStringLiteral("actionSendLabel"), QStringLiteral("Clear"));
    setUi(QStringLiteral("actionSheetOnVideo"), true);                    // over the video, where the Pencil is, not down the Count tab
    setUi(QStringLiteral("actionSheetVisible"), true);
}

// ---------------------------------------------------------------------- video
void Backend::onFrame()
{
    m_framePending = false;
    ++m_frames;
    if (m_video)
        m_video->frameArrived();
    if (!m_ui->value(QStringLiteral("hasVideo")).toBool()) {
        setUi(QStringLiteral("hasVideo"), true);
        setUi(QStringLiteral("noVideo"), false);
    }
}

void Backend::onVideoRect()
{
    if (!m_video)
        return;
    const QRectF r = m_video->videoRect();
    m_overlay->setView(r, m_frameSize);
    setUi(QStringLiteral("ovX"), r.x());
    setUi(QStringLiteral("ovY"), r.y());
    setUi(QStringLiteral("ovW"), r.width());
    setUi(QStringLiteral("ovH"), r.height());
}

void Backend::onStats()
{
    const quint64 dec = m_dec->decoded, rx = m_link->rxBytes;
    const double fps = double(dec - m_lastDecoded), kbps = double(rx - m_lastRx) * 8 / 1000.0;
    const quint64 shown = m_frames - m_lastFrames;
    m_lastDecoded = dec, m_lastRx = rx, m_lastFrames = m_frames;
    QList<QVariantMap> rows;
    rows << kv(QStringLiteral("Link"), m_ui->value(QStringLiteral("linkText")).toString(),
               m_linkState == QLatin1String("online") ? vm::ACCENT : vm::MUTED);
    if (m_linkState == QLatin1String("online")) {
        rows << kv(QStringLiteral("Video"), QStringLiteral("%1 %2x%3 · %4").arg(m_codec.toUpper()).arg(m_videoSize.width())
                                                .arg(m_videoSize.height()).arg(m_decoderName));
        rows << kv(QStringLiteral("Frames"), QStringLiteral("%1 decoded, %2 drawn a second").arg(fps, 0, 'f', 0).arg(shown));
        rows << kv(QStringLiteral("Data"), QStringLiteral("%1 Mbit/s").arg(kbps / 1000.0, 0, 'f', 1));
        const quint64 errs = m_dec->errors, skipped = m_dec->skipped;
        const QString problem = m_dec->problem();             // e.g. a stream bigger than this tablet decodes
        if (problem != m_decProblem) {
            m_decProblem = problem;
            if (!problem.isEmpty())
                toast(problem, vm::BAD);
        }
        if (!problem.isEmpty())
            rows << kv(QStringLiteral("Decoder"), problem, vm::BAD);
        else if (errs || skipped)
            rows << kv(QStringLiteral("Decoder"), QStringLiteral("%1 errors, %2 waiting for a keyframe").arg(errs).arg(skipped), vm::WARN);
        rows << kv(QStringLiteral("Labels"), QStringLiteral("%1 updates received").arg(m_labels));
    }
    const QString fp = m_ui->value(QStringLiteral("fingerprint")).toString();
    if (!fp.isEmpty())
        rows << kv(QStringLiteral("Certificate"), fp, vm::MUTED);
    rows << kv(QStringLiteral("This tablet"), platform::deviceName(), vm::MUTED);
    m_linkRows->setRows(rows);
    refreshCounts();
    QString tierReason;
    const QString obsT = obsTier(&tierReason);
    m_analytics->tick(obsT, tierReason);
    if (++m_statTicks % 5 == 0 && m_linkState == QLatin1String("online"))
        statsLinkSample();
    m_statsView->setShownFeed(viewFeed());
    if (m_statsView->isOpen() && !m_inBackground)
        m_statsView->refresh();
    if (m_autoGlance && !m_glance && m_linkState == QLatin1String("online") && !m_labelsRec.isEmpty()
        && QDateTime::currentMSecsSinceEpoch() - m_lastInputMs > 20000)
        setGlance(true);                                 // 20 s without a touch: big digits for reading across the room
    if (m_toastAt && QDateTime::currentMSecsSinceEpoch() - m_toastAt > 8000) {
        m_toastAt = 0;
        setUi(QStringLiteral("toast"), QString());
    }
}

void Backend::onAppState(Qt::ApplicationState s)
{
    if (s != Qt::ApplicationActive)
        m_analytics->flush();                            // the OS may stop the app next: what the Stats tab has goes to the file now
    if (s == Qt::ApplicationSuspended || s == Qt::ApplicationHidden) {
        if (!m_wantConnected)
            return;
        if (m_background) {                    // stay connected (the keep-alive holds the process); video pauses, counts keep coming
            if (!m_inBackground) {
                m_inBackground = true;
                videoOn(false);
            }
        } else {                               // no keep-alive: the OS would freeze the socket anyway, so close cleanly
            m_resumeOnActive = true;
            disconnectServer(false);
        }
    } else if (s == Qt::ApplicationActive) {
        if (m_inBackground) {
            m_inBackground = false;
            videoOn(true);
        }
        if (m_resumeOnActive) {
            m_resumeOnActive = false;
            connectServer(m_host, m_port, QString());
        }
    }
}

QString Backend::tierNow() const
{
    if (!m_labelsAt.isValid())
        return QStringLiteral("fresh");
    if (!m_replaying && m_linkState != QLatin1String("online"))
        return QStringLiteral("lost");
    const QString power = m_state.value(QStringLiteral("power")).toObject().value(QStringLiteral("state")).toString();
    if (power == QLatin1String("paused") || power == QLatin1String("off"))
        return QStringLiteral("paused");
    // missed updates, not seconds: stale after two expected intervals without a count
    const double per = m_state.value(QStringLiteral("result")).toObject().value(QStringLiteral("t_ms")).toObject()
                           .value(QStringLiteral("total")).toDouble(3000) / 1000.0;
    const double age = m_labelsAt.msecsTo(QDateTime::currentDateTime()) / 1000.0;
    return age > 2 * std::max(1.5, per) + 2 ? QStringLiteral("stale") : QStringLiteral("fresh");
}

void Backend::onLabels(const QJsonObject &m)
{
    const QString model = m.value(QStringLiteral("mask_model")).toString();
    if (model != m_displayModel) {
        m_layerOverride.clear();
        m_displayModel = model;
    }
    m_display = disp::parse(m.value(QStringLiteral("display")), false);
    m_displayFeed = m.value(QStringLiteral("feed_id")).toString();
    m_overlay->setDisplay(m_display);
    m_labelsRec = m;
    m_labelsAt = QDateTime::currentDateTime();
    m_analytics->observe(stats::observe(m, m_display, m_labelsAt.toMSecsSinceEpoch(), stats::monoMs()));
    if (m_display.present) {
        m_prevShown.clear();
        m_names.clear();
        m_overlay->setLabels(m);
        refreshCounts();
        return;
    }
    const QJsonArray stacks = m.value(QStringLiteral("stacks")).toArray();
    m_names = est::assignNames(stacks, m_names, m_frameSize.width());
    m_overlay->setLabels(m);
    const QString tier = tierNow();
    const QList<StackEst> ests = est::build(m, m_names, tier, m_labelsAt.toString(QStringLiteral("HH:mm:ss")), &m_prevShown);
    QList<int> changed;
    for (const StackEst &e : ests)
        if (e.changed)
            changed.append(e.track);
    refreshCounts(changed);
    if (!changed.isEmpty()) {
        m_overlay->pulse(changed);
        QTimer::singleShot(700, this, [this] { refreshCounts(); });   // the panel digit's pulse ends
    }
}

void Backend::refreshCounts(const QList<int> &pulse)
{
    m_tier = tierNow();
    const QString asOf = m_labelsAt.isValid() ? m_labelsAt.toString(QStringLiteral("HH:mm:ss")) : QString();
    const QList<StackEst> ests = (m_display.present || m_labelsRec.isEmpty()) ? QList<StackEst>()
                                                       : est::build(m_labelsRec, m_names, m_tier, asOf, nullptr);
    m_overlay->setEstimates(ests, m_tier);
    QList<QVariantMap> rows;
    for (const StackEst &e : ests) {
        QString detail;
        if (std::isfinite(e.pool))
            detail = QStringLiteral("Raw reading %1").arg(e.pool, 0, 'f', 2) + (e.rings >= 0 ? QStringLiteral(", %1 rings found").arg(e.rings) : QString());
        const bool held = e.held && !e.struck;
        const QString tint = e.struck ? QString::fromLatin1(vm::FAINT) : held ? QString::fromLatin1(vm::BAD)
                             : e.word == QLatin1String("Settled") ? QString::fromLatin1(vm::TEXT) : e.color.name();
        rows.append({{QStringLiteral("number"), e.digits}, {QStringLiteral("numberTint"), tint}, {QStringLiteral("struck"), e.struck},
                     {QStringLiteral("title"), e.name}, {QStringLiteral("detail"), detail},
                     {QStringLiteral("note"), e.note}, {QStringLiteral("noteTint"), e.color.name()},
                     {QStringLiteral("noteBg"), QString::fromLatin1(held ? vm::BAD_BG : vm::QUIET_BG)},
                     {QStringLiteral("noteVisible"), !e.note.isEmpty()},
                     {QStringLiteral("rangeNote"), e.rangeNote}, {QStringLiteral("rangeVisible"), !e.rangeNote.isEmpty()},
                     {QStringLiteral("pulse"), pulse.contains(e.track)}});
    }
    m_stacks->setRows(m_display.present ? disp::panelRows(m_display, m_tier) : rows);
    // the takeover: when the counts are not fresh, say so across the video, with the clock time of the last count
    QString banner;
    const char *bt = vm::MUTED;
    if ((m_display.present || !ests.isEmpty()) && m_tier != QLatin1String("fresh")) {
        const int ago = int(m_labelsAt.secsTo(QDateTime::currentDateTime()));
        if (m_tier == QLatin1String("lost"))
            banner = QStringLiteral("Connection lost · showing the counts from %1 (%2 s ago)").arg(asOf).arg(ago), bt = vm::BAD;
        else if (m_tier == QLatin1String("paused"))
            banner = QStringLiteral("Counting paused · these counts are from %1").arg(asOf), bt = vm::WARN;
        else
            banner = QStringLiteral("No new count for %1 s · as of %2").arg(ago).arg(asOf), bt = vm::WARN;
    }
    // the footer's freshness line from the tablet's own clock (the server's state message goes quiet when the link drops)
    if (m_labelsAt.isValid()) {
        const int ago = int(m_labelsAt.secsTo(QDateTime::currentDateTime()));
        const double per = m_state.value(QStringLiteral("result")).toObject().value(QStringLiteral("t_ms")).toObject()
                               .value(QStringLiteral("total")).toDouble(0) / 1000.0;
        QString ut;
        const char *tint = vm::ACCENT;
        if (m_tier == QLatin1String("fresh"))
            ut = QStringLiteral("Count updated %1 s ago").arg(ago) + (per > 0 ? QStringLiteral(", %1 s per update").arg(per, 0, 'f', 1) : QString());
        else if (m_tier == QLatin1String("lost"))
            ut = QStringLiteral("No connection · last count %1").arg(asOf), tint = vm::BAD;
        else if (m_tier == QLatin1String("paused"))
            ut = QStringLiteral("Paused · last count %1").arg(asOf), tint = vm::WARN;
        else
            ut = QStringLiteral("No new count for %1 s · last %2").arg(ago).arg(asOf), tint = vm::WARN;
        setUi(QStringLiteral("updateText"), ut);
        setUi(QStringLiteral("updateTint"), QString::fromLatin1(tint));
    }
    setUi(QStringLiteral("bannerVisible"), !banner.isEmpty());
    setUi(QStringLiteral("bannerText"), banner);
    setUi(QStringLiteral("bannerTint"), QString::fromLatin1(bt));
    applyDisplay();
}

void Backend::applyDisplay()
{
    const auto &h = m_display.headline;
    const bool headline = m_display.present && h.present;
    const bool struck = m_tier != QLatin1String("fresh");
    setUi(QStringLiteral("headlineVisible"), headline);
    setUi(QStringLiteral("headlineLabel"), headline ? h.label : QString());
    setUi(QStringLiteral("headlineValue"), headline ? h.value : QString());
    setUi(QStringLiteral("headlineNote"), headline ? h.note : QString());
    setUi(QStringLiteral("headlineTint"), struck ? QString::fromLatin1(vm::FAINT)
        : h.state == QLatin1String("ok") ? QString::fromLatin1(vm::TEXT) : disp::color(h.state).name());
    setUi(QStringLiteral("headlineStruck"), headline && struck);
    const islands::Total total = islands::total(m_display);      // TOTAL over the island rows, above them (the freshness styling of the other counts)
    setUi(QStringLiteral("totalVisible"), total.present);
    setUi(QStringLiteral("totalValue"), total.present ? total.value : QString());
    setUi(QStringLiteral("totalNote"), total.present ? total.note : QString());
    setUi(QStringLiteral("totalTint"), struck ? QString::fromLatin1(vm::FAINT)
        : total.state == QLatin1String("ok") ? QString::fromLatin1(vm::TEXT) : disp::color(total.state).name());
    setUi(QStringLiteral("totalStruck"), total.present && struck);
    setUi(QStringLiteral("legacyLayersVisible"), !m_display.present);
    setUi(QStringLiteral("emptyVisible"), !m_ui->value(QStringLiteral("emptyNote")).toString().isEmpty() && !m_display.present);
    setUi(QStringLiteral("bannerTop"), m_ui->value(QStringLiteral("bannerVisible")).toBool() ? 64 : 8);
    m_banners->setRows(disp::bannerRows(m_globalDisplay, m_display));
    QSet<QString> hidden;
    setUi(QStringLiteral("dispLayersVisible"), m_display.present && !m_display.layers.isEmpty());
    for (int i = 0; i < 8; ++i) {
        const bool visible = m_display.present && i < m_display.layers.size();
        const disp::Layer layer = visible ? m_display.layers[i] : disp::Layer{};
        setUi(QStringLiteral("dispLayer%1Visible").arg(i), visible);
        setUi(QStringLiteral("dispLayer%1Title").arg(i), layer.title);
        setUi(QStringLiteral("dispLayer%1Note").arg(i), layer.note);
        const bool on = visible && m_layerOverride.value(layer.id, layer.on);
        if (visible && !on) hidden.insert(layer.id);
        if (QObject *o = m_controls.value(QStringLiteral("dispLayer%1").arg(i)))
            o->setProperty("checked", on);
    }
    m_overlay->setHiddenLayers(hidden);
    for (int i = 0; i < 6; ++i) {
        const bool visible = m_display.present && i < m_display.actions.size();
        const disp::Action a = visible ? m_display.actions[i] : disp::Action{};
        setUi(QStringLiteral("act%1Visible").arg(i), visible);
        setUi(QStringLiteral("act%1Label").arg(i), visible ? a.label : QString());
        setUi(QStringLiteral("act%1Enabled").arg(i), visible && a.enabled);
    }
    const auto &gh = m_globalDisplay.headline;
    const bool globalHeadline = m_globalDisplay.present && gh.present;
    setUi(QStringLiteral("gHeadlineVisible"), globalHeadline);
    setUi(QStringLiteral("gHeadlineLabel"), globalHeadline ? gh.label : QString());
    setUi(QStringLiteral("gHeadlineValue"), globalHeadline ? gh.value : QString());
    setUi(QStringLiteral("gHeadlineNote"), globalHeadline ? gh.note : QString());
    setUi(QStringLiteral("gHeadlineTint"), gh.state == QLatin1String("ok") ? QString::fromLatin1(vm::TEXT) : disp::color(gh.state).name());
    for (int i = 0; i < 4; ++i) {
        const bool visible = m_globalDisplay.present && i < m_globalDisplay.actions.size();
        const disp::Action a = visible ? m_globalDisplay.actions[i] : disp::Action{};
        setUi(QStringLiteral("gAct%1Visible").arg(i), visible);
        setUi(QStringLiteral("gAct%1Label").arg(i), visible ? a.label : QString());
        setUi(QStringLiteral("gAct%1Enabled").arg(i), visible && a.enabled);
    }
    if (!m_padRow.isEmpty() && (!padRowValid() || (!m_displayFeed.isEmpty() && m_displayFeed != m_padFeed)))
        closeNotePad();                                  // the island is gone, or the picture is another feed's
    updateVideoModes();                                  // the display's rows may have gained or lost their shapes
    if (m_actionLocal && m_videoMode != QLatin1String("draw"))
        closeActionSheet();                              // the Clear confirm belongs to draw mode
    if (!m_actionId.isEmpty() && !m_actionLocal) {
        const auto &actions = m_actionGlobal ? m_globalDisplay.actions : m_display.actions;
        const bool exists = std::any_of(actions.cbegin(), actions.cend(), [this](const disp::Action &a) { return a.id == m_actionId && a.enabled && disp::sameAction(a, m_presentedAction); });
        if (!exists || (!m_actionGlobal && (m_actionFeed != m_labelsRec.value(QStringLiteral("feed_id")) || m_actionModel != m_displayModel)))
            closeActionSheet();
    }
}

// The tier the Stats tab keeps: tierNow() plus the camera being away, and "off" / "wait" for the times that are not observation
// time (not connected by choice, connected but no estimate yet). Priority: lost, camera away, paused, stale, fresh.
QString Backend::obsTier(QString *reason) const
{
    auto why = [reason](const QString &s) { if (reason) *reason = s; };
    if (!m_replaying) {
        if (!m_wantConnected) { why(QStringLiteral("not connected")); return QStringLiteral("off"); }
        if (m_linkState != QLatin1String("online")) { why(m_ui->value(QStringLiteral("linkText")).toString()); return QStringLiteral("lost"); }
    }
    if (!m_labelsAt.isValid()) { why(QStringLiteral("waiting for the first estimate")); return QStringLiteral("wait"); }
    const QJsonObject power = m_state.value(QStringLiteral("power")).toObject();
    const QString ps = power.value(QStringLiteral("state")).toString(), pr = power.value(QStringLiteral("reason")).toString();
    const bool away = (viewFeed() == ptz::feedId() && m_ptz.present && !m_ptz.state.isEmpty() && m_ptz.state != QLatin1String("idle"))
                      || (ps == QLatin1String("paused") && pr.contains(QLatin1String("camera"), Qt::CaseInsensitive));
    if (away) {
        why(QStringLiteral("camera %1").arg(m_ptz.state.isEmpty() || m_ptz.state == QLatin1String("idle") ? pr : m_ptz.state));
        return QStringLiteral("ptz");
    }
    const QString tier = tierNow();
    if (tier == QLatin1String("paused"))
        why(pr.isEmpty() ? (ps == QLatin1String("off") ? QStringLiteral("models off") : QStringLiteral("paused by the operator")) : pr);
    else if (tier == QLatin1String("stale"))
        why(QStringLiteral("no new estimate for %1 s").arg(m_labelsAt.secsTo(QDateTime::currentDateTime())));
    else
        why(QString());
    return tier;
}

// What state says that the Stats tab logs as events: which model, counter and device run, the counter switch, power (with its
// reason), the feed shown, and the operators' notes (those of other devices as events of their own, all as the notes-vs-model list).
void Backend::statsOnState(const QJsonObject &prev, const QJsonObject &st)
{
    (void)prev;
    auto seen = [this](const QString &key, const QString &now, const QString &label, const QString &cat, const QString &type) {
        const bool known = m_statsSeen.contains(key);
        const QString before = m_statsSeen.value(key);
        if (known && before == now)
            return;
        m_statsSeen.insert(key, now);
        if (!known && now.isEmpty())
            return;
        m_analytics->event(cat, type, known ? QStringLiteral("%1: %2 \u2192 %3").arg(label, before.isEmpty() ? QStringLiteral("none") : before,
                                                                                   now.isEmpty() ? QStringLiteral("none") : now)
                                            : QStringLiteral("%1: %2").arg(label, now));
    };
    const QJsonObject models = st.value(QStringLiteral("models")).toObject();
    for (const char *kind : {"mask", "counter", "device"})
        seen(QString::fromLatin1(kind), models.value(QLatin1String(kind)).toObject().value(QStringLiteral("selected")).toString(),
             QString::fromLatin1(kind) + QStringLiteral(" model"), QStringLiteral("counts"), QStringLiteral("model"));
    const QJsonValue counterOn = st.value(QStringLiteral("toggles")).toObject().value(QStringLiteral("counter"));
    if (counterOn.isBool())
        seen(QStringLiteral("counter_on"), counterOn.toBool() ? QStringLiteral("on") : QStringLiteral("off"), QStringLiteral("counter"),
             QStringLiteral("counts"), QStringLiteral("model"));
    const QJsonObject power = st.value(QStringLiteral("power")).toObject();
    if (power.value(QStringLiteral("state")).isString()) {
        const QString ps = power.value(QStringLiteral("state")).toString(), pr = power.value(QStringLiteral("reason")).toString();
        seen(QStringLiteral("power"), pr.isEmpty() ? ps : QStringLiteral("%1 (%2)").arg(ps, pr), QStringLiteral("power"),
             QStringLiteral("counts"), QStringLiteral("power"));
    }
    const QString feed = viewFeed();
    if (!feed.isEmpty())
        seen(QStringLiteral("feed"), feed, QStringLiteral("picture"), QStringLiteral("camera"), QStringLiteral("feed"));
    if (m_notes.present && m_notes.on) {
        const QString me = platform::deviceName();
        for (const notes::Entry &e : std::as_const(m_notes.recent))
            m_analytics->note(e.ts, e.island, e.title, e.by, e.hasValue, e.value, e.hasModel, e.model, e.by == me);
    }
}

// One link sample: the decoder's and the link's counters over the last 5 s. Frames dropped = access units the decoder skipped
// or failed on, plus frames decoded but replaced before they were drawn (the one-slot hand-off).
void Backend::statsLinkSample()
{
    const qint64 mono = stats::monoMs();
    const quint64 dec = m_dec->decoded, rx = m_link->rxBytes, video = m_link->rxVideo, lost = m_dec->skipped + m_dec->errors;
    const double dt = m_sampleMono ? double(mono - m_sampleMono) / 1000.0 : 0;
    if (dt > 0) {
        const quint64 dDec = dec - m_sampleDec, dShown = m_frames - m_sampleShown;
        const quint64 overwritten = dDec > dShown ? dDec - dShown : 0;
        const double fps = double(dDec) / dt;
        double lagMs = -1;
        const FramePtr f = m_slot.latest();
        const double seq = m_labelsRec.value(QStringLiteral("seq")).toDouble(-1);
        if (f && f->seq && seq >= 0 && fps > 0.5)
            lagMs = std::max(0.0, (double(f->seq) - seq) / fps * 1000.0);       // how far the overlay is behind the picture
        const qint64 age = m_labelsAt.isValid() ? m_labelsAt.msecsTo(QDateTime::currentDateTime()) : -1;
        m_analytics->link({{QStringLiteral("fps"), std::round(fps * 10) / 10}, {QStringLiteral("rx"), std::round(double(video - m_sampleVideo) / dt * 10) / 10},
                           {QStringLiteral("drop"), qulonglong(lost - m_sampleLost + overwritten)},
                           {QStringLiteral("kbps"), qlonglong(std::lround(double(rx - m_sampleRx) * 8 / 1000.0 / dt))},
                           {QStringLiteral("rtt"), qlonglong(m_rttMs)}, {QStringLiteral("age"), qlonglong(age)},
                           {QStringLiteral("lag"), qlonglong(std::lround(lagMs))}, {QStringLiteral("resets"), qulonglong(m_decResets.load())},
                           {QStringLiteral("errs"), qulonglong(m_dec->errors.load())}});
    }
    m_sampleMono = mono;
    m_sampleDec = dec;
    m_sampleRx = rx;
    m_sampleVideo = video;
    m_sampleShown = m_frames;
    m_sampleLost = lost;
}

void Backend::pickWorker(int i)
{
    const auto workers = disp::workers(m_state.value(QStringLiteral("portal")).toObject());
    if (i < 0 || i >= workers.size()) return;
    const auto &worker = workers[i];
    if (worker.state == QLatin1String("active") || worker.state == QLatin1String("lost")) return;
    command(QStringLiteral("portal"), {{QStringLiteral("worker"), worker.id}});
    applyPortal(m_state); // Show the applied worker until the server confirms the change.
}

void Backend::notifyBanners()
{
    const QString title = m_ui->value(QStringLiteral("serverName")).toString();
    for (const bool global : {true, false}) {
        const auto &display = global ? m_globalDisplay : m_display;
        const QString scope = global ? QStringLiteral("global") : m_displayFeed;
        if (!scope.isEmpty()) {
            QList<stats::BannerIn> showing;
            for (const auto &b : display.banners)
                showing.append({b.id, b.level, b.text});
            m_analytics->banners(scope, showing);
        }
        for (const auto &b : display.banners)
            if (b.notify && m_notified.first(scope.toStdString(), b.id.toStdString()))
                platform::alert(title, b.text);
    }
}

void Backend::pressAction(bool global, int i)
{
    const auto &actions = global ? m_globalDisplay.actions : m_display.actions;
    if (i < 0 || i >= actions.size() || !actions[i].enabled) return;
    const auto &a = actions[i];
    closeActionSheet();
    if (a.confirm.isEmpty() && a.input.kind.isEmpty()) {
        sendAction(a, global, {});
        return;
    }
    m_presentedAction = a;
    m_actionId = a.id;
    m_actionGlobal = global;
    m_actionFeed = m_labelsRec.value(QStringLiteral("feed_id"));
    m_actionModel = m_displayModel;
    const bool number = a.input.kind == QLatin1String("number"), textInput = a.input.kind == QLatin1String("text");
    setUi(QStringLiteral("actionSheetTitle"), a.label);
    setUi(QStringLiteral("actionSheetText"), a.confirm);
    setUi(QStringLiteral("actionFieldVisible"), number || textInput);
    setUi(QStringLiteral("actionFieldHint"), a.input.label);
    // TextInput counts UTF-16 units; submission enforces the protocol's code-point limit.
    setUi(QStringLiteral("actionFieldMax"), textInput ? 2 * a.input.maxLen : 320);
    setUi(QStringLiteral("actionChoiceVisible"), a.input.kind == QLatin1String("choice"));
    if (QObject *o = m_controls.value(QStringLiteral("actionField"))) {
        o->setProperty("text", number && a.input.hasValue ? QString::number(a.input.value, 'g', 15) : QString());
        o->setProperty("inputMethodHints", int(number ? Qt::ImhFormattedNumbersOnly : Qt::ImhNone));
    }
    QList<QVariantMap> choices;
    for (const auto &label : a.input.choiceLabels)
        choices.append({{QStringLiteral("optLabel"), label}, {QStringLiteral("optOk"), true},
                        {QStringLiteral("optTint"), QString::fromLatin1(vm::TEXT)}, {QStringLiteral("optNote"), QString()},
                        {QStringLiteral("optNoteVisible"), false}, {QStringLiteral("optActive"), false}});
    m_actionChoices->setRows(choices);
    if (QObject *o = m_controls.value(QStringLiteral("actionChoice"))) o->setProperty("currentIndex", -1);
    setUi(QStringLiteral("actionSheetVisible"), true);
}

void Backend::submitAction()
{
    if (m_actionId.isEmpty()) return;
    if (m_actionLocal) {                                 // the tablet's own confirm: Clear ink
        const bool clear = m_actionId == QLatin1String("ink.clear");
        closeActionSheet();
        if (clear)
            queueInk(QStringLiteral("clear"));
        return;
    }
    const auto &actions = m_actionGlobal ? m_globalDisplay.actions : m_display.actions;
    const auto found = std::find_if(actions.cbegin(), actions.cend(), [this](const disp::Action &a) { return a.id == m_actionId && a.enabled && disp::sameAction(a, m_presentedAction); });
    if (found == actions.cend()) { closeActionSheet(); return; }
    const auto a = *found;
    QVariant value;
    if (a.input.kind == QLatin1String("number")) {
        const auto n = dispcore::checkNumber(a.input.number, text("actionField").toStdString());
        if (!n.ok) { toast(QString::fromStdString(n.error), vm::WARN); return; }
        // Avoid undefined conversion for valid integral doubles outside qint64's range.
        if (a.input.number.integer && n.value >= -9223372036854775808.0 && n.value < 9223372036854775808.0)
            value = QVariant::fromValue(qint64(n.value));
        else value = n.value;
    } else if (a.input.kind == QLatin1String("text")) {
        const QString typed = text("actionField").trimmed();
        if (typed.isEmpty()) { toast(QStringLiteral("Enter some text"), vm::WARN); return; }
        if (typed.toUcs4().size() > a.input.maxLen) {
            toast(QStringLiteral("Enter at most %1 characters").arg(a.input.maxLen), vm::WARN); return;
        }
        value = typed;
    } else if (a.input.kind == QLatin1String("choice")) {
        if (m_actionChoice < 0 || m_actionChoice >= a.input.choiceValues.size()) {
            toast(QStringLiteral("Choose an option"), vm::WARN); return;
        }
        value = a.input.choiceValues[m_actionChoice];
    }
    sendAction(a, m_actionGlobal, value);
    closeActionSheet();
}

void Backend::sendAction(const disp::Action &a, bool global, const QVariant &value)
{
    const QJsonValue feed = global ? QJsonValue(QJsonValue::Null) : m_labelsRec.value(QStringLiteral("feed_id"));
    command(QStringLiteral("action"), disp::actionArgs(a, feed, value));
}

void Backend::closeActionSheet()
{
    m_actionId.clear();
    m_actionLocal = false;
    setUi(QStringLiteral("actionSendLabel"), QStringLiteral("Send"));
    setUi(QStringLiteral("actionSheetOnVideo"), false);
    m_actionChoice = -1;
    m_actionChoices->setRows({});
    setUi(QStringLiteral("actionSheetVisible"), false);
    setUi(QStringLiteral("actionSheetTitle"), QString());
    setUi(QStringLiteral("actionSheetText"), QString());
    setUi(QStringLiteral("actionFieldVisible"), false);
    setUi(QStringLiteral("actionFieldHint"), QString());
    setUi(QStringLiteral("actionFieldMax"), 120);
    setUi(QStringLiteral("actionChoiceVisible"), false);
    if (QObject *o = m_controls.value(QStringLiteral("actionField"))) {
        if (o->property("activeFocus").toBool()) {
            o->setProperty("focus", false);
            QGuiApplication::inputMethod()->hide();
        }
        o->setProperty("text", QString());
    }
}

void Backend::setGlance(bool on)
{
    if (on == m_glance)
        return;
    m_glance = on;
    if (on)
        resetZoom();                                     // Glance shows the whole tray
    setUi(QStringLiteral("glance"), on);
    setUi(QStringLiteral("notGlance"), !on);
    m_overlay->setGlance(on);
    updatePtzUi();                                       // the circle controls are not in Glance
}

bool Backend::eventFilter(QObject *obj, QEvent *ev)
{
    const QEvent::Type t = ev->type();
    if ((t == QEvent::KeyPress || t == QEvent::KeyRelease) && static_cast<QKeyEvent *>(ev)->key() == Qt::Key_Back) {
        // Android Back, taken here whatever has focus: Qt closes the window, so quits the app, on a Back that nobody accepts.
        m_lastInputMs = QDateTime::currentMSecsSinceEpoch();
        m_analytics->touch();
        if (t == QEvent::KeyRelease && !static_cast<QKeyEvent *>(ev)->isAutoRepeat())
            back();
        ev->accept();
        return true;
    }
    // A Pencil press counts like a finger's. On iOS / Android PenInput runs first and turns it into a MouseButtonPress; the
    // TabletPress itself reaches here where nothing converts it (a desktop with a stylus).
    if (t == QEvent::TouchBegin || t == QEvent::MouseButtonPress || t == QEvent::TabletPress || t == QEvent::KeyPress) {
        m_lastInputMs = QDateTime::currentMSecsSinceEpoch();
        m_analytics->touch();
        if (m_glance) {                                  // the first touch only brings the controls back
            setGlance(false);
            return true;
        }
    }
    return QObject::eventFilter(obj, ev);
}

void Backend::videoOn(bool on)
{
    if (on) {                                  // a decoder from before the background may be dead (iOS): start clean at the keyframe
        VideoDecoder *dec = m_dec.get();
        ++m_decResets;
        QMetaObject::invokeMethod(m_link, [dec] { dec->reset(); }, Qt::QueuedConnection);
    }
    if (m_linkState == QLatin1String("online"))
        command(QStringLiteral("video"), {{QStringLiteral("on"), on}});
}

// One step per Back: an open drop-down, then Glance mode, then the note's number pad, then the video mode (circle, note or draw), then the zoom. With nothing left, the app goes to the background
// as with Home (connected, counts in the notification) instead of quitting.
void Backend::back()
{
    for (const QPointer<QObject> &o : std::as_const(m_controls)) {
        QObject *popup = o ? o->property("popup").value<QObject *>() : nullptr;      // a Select's (ComboBox) list
        if (popup && popup->property("visible").toBool()) {
            QMetaObject::invokeMethod(popup, "close");
            return;
        }
    }
    if (m_glance) {
        setGlance(false);
        return;
    }
    if (!m_padRow.isEmpty()) {                           // the number pad of a note
        closeNotePad();
        return;
    }
    if (!m_videoMode.isEmpty()) {                        // circle, note or draw mode
        setVideoMode(QString());
        return;
    }
    if (auto *z = qobject_cast<QQuickItem *>(m_zoomRoot.data()); z && z->scale() > 1.01) {
        resetZoom();
        return;
    }
    platform::moveToBackground();
}

void Backend::resetDisplayKeepAlive()
{
    m_keepText = m_ui->value(QStringLiteral("serverName")).toString();
    platform::keepAliveText(m_keepText);
}

void Backend::updateKeepAlive()
{
    const bool want = m_background && m_wantConnected;
    platform::backgroundKeepAlive(want, m_keepText.isEmpty() ? QStringLiteral("Connected to ") + m_host : m_keepText);
}

void Backend::clampZoom()
{
    auto *z = qobject_cast<QQuickItem *>(m_zoomRoot.data());
    if (!z || !z->parentItem() || m_clamping)
        return;
    m_clamping = true;
    const qreal s = z->scale();
    if (s <= 1.001) {                                    // not zoomed: back in place
        z->setPosition(QPointF(0, 0));
    } else {                                             // zoomed: the picture always covers the viewport
        const QRectF r = z->mapRectToItem(z->parentItem(), QRectF(0, 0, z->width(), z->height()));
        const QSizeF vp = z->parentItem()->size();
        qreal dx = 0, dy = 0;
        if (r.left() > 0) dx = -r.left();
        if (r.right() < vp.width()) dx = vp.width() - r.right();
        if (r.top() > 0) dy = -r.top();
        if (r.bottom() < vp.height()) dy = vp.height() - r.bottom();
        if (dx || dy)
            z->setPosition(z->position() + QPointF(dx, dy));
    }
    m_clamping = false;
    setUi(QStringLiteral("zoomed"), s > 1.01);
    setUi(QStringLiteral("zoomText"), QStringLiteral("%1× · reset").arg(s, 0, 'f', 1));
    updatePanUi();
}

QPointF Backend::viewportCentre() const
{
    auto *z = qobject_cast<QQuickItem *>(m_zoomRoot.data());
    const QQuickItem *vp = z ? z->parentItem() : nullptr;
    return vp ? QPointF(vp->width() / 2, vp->height() / 2) : QPointF();
}

void Backend::zoomStep(double factor, const QPointF &anchor)
{
    auto *z = qobject_cast<QQuickItem *>(m_zoomRoot.data());
    QQuickItem *vp = z ? z->parentItem() : nullptr;
    if (!vp || !(factor > 0))
        return;
    const qreal s0 = z->scale(), s1 = std::clamp<qreal>(s0 * factor, 1.0, 8.0);
    if (qFuzzyCompare(s0, s1))
        return;
    const QPointF under = z->mapFromItem(vp, anchor);    // the picture point now under the anchor
    m_clamping = true;                                   // scale and position are one step: clampZoom() runs once, after both
    z->setScale(s1);
    z->setPosition(z->position() + anchor - z->mapToItem(vp, under));
    m_clamping = false;
    clampZoom();                                         // keeps the picture covering the viewport; zoom state for the chips
    m_overlay->setZoom(z->scale());                      // crisp labels at the new zoom, as when a pinch ends
}

void Backend::pencilDoubleTap()
{
    auto *z = qobject_cast<QQuickItem *>(m_zoomRoot.data());
    QQuickItem *vp = z ? z->parentItem() : nullptr;
    if (!vp)
        return;
    m_lastInputMs = QDateTime::currentMSecsSinceEpoch();   // using the Pencil: no auto-Glance
    if (m_glance)
        return;
    const qreal s = z->scale();
    const double target = s < 1.5 ? 2.0 : s < 3.0 ? 4.0 : 1.0;
    QPointF anchor = viewportCentre();
    if (m_pen && m_pen->hasTouch()) {
        const QPointF p = vp->mapFromScene(m_pen->lastTouch());
        if (vp->contains(p))
            anchor = p;
    }
    zoomStep(target / s, anchor);
}

void Backend::resetZoom()
{
    if (auto *z = qobject_cast<QQuickItem *>(m_zoomRoot.data())) {
        z->setScale(1.0);
        z->setPosition(QPointF(0, 0));
    }
    m_overlay->setZoom(1.0);
}

void Backend::rememberServer()
{
    const QString key = QStringLiteral("%1:%2").arg(m_host).arg(m_port);
    m_recent.removeAll(key);
    m_recent.prepend(key);
    while (m_recent.size() > 6)
        m_recent.removeLast();
    m_settings.setValue(QStringLiteral("servers/recent"), m_recent);
    refreshServers();
}

void Backend::refreshServers()
{
    QList<QVariantMap> rows;
    for (const QString &k : m_recent) {
        const QString host = k.section(QLatin1Char(':'), 0, -2), port = k.section(QLatin1Char(':'), -1);
        const QString sk = QStringLiteral("servers/%1_%2").arg(host, port);
        const QString name = m_settings.value(sk + QStringLiteral("/server")).toString();
        const bool paired = m_settings.contains(sk + QStringLiteral("/token"));
        rows.append({{QStringLiteral("optLabel"), name.isEmpty() ? k : QStringLiteral("%1 (%2)").arg(name, k)},
                     {QStringLiteral("optOk"), true},
                     {QStringLiteral("optTint"), QString::fromLatin1(vm::TEXT)},
                     {QStringLiteral("optNote"), paired ? QStringLiteral("paired") : QStringLiteral("not paired: needs a code")},
                     {QStringLiteral("optNoteVisible"), true},
                     {QStringLiteral("optActive"), host == m_host && port.toInt() == m_port && m_linkState == QLatin1String("online")}});
    }
    m_servers->setRows(rows);
}

void Backend::pickServer(int i)
{
    if (i < 0 || i >= m_recent.size())
        return;
    const QString k = m_recent.value(i);
    const QString host = k.section(QLatin1Char(':'), 0, -2);
    const int port = k.section(QLatin1Char(':'), -1).toInt();
    if (QObject *o = m_controls.value(QStringLiteral("hostField")))
        o->setProperty("text", host);
    if (QObject *o = m_controls.value(QStringLiteral("portField")))
        o->setProperty("text", QString::number(port));
    if (m_settings.contains(QStringLiteral("servers/%1_%2/token").arg(host).arg(port)))
        connectServer(host, port, QString());
    else
        toast(QStringLiteral("Enter the pairing code %1 shows, then Connect").arg(host), vm::WARN);
}

void Backend::pickModel(const QString &kind, int i)
{
    const QStringList ids = vm::modelIds(m_state, kind);
    if (i < 0 || i >= ids.size())
        return;
    static const QHash<QString, QString> op{{QStringLiteral("mask"), QStringLiteral("mask_model")},
                                            {QStringLiteral("counter"), QStringLiteral("counter")},
                                            {QStringLiteral("device"), QStringLiteral("device")}};
    command(op.value(kind), {{QStringLiteral("id"), ids.at(i)}});
}

#include "backend.moc"
