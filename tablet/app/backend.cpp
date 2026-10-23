#include "backend.h"

#include "linkclient.h"
#include "overlay.h"
#include "platform.h"
#include "rowsmodel.h"
#include "videodecoder.h"
#include "videoitem.h"
#include "viewmodel.h"

#include <QDateTime>
#include <QGuiApplication>
#include <QJsonArray>
#include <QQmlPropertyMap>
#include <QTimer>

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

const char *const kMinp[] = {"0.05", "0.1", "0.2", "0.3", "0.5"};

class UiMap : public QQmlPropertyMap {          // the (non-deprecated) derived-type constructor
public:
    explicit UiMap(QObject *parent) : QQmlPropertyMap(this, parent) {}
};

QVariantMap kv(const QString &label, const QString &value, const char *tint = vm::TEXT)
{
    return {{QStringLiteral("label"), label}, {QStringLiteral("value"), value}, {QStringLiteral("tint"), QString::fromLatin1(tint)}};
}

} // namespace

Backend::Backend(QObject *parent)
    : QObject(parent),
      m_ui(new UiMap(this)),
      m_overlay(new Overlay(this)),
      m_stacks(new RowsModel({"number", "numberTint", "title", "detail", "note", "noteTint", "noteBg", "noteVisible"}, this)),
      m_linkRows(new RowsModel({"label", "value", "tint"}, this)),
      m_serverRows(new RowsModel({"label", "value", "tint"}, this)),
      m_statsTimer(new QTimer(this))
{
    // defaults for every ui key the QML binds to
    const QVariantMap c = vm::chrome({});
    for (auto it = c.cbegin(); it != c.cend(); ++it)
        m_ui->insert(it.key(), it.value());
    m_ui->insert(QStringLiteral("statusText"), QStringLiteral("Not connected"));
    m_ui->insert(QStringLiteral("emptyNote"), QStringLiteral("Connect to a server in the Connect tab."));
    m_ui->insert(QStringLiteral("emptyVisible"), true);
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
    m_ui->insert(QStringLiteral("modeNote"), QString());
    m_ui->insert(QStringLiteral("serverName"), QString());
    for (const char *k : {"ovX", "ovY", "ovW", "ovH"})
        m_ui->insert(QLatin1String(k), 0.0);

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
    m_link->onWelcome = [dec](const QJsonObject &w) {        // the link thread, before this connection's first video
        dec->reset();
        dec->open(w.value(QStringLiteral("video")).toObject().value(QStringLiteral("codec")).toString(QStringLiteral("h264")));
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
    connect(qGuiApp, &QGuiApplication::applicationStateChanged, this, &Backend::onAppState);

    m_host = m_settings.value(QStringLiteral("last/host")).toString();
    m_port = m_settings.value(QStringLiteral("last/port"), 8770).toInt();
}

Backend::~Backend()
{
    QMetaObject::invokeMethod(m_link, &LinkClient::close, Qt::BlockingQueuedConnection);
    m_linkThread.quit();
    m_linkThread.wait();
    m_dec.reset();
}

QObject *Backend::ui() const { return m_ui; }
QObject *Backend::stacksModel() const { return m_stacks; }
QObject *Backend::linkRows() const { return m_linkRows; }
QObject *Backend::serverRows() const { return m_serverRows; }
QObject *Backend::shapesModel() const { return m_overlay->shapes(); }
QObject *Backend::dotsModel() const { return m_overlay->dots(); }
QObject *Backend::heatModel() const { return m_overlay->heat(); }
QObject *Backend::tagsModel() const { return m_overlay->tags(); }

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
    on("modeServer", SIGNAL(clicked()), [this] {
        setUi(QStringLiteral("modeNote"), QString());
        if (QObject *o = m_controls.value(QStringLiteral("modeServer")))
            o->setProperty("active", true);
        if (QObject *o = m_controls.value(QStringLiteral("modeLocal")))
            o->setProperty("active", false);
    });
    on("modeLocal", SIGNAL(clicked()), [this] {
        setUi(QStringLiteral("modeNote"), QStringLiteral("Counting on this tablet is not available yet: the models are being "
                                                         "converted and checked for parity first (tablet/export). Use a server."));
    });
    if (QObject *o = m_controls.value(QStringLiteral("modeServer")))
        o->setProperty("active", true);
    if (QObject *o = m_controls.value(QStringLiteral("hostField")))
        o->setProperty("text", m_host);
    if (QObject *o = m_controls.value(QStringLiteral("portField")))
        o->setProperty("text", QString::number(m_port));
    if (!m_host.isEmpty() && m_settings.contains(serverKey() + QStringLiteral("/token")))
        setUi(QStringLiteral("pairedNote"), QStringLiteral("Paired with %1 (%2)").arg(m_host,
                                                         m_settings.value(serverKey() + QStringLiteral("/server")).toString()));
}

void Backend::command(const QString &op, const QVariantMap &args)
{
    if (m_linkState != QLatin1String("online")) {
        toast(QStringLiteral("Not connected to a server"), vm::WARN);
        return;
    }
    const QVariantMap msg{{QStringLiteral("t"), QStringLiteral("cmd")}, {QStringLiteral("id"), ++m_cmdId},
                          {QStringLiteral("op"), op}, {QStringLiteral("args"), args}};
    QMetaObject::invokeMethod(m_link, "send", Qt::QueuedConnection, Q_ARG(QVariantMap, msg));
}

// ---------------------------------------------------------------------- the link
void Backend::connectServer(const QString &host, int port, const QString &code)
{
    if (host.isEmpty() || port <= 0) {
        toast(QStringLiteral("Enter the server's address and port"), vm::WARN);
        return;
    }
    m_host = host;
    m_port = port;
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
    if (!token.isEmpty()) {
        target.insert(QStringLiteral("token"), token);
        target.insert(QStringLiteral("fingerprint"), pin);
    } else {
        target.insert(QStringLiteral("code"), digits);
    }
    m_wantConnected = true;
    setUi(QStringLiteral("connectText"), QStringLiteral("Disconnect"));
    QMetaObject::invokeMethod(m_link, "open", Qt::QueuedConnection, Q_ARG(QVariantMap, target));
}

void Backend::disconnectServer()
{
    m_wantConnected = false;
    setUi(QStringLiteral("connectText"), QStringLiteral("Connect"));
    QMetaObject::invokeMethod(m_link, &LinkClient::close, Qt::QueuedConnection);
}

void Backend::onLinkStatus(const QString &state, const QString &detail)
{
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
    if (state != QLatin1String("online")) {
        setUi(QStringLiteral("statusText"), detail);
        setUi(QStringLiteral("statusTint"), QString::fromLatin1(tint));
        platform::keepScreenOn(false);
        if (state != QLatin1String("connecting")) {
            m_overlay->clear();
            if (m_video)
                m_video->clearVideo();
            setUi(QStringLiteral("hasVideo"), false);
            setUi(QStringLiteral("noVideo"), true);
        }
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
    if (QObject *o = m_controls.value(QStringLiteral("codeField")))
        o->setProperty("text", QString());
    setUi(QStringLiteral("pairedNote"), QStringLiteral("Paired with %1 (%2)").arg(m_host, server));
    toast(QStringLiteral("Paired with %1. Check the fingerprint matches the one the server shows: %2…").arg(server, fp.left(23)), vm::ACCENT);
}

void Backend::onMessage(const QJsonObject &m)
{
    const QString t = m.value(QStringLiteral("t")).toString();
    if (t == QLatin1String("welcome")) {
        const QJsonObject v = m.value(QStringLiteral("video")).toObject(), fr = m.value(QStringLiteral("frame")).toObject();
        m_codec = v.value(QStringLiteral("codec")).toString();
        m_videoSize = QSize(v.value(QStringLiteral("w")).toInt(), v.value(QStringLiteral("h")).toInt());
        m_frameSize = QSize(fr.value(QStringLiteral("w")).toInt(1920), fr.value(QStringLiteral("h")).toInt(1080));
        setUi(QStringLiteral("serverName"), m.value(QStringLiteral("server")).toString());
        if (m_video) {
            m_video->setColor(v.value(QStringLiteral("matrix")).toString(), v.value(QStringLiteral("range")).toString());
            m_video->setFrameSize(m_videoSize);
        }
        onVideoRect();
    } else if (t == QLatin1String("state")) {
        applyState(m);
    } else if (t == QLatin1String("labels")) {
        ++m_labels;
        m_overlay->setLabels(m);
        emit labelsArrived();
    } else if (t == QLatin1String("reply")) {
        if (!m.value(QStringLiteral("ok")).toBool())
            toast(m.value(QStringLiteral("error")).toString(), vm::BAD);
        else if (m.contains(QStringLiteral("snapshot")))
            toast(QStringLiteral("Snapshot saved on the server"), vm::ACCENT);
    } else if (t == QLatin1String("event") || t == QLatin1String("error")) {
        toast(m.value(QStringLiteral("error")).toString(m.value(QStringLiteral("type")).toString()), t == QLatin1String("error") ? vm::BAD : vm::MUTED);
    }
}

void Backend::applyState(const QJsonObject &st)
{
    m_state = st;
    const QVariantMap c = vm::chrome(st);
    for (auto it = c.cbegin(); it != c.cend(); ++it)
        setUi(it.key(), it.value());
    m_stacks->setRows(vm::stackRows(st));
    const QString empty = vm::emptyNote(st);
    setUi(QStringLiteral("emptyNote"), empty);
    setUi(QStringLiteral("emptyVisible"), !empty.isEmpty());
    m_serverRows->setRows(vm::serverRows(st));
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
        if (errs || skipped)
            rows << kv(QStringLiteral("Decoder"), QStringLiteral("%1 errors, %2 waiting for a keyframe").arg(errs).arg(skipped), vm::WARN);
        rows << kv(QStringLiteral("Labels"), QStringLiteral("%1 updates received").arg(m_labels));
    }
    const QString fp = m_ui->value(QStringLiteral("fingerprint")).toString();
    if (!fp.isEmpty())
        rows << kv(QStringLiteral("Certificate"), fp, vm::MUTED);
    rows << kv(QStringLiteral("This tablet"), platform::deviceName(), vm::MUTED);
    m_linkRows->setRows(rows);
    if (m_toastAt && QDateTime::currentMSecsSinceEpoch() - m_toastAt > 8000) {
        m_toastAt = 0;
        setUi(QStringLiteral("toast"), QString());
    }
}

void Backend::onAppState(Qt::ApplicationState s)
{
    if (s == Qt::ApplicationSuspended || s == Qt::ApplicationHidden) {
        if (m_wantConnected) {                 // iOS / Android stop background sockets anyway: close cleanly, save power
            m_resumeOnActive = true;
            disconnectServer();
        }
    } else if (s == Qt::ApplicationActive && m_resumeOnActive) {
        m_resumeOnActive = false;
        connectServer(m_host, m_port, QString());
    }
}

#include "backend.moc"
