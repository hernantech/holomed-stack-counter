#include "linkclient.h"

#include <QCryptographicHash>
#include <QDateTime>
#include <QJsonDocument>
#include <QSslCertificate>
#include <QSslConfiguration>
#include <QSslSocket>
#include <QTimer>
#include <QtEndian>

namespace {

constexpr quint8 T_JSON = 0x01;
constexpr quint8 T_VIDEO = 0x02;
constexpr qsizetype kMaxMsg = 64 * 1024 * 1024;
constexpr int kVideoHeader = 16;          // <IqB3x: seq u32, pts_us i64, flags u8, 3 pad
constexpr int kPingMs = 5000;
constexpr int kDeadMs = 12000;
constexpr int kProto = 1;

QString colonHex(const QByteArray &digest)
{
    const QByteArray h = digest.toHex().toUpper();
    QString out;
    for (qsizetype i = 0; i < h.size(); i += 2) {
        if (i)
            out += QLatin1Char(':');
        out += QLatin1String(h.mid(i, 2));
    }
    return out;
}

} // namespace

LinkClient::LinkClient(QObject *parent) : QObject(parent) {}

LinkClient::~LinkClient()
{
    dropSocket();
}

void LinkClient::open(const QVariantMap &target)
{
    if (!m_tick) {                               // timers live on this (the link) thread
        m_tick = new QTimer(this);
        m_tick->setInterval(1000);
        connect(m_tick, &QTimer::timeout, this, &LinkClient::onTick);
        m_retry = new QTimer(this);
        m_retry->setSingleShot(true);
        connect(m_retry, &QTimer::timeout, this, &LinkClient::reconnect);
    }
    m_target = target;
    m_want = true;
    m_backoff = 0;
    reconnect();
}

void LinkClient::close()
{
    m_want = false;
    if (m_retry)
        m_retry->stop();
    if (m_tick)
        m_tick->stop();
    dropSocket();
    emit status(QStringLiteral("offline"), QStringLiteral("Disconnected"));
}

void LinkClient::dropSocket()
{
    if (!m_sock)
        return;
    m_sock->disconnect(this);
    m_sock->abort();
    m_sock->deleteLater();
    m_sock = nullptr;
    m_buf.clear();
    m_off = 0;
    m_authed = false;
}

void LinkClient::reconnect()
{
    if (!m_want)
        return;
    dropSocket();
    const QString host = m_target.value(QStringLiteral("host")).toString();
    const int port = m_target.value(QStringLiteral("port")).toInt();
    if (!QSslSocket::supportsSsl()) {
        fail(QStringLiteral("This build has no TLS support (Android: OpenSSL libraries missing)"), false);
        return;
    }
    m_sock = new QSslSocket(this);
    m_sock->setPeerVerifyMode(QSslSocket::QueryPeer);         // self-signed: trust is the pinned fingerprint
    m_sock->setSocketOption(QAbstractSocket::LowDelayOption, 1);
    m_sock->setSocketOption(QAbstractSocket::KeepAliveOption, 1);
    connect(m_sock, &QSslSocket::encrypted, this, &LinkClient::onEncrypted);
    connect(m_sock, &QSslSocket::readyRead, this, &LinkClient::onReadyRead);
    connect(m_sock, &QSslSocket::disconnected, this, &LinkClient::onDisconnected);
    connect(m_sock, &QSslSocket::errorOccurred, this, &LinkClient::onSocketError);
    connect(m_sock, &QSslSocket::sslErrors, m_sock, [this](const QList<QSslError> &) {
        m_sock->ignoreSslErrors();                             // checked against the pin in onEncrypted
    });
    emit status(QStringLiteral("connecting"), QStringLiteral("Connecting to %1:%2…").arg(host).arg(port));
    m_lastRx = QDateTime::currentMSecsSinceEpoch();
    m_sock->connectToHostEncrypted(host, quint16(port));
    m_tick->start();
}

void LinkClient::onEncrypted()
{
    const QString fp = colonHex(m_sock->peerCertificate().digest(QCryptographicHash::Sha256));
    const QString pinned = m_target.value(QStringLiteral("fingerprint")).toString();
    emit certificate(fp);
    if (!pinned.isEmpty() && pinned != fp) {
        fail(QStringLiteral("The server's certificate changed (%1…). Pair again if this is expected.").arg(fp.left(23)), false);
        return;
    }
    QVariantMap hello;
    const QString token = m_target.value(QStringLiteral("token")).toString();
    if (!token.isEmpty()) {
        hello = {{QStringLiteral("t"), QStringLiteral("hello")}, {QStringLiteral("token"), token}};
    } else {
        hello = {{QStringLiteral("t"), QStringLiteral("pair")}, {QStringLiteral("code"), m_target.value(QStringLiteral("code"))}};
    }
    hello.insert(QStringLiteral("v"), kProto);
    hello.insert(QStringLiteral("device"), m_target.value(QStringLiteral("device")));
    hello.insert(QStringLiteral("name"), m_target.value(QStringLiteral("name")));
    const QVariantMap decode = m_target.value(QStringLiteral("decode")).toMap();
    if (!decode.isEmpty())                                   // the largest picture per codec (Android): a server may send less
        hello.insert(QStringLiteral("decode"), decode);
    send(hello);
}

void LinkClient::send(const QVariantMap &msg)
{
    if (!m_sock || !m_sock->isEncrypted())
        return;
    writeFrame(T_JSON, QJsonDocument(QJsonObject::fromVariantMap(msg)).toJson(QJsonDocument::Compact));
}

void LinkClient::writeFrame(quint8 type, const QByteArray &payload)
{
    char hdr[5];
    qToLittleEndian<quint32>(quint32(payload.size() + 1), hdr);
    hdr[4] = char(type);
    m_sock->write(hdr, 5);
    m_sock->write(payload);
}

void LinkClient::onReadyRead()
{
    if (!m_sock)
        return;
    const QByteArray chunk = m_sock->readAll();
    rxBytes += quint64(chunk.size());
    m_lastRx = QDateTime::currentMSecsSinceEpoch();
    if (m_off > 0 && m_off * 2 > m_buf.size()) {               // compact now and then instead of per message
        m_buf.remove(0, m_off);
        m_off = 0;
    }
    m_buf.append(chunk);
    while (m_buf.size() - m_off >= 5) {
        const char *p = m_buf.constData() + m_off;
        const quint32 len = qFromLittleEndian<quint32>(p);
        if (len < 1 || qsizetype(len) > kMaxMsg) {
            fail(QStringLiteral("Bad message from the server (length %1)").arg(len), true);
            return;
        }
        if (m_buf.size() - m_off < 4 + qsizetype(len))
            break;
        const quint8 type = quint8(p[4]);
        dispatch(type, p + 5, qsizetype(len) - 1);
        if (!m_sock)
            return;                                            // dispatch may have dropped the connection
        m_off += 4 + qsizetype(len);
    }
}

void LinkClient::dispatch(quint8 type, const char *p, qsizetype n)
{
    if (type == T_VIDEO) {
        if (n < kVideoHeader || !m_authed)
            return;
        const quint32 seq = qFromLittleEndian<quint32>(p);
        const qint64 pts = qFromLittleEndian<qint64>(p + 4);
        const bool key = (quint8(p[12]) & 1) != 0;
        ++rxVideo;
        if (onVideo)
            onVideo(QByteArray(p + kVideoHeader, n - kVideoHeader), seq, pts, key);
        return;
    }
    if (type != T_JSON)
        return;
    ++rxJson;
    QJsonParseError err{};
    const QJsonDocument doc = QJsonDocument::fromJson(QByteArray::fromRawData(p, n), &err);
    if (!doc.isObject())
        return;
    const QJsonObject m = doc.object();
    const QString t = m.value(QStringLiteral("t")).toString();
    if (t == QLatin1String("paired")) {
        const QString token = m.value(QStringLiteral("token")).toString();
        const QString fp = m.value(QStringLiteral("fingerprint")).toString();
        m_target.insert(QStringLiteral("token"), token);
        m_target.remove(QStringLiteral("code"));
        m_target.insert(QStringLiteral("fingerprint"), fp);
        emit paired(token, fp, m.value(QStringLiteral("server")).toString());
        return;
    }
    if (t == QLatin1String("error") && !m_authed) {
        fail(m.value(QStringLiteral("error")).toString(), false);   // wrong code / unknown device: retrying won't help
        return;
    }
    if (t == QLatin1String("welcome")) {
        if (onWelcome)
            onWelcome(m);
        m_authed = true;
        m_backoff = 0;
        emit status(QStringLiteral("online"), QStringLiteral("Connected to %1").arg(m.value(QStringLiteral("server")).toString()));
    }
    emit message(m);
}

void LinkClient::onTick()
{
    if (!m_sock)
        return;
    const qint64 now = QDateTime::currentMSecsSinceEpoch();
    if (m_authed && now - m_lastRx > kDeadMs) {
        fail(QStringLiteral("The server stopped answering"), true);
        return;
    }
    if (m_authed && now - m_lastPing > kPingMs) {
        m_lastPing = now;
        send({{QStringLiteral("t"), QStringLiteral("ping")}, {QStringLiteral("at"), now}});
    }
}

void LinkClient::onDisconnected()
{
    if (m_want)
        fail(QStringLiteral("Connection closed"), true);
}

void LinkClient::onSocketError(QAbstractSocket::SocketError)
{
    if (m_sock && m_want)
        fail(m_sock->errorString(), true);
}

void LinkClient::fail(const QString &why, bool retry)
{
    dropSocket();
    if (!retry || !m_want) {
        m_want = false;
        if (m_tick)
            m_tick->stop();
        emit status(QStringLiteral("error"), why);
        return;
    }
    static const int steps[] = {1000, 2000, 4000, 8000};
    const int ms = steps[std::min(m_backoff, 3)];
    ++m_backoff;
    emit status(QStringLiteral("connecting"), QStringLiteral("%1. Retrying in %2 s…").arg(why).arg(ms / 1000));
    m_retry->start(ms);
}
