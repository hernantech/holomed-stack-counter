// The offload link (tablet/DESIGN.md, "Offload link"): TLS over TCP to mac/gui/tablet_link.py, the server's certificate pinned
// by its SHA-256 fingerprint, framed messages (u32 length, u8 type, payload), pairing with a 6-digit code once, then a token.
// Lives on its own thread; video access units go straight to onVideo on that thread (the decoder), JSON is emitted.
#pragma once

#include <QAbstractSocket>
#include <QJsonObject>
#include <QObject>
#include <QVariantMap>
#include <atomic>
#include <functional>

class QSslSocket;
class QTimer;

class LinkClient : public QObject {
    Q_OBJECT

public:
    explicit LinkClient(QObject *parent = nullptr);
    ~LinkClient() override;

    // Called on the link thread for every video access unit (Annex-B).
    std::function<void(const QByteArray &au, quint32 seq, qint64 ptsUs, bool key)> onVideo;
    // Called on the link thread with the welcome message, before any video of that connection (opens the decoder).
    std::function<void(const QJsonObject &welcome)> onWelcome;

    std::atomic<quint64> rxBytes{0};
    std::atomic<quint64> rxVideo{0};
    std::atomic<quint64> rxJson{0};

public slots:
    // target: host, port, token (paired before) or code (first time), fingerprint (pinned, may be empty), device, name,
    // decode (optional: the largest picture per codec, platform::videoDecodeLimits)
    void open(const QVariantMap &target);
    void close();
    void send(const QVariantMap &msg);

signals:
    // state: connecting | online | offline | error; detail: a sentence for the UI
    void status(const QString &state, const QString &detail);
    void certificate(const QString &fingerprint);
    void paired(const QString &token, const QString &fingerprint, const QString &server);
    void message(const QJsonObject &msg);

private slots:
    void onEncrypted();
    void onReadyRead();
    void onDisconnected();
    void onSocketError(QAbstractSocket::SocketError e);
    void onTick();
    void reconnect();

private:
    void writeFrame(quint8 type, const QByteArray &payload);
    void dispatch(quint8 type, const char *p, qsizetype n);
    void fail(const QString &why, bool retry);
    void dropSocket();

    QSslSocket *m_sock = nullptr;
    QTimer *m_tick = nullptr;
    QTimer *m_retry = nullptr;
    QByteArray m_buf;
    qsizetype m_off = 0;
    QVariantMap m_target;
    bool m_want = false;
    bool m_authed = false;
    qint64 m_lastRx = 0;
    qint64 m_lastPing = 0;
    int m_backoff = 0;
};
