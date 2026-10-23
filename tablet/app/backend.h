// The app's logic. QML holds no JavaScript (the mac/gui rule): it binds to `backend.ui.*` (a QQmlPropertyMap) and to the
// list models here, and every control is found by objectName in bind() and connected from C++.
//
// Threads: the link (TLS socket, framing) and the video decoder's input run on m_linkThread; decoded frames land in a
// one-slot FrameSlot that the render thread reads; everything else is on the GUI thread.
#pragma once

#include "frames.h"

#include <QHash>
#include <QJsonObject>
#include <QObject>
#include <QPointer>
#include <QSettings>
#include <QSize>
#include <QThread>
#include <atomic>
#include <memory>

class LinkClient;
class Overlay;
class QQmlPropertyMap;
class QTimer;
class RowsModel;
class VideoDecoder;
class VideoItem;

class Backend : public QObject {
    Q_OBJECT
    Q_PROPERTY(QObject *ui READ ui CONSTANT)
    Q_PROPERTY(QObject *stacksModel READ stacksModel CONSTANT)
    Q_PROPERTY(QObject *linkRows READ linkRows CONSTANT)
    Q_PROPERTY(QObject *serverRows READ serverRows CONSTANT)
    Q_PROPERTY(QObject *shapesModel READ shapesModel CONSTANT)
    Q_PROPERTY(QObject *dotsModel READ dotsModel CONSTANT)
    Q_PROPERTY(QObject *heatModel READ heatModel CONSTANT)
    Q_PROPERTY(QObject *tagsModel READ tagsModel CONSTANT)

public:
    explicit Backend(QObject *parent = nullptr);
    ~Backend() override;

    QObject *ui() const;
    QObject *stacksModel() const;
    QObject *linkRows() const;
    QObject *serverRows() const;
    QObject *shapesModel() const;
    QObject *dotsModel() const;
    QObject *heatModel() const;
    QObject *tagsModel() const;
    Overlay *overlay() const { return m_overlay; }

    // Find the controls (objectName) under root and connect them. Call once after the QML is loaded.
    void bind(QObject *root);
    // Connect to a server: the token saved for host:port, else the pairing code.
    void connectServer(const QString &host, int port, const QString &code);
    void disconnectServer();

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

private:
    void command(const QString &op, const QVariantMap &args = {});
    void applyState(const QJsonObject &st);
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
    QQmlPropertyMap *m_ui;
    Overlay *m_overlay;
    RowsModel *m_stacks, *m_linkRows, *m_serverRows;
    QHash<QString, QPointer<QObject>> m_controls;
    QJsonObject m_state;
    QSettings m_settings;
    QTimer *m_statsTimer;

    QString m_host;
    int m_port = 8770;
    QString m_linkState = QStringLiteral("offline");
    QString m_codec;
    QString m_decoderName;
    QSize m_videoSize, m_frameSize{1920, 1080};
    bool m_wantConnected = false;
    bool m_resumeOnActive = false;
    std::atomic<bool> m_framePending{false};
    quint64 m_frames = 0, m_labels = 0;
    quint64 m_lastDecoded = 0, m_lastRx = 0, m_lastFrames = 0;
    int m_cmdId = 0;
    qint64 m_toastAt = 0;
};
