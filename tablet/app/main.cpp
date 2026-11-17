// HoloTablet: the stack counter's live view on a tablet. Offload mode connects to the Mac app's (or the Jetson's) tablet
// link; on-device mode comes later (tablet/DESIGN.md).
//
//   HoloTablet                                    the app
//   HoloTablet --connect HOST:PORT [--code N]     connect at start (pairs with N the first time)
//   HoloTablet --snapshot out.png --connect ...   desktop test: render offscreen after --after seconds, save, exit
#include "analytics.h"
#include "backend.h"
#include "overlay.h"
#include "platform.h"
#include "snapshot.h"

#include <QCommandLineParser>
#include <QGuiApplication>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QDir>
#include <QElapsedTimer>
#include <QQuickWindow>
#include <QSettings>
#include <QStandardPaths>
#include <QTimer>

int main(int argc, char **argv)
{
    QGuiApplication app(argc, argv);
    app.setOrganizationName(QStringLiteral("Holomed"));
    app.setOrganizationDomain(QStringLiteral("holomed.ai"));
    app.setApplicationName(QStringLiteral("HoloTablet"));
    QQuickStyle::setStyle(QStringLiteral("Basic"));      // every control is styled here; Basic is the light, customisable one

    QCommandLineParser p;
    p.addHelpOption();
    QCommandLineOption oConnect(QStringLiteral("connect"), QStringLiteral("Server to connect to at start."), QStringLiteral("host:port"));
    QCommandLineOption oCode(QStringLiteral("code"), QStringLiteral("Pairing code (first connection)."), QStringLiteral("code"));
    QCommandLineOption oSnap(QStringLiteral("snapshot"), QStringLiteral("Render offscreen, save a PNG, exit."), QStringLiteral("png"));
    QCommandLineOption oAfter(QStringLiteral("after"), QStringLiteral("Seconds before the snapshot."), QStringLiteral("s"), QStringLiteral("6"));
    QCommandLineOption oSize(QStringLiteral("size"), QStringLiteral("Snapshot size."), QStringLiteral("WxH"), QStringLiteral("1366x1024"));
    QCommandLineOption oGrab(QStringLiteral("grab"), QStringLiteral("After --after seconds (and a first frame), save the window to "
                             "the app's Documents folder under this name (device tests; fetch it with devicectl copy from)."), QStringLiteral("name"));
    QCommandLineOption oSettings(QStringLiteral("settings"), QStringLiteral("Keep settings (pairings) as INI files in this folder (tests)."),
                                 QStringLiteral("dir"));
    QCommandLineOption oGlance(QStringLiteral("glance"), QStringLiteral("Snapshot test: Glance mode on."));
    QCommandLineOption oState(QStringLiteral("state"), QStringLiteral("Snapshot test: render this saved server state (JSON), no link."),
                              QStringLiteral("json"));
    QCommandLineOption oReplay(QStringLiteral("replay"), QStringLiteral("Replay JSON link messages without a connection; repeat for multiple files."), QStringLiteral("file"));
    QCommandLineOption oTab(QStringLiteral("tab"), QStringLiteral("Snapshot test: show this tab (0-4)."), QStringLiteral("n"));
    QCommandLineOption oStatsDir(QStringLiteral("stats-dir"), QStringLiteral("Keep the Stats tab's files in this folder (tests)."), QStringLiteral("dir"));
    p.addOptions({oConnect, oCode, oSnap, oAfter, oSize, oSettings, oGrab, oGlance, oState, oTab, oReplay, oStatsDir});
    p.process(app);
    if (p.isSet(oStatsDir))
        Analytics::setDirectory(p.value(oStatsDir));
    if (p.isSet(oSettings)) {
        QSettings::setDefaultFormat(QSettings::IniFormat);
        QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, p.value(oSettings));
    }

    QString host;
    int port = 8770;
    if (p.isSet(oConnect)) {
        const QString t = p.value(oConnect);
        host = t.section(QLatin1Char(':'), 0, -2);
        port = t.section(QLatin1Char(':'), -1).toInt();
        if (host.isEmpty())
            host = t, port = 8770;
    }

    if (p.isSet(oSnap)) {
        SnapshotArgs a;
        a.out = p.value(oSnap);
        a.host = host;
        a.port = port;
        a.code = p.value(oCode);
        a.afterS = p.value(oAfter).toDouble();
        a.glance = p.isSet(oGlance);
        a.stateFile = p.value(oState);
        a.replayFiles = p.values(oReplay);
        a.tab = p.isSet(oTab) ? p.value(oTab).toInt() : -1;
        const QStringList wh = p.value(oSize).split(QLatin1Char('x'));
        if (wh.size() == 2)
            a.size = QSize(wh[0].toInt(), wh[1].toInt());
        return runSnapshot(a);
    }

    Backend backend;                                     // outlives the engine: the QML binds to it until the end
    QQmlApplicationEngine engine;
    engine.addImageProvider(QStringLiteral("heat"), backend.overlay()->provider());
    engine.rootContext()->setContextProperty(QStringLiteral("backend"), &backend);
    engine.loadFromModule("HoloTablet", "Main");
    if (engine.rootObjects().isEmpty())
        return 1;
    backend.bind(engine.rootObjects().first());
    if (auto *win = qobject_cast<QQuickWindow *>(engine.rootObjects().first()))        // iPad: the Pencil's double tap cycles the zoom
        platform::attachPencilInteraction(win, [&backend] { backend.pencilDoubleTap(); });
#ifdef Q_OS_ANDROID
    // The iPad hides the status bar. On Android 15+ an app targeting API 35 draws under the system bars, so the header and
    // footer would sit beneath them. Full screen hides the bars (a swipe brings them back) and gives a 16:10 tablet its height.
    if (auto *win = qobject_cast<QQuickWindow *>(engine.rootObjects().first()))
        win->showFullScreen();
#endif
    if (p.isSet(oReplay)) {
        QJsonArray messages;
        if (!readReplayFiles(p.values(oReplay), messages)) return 4;
        backend.replay(messages);
        if (p.isSet(oGlance)) backend.setGlance(true);
        if (p.isSet(oTab))
            if (QObject *tabs = engine.rootObjects().first()->findChild<QObject *>(QStringLiteral("tabs")))
                tabs->setProperty("currentIndex", p.value(oTab).toInt());
    } else backend.start(host, port, p.value(oCode));          // --connect, else back to the last server if it was connected
    if (p.isSet(oGrab)) {                                // a screenshot of the real window, for tests on a device
        auto *win = qobject_cast<QQuickWindow *>(engine.rootObjects().first());
        const QString name = p.value(oGrab);
        const bool replaying = p.isSet(oReplay);
        const int afterMs = int(p.value(oAfter).toDouble() * 1000);
        auto *t = new QTimer(&app);
        QElapsedTimer *since = new QElapsedTimer;
        since->start();
        QObject::connect(t, &QTimer::timeout, &app, [=, &backend] {
            if (since->elapsed() < afterMs || (!replaying && backend.framesShown() == 0 && since->elapsed() < afterMs + 30000))
                return;
            t->stop();
            const QString dir = QStandardPaths::writableLocation(QStandardPaths::DocumentsLocation);
            QDir().mkpath(dir);
            const QString path = dir + QLatin1Char('/') + name;
            const bool ok = win && win->grabWindow().save(path);
            qInfo("grab: %s %s (frames %llu, labels %llu)", ok ? "saved" : "FAILED", qPrintable(path),
                  static_cast<unsigned long long>(backend.framesShown()), static_cast<unsigned long long>(backend.labelsSeen()));
        });
        t->start(250);
    }
    return app.exec();
}
