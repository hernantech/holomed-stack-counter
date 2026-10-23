// HoloTablet: the stack counter's live view on a tablet. Offload mode connects to the Mac app's (or the Jetson's) tablet
// link; on-device mode comes later (tablet/DESIGN.md).
//
//   HoloTablet                                    the app
//   HoloTablet --connect HOST:PORT [--code N]     connect at start (pairs with N the first time)
//   HoloTablet --snapshot out.png --connect ...   desktop test: render offscreen after --after seconds, save, exit
#include "backend.h"
#include "overlay.h"
#include "snapshot.h"

#include <QCommandLineParser>
#include <QGuiApplication>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QSettings>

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
    QCommandLineOption oSettings(QStringLiteral("settings"), QStringLiteral("Keep settings (pairings) as INI files in this folder (tests)."),
                                 QStringLiteral("dir"));
    p.addOptions({oConnect, oCode, oSnap, oAfter, oSize, oSettings});
    p.process(app);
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
    if (!host.isEmpty())
        backend.connectServer(host, port, p.value(oCode));
    return app.exec();
}
