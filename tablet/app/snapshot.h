// Desktop test mode: render MainView offscreen (QQuickRenderControl on the RHI, no window on screen), connect to a server,
// wait, save one frame as PNG and print what arrived. Used to check the whole tablet path on the Mac before a device.
#pragma once

#include <QSize>
#include <QString>
#include <QStringList>
#include <QJsonArray>

struct SnapshotArgs {
    QString out;
    QString host;
    int port = 8770;
    QString code;
    double afterS = 6.0;
    QSize size{1366, 1024};
    bool glance = false;
    int tab = -1;          // show this tab (0 Count, 1 Layers, 2 Connect, 3 System)
    QStringList replayFiles;
    QString stateFile;     // render this saved server state (JSON) instead of connecting
};

bool readReplayFiles(const QStringList &files, QJsonArray &messages);
int runSnapshot(const SnapshotArgs &a);
