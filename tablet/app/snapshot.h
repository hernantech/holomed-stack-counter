// Desktop test mode: render MainView offscreen (QQuickRenderControl on the RHI, no window on screen), connect to a server,
// wait, save one frame as PNG and print what arrived. Used to check the whole tablet path on the Mac before a device.
#pragma once

#include <QSize>
#include <QString>

struct SnapshotArgs {
    QString out;
    QString host;
    int port = 8770;
    QString code;
    double afterS = 6.0;
    QSize size{1366, 1024};
    bool glance = false;
};

int runSnapshot(const SnapshotArgs &a);
