#include "platform.h"

#include <QSysInfo>
#include <QDebug>

namespace platform {

QString deviceName()
{
    return QSysInfo::machineHostName().section(QLatin1Char('.'), 0, 0);
}

QString deviceModel()
{
    return QSysInfo::prettyProductName();
}

void alert(const QString &title, const QString &text)
{
    qInfo().noquote() << title << ":" << text;
}

void keepScreenOn(bool) {}
void backgroundKeepAlive(bool, const QString &) {}
void keepAliveText(const QString &) {}
void moveToBackground() {}
QVariantMap videoDecodeLimits() { return {}; }
void attachPencilInteraction(QWindow *, std::function<void()>) {}
bool shareFile(const QString &, const QString &, const QString &) { return false; }

} // namespace platform
