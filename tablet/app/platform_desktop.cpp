#include "platform.h"

#include <QSysInfo>

namespace platform {

QString deviceName()
{
    return QSysInfo::machineHostName().section(QLatin1Char('.'), 0, 0);
}

QString deviceModel()
{
    return QSysInfo::prettyProductName();
}

void keepScreenOn(bool) {}
void backgroundKeepAlive(bool, const QString &) {}
void keepAliveText(const QString &) {}
void moveToBackground() {}
QVariantMap videoDecodeLimits() { return {}; }

} // namespace platform
