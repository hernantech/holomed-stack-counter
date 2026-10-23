// Small platform services: the device's name for pairing, and keeping the screen on while a live view is up.
#pragma once

#include <QString>

namespace platform {

QString deviceName();    // what the server lists the tablet as, e.g. "Alex's iPad"
QString deviceModel();   // e.g. "iPad8,12", "SM-X710"
void keepScreenOn(bool on);

} // namespace platform
