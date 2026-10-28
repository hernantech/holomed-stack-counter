// Small platform services: the device's name for pairing, and keeping the screen on while a live view is up.
#pragma once

#include <QString>

namespace platform {

QString deviceName();    // what the server lists the tablet as, e.g. "Alex's iPad"
QString deviceModel();   // e.g. "iPad8,12", "SM-X710"
void keepScreenOn(bool on);
// Keep the app running while it is in the background and connected (iOS: a silent, mixed audio session; Android: a
// foreground service with a notification showing `text`). Off: the OS suspends the app as usual.
void backgroundKeepAlive(bool on, const QString &text);
void keepAliveText(const QString &text);              // the Android notification's line (counts); no-op elsewhere
// Android Back with nothing left to close: the app goes to the background as with Home (it stays connected). No-op elsewhere.
void moveToBackground();

} // namespace platform
