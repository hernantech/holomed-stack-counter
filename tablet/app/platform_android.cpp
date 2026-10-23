#include "platform.h"

#include <QCoreApplication>
#include <QJniObject>

namespace platform {

namespace {
QString buildField(const char *name)
{
    return QJniObject::getStaticObjectField<jstring>("android/os/Build", name).toString();
}
} // namespace

QString deviceName()
{
    const QString maker = buildField("MANUFACTURER"), model = buildField("MODEL");
    return model.startsWith(maker, Qt::CaseInsensitive) ? model : maker + QLatin1Char(' ') + model;
}

QString deviceModel()
{
    return buildField("MODEL");
}

void keepScreenOn(bool on)
{
    // Window.addFlags / clearFlags(FLAG_KEEP_SCREEN_ON) on the UI thread
    QNativeInterface::QAndroidApplication::runOnAndroidMainThread([on] {
        QJniObject activity = QNativeInterface::QAndroidApplication::context();
        if (!activity.isValid())
            return;
        QJniObject window = activity.callObjectMethod("getWindow", "()Landroid/view/Window;");
        if (!window.isValid())
            return;
        const jint kKeepScreenOn = 0x00000080;
        window.callMethod<void>(on ? "addFlags" : "clearFlags", "(I)V", kKeepScreenOn);
    });
}

} // namespace platform
