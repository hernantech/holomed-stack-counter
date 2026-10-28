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
    // The name the owner gave the tablet (Settings > About > Device name), like the iPad's; else maker and model.
    QJniObject ctx = QNativeInterface::QAndroidApplication::context();
    if (ctx.isValid()) {
        QJniObject resolver = ctx.callObjectMethod("getContentResolver", "()Landroid/content/ContentResolver;");
        if (resolver.isValid()) {
            const QString name = QJniObject::callStaticObjectMethod(
                "android/provider/Settings$Global", "getString",
                "(Landroid/content/ContentResolver;Ljava/lang/String;)Ljava/lang/String;", resolver.object(),
                QJniObject::fromString(QStringLiteral("device_name")).object<jstring>()).toString().trimmed();
            if (!name.isEmpty())
                return name;
        }
    }
    const QString maker = buildField("MANUFACTURER"), model = buildField("MODEL");
    return model.startsWith(maker, Qt::CaseInsensitive) ? model : maker + QLatin1Char(' ') + model;
}

QString deviceModel()
{
    return buildField("MODEL");
}

void backgroundKeepAlive(bool on, const QString &text)
{
    QNativeInterface::QAndroidApplication::runOnAndroidMainThread([on, text] {
        QJniObject ctx = QNativeInterface::QAndroidApplication::context();
        if (!ctx.isValid())
            return;
        if (on)
            QJniObject::callStaticMethod<void>("ai/galoislabs/holomed/tablet/KeepAliveService", "start",
                                               "(Landroid/content/Context;Ljava/lang/String;)V", ctx.object(),
                                               QJniObject::fromString(text).object<jstring>());
        else
            QJniObject::callStaticMethod<void>("ai/galoislabs/holomed/tablet/KeepAliveService", "stop",
                                               "(Landroid/content/Context;)V", ctx.object());
    });
}

void keepAliveText(const QString &text)
{
    QNativeInterface::QAndroidApplication::runOnAndroidMainThread([text] {
        QJniObject::callStaticMethod<void>("ai/galoislabs/holomed/tablet/KeepAliveService", "update", "(Ljava/lang/String;)V",
                                           QJniObject::fromString(text).object<jstring>());
    });
}

void moveToBackground()
{
    // Activity.moveTaskToBack: what Home does. The process, the link and the keep-alive service carry on.
    QNativeInterface::QAndroidApplication::runOnAndroidMainThread([] {
        QJniObject activity = QNativeInterface::QAndroidApplication::context();
        if (activity.isValid())
            activity.callMethod<jboolean>("moveTaskToBack", "(Z)Z", jboolean(JNI_TRUE));
    });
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
