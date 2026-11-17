#include "platform.h"

#include <QCoreApplication>
#include <QJniEnvironment>
#include <QJniObject>
#include <QSize>
#include <QVariantList>

#include <utility>

namespace platform {

namespace {
QString buildField(const char *name)
{
    return QJniObject::getStaticObjectField<jstring>("android/os/Build", name).toString();
}

// The largest of a few stream sizes that some regular (not secure) decoder of `mime` takes, from MediaCodecList. The Idea Tab
// Plus answers 2560x1440 for both codecs (its codec XML: max 2560x1440, 1080p at 60 fps).
QSize largestDecodable(const QString &mime)
{
    static const QSize kSizes[] = {{3840, 2160}, {2560, 1440}, {1920, 1080}, {1280, 720}};
    QJniEnvironment env;
    const QJniObject list("android/media/MediaCodecList", "(I)V", jint(0));            // MediaCodecList.REGULAR_CODECS
    const QJniObject infos = list.isValid() ? list.callObjectMethod("getCodecInfos", "()[Landroid/media/MediaCodecInfo;")
                                            : QJniObject();
    if (!infos.isValid())
        return {};
    const auto arr = infos.object<jobjectArray>();
    QSize best;
    for (jsize i = 0, n = env->GetArrayLength(arr); i < n; ++i) {
        const QJniObject info = QJniObject::fromLocalRef(env->GetObjectArrayElement(arr, i));
        if (!info.isValid() || info.callMethod<jboolean>("isEncoder", "()Z")
            || info.callObjectMethod("getName", "()Ljava/lang/String;").toString().endsWith(QLatin1String(".secure")))
            continue;
        bool has = false;
        const QJniObject types = info.callObjectMethod("getSupportedTypes", "()[Ljava/lang/String;");
        if (types.isValid()) {
            const auto tarr = types.object<jobjectArray>();
            for (jsize k = 0, m = env->GetArrayLength(tarr); k < m && !has; ++k)
                has = QJniObject::fromLocalRef(env->GetObjectArrayElement(tarr, k)).toString().compare(mime, Qt::CaseInsensitive) == 0;
        }
        if (!has)
            continue;
        const QJniObject caps = info.callObjectMethod("getCapabilitiesForType",
                                                      "(Ljava/lang/String;)Landroid/media/MediaCodecInfo$CodecCapabilities;",
                                                      QJniObject::fromString(mime).object<jstring>());
        const QJniObject video = caps.isValid()
            ? caps.callObjectMethod("getVideoCapabilities", "()Landroid/media/MediaCodecInfo$VideoCapabilities;") : QJniObject();
        if (!video.isValid())
            continue;
        for (const QSize &s : kSizes) {
            if (best.isValid() && qint64(s.width()) * s.height() <= qint64(best.width()) * best.height())
                break;                                       // no bigger than what another decoder already takes
            if (video.callMethod<jboolean>("isSizeSupported", "(II)Z", jint(s.width()), jint(s.height()))) {
                best = s;
                break;
            }
        }
    }
    return best;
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

void alert(const QString &title, const QString &text)
{
    QNativeInterface::QAndroidApplication::runOnAndroidMainThread([title, text] {
        static jint nextId = 100; // separate from the foreground service's id
        const QJniObject ctx = QNativeInterface::QAndroidApplication::context();
        if (!ctx.isValid()) return;
        const jint id = nextId++;
        QJniObject::callStaticMethod<void>("ai/galoislabs/holomed/tablet/KeepAliveService", "alert",
            "(Landroid/content/Context;ILjava/lang/String;Ljava/lang/String;)V", ctx.object(), id,
            QJniObject::fromString(title).object<jstring>(), QJniObject::fromString(text).object<jstring>());
    });
}

void keepAliveText(const QString &text)
{
    QNativeInterface::QAndroidApplication::runOnAndroidMainThread([text] {
        QJniObject::callStaticMethod<void>("ai/galoislabs/holomed/tablet/KeepAliveService", "update", "(Ljava/lang/String;)V",
                                           QJniObject::fromString(text).object<jstring>());
    });
}

QVariantMap videoDecodeLimits()
{
    static const QVariantMap limits = [] {                  // the codec list does not change while the app runs
        QVariantMap m;
        for (const auto &[codec, mime] : {std::pair{"hevc", "video/hevc"}, std::pair{"h264", "video/avc"}}) {
            const QSize s = largestDecodable(QLatin1String(mime));
            if (s.isValid())
                m.insert(QLatin1String(codec), QVariantList{s.width(), s.height()});
        }
        return m;
    }();
    return limits;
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

void attachPencilInteraction(QWindow *, std::function<void()>) {}

bool shareFile(const QString &path, const QString &mime, const QString &title)
{
    // ShareHelper.share(Context, path, mime, title) on the UI thread: an ACTION_SEND chooser with a FileProvider URI
    // (the manifest's qtprovider covers the app's files folder, where the Stats tab writes its exports)
    QNativeInterface::QAndroidApplication::runOnAndroidMainThread([path, mime, title] {
        const QJniObject ctx = QNativeInterface::QAndroidApplication::context();
        if (!ctx.isValid())
            return;
        QJniObject::callStaticMethod<jboolean>("ai/galoislabs/holomed/tablet/ShareHelper", "share",
            "(Landroid/content/Context;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;)Z", ctx.object(),
            QJniObject::fromString(path).object<jstring>(), QJniObject::fromString(mime).object<jstring>(),
            QJniObject::fromString(title).object<jstring>());
    });
    return true;
}

} // namespace platform
