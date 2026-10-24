#include "snapshot.h"

#include "backend.h"
#include "overlay.h"

#include <QElapsedTimer>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QGuiApplication>
#include <QImage>
#include <QQmlComponent>
#include <QQmlContext>
#include <QQmlEngine>
#include <QQuickItem>
#include <QQuickRenderControl>
#include <QQuickRenderTarget>
#include <QQuickWindow>
#include <QTimer>
#include <cstdio>
#include <rhi/qrhi.h>

int runSnapshot(const SnapshotArgs &a)
{
    // The offscreen platform plugin makes Qt Quick pick its software renderer; the render-control path needs the RHI one.
    QQuickWindow::setSceneGraphBackend(QStringLiteral("rhi"));   // not the auto choice (software, on offscreen)
#ifdef __APPLE__
    QQuickWindow::setGraphicsApi(QSGRendererInterface::Metal);
#else
    QQuickWindow::setGraphicsApi(QSGRendererInterface::OpenGL);
#endif
    QQuickRenderControl rc;
    QQuickWindow win(&rc);
    win.setGeometry(0, 0, a.size.width(), a.size.height());

    Backend backend;                                     // outlives the engine and the QML that binds to it
    QQmlEngine engine;
    engine.addImageProvider(QStringLiteral("heat"), backend.overlay()->provider());
    engine.rootContext()->setContextProperty(QStringLiteral("backend"), &backend);
    QQmlComponent comp(&engine);
    comp.loadFromModule("HoloTablet", "MainView");
    auto *root = qobject_cast<QQuickItem *>(comp.create());
    if (!root) {
        for (const auto &e : comp.errors())
            fprintf(stderr, "%s\n", qPrintable(e.toString()));
        return 2;
    }
    root->setParentItem(win.contentItem());
    win.contentItem()->setSize(a.size);
    root->setSize(a.size);

    if (!rc.initialize()) {
        fprintf(stderr, "snapshot: QQuickRenderControl::initialize failed\n");
        return 3;
    }
    QRhi *rhi = rc.rhi();
    std::unique_ptr<QRhiTexture> tex(rhi->newTexture(QRhiTexture::RGBA8, a.size, 1, QRhiTexture::RenderTarget | QRhiTexture::UsedAsTransferSource));
    std::unique_ptr<QRhiRenderBuffer> ds(rhi->newRenderBuffer(QRhiRenderBuffer::DepthStencil, a.size, 1));
    if (!tex->create() || !ds->create())
        return 3;
    QRhiTextureRenderTargetDescription desc{QRhiColorAttachment(tex.get())};
    desc.setDepthStencilBuffer(ds.get());
    std::unique_ptr<QRhiTextureRenderTarget> rt(rhi->newTextureRenderTarget(desc));
    std::unique_ptr<QRhiRenderPassDescriptor> rp(rt->newCompatibleRenderPassDescriptor());
    rt->setRenderPassDescriptor(rp.get());
    if (!rt->create())
        return 3;
    win.setRenderTarget(QQuickRenderTarget::fromRhiRenderTarget(rt.get()));

    backend.bind(root);
    if (!a.stateFile.isEmpty()) {
        QFile f(a.stateFile);
        if (!f.open(QIODevice::ReadOnly))
            return 4;
        backend.loadState(QJsonDocument::fromJson(f.readAll()).object());
    } else {
        backend.connectServer(a.host, a.port, a.code);
    }
    if (a.tab >= 0)
        QTimer::singleShot(500, root, [root, tab = a.tab] {
            if (QObject *o = root->findChild<QObject *>(QStringLiteral("tabs")))
                o->setProperty("currentIndex", tab);
        });
    if (a.glance)
        QTimer::singleShot(3000, &backend, [&backend] { backend.setGlance(true); });

    QElapsedTimer t;
    t.start();
    int rc_exit = -1;
    QTimer timer;
    QObject::connect(&timer, &QTimer::timeout, [&] {
        const bool done = t.elapsed() > qint64(a.afterS * 1000) && backend.framesShown() > 0;
        const bool timeout = t.elapsed() > qint64((a.afterS + 20) * 1000);
        rc.polishItems();
        rc.beginFrame();
        rc.sync();
        rc.render();
        QRhiReadbackResult rb;
        if (done || timeout) {
            QRhiResourceUpdateBatch *u = rhi->nextResourceUpdateBatch();
            u->readBackTexture(tex.get(), &rb);
            rc.commandBuffer()->resourceUpdate(u);
        }
        rc.endFrame();
        if (done || timeout) {
            QImage img(reinterpret_cast<const uchar *>(rb.data.constData()), rb.pixelSize.width(), rb.pixelSize.height(),
                       QImage::Format_RGBA8888_Premultiplied);
            if (rhi->isYUpInFramebuffer())
                img = img.flipped();
            img.copy().save(a.out);
            printf("{\"png\": \"%s\", \"frames_shown\": %llu, \"labels\": %llu, \"backend\": \"%s\", \"ok\": %s}\n", qPrintable(a.out),
                   static_cast<unsigned long long>(backend.framesShown()), static_cast<unsigned long long>(backend.labelsSeen()),
                   rhi->backendName(), done ? "true" : "false");
            fflush(stdout);
            rc_exit = done ? 0 : 4;
            qApp->exit(rc_exit);
        }
    });
    timer.start(50);
    const int code = qApp->exec();
    delete root;                                         // the QML goes before the backend
    return code;
}
