// The video on the GPU: one quad, Y (R8) + CbCr (RG8) textures, YUV -> RGB in the fragment shader, through Qt's RHI
// (Metal on Apple, Vulkan or GLES on Android). Apple frames are mapped without a copy; CPU NV12 frames are uploaded.
#pragma once

#include "frames.h"

#include <QMatrix4x4>
#include <QRectF>
#include <QSGRenderNode>
#include <memory>

class QQuickWindow;
class QRhi;
class QRhiBuffer;
class QRhiGraphicsPipeline;
class QRhiSampler;
class QRhiShaderResourceBindings;
class QRhiTexture;
class MetalNv12;

class Nv12Node : public QSGRenderNode {
public:
    explicit Nv12Node(QQuickWindow *window);
    ~Nv12Node() override;

    // From VideoItem::updatePaintNode (render thread, GUI thread blocked).
    void sync(FramePtr frame, quint64 frameCount, const QRectF &videoRect, const QMatrix4x4 &yuv2rgb);

    void prepare() override;
    void render(const RenderState *state) override;
    void releaseResources() override;
    RenderingFlags flags() const override;
    QRectF rect() const override { return m_rect; }

private:
    bool ensureTextures(QRhi *rhi, QSize size, bool *recreated);
    void buildPipeline(QRhi *rhi);

    QQuickWindow *m_window;
    FramePtr m_frame;
    quint64 m_count = 0, m_shownCount = 0;
    QRectF m_rect;
    bool m_rectDirty = true;
    QMatrix4x4 m_yuv;
    bool m_vu = false;

    std::unique_ptr<QRhiBuffer> m_vbuf, m_ubuf;
    std::unique_ptr<QRhiSampler> m_sampler;
    std::unique_ptr<QRhiTexture> m_texY, m_texUV;
    std::unique_ptr<QRhiShaderResourceBindings> m_srb;
    std::unique_ptr<QRhiGraphicsPipeline> m_ps;
    bool m_haveImage = false;
#ifdef __APPLE__
    std::unique_ptr<MetalNv12> m_metal;
#endif
};

// BT.601 / BT.709, limited / full range: (Y, Cb, Cr, 1) -> (R, G, B, 1).
QMatrix4x4 yuvToRgbMatrix(const QString &matrix, const QString &range);
