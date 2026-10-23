#include "nv12node.h"

#ifdef __APPLE__
#include "metaltex.h"
#endif

#include <QFile>
#include <QQuickWindow>
#include <rhi/qrhi.h>
#include <rhi/qshader.h>

namespace {

QShader loadShader(const QString &path)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        qWarning("Nv12Node: missing shader %s", qPrintable(path));
        return {};
    }
    return QShader::fromSerialized(f.readAll());
}

constexpr quint32 kUniformSize = 64 + 64 + 16;   // mvp, yuv2rgb, params

} // namespace

QMatrix4x4 yuvToRgbMatrix(const QString &matrix, const QString &range)
{
    // range: (Y, Cb, Cr) -> (y in 0..1, cb / cr in -0.5..0.5)
    QMatrix4x4 r;
    if (range == QLatin1String("full")) {
        r = QMatrix4x4(1, 0, 0, 0,
                       0, 1, 0, -0.5f,
                       0, 0, 1, -0.5f,
                       0, 0, 0, 1);
    } else {
        const float ky = 255.f / 219.f, kc = 255.f / 224.f;
        r = QMatrix4x4(ky, 0, 0, -16.f / 255.f * ky,
                       0, kc, 0, -128.f / 255.f * kc,
                       0, 0, kc, -128.f / 255.f * kc,
                       0, 0, 0, 1);
    }
    QMatrix4x4 k;
    if (matrix == QLatin1String("bt709")) {
        k = QMatrix4x4(1, 0, 1.5748f, 0,
                       1, -0.187324f, -0.468124f, 0,
                       1, 1.8556f, 0, 0,
                       0, 0, 0, 1);
    } else {   // bt601 (what the Mac server sends: cv2 BGR -> I420)
        k = QMatrix4x4(1, 0, 1.402f, 0,
                       1, -0.344136f, -0.714136f, 0,
                       1, 1.772f, 0, 0,
                       0, 0, 0, 1);
    }
    return k * r;
}

Nv12Node::Nv12Node(QQuickWindow *window)
    : m_window(window), m_yuv(yuvToRgbMatrix(QStringLiteral("bt601"), QStringLiteral("limited")))
{
}

Nv12Node::~Nv12Node()
{
    releaseResources();
}

void Nv12Node::sync(FramePtr frame, quint64 frameCount, const QRectF &videoRect, const QMatrix4x4 &yuv2rgb)
{
    if (frame && frameCount != m_count) {
        m_frame = std::move(frame);
        m_count = frameCount;
    }
    if (videoRect != m_rect) {
        m_rect = videoRect;
        m_rectDirty = true;
    }
    m_yuv = yuv2rgb;
    markDirty(QSGNode::DirtyMaterial);
}

QSGRenderNode::RenderingFlags Nv12Node::flags() const
{
    return BoundedRectRendering | NoExternalRendering;
}

void Nv12Node::releaseResources()
{
    m_ps.reset();
    m_srb.reset();
    m_texY.reset();
    m_texUV.reset();
    m_sampler.reset();
    m_ubuf.reset();
    m_vbuf.reset();
    m_haveImage = false;
    m_shownCount = 0;
#ifdef __APPLE__
    m_metal.reset();
#endif
}

bool Nv12Node::ensureTextures(QRhi *rhi, QSize size, bool *recreated)
{
    if (m_texY && m_texY->pixelSize() == size)
        return true;
    m_texY.reset(rhi->newTexture(QRhiTexture::R8, size));
    m_texUV.reset(rhi->newTexture(QRhiTexture::RG8, QSize((size.width() + 1) / 2, (size.height() + 1) / 2)));
    *recreated = true;
    return m_texY->create() && m_texUV->create();
}

void Nv12Node::buildPipeline(QRhi *rhi)
{
    m_ps.reset(rhi->newGraphicsPipeline());
    m_ps->setTopology(QRhiGraphicsPipeline::TriangleStrip);
    m_ps->setShaderStages({{QRhiShaderStage::Vertex, loadShader(QStringLiteral(":/shaders/nv12.vert.qsb"))},
                           {QRhiShaderStage::Fragment, loadShader(QStringLiteral(":/shaders/nv12.frag.qsb"))}});
    QRhiVertexInputLayout il;
    il.setBindings({{4 * sizeof(float)}});
    il.setAttributes({{0, 0, QRhiVertexInputAttribute::Float2, 0},
                      {0, 1, QRhiVertexInputAttribute::Float2, 2 * sizeof(float)}});
    m_ps->setVertexInputLayout(il);
    QRhiGraphicsPipeline::TargetBlend blend;          // premultiplied, for inherited opacity
    blend.enable = true;
    blend.srcColor = QRhiGraphicsPipeline::One;
    blend.dstColor = QRhiGraphicsPipeline::OneMinusSrcAlpha;
    blend.srcAlpha = QRhiGraphicsPipeline::One;
    blend.dstAlpha = QRhiGraphicsPipeline::OneMinusSrcAlpha;
    m_ps->setTargetBlends({blend});
    m_ps->setShaderResourceBindings(m_srb.get());
    m_ps->setRenderPassDescriptor(renderTarget()->renderPassDescriptor());
    m_ps->setSampleCount(renderTarget()->sampleCount());
    if (!m_ps->create()) {
        qWarning("Nv12Node: pipeline create failed");
        m_ps.reset();
    }
}

void Nv12Node::prepare()
{
    QRhi *rhi = m_window->rhi();
    if (!rhi || !m_frame)
        return;
    QRhiResourceUpdateBatch *u = rhi->nextResourceUpdateBatch();
    if (!m_vbuf) {
        m_vbuf.reset(rhi->newBuffer(QRhiBuffer::Dynamic, QRhiBuffer::VertexBuffer, 16 * sizeof(float)));
        m_vbuf->create();
        m_ubuf.reset(rhi->newBuffer(QRhiBuffer::Dynamic, QRhiBuffer::UniformBuffer, kUniformSize));
        m_ubuf->create();
        m_sampler.reset(rhi->newSampler(QRhiSampler::Linear, QRhiSampler::Linear, QRhiSampler::None,
                                        QRhiSampler::ClampToEdge, QRhiSampler::ClampToEdge));
        m_sampler->create();
        m_rectDirty = true;
    }
    if (m_rectDirty) {
        const float x0 = float(m_rect.left()), y0 = float(m_rect.top()), x1 = float(m_rect.right()), y1 = float(m_rect.bottom());
        const float v[16] = {x0, y0, 0, 0, x1, y0, 1, 0, x0, y1, 0, 1, x1, y1, 1, 1};
        u->updateDynamicBuffer(m_vbuf.get(), 0, sizeof(v), v);
        m_rectDirty = false;
    }

    bool recreated = false;
    if (m_count != m_shownCount) {
        m_shownCount = m_count;
        const QSize sz(m_frame->width, m_frame->height);
#ifdef __APPLE__
        if (m_frame->pixelBuffer && rhi->backend() == QRhi::Metal) {
            if (!m_texY || m_texY->pixelSize() != sz) {
                m_texY.reset(rhi->newTexture(QRhiTexture::R8, sz));
                m_texUV.reset(rhi->newTexture(QRhiTexture::RG8, QSize((sz.width() + 1) / 2, (sz.height() + 1) / 2)));
                recreated = true;
            }
            if (!m_metal)
                m_metal = std::make_unique<MetalNv12>();
            m_haveImage = m_metal->wrap(rhi, m_frame->pixelBuffer, m_texY.get(), m_texUV.get());
            m_vu = false;
        } else
#endif
        if (!m_frame->y.isEmpty() && !m_frame->uv.isEmpty()) {
            if (ensureTextures(rhi, sz, &recreated)) {
                QRhiTextureSubresourceUploadDescription dy(m_frame->y.constData(), quint32(m_frame->y.size()));
                dy.setDataStride(quint32(m_frame->yStride));
                QRhiTextureSubresourceUploadDescription duv(m_frame->uv.constData(), quint32(m_frame->uv.size()));
                duv.setDataStride(quint32(m_frame->uvStride));
                u->uploadTexture(m_texY.get(), QRhiTextureUploadDescription({0, 0, dy}));
                u->uploadTexture(m_texUV.get(), QRhiTextureUploadDescription({0, 0, duv}));
                m_haveImage = true;
                m_vu = m_frame->vuOrder;
            }
        }
    }
    if (!m_haveImage) {
        u->release();
        m_rectDirty = true;                         // the vertex update above was dropped with the batch
        return;
    }
    if (!m_srb || recreated) {
        m_srb.reset(rhi->newShaderResourceBindings());
        m_srb->setBindings({
            QRhiShaderResourceBinding::uniformBuffer(0, QRhiShaderResourceBinding::VertexStage | QRhiShaderResourceBinding::FragmentStage, m_ubuf.get()),
            QRhiShaderResourceBinding::sampledTexture(1, QRhiShaderResourceBinding::FragmentStage, m_texY.get(), m_sampler.get()),
            QRhiShaderResourceBinding::sampledTexture(2, QRhiShaderResourceBinding::FragmentStage, m_texUV.get(), m_sampler.get()),
        });
        m_srb->create();
        m_ps.reset();
    }
    QRhiRenderPassDescriptor *rp = renderTarget()->renderPassDescriptor();
    if (m_ps && (!m_ps->renderPassDescriptor()->isCompatible(rp) || m_ps->sampleCount() != renderTarget()->sampleCount()))
        m_ps.reset();
    if (!m_ps)
        buildPipeline(rhi);

    const QMatrix4x4 mvp = *projectionMatrix() * *matrix();
    u->updateDynamicBuffer(m_ubuf.get(), 0, 64, mvp.constData());
    u->updateDynamicBuffer(m_ubuf.get(), 64, 64, m_yuv.constData());
    const float params[4] = {float(inheritedOpacity()), m_vu ? 1.f : 0.f, 0.f, 0.f};
    u->updateDynamicBuffer(m_ubuf.get(), 128, 16, params);
    commandBuffer()->resourceUpdate(u);
}

void Nv12Node::render(const RenderState *)
{
    if (!m_ps || !m_haveImage)
        return;
    QRhiCommandBuffer *cb = commandBuffer();
    cb->setGraphicsPipeline(m_ps.get());
    const QSize rt = renderTarget()->pixelSize();
    cb->setViewport(QRhiViewport(0, 0, float(rt.width()), float(rt.height())));
    cb->setShaderResources(m_srb.get());
    const QRhiCommandBuffer::VertexInput vi(m_vbuf.get(), 0);
    cb->setVertexInput(0, 1, &vi);
    cb->draw(4);
}
