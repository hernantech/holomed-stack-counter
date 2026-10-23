#include "videoitem.h"

#include "nv12node.h"

#include <QQuickWindow>

VideoItem::VideoItem()
    : m_yuv(yuvToRgbMatrix(QStringLiteral("bt601"), QStringLiteral("limited")))
{
    setFlag(ItemHasContents, true);
}

void VideoItem::setColor(const QString &matrix, const QString &range)
{
    m_yuv = yuvToRgbMatrix(matrix, range);
    update();
}

void VideoItem::setFrameSize(QSize s)
{
    if (s.isEmpty() || s == m_frameSize)
        return;
    m_frameSize = s;
    relayout();
}

void VideoItem::clearVideo()
{
    if (m_slot)
        m_slot->clear();
    if (m_hasVideo) {
        m_hasVideo = false;
        emit hasVideoChanged();
    }
    update();
}

void VideoItem::frameArrived()
{
    if (!m_hasVideo) {
        m_hasVideo = true;
        emit hasVideoChanged();
    }
    if (m_slot) {
        FramePtr f = m_slot->latest();
        if (f)
            setFrameSize(QSize(f->width, f->height));
    }
    update();
}

void VideoItem::geometryChange(const QRectF &newGeometry, const QRectF &oldGeometry)
{
    QQuickItem::geometryChange(newGeometry, oldGeometry);
    relayout();
}

void VideoItem::relayout()
{
    QRectF r;
    const qreal w = width(), h = height();
    if (w > 0 && h > 0 && !m_frameSize.isEmpty()) {
        const qreal s = std::min(w / m_frameSize.width(), h / m_frameSize.height());
        const qreal vw = m_frameSize.width() * s, vh = m_frameSize.height() * s;
        r = QRectF((w - vw) / 2, (h - vh) / 2, vw, vh);
    }
    if (r != m_vr) {
        m_vr = r;
        emit videoRectChanged();
        update();
    }
}

QSGNode *VideoItem::updatePaintNode(QSGNode *old, UpdatePaintNodeData *)
{
    if (!m_slot || !window() || !window()->rhi()) {
        delete old;
        return nullptr;
    }
    quint64 count = 0;
    FramePtr f = m_slot->latest(&count);
    if (!f) {
        delete old;
        return nullptr;
    }
    auto *node = static_cast<Nv12Node *>(old);
    if (!node)
        node = new Nv12Node(window());
    node->sync(std::move(f), count, m_vr, m_yuv);
    return node;
}

void VideoItem::releaseResources()
{
    QQuickItem::releaseResources();
}
