// The live video in QML: an Nv12Node letterboxed in the item. The backend hands it a FrameSlot and calls frameArrived()
// (queued) whenever the decoder puts a frame there. videoRect is where the picture lands, for the overlay.
#pragma once

#include "frames.h"

#include <QMatrix4x4>
#include <QQuickItem>
#include <QSize>
#include <atomic>

class VideoItem : public QQuickItem {
    Q_OBJECT
    QML_ELEMENT
    Q_PROPERTY(QRectF videoRect READ videoRect NOTIFY videoRectChanged)
    Q_PROPERTY(bool hasVideo READ hasVideo NOTIFY hasVideoChanged)

public:
    VideoItem();

    void setSlot(FrameSlot *slot) { m_slot = slot; }
    void setColor(const QString &matrix, const QString &range);
    void setFrameSize(QSize s);
    QRectF videoRect() const { return m_vr; }
    bool hasVideo() const { return m_hasVideo; }
    void clearVideo();

public slots:
    void frameArrived();

signals:
    void videoRectChanged();
    void hasVideoChanged();

protected:
    QSGNode *updatePaintNode(QSGNode *old, UpdatePaintNodeData *) override;
    void geometryChange(const QRectF &newGeometry, const QRectF &oldGeometry) override;
    void releaseResources() override;

private:
    void relayout();

    FrameSlot *m_slot = nullptr;
    QSize m_frameSize{1920, 1080};
    QRectF m_vr;
    QMatrix4x4 m_yuv;
    bool m_hasVideo = false;
};
