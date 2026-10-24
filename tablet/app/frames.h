// Decoded video frames and the one-slot hand-off between the decoder thread and the render thread.
#pragma once

#include <QByteArray>
#include <QMutex>
#include <QSize>
#include <memory>

struct VideoFrame {
    quint32 seq = 0;          // the server's frame seq (the same seq a labels record carries)
    qint64 ptsUs = 0;
    int width = 0;
    int height = 0;

    // Apple: a retained CVPixelBufferRef ('420v' NV12, IOSurface-backed, Metal-compatible). Drawn zero-copy.
    void *pixelBuffer = nullptr;

    // CPU NV12 (Android v1): Y plane and interleaved chroma plane with their row strides. vuOrder: chroma is Cr,Cb (NV21).
    QByteArray y;
    QByteArray uv;
    int yStride = 0;
    int uvStride = 0;
    bool vuOrder = false;

    VideoFrame() = default;
    VideoFrame(const VideoFrame &) = delete;
    VideoFrame &operator=(const VideoFrame &) = delete;
    ~VideoFrame();            // releases pixelBuffer (frames.cpp)
};

using FramePtr = std::shared_ptr<VideoFrame>;

// The newest frame only: a slow display never makes the decoder queue.
class FrameSlot {
public:
    void put(FramePtr f)
    {
        QMutexLocker l(&m_lock);
        m_frame = std::move(f);
        ++m_count;
    }
    FramePtr latest(quint64 *count = nullptr) const
    {
        QMutexLocker l(&m_lock);
        if (count)
            *count = m_count;
        return m_frame;
    }
    void clear()
    {
        QMutexLocker l(&m_lock);
        m_frame.reset();
    }

private:
    mutable QMutex m_lock;
    FramePtr m_frame;
    quint64 m_count = 0;
};
