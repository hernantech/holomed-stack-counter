// Hardware video decoding behind one interface: VideoToolbox (vtdecoder.mm) on macOS / iOS, AMediaCodec (mcdecoder.cpp)
// on Android. decode() takes one Annex-B access unit; frames come back through onFrame on the decoder's own thread.
#pragma once

#include "frames.h"

#include <QMutex>
#include <QSize>
#include <QString>
#include <atomic>
#include <functional>
#include <memory>

class VideoDecoder {
public:
    virtual ~VideoDecoder() = default;

    // codec: "h264" or "hevc"; size: the stream's size from the server's welcome (empty if unknown).
    // false if this device cannot decode it.
    virtual bool open(const QString &codec, QSize size) = 0;
    // One access unit (Annex-B, parameter sets in keyframes). Never blocks for long; drops until the next keyframe on error.
    virtual void decode(const QByteArray &au, quint32 seq, qint64 ptsUs, bool key) = 0;
    // Forget the stream (a new connection starts at a keyframe).
    virtual void reset() = 0;
    virtual QString name() const = 0;

    // A sentence for the UI when this device cannot decode the stream, else empty. Any thread.
    QString problem() const
    {
        QMutexLocker l(&m_problemLock);
        return m_problem;
    }

    std::function<void(FramePtr)> onFrame;
    std::atomic<quint64> decoded{0};
    std::atomic<quint64> errors{0};
    std::atomic<quint64> skipped{0};      // access units dropped while waiting for a keyframe

protected:
    void setProblem(const QString &p)
    {
        QMutexLocker l(&m_problemLock);
        m_problem = p;
    }

private:
    mutable QMutex m_problemLock;
    QString m_problem;
};

std::unique_ptr<VideoDecoder> createVideoDecoder();
