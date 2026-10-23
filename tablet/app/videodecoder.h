// Hardware video decoding behind one interface: VideoToolbox (vtdecoder.mm) on macOS / iOS, AMediaCodec (mcdecoder.cpp)
// on Android. decode() takes one Annex-B access unit; frames come back through onFrame on the decoder's own thread.
#pragma once

#include "frames.h"

#include <QString>
#include <atomic>
#include <functional>
#include <memory>

class VideoDecoder {
public:
    virtual ~VideoDecoder() = default;

    // codec: "h264" or "hevc". false if this device cannot decode it.
    virtual bool open(const QString &codec) = 0;
    // One access unit (Annex-B, parameter sets in keyframes). Never blocks for long; drops until the next keyframe on error.
    virtual void decode(const QByteArray &au, quint32 seq, qint64 ptsUs, bool key) = 0;
    // Forget the stream (a new connection starts at a keyframe).
    virtual void reset() = 0;
    virtual QString name() const = 0;

    std::function<void(FramePtr)> onFrame;
    std::atomic<quint64> decoded{0};
    std::atomic<quint64> errors{0};
    std::atomic<quint64> skipped{0};      // access units dropped while waiting for a keyframe
};

std::unique_ptr<VideoDecoder> createVideoDecoder();
