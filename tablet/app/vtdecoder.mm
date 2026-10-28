// VideoToolbox decoder (macOS desktop build + iOS). Annex-B -> AVCC/HVCC -> VTDecompressionSession -> '420v' CVPixelBuffers
// (IOSurface-backed, Metal-compatible) that the render node maps to textures without a copy.
#include "annexb.h"
#include "videodecoder.h"

#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>

#include <QDebug>
#include <QMutex>

namespace {

struct FrameCtx {
    quint32 seq;
    qint64 pts;
};

class VTDecoder final : public VideoDecoder {
public:
    ~VTDecoder() override { teardown(); }

    bool open(const QString &codec, QSize) override        // the size comes from the stream's parameter sets
    {
        QMutexLocker l(&m_lock);
        teardownLocked();
        m_hevc = codec == QLatin1String("hevc");
        if (m_hevc && !VTIsHardwareDecodeSupported(kCMVideoCodecType_HEVC)) {
            qWarning() << "VTDecoder: no hardware HEVC decoder on this device";
            setProblem(QStringLiteral("This device has no hardware HEVC decoder"));
            return false;
        }
        setProblem({});
        m_codec = codec;
        return true;
    }

    void reset() override
    {
        QMutexLocker l(&m_lock);
        teardownLocked();
    }

    QString name() const override
    {
        return QStringLiteral("VideoToolbox %1").arg(m_codec);
    }

    void decode(const QByteArray &au, quint32 seq, qint64 ptsUs, bool key) override
    {
        QMutexLocker l(&m_lock);
        const QList<Nal> nals = splitAnnexB(au);
        bool paramsChanged = false;
        for (const Nal &n : nals) {
            const int t = m_hevc ? hevcType(n) : h264Type(n);
            QByteArray *dst = nullptr;
            if (m_hevc)
                dst = t == HEVC_VPS ? &m_vps : t == HEVC_SPS ? &m_sps : t == HEVC_PPS ? &m_pps : nullptr;
            else
                dst = t == H264_SPS ? &m_sps : t == H264_PPS ? &m_pps : nullptr;
            if (dst) {
                QByteArray v(reinterpret_cast<const char *>(n.data), n.size);
                if (v != *dst) {
                    *dst = v;
                    paramsChanged = true;
                }
            }
        }
        if (paramsChanged || (!m_session && key))
            rebuildLocked();
        if (!m_session || (m_needKey && !key)) {
            ++skipped;
            return;
        }
        m_needKey = false;

        QByteArray sample = toLengthPrefixed(nals, m_hevc);
        if (sample.isEmpty())
            return;
        CMBlockBufferRef block = nullptr;
        OSStatus st = CMBlockBufferCreateWithMemoryBlock(kCFAllocatorDefault, nullptr, size_t(sample.size()), kCFAllocatorDefault,
                                                         nullptr, 0, size_t(sample.size()), 0, &block);
        if (st == noErr)
            st = CMBlockBufferReplaceDataBytes(sample.constData(), block, 0, size_t(sample.size()));
        CMSampleBufferRef sb = nullptr;
        if (st == noErr) {
            const size_t sz = size_t(sample.size());
            CMSampleTimingInfo timing = {kCMTimeInvalid, CMTimeMake(ptsUs, 1000000), kCMTimeInvalid};
            st = CMSampleBufferCreateReady(kCFAllocatorDefault, block, m_format, 1, 1, &timing, 1, &sz, &sb);
        }
        if (block)
            CFRelease(block);
        if (st != noErr || !sb) {
            ++errors;
            return;
        }
        auto *ctx = new FrameCtx{seq, ptsUs};
        VTDecodeInfoFlags info = 0;
        st = VTDecompressionSessionDecodeFrame(m_session, sb, kVTDecodeFrame_EnableAsynchronousDecompression, ctx, &info);
        CFRelease(sb);
        if (st != noErr) {
            delete ctx;                              // the callback is not called when DecodeFrame itself fails
            ++errors;
            if (st == kVTInvalidSessionErr) {        // iOS invalidates sessions in the background: rebuild at the next keyframe
                teardownLocked();
            }
            m_needKey = true;
        }
    }

private:
    static void outputCallback(void *refCon, void *frameRefCon, OSStatus status, VTDecodeInfoFlags, CVImageBufferRef image,
                               CMTime, CMTime)
    {
        auto *self = static_cast<VTDecoder *>(refCon);
        std::unique_ptr<FrameCtx> ctx(static_cast<FrameCtx *>(frameRefCon));
        if (status != noErr || !image) {
            ++self->errors;
            return;
        }
        auto f = std::make_shared<VideoFrame>();
        f->seq = ctx->seq;
        f->ptsUs = ctx->pts;
        f->width = int(CVPixelBufferGetWidth(image));
        f->height = int(CVPixelBufferGetHeight(image));
        f->pixelBuffer = CVPixelBufferRetain(image);
        ++self->decoded;
        if (self->onFrame)
            self->onFrame(std::move(f));
    }

    void rebuildLocked()
    {
        if ((m_hevc && (m_vps.isEmpty() || m_sps.isEmpty() || m_pps.isEmpty())) || (!m_hevc && (m_sps.isEmpty() || m_pps.isEmpty())))
            return;
        CMVideoFormatDescriptionRef fmt = nullptr;
        OSStatus st;
        if (m_hevc) {
            const uint8_t *ps[3] = {reinterpret_cast<const uint8_t *>(m_vps.constData()), reinterpret_cast<const uint8_t *>(m_sps.constData()),
                                    reinterpret_cast<const uint8_t *>(m_pps.constData())};
            const size_t sz[3] = {size_t(m_vps.size()), size_t(m_sps.size()), size_t(m_pps.size())};
            st = CMVideoFormatDescriptionCreateFromHEVCParameterSets(kCFAllocatorDefault, 3, ps, sz, 4, nullptr, &fmt);
        } else {
            const uint8_t *ps[2] = {reinterpret_cast<const uint8_t *>(m_sps.constData()), reinterpret_cast<const uint8_t *>(m_pps.constData())};
            const size_t sz[2] = {size_t(m_sps.size()), size_t(m_pps.size())};
            st = CMVideoFormatDescriptionCreateFromH264ParameterSets(kCFAllocatorDefault, 2, ps, sz, 4, &fmt);
        }
        if (st != noErr || !fmt) {
            qWarning() << "VTDecoder: bad parameter sets" << st;
            ++errors;
            return;
        }
        if (m_session && VTDecompressionSessionCanAcceptFormatDescription(m_session, fmt)) {
            if (m_format)
                CFRelease(m_format);
            m_format = fmt;
            return;
        }
        teardownLocked();
        m_format = fmt;
        @autoreleasepool {
            NSDictionary *attrs = @{
                (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),
                (id)kCVPixelBufferMetalCompatibilityKey: @YES,
                (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
            };
            VTDecompressionOutputCallbackRecord cb = {&VTDecoder::outputCallback, this};
            st = VTDecompressionSessionCreate(kCFAllocatorDefault, m_format, nullptr, (__bridge CFDictionaryRef)attrs, &cb, &m_session);
        }
        if (st != noErr || !m_session) {
            qWarning() << "VTDecoder: session create failed" << st;
            m_session = nullptr;
            ++errors;
            return;
        }
        VTSessionSetProperty(m_session, kVTDecompressionPropertyKey_RealTime, kCFBooleanTrue);
        m_needKey = true;
    }

    void teardown()
    {
        QMutexLocker l(&m_lock);
        teardownLocked();
    }

    void teardownLocked()
    {
        if (m_session) {
            VTDecompressionSessionWaitForAsynchronousFrames(m_session);
            VTDecompressionSessionInvalidate(m_session);
            CFRelease(m_session);
            m_session = nullptr;
        }
        if (m_format) {
            CFRelease(m_format);
            m_format = nullptr;
        }
        m_needKey = true;
    }

    QMutex m_lock;
    QString m_codec = QStringLiteral("h264");
    bool m_hevc = false;
    bool m_needKey = true;
    QByteArray m_vps, m_sps, m_pps;
    CMVideoFormatDescriptionRef m_format = nullptr;
    VTDecompressionSessionRef m_session = nullptr;
};

} // namespace

std::unique_ptr<VideoDecoder> createVideoDecoder()
{
    return std::make_unique<VTDecoder>();
}
