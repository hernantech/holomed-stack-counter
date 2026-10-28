// Android decoder: NDK AMediaCodec (the device's hardware decoder) rendering into an AImageReader surface (YUV_420_888,
// so the plane layout is standard whatever the vendor's internal format). v1 copies the planes into an NV12 frame that the
// render node uploads as two textures; v2 (later) hands the AHardwareBuffer to the GPU without a copy.
//
// The reader and the codec are sized from the stream (the server's welcome, corrected by the codec's output format). The
// input queue holds a whole catch-up burst: when a tablet joins or comes back, the server replays the cached GOP at once.
#include "annexb.h"
#include "videodecoder.h"

#include <QDebug>

#include <android/hardware_buffer.h>
#include <android/native_window.h>
#include <media/NdkImageReader.h>
#include <media/NdkMediaCodec.h>
#include <media/NdkMediaFormat.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <thread>

namespace {

constexpr size_t kMaxQueuedAus = 256;                    // = the server's per-client video queue (tablet_link.Client.vid_max)
constexpr qsizetype kMaxQueuedBytes = 32 * 1024 * 1024;

struct Au {
    QByteArray data;
    quint32 seq;
    qint64 pts;
};

class McDecoder final : public VideoDecoder {
public:
    ~McDecoder() override { stop(); }

    bool open(const QString &codec, QSize size) override
    {
        stop();
        m_hevc = codec == QLatin1String("hevc");
        m_mime = m_hevc ? "video/hevc" : "video/avc";
        m_size = size.isEmpty() ? QSize(1920, 1080) : size;
        m_vps.clear(), m_sps.clear(), m_pps.clear();
        m_needKey = true;
        m_resize = false;
        setProblem({});
        return true;
    }

    void reset() override
    {
        stop();
        m_vps.clear(), m_sps.clear(), m_pps.clear();
        m_needKey = true;
        m_resize = false;
    }

    QString name() const override { return QStringLiteral("MediaCodec %1").arg(QLatin1String(m_mime)); }

    void decode(const QByteArray &au, quint32 seq, qint64 ptsUs, bool key) override
    {
        const QList<Nal> nals = splitAnnexB(au);
        bool changed = false;
        for (const Nal &n : nals) {
            const int t = m_hevc ? hevcType(n) : h264Type(n);
            QByteArray *dst = m_hevc ? (t == HEVC_VPS ? &m_vps : t == HEVC_SPS ? &m_sps : t == HEVC_PPS ? &m_pps : nullptr)
                                     : (t == H264_SPS ? &m_sps : t == H264_PPS ? &m_pps : nullptr);
            if (dst) {
                QByteArray v(reinterpret_cast<const char *>(n.data), n.size);
                if (v != *dst) {
                    *dst = v;
                    changed = true;
                }
            }
        }
        if (key && m_resize.exchange(false)) {           // the codec reported another picture size: set up again for it
            m_size = QSize(m_outW, m_outH);
            changed = true;
        }
        if (key && (changed || !m_codec)) {
            stop();
            start();
        }
        if (!m_codec) {
            ++skipped;
            return;
        }
        {
            std::lock_guard<std::mutex> l(m_qlock);
            if (m_needKey && !key) {
                ++skipped;
                return;
            }
            if (m_q.size() >= kMaxQueuedAus || m_qBytes + au.size() > kMaxQueuedBytes) {
                clearQueueLocked();                      // the decoder fell behind: start again at a keyframe
                ++skipped;
                if (!key) {
                    m_needKey = true;
                    return;
                }
            }
            m_needKey = false;
            m_q.push_back(Au{au, seq, ptsUs});
            m_qBytes += au.size();
        }
        m_qcv.notify_one();
    }

private:
    static QByteArray startCoded(const QByteArray &nal)
    {
        return QByteArray("\x00\x00\x00\x01", 4) + nal;
    }

    QString label() const { return m_hevc ? QStringLiteral("HEVC") : QStringLiteral("H.264"); }

    void start()
    {
        if (m_sps.isEmpty() || m_pps.isEmpty() || (m_hevc && m_vps.isEmpty()))
            return;
        const int w = m_size.width(), h = m_size.height();
        if (AImageReader_newWithUsage(w, h, AIMAGE_FORMAT_YUV_420_888, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, 3, &m_reader) != AMEDIA_OK) {
            qWarning("McDecoder: AImageReader %dx%d failed", w, h);
            ++errors;
            return;
        }
        AImageReader_ImageListener listener{this, &McDecoder::onImage};
        AImageReader_setImageListener(m_reader, &listener);
        ANativeWindow *win = nullptr;
        AImageReader_getWindow(m_reader, &win);

        m_codec = AMediaCodec_createDecoderByType(m_mime);
        if (!m_codec) {
            qWarning("McDecoder: no decoder for %s", m_mime);
            setProblem(QStringLiteral("This tablet has no %1 decoder").arg(label()));
            ++errors;
            releaseReader();
            return;
        }
        AMediaFormat *fmt = AMediaFormat_new();
        AMediaFormat_setString(fmt, AMEDIAFORMAT_KEY_MIME, m_mime);
        AMediaFormat_setInt32(fmt, AMEDIAFORMAT_KEY_WIDTH, w);
        AMediaFormat_setInt32(fmt, AMEDIAFORMAT_KEY_HEIGHT, h);
        AMediaFormat_setInt32(fmt, AMEDIAFORMAT_KEY_MAX_INPUT_SIZE, std::max(1 << 20, w * h));   // a keyframe of this size fits
        AMediaFormat_setInt32(fmt, "low-latency", 1);
        if (m_hevc) {
            const QByteArray csd = startCoded(m_vps) + startCoded(m_sps) + startCoded(m_pps);
            AMediaFormat_setBuffer(fmt, "csd-0", csd.constData(), size_t(csd.size()));
        } else {
            const QByteArray sps = startCoded(m_sps), pps = startCoded(m_pps);
            AMediaFormat_setBuffer(fmt, "csd-0", sps.constData(), size_t(sps.size()));
            AMediaFormat_setBuffer(fmt, "csd-1", pps.constData(), size_t(pps.size()));
        }
        media_status_t st = AMediaCodec_configure(m_codec, fmt, win, nullptr, 0);
        AMediaFormat_delete(fmt);
        if (st == AMEDIA_OK)
            st = AMediaCodec_start(m_codec);
        if (st != AMEDIA_OK) {
            qWarning("McDecoder: configure/start %s %dx%d failed (%d)", m_mime, w, h, int(st));
            setProblem(QStringLiteral("This tablet cannot decode %1 %2×%3").arg(label()).arg(w).arg(h));
            AMediaCodec_delete(m_codec);
            m_codec = nullptr;
            releaseReader();
            ++errors;
            return;
        }
        setProblem({});
        m_outW = w, m_outH = h;
        m_loggedImage = false;
        m_run = true;
        m_needKey = true;
        m_thread = std::thread([this] { loop(); });
    }

    void stop()
    {
        if (m_thread.joinable()) {
            m_run = false;
            m_qcv.notify_all();
            m_thread.join();
        }
        if (m_codec) {
            AMediaCodec_stop(m_codec);
            AMediaCodec_delete(m_codec);
            m_codec = nullptr;
        }
        releaseReader();
        std::lock_guard<std::mutex> l(m_qlock);
        clearQueueLocked();
    }

    void clearQueueLocked()
    {
        m_q.clear();
        m_qBytes = 0;
    }

    void dropToKeyframe()                                    // the decoder thread lost an AU: the rest of the GOP is useless
    {
        std::lock_guard<std::mutex> l(m_qlock);
        clearQueueLocked();
        m_needKey = true;
    }

    void noteOutputFormat()
    {
        AMediaFormat *f = AMediaCodec_getOutputFormat(m_codec);
        if (!f)
            return;
        int32_t w = 0, h = 0;
        AMediaFormat_getInt32(f, AMEDIAFORMAT_KEY_WIDTH, &w);
        AMediaFormat_getInt32(f, AMEDIAFORMAT_KEY_HEIGHT, &h);
        qWarning("McDecoder: output format %s", AMediaFormat_toString(f));
        AMediaFormat_delete(f);
        if (w > 0 && h > 0 && (w != m_outW || h != m_outH)) {
            qWarning("McDecoder: output %dx%d, set up for %dx%d: again at the next keyframe", w, h, int(m_outW), int(m_outH));
            m_outW = w, m_outH = h;
            m_resize = true;
        }
    }

    void releaseReader()
    {
        if (m_reader) {
            AImageReader_delete(m_reader);
            m_reader = nullptr;
        }
    }

    void loop()
    {
        while (m_run) {
            Au au;
            bool have = false;
            {
                std::unique_lock<std::mutex> l(m_qlock);
                m_qcv.wait_for(l, std::chrono::milliseconds(10), [this] { return !m_q.empty() || !m_run; });
                if (!m_q.empty()) {
                    au = std::move(m_q.front());
                    m_q.pop_front();
                    m_qBytes -= au.data.size();
                    have = true;
                }
            }
            if (have) {
                const ssize_t idx = AMediaCodec_dequeueInputBuffer(m_codec, 50000);
                if (idx >= 0) {
                    size_t cap = 0;
                    uint8_t *buf = AMediaCodec_getInputBuffer(m_codec, size_t(idx), &cap);
                    const size_t n = size_t(au.data.size());
                    if (!buf || n > cap) {          // never queue a cut AU: hand the buffer back empty, wait for a keyframe
                        qWarning("McDecoder: AU of %zu bytes > input buffer %zu", n, cap);
                        AMediaCodec_queueInputBuffer(m_codec, size_t(idx), 0, 0, uint64_t(au.pts), 0);
                        ++errors;
                        dropToKeyframe();
                    } else {
                        std::memcpy(buf, au.data.constData(), n);
                        {
                            std::lock_guard<std::mutex> l(m_seqLock);
                            m_seqOf[au.pts] = au.seq;
                            while (m_seqOf.size() > 64)
                                m_seqOf.erase(m_seqOf.begin());
                        }
                        AMediaCodec_queueInputBuffer(m_codec, size_t(idx), 0, n, uint64_t(au.pts), 0);
                    }
                } else {
                    ++errors;                       // no input buffer within 50 ms: drop this AU, wait for a keyframe
                    dropToKeyframe();
                }
            }
            AMediaCodecBufferInfo info;
            for (;;) {
                const ssize_t o = AMediaCodec_dequeueOutputBuffer(m_codec, &info, 0);
                if (o >= 0)
                    AMediaCodec_releaseOutputBuffer(m_codec, size_t(o), info.size > 0);   // render: the image reader gets it
                else if (o == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED)
                    noteOutputFormat();
                else if (o == AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED)
                    continue;
                else
                    break;
            }
        }
    }

    // Once per decoder: what the codec's frames really are (format, planes, strides), for devices that differ.
    static void logImage(AImage *img, const uint8_t *py, const uint8_t *pu, const uint8_t *pv, int ly, int lu, int lv,
                         int32_t sy, int32_t suv, int32_t pxu)
    {
        int32_t fmt = 0, planes = 0;
        AImage_getFormat(img, &fmt);
        AImage_getNumberOfPlanes(img, &planes);
        AHardwareBuffer *hb = nullptr;
        AHardwareBuffer_Desc d{};
        if (AImage_getHardwareBuffer(img, &hb) == AMEDIA_OK && hb)
            AHardwareBuffer_describe(hb, &d);
        qWarning("McDecoder: image format 0x%x, %d planes; buffer %ux%u format 0x%x stride %u usage 0x%llx; "
                 "Y %p len %d stride %d, U %p len %d, V %p len %d, chroma stride %d pixel %d",
                 fmt, planes, d.width, d.height, d.format, d.stride, static_cast<unsigned long long>(d.usage),
                 static_cast<const void *>(py), ly, sy, static_cast<const void *>(pu), lu, static_cast<const void *>(pv), lv,
                 suv, pxu);
    }

    static void onImage(void *ctx, AImageReader *reader)
    {
        auto *self = static_cast<McDecoder *>(ctx);
        AImage *img = nullptr;
        if (AImageReader_acquireLatestImage(reader, &img) != AMEDIA_OK || !img)
            return;
        self->copyOut(img);
        AImage_delete(img);
    }

    void copyOut(AImage *img)
    {
        AImageCropRect crop{};
        int32_t w = 0, h = 0;
        AImage_getWidth(img, &w);
        AImage_getHeight(img, &h);
        if (AImage_getCropRect(img, &crop) == AMEDIA_OK && crop.right > crop.left && crop.bottom > crop.top)
            w = crop.right - crop.left, h = crop.bottom - crop.top;
        else
            crop = AImageCropRect{0, 0, w, h};
        uint8_t *py = nullptr, *pu = nullptr, *pv = nullptr;
        int ly = 0, lu = 0, lv = 0;
        int32_t sy = 0, suv = 0, pxu = 0;
        if (AImage_getPlaneData(img, 0, &py, &ly) != AMEDIA_OK || AImage_getPlaneData(img, 1, &pu, &lu) != AMEDIA_OK
            || AImage_getPlaneData(img, 2, &pv, &lv) != AMEDIA_OK) {
            ++errors;
            return;
        }
        AImage_getPlaneRowStride(img, 0, &sy);
        AImage_getPlaneRowStride(img, 1, &suv);
        AImage_getPlanePixelStride(img, 1, &pxu);
        if (!m_loggedImage.exchange(true))
            logImage(img, py, pu, pv, ly, lu, lv, sy, suv, pxu);
        // A buffer the platform cannot lock as YCbCr hands out "OK" planes with no data (MT8755): never read through them.
        if (!py || !pu || !pv || sy < w || suv <= 0 || pxu <= 0) {
            ++errors;
            setProblem(QStringLiteral("This tablet's decoder hands out frames the app cannot read (logcat: McDecoder)"));
            return;
        }
        const int cw = (w + 1) / 2, ch = (h + 1) / 2;
        auto f = std::make_shared<VideoFrame>();
        f->width = w, f->height = h;
        f->y.resize(qsizetype(w) * h);
        f->uv.resize(qsizetype(cw) * 2 * ch);
        f->yStride = w, f->uvStride = cw * 2;
        for (int r = 0; r < h; ++r)
            std::memcpy(f->y.data() + qsizetype(r) * w, py + qsizetype(r + crop.top) * sy + crop.left, size_t(w));
        const int cx = crop.left / 2, cy = crop.top / 2;
        if (pxu == 2 && (pv == pu + 1 || pu == pv + 1)) {   // interleaved: NV12 (U first) or NV21 (V first)
            const uint8_t *base = pv == pu + 1 ? pu : pv;
            f->vuOrder = base == pv;
            for (int r = 0; r < ch; ++r)
                std::memcpy(f->uv.data() + qsizetype(r) * cw * 2, base + qsizetype(r + cy) * suv + cx * 2, size_t(cw) * 2);
        } else {                                           // planar: interleave
            for (int r = 0; r < ch; ++r) {
                const uint8_t *ru = pu + qsizetype(r + cy) * suv + cx * pxu, *rv = pv + qsizetype(r + cy) * suv + cx * pxu;
                auto *d = reinterpret_cast<uint8_t *>(f->uv.data()) + qsizetype(r) * cw * 2;
                for (int c = 0; c < cw; ++c)
                    d[2 * c] = ru[c * pxu], d[2 * c + 1] = rv[c * pxu];
            }
        }
        int64_t ts = 0;
        AImage_getTimestamp(img, &ts);
        f->ptsUs = ts / 1000;
        {
            std::lock_guard<std::mutex> l(m_seqLock);
            auto it = m_seqOf.find(f->ptsUs);
            f->seq = it != m_seqOf.end() ? it->second : 0;
        }
        ++decoded;
        if (onFrame)
            onFrame(std::move(f));
    }

    const char *m_mime = "video/avc";
    bool m_hevc = false;
    QSize m_size{1920, 1080};                            // what the reader and the codec are set up for (link thread)
    std::atomic<int> m_outW{0}, m_outH{0};               // the codec's output size, from its output format
    std::atomic<bool> m_resize{false};
    std::atomic<bool> m_loggedImage{false};
    std::atomic<bool> m_needKey{true};
    std::atomic<bool> m_run{false};
    QByteArray m_vps, m_sps, m_pps;
    AMediaCodec *m_codec = nullptr;
    AImageReader *m_reader = nullptr;
    std::thread m_thread;
    std::mutex m_qlock;
    std::condition_variable m_qcv;
    std::deque<Au> m_q;
    qsizetype m_qBytes = 0;
    std::mutex m_seqLock;
    std::map<qint64, quint32> m_seqOf;
};

} // namespace

std::unique_ptr<VideoDecoder> createVideoDecoder()
{
    return std::make_unique<McDecoder>();
}
