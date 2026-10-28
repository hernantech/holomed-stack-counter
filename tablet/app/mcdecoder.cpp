// Android decoder: NDK AMediaCodec (the device's hardware decoder) in byte-buffer mode. The codec writes each frame into an
// output buffer laid out as its output format says (MediaImage2 "image-data", else color-format + stride + slice-height);
// the frame is copied into NV12 (or NV21) planes that the render node uploads as two textures.
//
// Not an AImageReader surface: on the MT8755 (Lenovo Idea Tab Plus) the decoder's surface buffers are a vendor format
// (0x7f000001) that the platform cannot lock as YCbCr, so the chroma planes come back empty. Byte-buffer output is a layout
// every decoder must describe (CTS), for one CPU copy per frame: about 3 MB at 1080p.
//
// The codec is set up for the stream's size (the server's welcome) so a keyframe fits its input buffers. The input queue
// holds a whole catch-up burst: when a tablet joins or comes back, the server replays the cached GOP at once.
#include "annexb.h"
#include "videodecoder.h"

#include <QDebug>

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
constexpr int32_t kColorYuv420Planar = 19;               // MediaCodecInfo.CodecCapabilities.COLOR_Format*
constexpr int32_t kColorYuv420SemiPlanar = 21;
constexpr int32_t kColorYuv420Flexible = 0x7F420888;

// media/hardware/VideoAPI.h MediaImage2 (packed, all 32-bit): the layout a codec reports as "image-data" for byte buffers.
struct MediaImage2 {
    uint32_t type, numPlanes, width, height, bitDepth, bitDepthAllocated;
    struct Plane {
        uint32_t offset;
        int32_t colInc, rowInc;
        uint32_t horizSubsampling, vertSubsampling;
    } plane[4];
};
static_assert(sizeof(MediaImage2) == 104, "MediaImage2 layout");
constexpr uint32_t kMediaImageTypeYuv = 1;

// Where the planes of an output buffer are, from the codec's output format.
struct Layout {
    bool ok = false;
    int width = 0, height = 0;                           // the picture (crop)
    int left = 0, top = 0;                               // the crop's origin in the buffer
    size_t yOff = 0, uOff = 0, vOff = 0;
    int yRow = 0, uvRow = 0, uvCol = 0;                  // row increments; chroma column increment (1 planar, 2 interleaved)
    int32_t color = 0;
};

Layout readLayout(AMediaFormat *f)
{
    Layout l;
    int32_t w = 0, h = 0, stride = 0, slice = 0;
    AMediaFormat_getInt32(f, AMEDIAFORMAT_KEY_WIDTH, &w);
    AMediaFormat_getInt32(f, AMEDIAFORMAT_KEY_HEIGHT, &h);
    AMediaFormat_getInt32(f, "stride", &stride);
    AMediaFormat_getInt32(f, "slice-height", &slice);
    AMediaFormat_getInt32(f, AMEDIAFORMAT_KEY_COLOR_FORMAT, &l.color);
    int32_t cl = 0, ct = 0, cr = w - 1, cb = h - 1;      // inclusive, as MediaFormat's crop
    if (!AMediaFormat_getRect(f, "crop", &cl, &ct, &cr, &cb)) {
        AMediaFormat_getInt32(f, "crop-left", &cl);
        AMediaFormat_getInt32(f, "crop-top", &ct);
        AMediaFormat_getInt32(f, "crop-right", &cr);
        AMediaFormat_getInt32(f, "crop-bottom", &cb);
    }
    l.left = cl, l.top = ct, l.width = cr - cl + 1, l.height = cb - ct + 1;
    if (l.width <= 0 || l.height <= 0)
        return l;
    void *data = nullptr;
    size_t size = 0;
    if (AMediaFormat_getBuffer(f, "image-data", &data, &size) && data && size >= sizeof(MediaImage2)) {
        MediaImage2 mi;
        std::memcpy(&mi, data, sizeof mi);
        const auto &y = mi.plane[0], &u = mi.plane[1], &v = mi.plane[2];
        if (mi.type == kMediaImageTypeYuv && mi.numPlanes == 3 && mi.bitDepthAllocated == 8 && y.colInc == 1 && y.rowInc > 0
            && u.rowInc > 0 && u.colInc > 0 && v.rowInc == u.rowInc && v.colInc == u.colInc) {
            l.yOff = y.offset, l.uOff = u.offset, l.vOff = v.offset;
            l.yRow = y.rowInc, l.uvRow = u.rowInc, l.uvCol = u.colInc;
            l.ok = true;
        }
        return l;
    }
    if (stride <= 0)
        stride = w;
    if (slice <= 0)
        slice = h;
    l.yOff = 0, l.yRow = stride;
    if (l.color == kColorYuv420SemiPlanar) {
        l.uOff = size_t(stride) * size_t(slice), l.vOff = l.uOff + 1, l.uvRow = stride, l.uvCol = 2, l.ok = true;
    } else if (l.color == kColorYuv420Planar) {
        l.uOff = size_t(stride) * size_t(slice), l.vOff = l.uOff + size_t(stride / 2) * size_t(slice / 2);
        l.uvRow = stride / 2, l.uvCol = 1, l.ok = true;
    }
    return l;
}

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
        setProblem({});
        return true;
    }

    void reset() override
    {
        stop();
        m_vps.clear(), m_sps.clear(), m_pps.clear();
        m_needKey = true;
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
        m_codec = AMediaCodec_createDecoderByType(m_mime);
        if (!m_codec) {
            qWarning("McDecoder: no decoder for %s", m_mime);
            setProblem(QStringLiteral("This tablet has no %1 decoder").arg(label()));
            ++errors;
            return;
        }
        AMediaFormat *fmt = AMediaFormat_new();
        AMediaFormat_setString(fmt, AMEDIAFORMAT_KEY_MIME, m_mime);
        AMediaFormat_setInt32(fmt, AMEDIAFORMAT_KEY_WIDTH, w);
        AMediaFormat_setInt32(fmt, AMEDIAFORMAT_KEY_HEIGHT, h);
        AMediaFormat_setInt32(fmt, AMEDIAFORMAT_KEY_MAX_INPUT_SIZE, std::max(1 << 20, w * h));   // a keyframe of this size fits
        AMediaFormat_setInt32(fmt, AMEDIAFORMAT_KEY_COLOR_FORMAT, kColorYuv420Flexible);     // a CPU layout, described below
        AMediaFormat_setInt32(fmt, "low-latency", 1);
        if (m_hevc) {
            const QByteArray csd = startCoded(m_vps) + startCoded(m_sps) + startCoded(m_pps);
            AMediaFormat_setBuffer(fmt, "csd-0", csd.constData(), size_t(csd.size()));
        } else {
            const QByteArray sps = startCoded(m_sps), pps = startCoded(m_pps);
            AMediaFormat_setBuffer(fmt, "csd-0", sps.constData(), size_t(sps.size()));
            AMediaFormat_setBuffer(fmt, "csd-1", pps.constData(), size_t(pps.size()));
        }
        media_status_t st = AMediaCodec_configure(m_codec, fmt, nullptr, nullptr, 0);      // no surface: byte buffers
        AMediaFormat_delete(fmt);
        if (st == AMEDIA_OK)
            st = AMediaCodec_start(m_codec);
        if (st != AMEDIA_OK) {
            qWarning("McDecoder: configure/start %s %dx%d failed (%d)", m_mime, w, h, int(st));
            setProblem(QStringLiteral("This tablet cannot decode %1 %2×%3").arg(label()).arg(w).arg(h));
            AMediaCodec_delete(m_codec);
            m_codec = nullptr;
            ++errors;
            return;
        }
        setProblem({});
        m_layout = Layout{};
        m_haveLayout = false;
        m_badBuffer = false;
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

    // Decoder thread: the layout of the output buffers, at the start and whenever the codec changes it.
    void noteOutputFormat()
    {
        AMediaFormat *f = AMediaCodec_getOutputFormat(m_codec);
        if (!f)
            return;
        qWarning("McDecoder: output format %s", AMediaFormat_toString(f));
        m_layout = readLayout(f);
        m_haveLayout = true;
        AMediaFormat_delete(f);
        if (!m_layout.ok) {
            qWarning("McDecoder: no usable layout in the output format (color-format %d)", int(m_layout.color));
            setProblem(QStringLiteral("This tablet's decoder output has a layout the app cannot read (logcat: McDecoder)"));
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
                if (o >= 0) {
                    if (info.size > 0) {
                        if (!m_haveLayout)
                            noteOutputFormat();
                        size_t cap = 0;
                        const uint8_t *buf = AMediaCodec_getOutputBuffer(m_codec, size_t(o), &cap);
                        if (buf && m_layout.ok && size_t(info.offset) + size_t(info.size) <= cap)
                            copyOut(buf + info.offset, size_t(info.size), info.presentationTimeUs);
                        else
                            ++errors;
                    }
                    AMediaCodec_releaseOutputBuffer(m_codec, size_t(o), false);
                } else if (o == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED) {
                    noteOutputFormat();
                } else if (o == AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED) {
                    continue;
                } else {
                    break;
                }
            }
        }
    }

    // Decoder thread: one output buffer -> an NV12 / NV21 frame of the visible picture.
    void copyOut(const uint8_t *buf, size_t size, qint64 ptsUs)
    {
        const Layout &l = m_layout;
        const int w = l.width, h = l.height, cw = (w + 1) / 2, ch = (h + 1) / 2, cx = l.left / 2, cy = l.top / 2;
        const size_t yEnd = l.yOff + size_t(l.top + h - 1) * size_t(l.yRow) + size_t(l.left + w);
        const size_t uvEnd = std::max(l.uOff, l.vOff) + size_t(cy + ch - 1) * size_t(l.uvRow) + size_t(cx + cw - 1) * size_t(l.uvCol) + 1;
        if (yEnd > size || uvEnd > size) {                   // the layout does not fit this buffer: never read past it
            if (!m_badBuffer) {
                m_badBuffer = true;
                qWarning("McDecoder: buffer of %zu bytes too small for the layout (needs %zu / %zu)", size, yEnd, uvEnd);
            }
            ++errors;
            return;
        }
        auto f = std::make_shared<VideoFrame>();
        f->width = w, f->height = h;
        f->y.resize(qsizetype(w) * h);
        f->uv.resize(qsizetype(cw) * 2 * ch);
        f->yStride = w, f->uvStride = cw * 2;
        const uint8_t *py = buf + l.yOff + size_t(l.top) * size_t(l.yRow) + size_t(l.left);
        for (int r = 0; r < h; ++r)
            std::memcpy(f->y.data() + qsizetype(r) * w, py + size_t(r) * size_t(l.yRow), size_t(w));
        const uint8_t *pu = buf + l.uOff + size_t(cy) * size_t(l.uvRow) + size_t(cx) * size_t(l.uvCol);
        const uint8_t *pv = buf + l.vOff + size_t(cy) * size_t(l.uvRow) + size_t(cx) * size_t(l.uvCol);
        if (l.uvCol == 2 && (pv == pu + 1 || pu == pv + 1)) {   // interleaved: NV12 (U first) or NV21 (V first)
            const uint8_t *base = std::min(pu, pv);
            f->vuOrder = base == pv;
            for (int r = 0; r < ch; ++r)
                std::memcpy(f->uv.data() + qsizetype(r) * cw * 2, base + size_t(r) * size_t(l.uvRow), size_t(cw) * 2);
        } else {                                               // planar (or any other step): interleave
            for (int r = 0; r < ch; ++r) {
                const uint8_t *ru = pu + size_t(r) * size_t(l.uvRow), *rv = pv + size_t(r) * size_t(l.uvRow);
                auto *d = reinterpret_cast<uint8_t *>(f->uv.data()) + qsizetype(r) * cw * 2;
                for (int c = 0; c < cw; ++c)
                    d[2 * c] = ru[size_t(c) * size_t(l.uvCol)], d[2 * c + 1] = rv[size_t(c) * size_t(l.uvCol)];
            }
        }
        f->ptsUs = ptsUs;
        {
            std::lock_guard<std::mutex> lk(m_seqLock);
            auto it = m_seqOf.find(f->ptsUs);
            f->seq = it != m_seqOf.end() ? it->second : 0;
        }
        ++decoded;
        if (onFrame)
            onFrame(std::move(f));
    }

    const char *m_mime = "video/avc";
    bool m_hevc = false;
    QSize m_size{1920, 1080};                            // what the codec is set up for (link thread)
    std::atomic<bool> m_needKey{true};
    std::atomic<bool> m_run{false};
    QByteArray m_vps, m_sps, m_pps;
    AMediaCodec *m_codec = nullptr;
    Layout m_layout;                                     // decoder thread only
    bool m_haveLayout = false;
    bool m_badBuffer = false;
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
