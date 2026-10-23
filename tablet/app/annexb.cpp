#include "annexb.h"

QList<Nal> splitAnnexB(const QByteArray &au)
{
    QList<Nal> out;
    const auto *p = reinterpret_cast<const unsigned char *>(au.constData());
    const int n = int(au.size());
    int i = 0, start = -1;
    while (i + 3 <= n) {
        if (p[i] == 0 && p[i + 1] == 0 && p[i + 2] == 1) {
            if (start >= 0) {
                int end = i;
                while (end > start && p[end - 1] == 0)     // trailing zeros belong to the next 4-byte start code
                    --end;
                if (end > start)
                    out.append(Nal{p + start, end - start});
            }
            i += 3;
            start = i;
        } else {
            ++i;
        }
    }
    if (start >= 0 && start < n)
        out.append(Nal{p + start, n - start});
    return out;
}

QByteArray toLengthPrefixed(const QList<Nal> &nals, bool hevc)
{
    QByteArray out;
    qsizetype total = 0;
    for (const Nal &x : nals)
        total += 4 + x.size;
    out.reserve(total);
    for (const Nal &x : nals) {
        const int t = hevc ? hevcType(x) : h264Type(x);
        const bool skip = hevc ? (t == HEVC_VPS || t == HEVC_SPS || t == HEVC_PPS || t == HEVC_AUD)
                               : (t == H264_SPS || t == H264_PPS || t == H264_AUD);
        if (skip)
            continue;
        const quint32 len = quint32(x.size);
        const char hdr[4] = {char(len >> 24), char(len >> 16), char(len >> 8), char(len)};
        out.append(hdr, 4);
        out.append(reinterpret_cast<const char *>(x.data), x.size);
    }
    return out;
}
