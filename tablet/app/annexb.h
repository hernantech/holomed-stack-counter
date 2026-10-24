// H.264 / H.265 Annex-B helpers: split an access unit into NAL units, classify them.
#pragma once

#include <QByteArray>
#include <QList>

struct Nal {
    const unsigned char *data = nullptr;   // the NAL unit without its start code
    int size = 0;
};

QList<Nal> splitAnnexB(const QByteArray &au);

inline int h264Type(const Nal &n) { return n.size ? (n.data[0] & 0x1F) : -1; }
inline int hevcType(const Nal &n) { return n.size ? ((n.data[0] >> 1) & 0x3F) : -1; }

// H.264: 7 SPS, 8 PPS, 9 AUD, 5 IDR. H.265: 32 VPS, 33 SPS, 34 PPS, 35 AUD, 16..21 IRAP.
enum { H264_IDR = 5, H264_SPS = 7, H264_PPS = 8, H264_AUD = 9 };
enum { HEVC_VPS = 32, HEVC_SPS = 33, HEVC_PPS = 34, HEVC_AUD = 35 };

// The NAL units as AVCC / HVCC sample data (4-byte big-endian lengths), leaving out parameter sets and delimiters.
QByteArray toLengthPrefixed(const QList<Nal> &nals, bool hevc);
