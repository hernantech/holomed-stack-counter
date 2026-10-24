#include "metaltex.h"

#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>

#include <QDebug>
#include <rhi/qrhi.h>

MetalNv12::~MetalNv12()
{
    release();
}

void MetalNv12::release()
{
    for (int i = 0; i < kKeep; ++i) {
        for (void *&t : m_keep[i]) {
            if (t)
                CFRelease(t);
            t = nullptr;
        }
        if (m_keepPb[i])
            CVPixelBufferRelease(static_cast<CVPixelBufferRef>(m_keepPb[i]));
        m_keepPb[i] = nullptr;
    }
    if (m_cache)
        CFRelease(m_cache);
    m_cache = nullptr;
}

bool MetalNv12::wrap(QRhi *rhi, void *pixelBuffer, QRhiTexture *texY, QRhiTexture *texUV)
{
    if (!rhi || rhi->backend() != QRhi::Metal || !pixelBuffer)
        return false;
    auto pb = static_cast<CVPixelBufferRef>(pixelBuffer);
    if (CVPixelBufferGetPlaneCount(pb) != 2)
        return false;
    if (!m_cache) {
        auto *h = static_cast<const QRhiMetalNativeHandles *>(rhi->nativeHandles());
        id<MTLDevice> dev = (__bridge id<MTLDevice>)h->dev;
        CVMetalTextureCacheRef cache = nullptr;
        if (CVMetalTextureCacheCreate(kCFAllocatorDefault, nullptr, dev, nullptr, &cache) != kCVReturnSuccess) {
            qWarning() << "MetalNv12: CVMetalTextureCacheCreate failed";
            return false;
        }
        m_cache = cache;
    }
    auto cache = static_cast<CVMetalTextureCacheRef>(m_cache);
    const size_t w = CVPixelBufferGetWidthOfPlane(pb, 0), h = CVPixelBufferGetHeightOfPlane(pb, 0);
    const size_t cw = CVPixelBufferGetWidthOfPlane(pb, 1), ch = CVPixelBufferGetHeightOfPlane(pb, 1);
    CVMetalTextureRef ty = nullptr, tuv = nullptr;
    CVReturn r1 = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nullptr, MTLPixelFormatR8Unorm, w, h, 0, &ty);
    CVReturn r2 = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nullptr, MTLPixelFormatRG8Unorm, cw, ch, 1, &tuv);
    if (r1 != kCVReturnSuccess || r2 != kCVReturnSuccess || !ty || !tuv) {
        if (ty)
            CFRelease(ty);
        if (tuv)
            CFRelease(tuv);
        return false;
    }
    id<MTLTexture> my = CVMetalTextureGetTexture(ty);
    id<MTLTexture> muv = CVMetalTextureGetTexture(tuv);
    texY->setPixelSize(QSize(int(w), int(h)));
    texUV->setPixelSize(QSize(int(cw), int(ch)));
    const bool ok = texY->createFrom({quint64(reinterpret_cast<quintptr>((__bridge void *)my)), 0})
                    && texUV->createFrom({quint64(reinterpret_cast<quintptr>((__bridge void *)muv)), 0});
    // keep this frame's textures (and its buffer) alive while older frames may still be on the GPU
    int k = m_next;
    for (void *&t : m_keep[k]) {
        if (t)
            CFRelease(t);
    }
    if (m_keepPb[k])
        CVPixelBufferRelease(static_cast<CVPixelBufferRef>(m_keepPb[k]));
    m_keep[k][0] = ty;
    m_keep[k][1] = tuv;
    m_keepPb[k] = CVPixelBufferRetain(pb);
    m_next = (m_next + 1) % kKeep;
    if (++m_frames % 120 == 0)
        CVMetalTextureCacheFlush(cache, 0);
    return ok;
}
