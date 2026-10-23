// Apple only: wrap the two planes of an NV12 CVPixelBuffer as Metal textures (CVMetalTextureCache, no copy) and hand them
// to QRhi. The CVMetalTextureRefs must outlive the GPU's use of the frame: MetalNv12 keeps the last few.
#pragma once

#include <QSize>

class QRhi;
class QRhiTexture;

class MetalNv12 {
public:
    MetalNv12() = default;
    ~MetalNv12();
    MetalNv12(const MetalNv12 &) = delete;
    MetalNv12 &operator=(const MetalNv12 &) = delete;

    // Points texY (R8, w x h) and texUV (RG8, w/2 x h/2) at the planes of pixelBuffer. The textures must already exist
    // (newTexture) with the right size and format; they are re-created from the native objects. false on failure.
    bool wrap(QRhi *rhi, void *pixelBuffer, QRhiTexture *texY, QRhiTexture *texUV);
    void release();

private:
    void *m_cache = nullptr;           // CVMetalTextureCacheRef
    static constexpr int kKeep = 4;    // frames whose textures stay alive (Qt Quick keeps up to 2-3 in flight)
    void *m_keep[kKeep][2] = {};       // CVMetalTextureRef
    void *m_keepPb[kKeep] = {};        // CVPixelBufferRef
    int m_next = 0;
    int m_frames = 0;
};
