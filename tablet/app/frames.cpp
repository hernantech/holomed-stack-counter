#include "frames.h"

#ifdef __APPLE__
#include <CoreVideo/CVPixelBuffer.h>
#endif

VideoFrame::~VideoFrame()
{
#ifdef __APPLE__
    if (pixelBuffer)
        CVPixelBufferRelease(static_cast<CVPixelBufferRef>(pixelBuffer));
#endif
}
