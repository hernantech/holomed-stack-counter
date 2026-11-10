"""servo_ocr.py — macOS Vision OCR (pyobjc) for the PTZ's burnt-in OSD (P/T/Z pose). ocr(path or BGR array) -> [(text, conf, (x,y,w,h) normalised)]."""
import Vision, Quartz, cv2, numpy as np, re, tempfile, os
from Foundation import NSURL
def ocr(img):
    if isinstance(img, np.ndarray):
        p = tempfile.mktemp(suffix=".png"); cv2.imwrite(p, img)
    else: p = img
    url = NSURL.fileURLWithPath_(os.path.abspath(p))
    src = Quartz.CGImageSourceCreateWithURL(url, None); cg = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
    req = Vision.VNRecognizeTextRequest.alloc().init(); req.setRecognitionLevel_(0); req.setUsesLanguageCorrection_(False)
    h = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg, None); h.performRequests_error_([req], None)
    out = []
    for r in (req.results() or []):
        c = r.topCandidates_(1)[0]; bb = r.boundingBox()
        out.append((str(c.string()), float(c.confidence()), (bb.origin.x, 1 - bb.origin.y - bb.size.height, bb.size.width, bb.size.height)))
    if isinstance(img, np.ndarray): os.remove(p)
    return out
POSE = re.compile(r"P\s*(\d{2,3})\s*[-–]?\s*T\s*(\d{1,3})\s*[-–]?\s*Z\s*(\d{2,3})", re.I)
def pose(img):
    for t, c, bb in ocr(img):
        m = POSE.search(t.replace("O", "0").replace("o", "0"))
        if m: return dict(P=int(m.group(1)), T=int(m.group(2)), Z=int(m.group(3)), text=t, conf=c, bb=bb)
    return None
if __name__ == "__main__":
    import sys
    for f in sys.argv[1:]: print(f, [t for t, c, b in ocr(f)], pose(f))
