#!/usr/bin/env python
"""live_feed.py - live stack counter: frame source -> RF-DETR seg masks -> stack grouping -> live_count (pool v1) per stack
-> causal temporal filter -> overlay jpg + JSON lines (+ mp4).

  source   rtsp://...           newest frame of a site PTZ camera (rtsp_cam.RtspCam: rtspsrc over TCP -> NVDEC ->
                                full-res BGR; --codec h265|h264, from the camera's SDP; optional 0600 --auth-file).
                                Default: the .102 N803-HS5X wide tray view, main stream 3840x2160 H.265 20 fps.
                                One RTSP session; on failure it is released and reopened with backoff 10 -> 120 s.
           dir:<frames dir>     sorted *.png / *.jpg, every frame in order (recorded-clip fallback / offline replay)
           <video file>         every --stride-th frame in order
  masks    live_masks.stack_components: union of RF-DETR instance masks of every class (conf 0.5; seg-medium labels the
           AccurateCount hemostat stack 'tweezer', so a forcep-only rule finds nothing there), 5 px join, components
           >= --min-area px at 1080p; a component is a stack only if it holds >= --min-rings CoLSR ring detections
           (score > 0.40, the released CoLSR-only threshold) - single tweezers / scalpels have none and skip the heads
  tracks   a component is matched to a track when it covers >= 50 % of the track's last clean mask (greedy); unmatched ->
           new track (v2, 11:58; v1 matched by IoU >= 0.3 and lost the track whenever a hand merged into the component)
  gate     causal occlusion flag per track (real_v2_labels.py signals made causal): in the track mask dilated 10 px, vs the
           per-pixel median of the track's last <= 9 crops, occluded or not (v2; v1 used accepted crops only and latched
           after an in-place stack change or an occluded first update): chroma = fraction of pixels whose Lab (a, b) moved
           > 20 (skin, sleeves, gloves are chromatic over steel; lighting / shadows are not) > 0.012, or skin = YCrCb
           skin-box pixels minus the reference's > 150, or the mask area off the accepted median by > 25 % (a hand over the
           stack cuts the instrument masks, or merges a hand into it). The first update of a track has no reference and is
           accepted (warm-up, flagged while < 3 reference crops).
  filter   shown count = round(median of the last --n unoccluded pooled expectations of the track) (pre-registered
           N = 9); an occluded update keeps the previous shown count. Display only (12:27, after the first PTZ run showed
           1-2-update tracks on hand-merged blobs flashing counts of 9-16): the overlay prints '?' until a track has >= 3
           accepted updates (`confirmed` in the JSONL; `shown` itself is unchanged, so the replay scoring is unaffected)
  outputs  <out>/latest.jpg (atomic), <out>/live.jsonl (one line per update, incl. ring_px = median CoLSR ring-box long
           side in 1080p px inside the stack), <out>/live.mp4 (--mp4, 960x540 per update), <out>/frames/ (--save-every K:
           every K-th overlay, capped at --save-max files)

  PYTHONPATH=~/colsr_count/pydeps ~/colsr/venv/bin/python live_feed.py --out ~/colsr_count/out/live   (.102 RTSP)
"""
import argparse, glob, json, os, signal, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('HOLOMED_NO_VPI', '1')
SIZE = (1920, 1080)
D_OCC, AB_T, CHROMA_T, SKIN_T, AREA_T, REF_N, COV_T = 10, 20.0, 0.012, 150, 0.25, 9, 0.5
STOP = threading.Event()


# ---------------------------------------------------------------------- sources
DEF_RTSP = 'rtsp://192.168.1.102:554/media/live/1/1'   # ONVIF GetStreamUri, profile 0001 (main, 3840x2160)


class RtspSource:
    def __init__(self, url, codec='h265', auth_file=None):
        from rtsp_cam import RtspCam
        self.cam, self.name, self.seq = RtspCam(url, codec, auth_file=auth_file), f'{url} ({codec})', 0

    def get(self):
        ok, f = self.cam.read()
        if not ok:
            raise RuntimeError('no RTSP frame for 3 s')
        self.seq += 1
        return f, self.seq, f'rtsp#{self.seq}'

    def close(self):
        self.cam.release()


class DirSource:
    def __init__(self, d, fps=0.0, loop=False):
        self.files = sorted(glob.glob(f'{d}/*.png') + glob.glob(f'{d}/*.jpg'))
        self.i, self.fps, self.loop, self.name = 0, fps, loop, f'dir:{d} ({len(self.files)} frames)'

    def get(self):
        import cv2
        if self.i >= len(self.files) and self.loop:
            self.i = 0
        if self.i >= len(self.files):
            return None, 0, ''
        p = self.files[self.i]; self.i += 1
        return cv2.imread(p, cv2.IMREAD_COLOR), self.i, os.path.basename(p)

    def close(self):
        pass


class VideoSource:
    def __init__(self, p, stride=1):
        import cv2
        self.cap, self.stride, self.i, self.name = cv2.VideoCapture(p), stride, 0, p

    def get(self):
        for _ in range(self.stride - 1):
            self.cap.grab(); self.i += 1
        ok, f = self.cap.read(); self.i += 1
        return (f if ok else None), self.i, f'{os.path.basename(self.name)}#{self.i}'

    def close(self):
        self.cap.release()


# ---------------------------------------------------------------------- occlusion gate + tracks
def skin(im):
    import cv2
    y = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)
    return (y[..., 1] >= 140) & (y[..., 1] <= 180) & (y[..., 2] >= 80) & (y[..., 2] <= 130) & (y[..., 0] > 60)


def ab(im):
    import cv2, numpy as np
    return cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)[..., 1:] - 128


def bbox(m):
    import numpy as np
    ys, xs = np.nonzero(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else (0, 0, 0, 0)


class Track:
    """One physical stack. anchor = its mask at the last accepted update (matching); refs / areas = the crops / mask areas
    of its last REF_N updates, occluded or not (the gate's reference is their per-pixel median: occluders pass in a few
    updates, so the median is the bare stack, and an in-place change of the stack is absorbed within ~REF_N / 2 updates,
    as real_v2's rolling-median reference); hist = the pooled expectations of its last N accepted updates."""
    nid = 0

    def __init__(self, mask):
        import numpy as np, cv2
        Track.nid += 1
        self.id, self.mask, self.anchor, self.miss = Track.nid, mask, mask, 0
        self.abox = bbox(mask)
        ys, xs = np.nonzero(cv2.dilate(mask, np.ones((81, 81), np.uint8)))
        self.win = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)  # fixed crop window of the track
        self.refs, self.areas, self.hist, self.shown, self.n_upd = [], [], [], None, 0

    def gate(self, bgr, mask):
        import numpy as np, cv2
        x0, y0, x1, y1 = self.win
        crop = bgr[y0:y1, x0:x1].copy()
        reg = cv2.dilate(mask[y0:y1, x0:x1], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * D_OCC + 1, 2 * D_OCC + 1))) > 0
        area = int(mask.sum())
        if not self.refs:
            return dict(occluded=False, warmup=True, chroma=None, skin=None, area_ratio=None), crop
        ref = np.median(np.stack(self.refs), 0).astype(np.uint8)
        chroma = float((np.sqrt(((ab(crop) - ab(ref)) ** 2).sum(-1))[reg] > AB_T).mean()) if reg.any() else 0.0
        sk = int(skin(crop)[reg].sum()) - int(skin(ref)[reg].sum())
        ar = area / max(1.0, float(np.median(self.areas)))
        occ = bool(chroma > CHROMA_T or sk > SKIN_T or abs(ar - 1) > AREA_T)
        return dict(occluded=occ, warmup=len(self.refs) < 3, chroma=round(chroma, 4), skin=sk, area_ratio=round(ar, 3)), crop

    def update(self, pool, g, crop, mask, n):
        import numpy as np
        self.mask, self.miss, self.n_upd = mask, 0, self.n_upd + 1
        self.refs = (self.refs + [crop])[-REF_N:]
        self.areas = (self.areas + [int(mask.sum())])[-REF_N:]
        if not g['occluded']:
            self.anchor, self.abox = mask, bbox(mask)
            self.hist = (self.hist + [pool])[-n:]
            self.shown = int(np.round(np.median(self.hist)))
        return self.shown


def match(tracks, comps):
    """Greedy assignment by anchor coverage |comp & anchor| / |anchor| >= 0.5 (a hand merged into the stack's component
    still covers the stack's last clean mask, so the track and its history survive the occlusion) -> tracks aligned with
    comps (new tracks for the unmatched; tracks unseen for 30 updates are dropped)."""
    pairs = []
    cb = [bbox(c) for c in comps]
    for i, c in enumerate(comps):
        for j, t in enumerate(tracks):
            a, b = cb[i], t.abox
            x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
            if x1 <= x0 or y1 <= y0:
                continue
            inter = int((c[y0:y1, x0:x1] & t.anchor[y0:y1, x0:x1]).sum())
            if inter:
                pairs.append((inter / max(1, int(t.anchor[b[1]:b[3], b[0]:b[2]].sum())), i, j))
    out, used_c, used_t = [None] * len(comps), set(), set()
    for cov, i, j in sorted(pairs, reverse=True):
        if cov >= COV_T and i not in used_c and j not in used_t:
            out[i] = tracks[j]; used_c.add(i); used_t.add(j)
    for j, t in enumerate(tracks):
        if j not in used_t:
            t.miss += 1
    for i, c in enumerate(comps):
        if out[i] is None:
            out[i] = Track(c); tracks.append(out[i])
    tracks[:] = [t for t in tracks if t.miss <= 30]
    return out


# ---------------------------------------------------------------------- overlay
def overlay(bgr, recs, head):
    import numpy as np, cv2
    im = bgr.copy()
    for r, m in recs:
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if r.get('skipped'):
            cv2.drawContours(im, cs, -1, (128, 128, 128), 1)
            continue
        col = (0, 0, 255) if r['occluded'] else (0, 255, 0)
        cv2.drawContours(im, cs, -1, col, 3)
        x0, y0 = int(r['roi'][0]), int(r['roi'][1])
        txt = f"#{r['track']}: {r['shown'] if (r['shown'] is not None and r.get('confirmed')) else '?'}"
        sub = f"raw {r['pool']:.2f}" + (f" ring {r['ring_px']:.0f}px" if r.get('ring_px') else '') \
            + (' OCC' if r['occluded'] else '') + (' warmup' if r.get('warmup') else '')
        org = (max(5, x0), max(60, y0 - 10))
        for t, o, s in ((txt, org, 1.6), (sub, (org[0], org[1] + 40), 0.9)):
            cv2.putText(im, t, o, cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(im, t, o, cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), 2, cv2.LINE_AA)
    for j, line in enumerate(head):
        cv2.putText(im, line, (10, 30 + 30 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(im, line, (10, 30 + 30 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default=DEF_RTSP)
    ap.add_argument('--codec', default='h265', choices=['h265', 'h264'])
    ap.add_argument('--auth-file', default=os.path.expanduser('~/colsr_count/.cam_auth'), help='0600 user:password, only if RTSP needs auth')
    ap.add_argument('--save-every', type=int, default=0)
    ap.add_argument('--save-max', type=int, default=200)
    ap.add_argument('--out', default=os.path.expanduser('~/colsr_count/out/live'))
    ap.add_argument('--precision', default='fp32', choices=['fp32', 'fp16'])
    ap.add_argument('--n', type=int, default=9, help='causal median over the last N unoccluded updates (pre-registered 9)')
    ap.add_argument('--classes', default='forcep,forcep_stack,fork,retractor,scalpel,suction,tweezer')
    ap.add_argument('--min-rings', type=int, default=2)
    ap.add_argument('--min-area', type=int, default=4000)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--fps', type=float, default=0.0)
    ap.add_argument('--mp4', action='store_true')
    ap.add_argument('--loop', action='store_true', help='dir: source restarts at the end (profiling load)')
    ap.add_argument('--max-updates', type=int, default=0)
    ap.add_argument('--no-counter', action='store_true', help='RF-DETR + grouping only (profiling)')
    a = ap.parse_args()
    a.out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(a.out, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    signal.signal(signal.SIGINT, lambda *_: STOP.set())
    signal.signal(signal.SIGHUP, lambda *_: STOP.set())  # tmux kill-session
    import numpy as np, cv2, torch
    import live_masks as LM
    from live_count import LiveCounter
    classes = tuple(c for c in a.classes.split(',') if c)
    t0 = time.time()
    masker = LM.RfdetrMasker()
    lc = None if a.no_counter else LiveCounter(precision=a.precision)
    print(f'[live] RF-DETR providers {masker.providers}; counter {lc.load_report if lc else None}; load {time.time() - t0:.1f} s', flush=True)
    def open_source():
        if a.source.startswith('rtsp://'):
            return RtspSource(a.source, a.codec, a.auth_file)
        if a.source.startswith('dir:'):
            return DirSource(a.source[4:], a.fps, a.loop)
        return VideoSource(a.source, a.stride)

    def connect():
        back = 10
        while not STOP.is_set():
            try:
                return open_source()
            except Exception as e:  # cheap cameras cap concurrent clients: back off, never hammer
                print(f'[live] source not available ({e!r}); retry in {back} s', flush=True)
                STOP.wait(back); back = min(120, back * 2)
        return None
    src = connect()
    if src is None:
        return
    if a.save_every:
        os.makedirs(f'{a.out}/frames', exist_ok=True)
    print(f'[live] source {src.name}', flush=True)
    jl = open(f'{a.out}/live.jsonl', 'a')
    vw = None
    tracks, k, rate = [], 0, []
    while not STOP.is_set():
        T0 = time.perf_counter()
        try:
            frame, seq, tag = src.get()
        except Exception as e:
            print(f'[live] source error {e!r}; releasing and reconnecting', flush=True)
            src.close(); src = connect()
            if src is None:
                break
            continue
        if frame is None:
            break
        tm = dict(grab=time.perf_counter() - T0)
        t = time.perf_counter()
        bgr = frame if frame.shape[:2] == (SIZE[1], SIZE[0]) else cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
        tm['resize'] = time.perf_counter() - t
        inst, trf = masker(bgr); tm.update(trf)
        t = time.perf_counter()
        comps = LM.stack_components(inst, classes, a.min_area)
        trs = match(tracks, comps)
        tm['group'] = time.perf_counter() - t
        res = lc.count(bgr, comps, a.min_rings) if (lc and comps) else dict(stacks=[None] * len(comps), t={})
        tm.update({f'cnt_{kk}': v for kk, v in res['t'].items()})
        t = time.perf_counter()
        recs = []
        for tr, c, s in zip(trs, comps, res['stacks']):
            if s and s.get('skipped'):  # not a stack (no ring handles): no count, no history
                recs.append((dict(track=tr.id, skipped=True, rings=s['rings'], ring_px=s.get('ring_px'), roi=s['roi'], area=s['area'], pool=float('nan'),
                                  shown=None, occluded=False), c))
                continue
            g, crop = tr.gate(bgr, c)
            pool = s['pool'] if s else float('nan')
            shown = tr.update(pool, g, crop, c, a.n) if s else tr.shown
            recs.append((dict(track=tr.id, pool=round(pool, 3), count_raw=s['count'] if s else None, shown=shown, rings=s.get('rings') if s else None, ring_px=s.get('ring_px') if s else None, confirmed=len(tr.hist) >= 3,
                              n_hist=len(tr.hist), roi=s['roi'] if s else [0, 0, 0, 0], area=int(c.sum()), **g,
                              heads=[round(h['e'], 3) for h in s['heads']] if s else None), c))
        tm['gate'] = time.perf_counter() - t
        tm['total'] = time.perf_counter() - T0
        rate.append(time.time())
        hz = (len(rate) - 1) / (rate[-1] - rate[0]) if len(rate) > 1 else 0.0
        rate = rate[-20:]
        line = dict(ts=round(time.time(), 3), seq=seq, frame=tag, n_inst=len(inst),
                    classes={c: sum(d['name'] == c for d in inst) for c in classes if any(d['name'] == c for d in inst)},
                    stacks=[r for r, _ in recs],
                    t_ms={kk: round(v * 1000, 1) for kk, v in tm.items()}, rate_hz=round(hz, 3))
        jl.write(json.dumps(line) + '\n'); jl.flush()
        if jl.tell() > 200 * 2 ** 20:  # bounded disk on the 57 GB eMMC: keep the current + one previous 200 MB file
            jl.close(); os.replace(f'{a.out}/live.jsonl', f'{a.out}/live.jsonl.1'); jl = open(f'{a.out}/live.jsonl', 'a')
        head = [f'pool v1 (Quinn x3 + Quentin-last x3) {a.precision} | {src.name[:60]}',
                f'{tag} | {sum(not r.get("skipped") for r, _ in recs)} stacks | {tm["total"] * 1000:.0f} ms/update | {hz:.2f} Hz | median of last {a.n} unoccluded']
        if a.source.startswith('rtsp://'):
            head.append('UNVERIFIED: PTZ camera domain, no ground truth (validated only on the AccurateCount DSLR clip)')
        ov = overlay(bgr, recs, head)
        tmp = f'{a.out}/.latest.tmp.jpg'
        cv2.imwrite(tmp, ov, [cv2.IMWRITE_JPEG_QUALITY, 85]); os.replace(tmp, f'{a.out}/latest.jpg')
        if a.save_every and k % a.save_every == 0 and len(os.listdir(f'{a.out}/frames')) < a.save_max:
            cv2.imwrite(f'{a.out}/frames/{time.strftime("%H%M%S")}_{k:05d}.jpg', ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if a.mp4:
            if vw is None:
                vw = cv2.VideoWriter(f'{a.out}/live.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 2.0, (960, 540))
            vw.write(cv2.resize(ov, (960, 540), interpolation=cv2.INTER_AREA))
        k += 1
        if k <= 3 or k % 10 == 0:
            print(f'[live] {k} {tag} ' + ' | '.join(f"#{r['track']} {r['pool']:.2f}->{r['shown']}{' OCC' if r['occluded'] else ''}"
                                                    for r, _ in recs if not r.get('skipped'))
                  + f" | {sum(bool(r.get('skipped')) for r, _ in recs)} non-stack comps"
                  + f" | {tm['total'] * 1000:.0f} ms {hz:.2f} Hz", flush=True)
        if a.max_updates and k >= a.max_updates:
            break
    if vw is not None:
        vw.release()
    src.close()
    print(f'[live] stopped after {k} updates', flush=True)


if __name__ == '__main__':
    main()
