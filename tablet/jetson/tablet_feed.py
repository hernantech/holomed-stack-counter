#!/usr/bin/env python
"""tablet_feed.py - the Jetson's pool v1 live_feed.py, unchanged, with the tablet link on top (tablet/DESIGN.md).

live_feed.py and rtsp_cam.py are frozen (quinn_quentin_pool_v1/code, deployed to ~/colsr_count/code). This wraps them from the
outside instead of editing them:
  labels   live_feed.overlay(bgr, recs, head) runs once per update with every stack's record and mask. Wrapped, it also sends
           the tablets a labels record: track, shown (once confirmed, as live_feed's own overlay), pool, occluded, warm-up,
           rings, roi, outline polygons.
  video    the camera's GStreamer pipeline (rtsp_cam.RtspCam) gets a tee after the parser. The decode branch is the same as
           before (NVDEC -> BGRx -> live_feed's INTER_AREA 4K -> 1080p, so the counts do not change). The second branch hands
           the camera's own H.265 access units (config-interval=-1: VPS/SPS/PPS before every keyframe) to the link through a
           leaky queue that can never stall the counter. One RTSP session, as before; no decode or encode for the tablet.
  control  live_feed has no pause or layer switches: those commands answer 'not on the Jetson'. The state the tablet shows
           (counts, age, time per update) is built from the updates.

  cd ~/colsr_count/code && PYTHONPATH=~/colsr_count/pydeps ~/colsr/venv/bin/python ~/colsr_count/tablet/tablet_feed.py \\
      --tablet 8770 --tablet-host <orin tailscale ip> [live_feed.py arguments: --source rtsp://... --codec h265 --out ...]
"""
import argparse
import math
import os
import re
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.expanduser(os.environ.get('COLSR_CODE', '~/colsr_count/code'))
for _p in (CODE, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tablet_link as TL  # noqa: E402

CAMS = {'192.168.1.102': 'cam102', '192.168.1.129': 'cam129'}
MS_RE = re.compile(r'(\d+) ms/update')


def _clean(v):
    """Strict JSON: NaN / inf -> None, recursively."""
    if isinstance(v, float):
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if hasattr(v, 'item'):                             # numpy scalars
        return _clean(v.item())
    return v


class Feed:
    """What the tablet link asks of a pipeline: state() and the command methods, from live_feed's updates."""

    def __init__(self, source):
        self.src = object()                             # the camera stream's identity for the link's relay
        self.source = source
        self.kind = next((k for ip, k in CAMS.items() if ip in source), 'file')
        self.last = None
        self.updates = 0
        self.live = False
        self.lock = threading.Lock()

    def state(self):
        with self.lock:
            last, n = self.last, self.updates
        st = dict(source=dict(kind=self.kind, label=self.source.split('@')[-1], status='live' if self.live else 'connecting',
                              fps=20.0 if self.live else 0.0),
                  toggles=dict(counter=True, masks=True, overlay=True, instances=False, boxes=False, points=False, heat=False,
                               minp=0.2),
                  power=dict(state='running'), recording=dict(on=False), updates=n,
                  runtime=dict(device='cuda (Jetson AGX Orin)', threads='live_feed', error=None),
                  models=dict(counter=dict(label='pool v1 (Quinn x3 + Quentin-last x3), fp32')))
        if last is not None:
            t, stacks, ms = last
            st['result'] = dict(age_s=round(time.time() - t, 1), counter=True, t_ms=dict(total=ms), stacks=stacks,
                                mask_model='seg7_432 (RF-DETR seg-medium)')
        return st

    def update(self, stacks, ms):
        with self.lock:
            self.last = (time.time(), stacks, ms)
            self.updates += 1

    def _not_here(self, *a, **k):
        raise ValueError('not on the Jetson server: live_feed has no pause, layer or model switches')

    set_power = toggle = set_counter = set_mask_model = set_device = record_config = record = snapshot = set_source = _not_here


def labels_of(recs, head, n):
    """live_feed's per-update (record, mask) pairs -> (labels record for the tablets, stacks for the state, ms per update)."""
    import cv2
    import numpy as np
    stacks, rows = [], []
    for r, m in recs:
        cs, _ = cv2.findContours(np.asarray(m, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = [(cv2.approxPolyDP(c, 1.5, True) if len(c) >= 4 else c).reshape(-1, 2).tolist() for c in cs]
        confirmed = bool(r.get('confirmed'))
        d = dict(track=r.get('track'), skipped=bool(r.get('skipped')), occluded=bool(r.get('occluded')),
                 warmup=bool(r.get('warmup')), shown=r.get('shown') if (r.get('shown') is not None and confirmed) else None,
                 pool=r.get('pool'), rings=r.get('rings'), ring_px=r.get('ring_px'), roi=list(r.get('roi') or []),
                 area=r.get('area'), confirmed=confirmed)
        rows.append(_clean(d))
        stacks.append(_clean(dict(d, polys=polys)))
    m = MS_RE.search(head[1]) if len(head) > 1 else None
    ms = float(m.group(1)) if m else None
    return dict(type='update', seq=n, counter=True, stacks=stacks, instances=[], source='jetson'), rows, ms


TEE_RE = re.compile(r'rtph26([45])depay ! (h26[45]parse) ! nvv4l2decoder')


def teed_desc(desc):
    """rtsp_cam's launch string -> (the same with a tee after the parser and a raw branch, codec), or (None, None)."""
    m = TEE_RE.search(desc)
    if not m or 'appsink name=sink' not in desc:
        return None, None
    codec = 'hevc' if m.group(1) == '5' else 'h264'
    caps = 'video/x-h265' if codec == 'hevc' else 'video/x-h264'
    parse = m.group(2)
    teed = desc.replace(f'{parse} ! nvv4l2decoder',
                        f'{parse} config-interval=-1 ! {caps},stream-format=byte-stream,alignment=au ! tee name=tl ! '
                        f'queue ! nvv4l2decoder', 1)
    teed += (' tl. ! queue leaky=downstream max-size-buffers=120 max-size-bytes=0 max-size-time=0 ! '
             'appsink name=raw drop=true max-buffers=120 sync=false')
    return teed, codec


def install_tee(link, feed, log=print):
    """Rewrite rtsp_cam's GStreamer pipeline at parse time: a tee after the parser, the decode branch unchanged, a leaky branch
    with the camera's own access units for the tablets."""
    if '/usr/lib/python3/dist-packages' not in sys.path:
        sys.path.append('/usr/lib/python3/dist-packages')   # the system gi, appended like rtsp_cam does (the venv's numpy / cv2 win)
    try:
        import gi
        gi.require_version('Gst', '1.0')
        from gi.repository import Gst
    except Exception as e:
        log(f'[tablet] no GStreamer ({e!r}): counts only, no video for the tablets')
        return None
    Gst.init(None)
    orig = Gst.parse_launch
    gen = [0]

    def parse_launch(desc):
        teed, codec = teed_desc(desc) if 'rtspsrc' in desc else (None, None)
        if teed is None:
            return orig(desc)
        log(f'[tablet] video tee in the camera pipeline ({codec})')
        pipe = orig(teed)
        gen[0] += 1
        start_puller(pipe, codec, gen[0])
        return pipe

    def start_puller(pipe, codec, my_gen):
        relay = link.relay
        if relay is None or relay.codec != codec:
            relay = TL.Relay(codec, link._on_au)
            link.relay, link.relay_src = relay, feed.src
        relay.restart(0)
        sink = pipe.get_by_name('raw')

        def run():
            got, played, t0 = 0, False, time.monotonic()
            while gen[0] == my_gen and not link.stop_ev.is_set():
                s = sink.emit('try-pull-sample', int(0.5e9))
                if s is None:
                    state = pipe.get_state(0)[1]
                    played = played or state == Gst.State.PLAYING
                    # NULL before the first PLAYING is the pipeline being built (rtsp_cam starts it after parse_launch);
                    # NULL after it is rtsp_cam releasing it (a reconnect): this branch ends with it
                    if state == Gst.State.NULL and (played or time.monotonic() - t0 > 120):
                        break
                    continue
                played = True
                buf = s.get_buffer()
                ok, mi = buf.map(Gst.MapFlags.READ)
                if not ok:
                    continue
                try:
                    au = bytes(mi.data)
                finally:
                    buf.unmap(mi)
                relay._au(au)                                   # alignment=au: one buffer is one access unit
                got += 1
                if got == 1:
                    feed.live = True
                    log(f'[tablet] camera stream to the tablets: {codec} passthrough from the same RTSP session')
            if gen[0] == my_gen:
                feed.live = False

        threading.Thread(target=run, daemon=True).start()

    Gst.parse_launch = parse_launch
    return orig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], add_help=False)
    ap.add_argument('--tablet', type=int, default=8770, metavar='PORT')
    ap.add_argument('--tablet-host', default='0.0.0.0', help='address to listen on (the tailnet address is enough)')
    ap.add_argument('--tablet-folder', default=os.path.expanduser('~/colsr_count/tablet/link'),
                    help='TLS certificate and paired devices (0700)')
    a, rest = ap.parse_known_args()
    import live_feed as LF
    say = lambda s: print(s, flush=True)
    source = LF.DEF_RTSP
    for i, x in enumerate(rest):
        if x == '--source' and i + 1 < len(rest):
            source = rest[i + 1]
        elif x.startswith('--source='):
            source = x.split('=', 1)[1]
    feed = Feed(source)
    link = TL.TabletLink(feed, port=a.tablet, host=a.tablet_host, folder=a.tablet_folder, ffmpeg=None, video='passthrough',
                         log=lambda s: print(f'[tablet] {s}', flush=True), server_name='Jetson AGX Orin').start()
    install_tee(link, feed, log=say)
    orig_overlay = LF.overlay
    n = [0]

    def overlay(bgr, recs, head):
        try:
            n[0] += 1
            rec, rows, ms = labels_of(recs, head, n[0])
            feed.update(rows, ms)
            link.on_result(rec)
        except Exception as e:                                  # the tablet side never stops the counter
            print(f'[tablet] labels failed: {e!r}', flush=True)
        return orig_overlay(bgr, recs, head)

    LF.overlay = overlay
    sys.argv = [LF.__file__] + rest
    try:
        LF.main()
    finally:
        link.stop()


if __name__ == '__main__':
    main()
