"""A smaller H.264 copy of one relayed feed, for viewers that cannot decode its native video.

The cloud worker relays the edge's compressed stream (the cameras' 3840x2160 HEVC). A viewer that states lower decode limits
(tablet_link "decode"; the Android tablet decodes up to 2560x1440) gets this instead: its own decode of the relayed access
units on a worker thread (PyAV, frame threads) and a libx264 re-encode at the 'viewer' profile (1080p, 20 fps, 4 Mbit/s,
1 s GOP). It runs only while such a viewer watches. The relay, the edge link and inference never wait on it: offer() never
blocks, and a backlog drops to the next keyframe.
"""
import collections
import threading

from .media import AccessUnitDecoder
from .policy import profile_settings
from .uplink import UplinkRendition


# Tests replace these: a fake encoder for UplinkRendition, a fake AccessUnitDecoder factory (codec -> decoder).
ENCODER_FACTORY = None
DECODER_FACTORY = None


def _threaded_codec(codec):
    import av
    context = av.CodecContext.create('h264' if codec == 'h264' else 'hevc', 'r')
    context.thread_type = 'AUTO'                     # a 4K HEVC decode over several cores
    return context


def viewer_video(width, height, fps):
    """The welcome's video for this copy of a width x height feed at fps, or None if the size is unusable."""
    try:
        s = profile_settings('viewer', width, height)
    except ValueError:
        return None
    return dict(codec='h264', w=s['width'], h=s['height'], fps=min(s['fps'], max(1, int(fps or s['fps']))),
                matrix='bt601', range='limited', passthrough=False)   # PyAV BGR <-> I420 on both sides: BT.601, limited


class RelayRendition:
    def __init__(self, codec, width, height, fps, on_au, max_queue=64):
        self.video = viewer_video(width, height, fps)
        if self.video is None:
            raise ValueError('feed size unusable for a viewer rendition')
        self.on_au, self.max_queue = on_au, max_queue
        self.decoder = (DECODER_FACTORY or (lambda c: AccessUnitDecoder(c, codec_factory=_threaded_codec)))(codec)
        self.rendition = UplinkRendition('viewer', width, height, self.video['fps'], self._encoded, mode='software',
                                         encoder_factory=ENCODER_FACTORY)
        self.cv, self.q = threading.Condition(), collections.deque()
        self.stop_ev, self.need_key = threading.Event(), True
        self.error, self.dropped, self.decode_errors = None, 0, 0
        self.thread = threading.Thread(target=self._run, daemon=True, name='viewer-rendition')
        self.thread.start()

    def offer(self, meta, au):
        """One relayed access unit, from any thread. Never blocks."""
        with self.cv:
            if self.stop_ev.is_set() or (self.need_key and not meta['keyframe']):
                return
            if len(self.q) >= self.max_queue:            # decoding fell behind: start again at a keyframe
                self.q.clear()
                self.dropped += 1
                if not meta['keyframe']:
                    self.need_key = True
                    return
            self.need_key = False
            self.q.append((meta, au))
            self.cv.notify()

    def _run(self):
        while not self.stop_ev.is_set():
            with self.cv:
                self.cv.wait_for(lambda: self.q or self.stop_ev.is_set(), timeout=.2)
                if self.stop_ev.is_set():
                    break
                if not self.q:
                    continue
                meta, au = self.q.popleft()
            try:
                frames = self.decoder.decode(meta, au)    # resets itself on a gap or an error: waits for a keyframe
            except Exception:
                self.decode_errors += 1
                continue
            for decoded, bgr in frames:
                self.rendition.push(bgr, decoded['seq'], decoded['capture_monotonic_us'])
            status = self.rendition.status()
            if status['error']:
                self.error = str(status['error'])[:300]
                self.stop_ev.set()

    def _encoded(self, seq, capture, key, au, ordinal):
        if not self.stop_ev.is_set():
            self.on_au(seq, capture, key, au)

    def alive(self):
        return not self.stop_ev.is_set() and self.thread.is_alive()

    def status(self):
        return dict(self.video, error=self.error, dropped=self.dropped, decode_errors=self.decode_errors,
                    encoder=self.rendition.status()['encoder'])

    def close(self):
        self.stop_ev.set()
        with self.cv:
            self.q.clear()
            self.cv.notify_all()
        if self.thread is not threading.current_thread():
            self.thread.join(timeout=2)
        self.rendition.close()
