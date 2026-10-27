"""Lazy software PyAV decoder; packet PTS carries edge frame provenance."""
from fractions import Fraction
from . import protocol as P


class AccessUnitDecoder:
    def __init__(self, codec, codec_factory=None):
        self.codec_name = codec
        self.factory = codec_factory
        self.reset_count = 0
        self.reset()

    def reset(self):
        self.codec = None
        self.mapping = {}
        self.last_seq = None
        self.wait_keyframe = True
        self.reset_count += 1

    def _open(self):
        if self.factory: return self.factory(self.codec_name)
        import av
        return av.CodecContext.create('h264' if self.codec_name == 'h264' else 'hevc', 'r')

    def decode(self, meta, au):
        P.validate_meta(meta)
        seq = meta['seq']
        continuity = meta.get('decode_seq', seq)
        if self.last_seq is not None and continuity != self.last_seq+1: self.reset()
        self.last_seq = continuity
        if self.wait_keyframe and not meta['keyframe']: return []
        if self.codec is None: self.codec = self._open()
        self.wait_keyframe = False
        import av
        packet = av.Packet(au)
        packet.pts = seq
        packet.time_base = Fraction(1, 1000000)
        self.mapping[seq] = dict(meta)
        if len(self.mapping) > 1024:
            self.reset()
            raise ValueError('decoder provenance backlog exceeded')
        try:
            frames = self.codec.decode(packet)
            out = []
            for frame in frames:
                mapped = self.mapping.pop(frame.pts, None)
                if mapped is not None: out.append((mapped, frame.to_ndarray(format='bgr24')))
            return out
        except Exception:
            self.reset()
            raise
