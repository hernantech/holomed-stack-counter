#!/usr/bin/env python
"""selftest_linux.py - the Jetson's media layer (mac/gui/sources_linux.py) on a recorded 4K camera clip. No camera session: the
source reads the clip through a fixed file:// url, so it cannot fall back to a camera.

  1 camera source: 1920x1080 frames at the clip's rate (20 fps), seqs increasing; the access units (what a tablet gets) start
    at a keyframe, and every decoded frame's seq is the seq of an access unit.
  2 raw.mp4 recorded while it runs (no restart): it starts at a keyframe, and the live frame `seq` is bit-identical to frame
    ref_of(seq)['index'] of raw.mp4 decoded by the same path (and differs from the next one).
  3 the tablet link's encode mode on NVENC: frames in = access units out, keyframe first, seq kept, the stream decodes.
  4 the recorder's labelled video on NVENC (recorder.selfcheck, backend gst).

  cd ~/holomed/deployment && PYTHONPATH=~/colsr_count/pydeps:~/holomed/pydeps ~/colsr/venv/bin/python tablet/jetson/selftest_linux.py CLIP
"""
import os
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for p in (os.path.join(REPO, 'mac'), os.path.join(REPO, 'mac', 'gui')):
    sys.path.insert(0, p)

import numpy as np  # noqa: E402

import recorder as REC  # noqa: E402
import sources_linux as SL  # noqa: E402
import tablet_link as TL  # noqa: E402

FAILS = []


def check(cond, what):
    print(('ok   ' if cond else 'FAIL ') + what, flush=True)
    if not cond:
        FAILS.append(what)


def test_source(clip, tmp):
    aus, keep, seqs, lock = [], {}, [], threading.Lock()

    class Relay:                                   # what tablet_link.Relay gets from the source
        def restart(self, seq0):
            aus.append(('restart', seq0, None))

        def au(self, seq, au):
            aus.append(('au', seq, TL.has_key('hevc', au)))

    def on_frame(frame, t, src):
        with lock:
            seqs.append((src.seq, frame.shape, t))
            if len(seqs) % 3 == 0 and len(keep) < 40:
                keep[src.seq] = frame

    src = SL.GstCamSource('cam102', url='file://' + os.path.abspath(clip))
    src.passthrough, src.on_frame = Relay(), on_frame
    t0 = time.monotonic()
    src.start()
    while not seqs and time.monotonic() - t0 < 20:
        time.sleep(0.05)
    check(bool(seqs), f'first frame after {time.monotonic() - t0:.2f} s ({src.status}{", " + src.error if src.error else ""})')
    time.sleep(1.5)
    keep.clear()                                   # keep frames from the recording only
    rec_dir = os.path.join(tmp, 'rec')
    os.makedirs(rec_dir)
    src.set_raw(rec_dir)
    time.sleep(4.0)
    src.set_raw(None)
    part = dict(src.raw_parts[0]) if src.raw_parts else {}
    refs = {s: src.ref_of(s) for s in list(keep)}
    time.sleep(0.5)
    fps, extra = src.fps, src.status_extra()
    src.close()
    with lock:
        got = list(seqs)
    dt = np.diff([t for _, _, t in got])
    rate = 1.0 / float(np.median(dt)) if len(dt) else 0.0
    print(f'info source: {len(got)} frames, {fps:.1f} fps over the last 40 (a loop of the clip seeks), {extra}', flush=True)
    check(19.0 <= rate <= 21.0, f'frame rate {rate:.1f} fps from the median frame interval (the clip: 20)')
    check(all(sh == (1080, 1920, 3) for _, sh, _ in got), '1920x1080 BGR frames')
    sq = [s for s, _, _ in got]
    check(all(b > a for a, b in zip(sq, sq[1:])), 'seqs strictly increasing')
    au_seqs = [s for k, s, _ in aus if k == 'au']
    first = next((x for x in aus if x[0] == 'au'), None)
    check(aus and aus[0][0] == 'restart' and first is not None and first[2], 'the tablets get a restart, then a keyframe first')
    check(set(sq) <= set(au_seqs), f'every frame seq is an access unit seq ({len(set(sq) - set(au_seqs))} missing)')
    check(part.get('frames', 0) > 60 and part.get('seq0') is not None, f"raw part: {part.get('frames')} frames from seq {part.get('seq0')}, "
                                                                     f"{part.get('gaps')} missing access units")
    key_seqs = {s for k, s, key in aus if k == 'au' and key}
    check(part.get('seq0') in key_seqs, 'raw.mp4 starts at a keyframe')
    raw = SL.decode_file(part['file']) if part.get('file') else []
    check(len(raw) == part.get('frames'), f'raw.mp4 decodes to {len(raw)} frames (written {part.get("frames")})')
    same = diff_next = tested = 0
    for s, f in keep.items():
        r = refs.get(s)
        if not r or r.get('part') != 1 or r['index'] >= len(raw):
            continue
        tested += 1
        same += int(np.array_equal(raw[r['index']], f))
        if r['index'] + 1 < len(raw):
            diff_next += int(not np.array_equal(raw[r['index'] + 1], f))
    check(tested >= 10 and same == tested, f'live frame == raw.mp4 frame ref.index: {same}/{tested} bit-identical')
    check(tested >= 10 and diff_next >= tested - 1, f'and != the next raw frame: {diff_next}/{tested}')


def test_encoder(tmp, codec='h264', fps=20.0, seconds=3.0):
    out, aus = [], bytearray()
    enc = SL.GstEncoder(1920, 1080, fps, codec, '4M', lambda seq, pts, key, au: out.append((seq, key, len(au))) or aus.extend(au))
    yy, xx = np.mgrid[0:1080, 0:1920]
    base = ((xx // 8 + yy // 8) % 256).astype(np.uint8)
    n = int(fps * seconds)
    t0 = time.monotonic()
    for k in range(1, n + 1):
        img = np.dstack([base, np.roll(base, 7 * k, axis=1), np.full_like(base, (k * 5) % 256)])
        enc.push(img, k, int(time.monotonic() * 1e6))
        time.sleep(max(0.0, t0 + k / fps - time.monotonic()))
    time.sleep(1.0)
    alive = enc.alive()
    enc.close()
    seqs = [s for s, _, _ in out]
    path = os.path.join(tmp, f'enc.{codec}')
    open(path, 'wb').write(aus)
    info, err = SL.decode_check(codec, path)
    print(f'info encoder {enc.encoder}: {enc.frames_in} in, {enc.aus_out} out, {enc.frames_dropped} dropped, '
          f'{len(aus) * 8 / 1000 / seconds:.0f} kbit/s', flush=True)
    check(alive and enc.frames_in >= n - 2 and enc.aus_out == enc.frames_in, f'NVENC {codec}: {enc.frames_in} frames in, {enc.aus_out} AUs out')
    check(bool(out) and out[0][1], 'first AU is a keyframe')
    check(seqs == sorted(seqs) and seqs[0] >= 1 and -1 not in seqs, f'seq kept ({seqs[:3]}...{seqs[-2:]})')
    check(int(info.get('nb_read_frames') or 0) == len(out) and not err, f"decodes: {info.get('nb_read_frames')} frames "
                                                                      f"{info.get('width')}x{info.get('height')} {err[:120]}")


def main():
    clip = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/holomed/test/cam102_4k.mp4')
    if not os.path.isfile(clip):
        raise SystemExit(f'no clip {clip}')
    tmp = tempfile.mkdtemp(prefix='selftest_linux_')
    print('== 1-2 camera source + raw.mp4 (clip)', flush=True)
    test_source(clip, tmp)
    print('== 3 tablet link encoder (NVENC)', flush=True)
    test_encoder(tmp, 'h264')
    test_encoder(tmp, 'hevc')
    print('== 4 recorder labelled video (NVENC)', flush=True)
    try:
        print('info ' + REC.selfcheck(os.path.join(tmp, 'recordings'), backend='gst', seconds=2.0, src_fps=20, fps_mode='source', res='1080p'))
        check(True, 'recorder selfcheck (gst, 1080p, source rate)')
    except Exception as e:
        check(False, f'recorder selfcheck: {e!r}'[:300])
    print('SELFTEST LINUX ' + ('PASSED' if not FAILS else f'FAILED ({len(FAILS)}): ' + '; '.join(FAILS)), flush=True)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
