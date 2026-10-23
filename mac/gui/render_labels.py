#!/usr/bin/env python
"""render_labels.py - make a labelled video offline from a recording's raw video (or the input file / folder) and its labels.

  python mac/gui/render_labels.py RAW LABELS -o OUT.mp4 [--res 1080p|720p|540p] [--fps source|24|30]
         [--layers outlines,counts,boxes,points,instances,heatmap] [--align shown|computed] [--minp 0.2]
         [--part N] [--epoch N] [--start S] [--duration S] [--backend auto|ffmpeg|cv2]

RAW is <recording>/raw.mp4 (a camera: 4K HEVC, decoded with VideoToolbox and scaled to 1080p exactly as the live app does),
or the video file / frames folder a file recording was made from. LABELS is the recording's labels.jsonl. The overlay is
drawn with the same code as the live window (overlay_draw.py: outlines, count tags, CoLSR boxes, instance points, instrument
outlines + names, density heatmap), at any resolution, frame rate (frames repeated / dropped like the live recorder) or
layer set, so it need not have been recorded live. --align shown applies each update from the frame that was on screen when
it took effect (what the window showed: `applied`); computed applies it from the frame it was computed on (`ref`), i.e.
about an update's duration earlier. A camera recording that reconnected has raw_2.mp4...: render each with --part N.
A looping file recording has the labels of every pass (epoch); one pass is rendered (--epoch, default the first seen).
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import overlay_draw as OD  # noqa: E402
import recorder as REC  # noqa: E402

W, H = 1920, 1080
LAYERS = ('outlines', 'counts', 'boxes', 'points', 'instances', 'heatmap')
DEFAULT_LAYERS = 'outlines,counts,boxes,points,instances'


def probe(ffprobe, path):
    """(fps, n_frames) of a video file via ffprobe, else cv2."""
    if ffprobe:
        try:
            r = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=avg_frame_rate,nb_frames',
                                '-of', 'json', path], capture_output=True, text=True, timeout=60)
            st = (json.loads(r.stdout or '{}').get('streams') or [{}])[0]
            num, _, den = (st.get('avg_frame_rate') or '0/1').partition('/')
            fps = float(num) / float(den or 1) if float(den or 1) else 0.0
            return fps, int(st.get('nb_frames') or 0)
        except Exception:
            pass
    cap = cv2.VideoCapture(path)
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, n


def frames_ffmpeg(ffmpeg, path, start=0.0):
    """Decode with ffmpeg (VideoToolbox for HEVC / H.264), scaled to 1080p with the live app's filter (scale_vt on the GPU when
    this ffmpeg has it, else swscale area on the CPU; GUI_HW_SCALE=0 forces the CPU one) -> yields bgr frames."""
    import sources as S
    hw = S.hw_scale_available(ffmpeg)
    cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-hwaccel', 'videotoolbox'] + \
          (['-hwaccel_output_format', 'videotoolbox_vld'] if hw else []) + (['-ss', f'{start:.3f}'] if start else []) + \
          ['-i', path, '-an', '-sn', '-vf', f'scale_vt=w={W}:h={H},hwdownload,format=nv12' if hw else f'scale={W}:{H}:flags=area',
           '-pix_fmt', 'bgr24', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    nbytes = W * H * 3
    try:
        while True:
            buf = bytearray(nbytes)
            mv, pos = memoryview(buf), 0
            while pos < nbytes:
                n = p.stdout.readinto(mv[pos:])
                if not n:
                    break
                pos += n
            if pos < nbytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()


def frames_cv2(path, start_frame=0):
    cap = cv2.VideoCapture(path)
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f if f.shape[:2] == (H, W) else cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
    cap.release()


def frames_folder(path):
    for f in sorted(glob.glob(path + '/*.png') + glob.glob(path + '/*.jpg')):
        im = cv2.imread(f, cv2.IMREAD_COLOR)
        if im is not None:
            yield im if im.shape[:2] == (H, W) else cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)


def load_labels(path):
    lines = [json.loads(l) for l in open(path) if l.strip()]
    start = next((l for l in lines if l['type'] == 'start'), {})
    ups = [l for l in lines if l['type'] == 'update']
    return start, ups, lines


def key_of(u, align):
    """(part, epoch, index) the update applies from; None if the record has no usable reference."""
    ref = (u.get('applied') if align == 'shown' else None) or u.get('ref')
    if not ref or ref.get('index') is None:
        return None
    return ref.get('part'), ref.get('epoch'), int(ref['index'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('raw', help='raw.mp4, or the video file / frames folder of a file recording')
    ap.add_argument('labels', help='labels.jsonl')
    ap.add_argument('-o', '--out', required=True)
    ap.add_argument('--res', default='1080p', choices=list(REC.RES))
    ap.add_argument('--fps', default='source', choices=list(REC.FPS_MODES))
    ap.add_argument('--layers', default=DEFAULT_LAYERS, help=f'comma list from {",".join(LAYERS)} (default {DEFAULT_LAYERS})')
    ap.add_argument('--align', default='shown', choices=('shown', 'computed'))
    ap.add_argument('--minp', type=float, default=None, help='instance points with p >= this (default: the setting recorded)')
    ap.add_argument('--part', type=int, default=None, help='camera recording: which raw part the RAW file is (default: from its name)')
    ap.add_argument('--epoch', type=int, default=None, help='file recording: which pass of the input the labels are taken from')
    ap.add_argument('--start', type=float, default=0.0, help='skip this many seconds of RAW')
    ap.add_argument('--duration', type=float, default=0.0, help='render this many seconds (0 = all)')
    ap.add_argument('--backend', default='auto', choices=list(REC.BACKENDS))
    ap.add_argument('--ffmpeg', default=None, help='ffmpeg to use (default: the one on the PATH)')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args(argv)
    say = (lambda *x: None) if a.quiet else (lambda *x: print('[render]', *x, flush=True))
    layers = set(l.strip() for l in a.layers.split(',') if l.strip())
    bad = layers - set(LAYERS)
    if bad:
        ap.error(f'unknown layers {sorted(bad)}; choose from {", ".join(LAYERS)}')
    ffmpeg, ffprobe = REC.find_ffmpeg(a.ffmpeg)
    start, ups, _ = load_labels(a.labels)
    minp = a.minp if a.minp is not None else float(((start.get('meta') or {}).get('toggles') or {}).get('minp', 0.2))
    is_dir = os.path.isdir(a.raw)
    kind = start.get('kind') or ('file' if is_dir or 'raw' not in os.path.basename(a.raw) else 'cam')
    # which updates apply to this RAW, keyed by frame index
    if start.get('raw_input') or kind not in ('cam102', 'cam129', 'cam'):
        part = None
        epochs = sorted({(u.get('ref') or {}).get('epoch', 0) for u in ups if u.get('ref')})
        epoch = a.epoch if a.epoch is not None else (epochs[0] if epochs else 0)
    else:
        name = os.path.basename(a.raw)
        part = a.part if a.part is not None else (int(name[4:-4]) if name.startswith('raw_') and name[4:-4].isdigit() else 1)
        epoch = None
    keyed = []
    for u in ups:
        k = key_of(u, a.align)
        if k is None:
            continue
        p, e, idx = k
        if (part is not None and p != part) or (epoch is not None and (e or 0) != epoch):
            continue
        keyed.append((idx, u))
    keyed.sort(key=lambda t: t[0])
    say(f"{len(ups)} updates in {os.path.basename(a.labels)}, {len(keyed)} apply to this raw"
        + (f' (part {part})' if part else f' (epoch {epoch})') + f'; align {a.align}; layers {", ".join(sorted(layers))}')
    # input rate and frames
    if is_dir:
        fps_in = float(start.get('source_fps') or 2.0)
        src = frames_folder(a.raw)
        n_in = len(glob.glob(a.raw + '/*.png') + glob.glob(a.raw + '/*.jpg'))
    else:
        fps_in, n_in = probe(ffprobe, a.raw)
        fps_in = fps_in or float(start.get('source_fps') or 20.0)
        src = frames_ffmpeg(ffmpeg, a.raw, a.start) if ffmpeg else frames_cv2(a.raw, int(round(a.start * fps_in)))
    fps_out = int(round(fps_in if a.fps == 'source' else float(a.fps)))
    be = REC.Recorder(os.path.dirname(os.path.abspath(a.out)) or '.', ffmpeg=a.ffmpeg, backend=a.backend, log=say).backend_name()
    if be is None:
        sys.exit('no encoder: ffmpeg with h264_videotoolbox not found and --backend ffmpeg was asked')
    writer = REC.open_writer(be, ffmpeg, a.out, a.res, fps_out)
    w_out, h_out = REC.RES[a.res]
    say(f'{a.raw}: {fps_in:g} fps in, {n_in or "?"} frames -> {a.out}: {a.res} at {fps_out} fps, {writer.name}')
    i0 = int(round(a.start * fps_in))
    i_end = i0 + int(round(a.duration * fps_in)) if a.duration else None
    cur, cur_key, layer = None, None, None
    n_written = n_dup = 0
    t0 = time.monotonic()
    ki = 0
    try:
        for i, frame in enumerate(src, start=i0):
            if i_end is not None and i >= i_end:
                break
            while ki < len(keyed) and keyed[ki][0] <= i:          # the latest update that applies at this frame
                cur = keyed[ki][1]
                ki += 1
            if cur is not None and cur is not cur_key:
                cur_key = cur
                layer = OD.render_record(cur, W, H, layers, minp)   # (layer, mask, heat patches, tags), once per update
            out = frame
            if layer is not None:
                out = frame.copy()
                base, mask, heat, tags = layer
                OD.blend_heat(out, heat)
                OD.apply_layer(out, base, mask)
            if (w_out, h_out) != (W, H):
                out = cv2.resize(out, (w_out, h_out), interpolation=cv2.INTER_AREA)
            elif out is frame:
                out = frame.copy()
            if layer is not None:
                OD.draw_tags(out, layer[3])
            reps = int(round((i - i0 + 1) * fps_out / fps_in)) - int(round((i - i0) * fps_out / fps_in))   # CFR: repeat / drop
            for _ in range(reps):
                writer.write(out)
            n_written += reps
            n_dup += max(0, reps - 1)
            if not a.quiet and n_written and n_written % (10 * fps_out) == 0:
                say(f'{n_written} frames ({n_written / fps_out:.0f} s) in {time.monotonic() - t0:.1f} s')
    finally:
        err = writer.close()
    say(f'done: {n_written} frames ({n_written / max(1, fps_out):.1f} s, {n_dup} repeated), {len(keyed)} updates, '
        f'{time.monotonic() - t0:.1f} s, {os.path.getsize(a.out) / 2 ** 20:.1f} MB' + (f'; encoder: {err}' if err else ''))
    return 0 if not err else 1


if __name__ == '__main__':
    sys.exit(main())
