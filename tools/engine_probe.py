"""Feed frames through a live engine the way the worker does, and check the records.

    ssh -N -L 8781:127.0.0.1:8781 <engine host> &          # read-only tunnel
    HOLOMED_ENGINES=trayvision=http://127.0.0.1:8781 python tools/engine_probe.py --frame frame.png
    ... tools/engine_probe.py --video clip.mp4 [--vote] [--max-reads 12]    # or --video <recording dir>

--frame: prints the catalog rows, /health, the per-island counts the clients would show next to
the engine's own count values, and whether the record passes the worker protocol
(P.validate_result). Exits 1 on any contract violation, protocol failure or count mismatch.
--video: replays a clip (or the video in a recording folder) at its own clock with the worker's
newest-frame pacing (frames that arrive while a read is in flight are skipped); prints each read,
or with --vote each provisional/final/re-check record of the worker's vote session.
--resample cubic: downscale larger frames with bicubic instead of the worker's INTER_AREA (count
parity check against an ffmpeg-bicubic pipeline; cv2 bicubic is close to, not identical with, ffmpeg's).
Every read is one real /infer call; --max-reads bounds them.
"""
import argparse
import json
import os
import sys
import time
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from offload.display import attach
from offload import protocol as P  # noqa: E402
from offload.engines import EngineClient, EngineRegistry, IslandTracker  # noqa: E402


def resample(frame, row, how):
    """'cubic': pre-downscale to the model's input with bicubic, so the worker's INTER_AREA step passes it through."""
    if frame is None or how == 'area':
        return frame
    import cv2
    h, w = frame.shape[:2]
    fits = [(aw, ah) for aw, ah in row['accepts'] if aw <= w and ah <= h and aw * h == ah * w and (aw, ah) != (w, h)]
    if not fits or [w, h] in row['accepts']:
        return frame
    return cv2.resize(frame, max(fits, key=lambda s: s[0] * s[1]), interpolation=cv2.INTER_CUBIC)


def video_path(path):
    if os.path.isdir(path):
        videos = sorted(f for f in os.listdir(path) if f.lower().endswith(('.mp4', '.mkv', '.mov', '.ts', '.avi', '.h264', '.hevc')))
        if not videos:
            sys.exit(f'no video file in {path}')
        path = os.path.join(path, videos[0])
    return path


def replay(registry, model, a):
    """Replay a clip at its own clock with the worker's newest-frame pacing."""
    import cv2
    from offload.engine_vote import SceneGate, VoteSession, parse_vote
    path = video_path(a.video)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f'cannot open {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 12.
    row, tracker, session_id = registry.specs[model], IslandTracker(), str(uuid.uuid4())
    reads = [0]

    def read(frame, meta):
        reads[0] += 1
        return registry.read(model, frame, meta)
    session = None
    if a.vote:
        cfg = row.get('vote') or parse_vote({})
        if not row.get('vote'):
            print('model has no counting.vote; using the default 3-read vote')

        def to_record(rd, meta, items, count, vote, assign=True):
            return registry.to_record(rd, meta, True, tracker, items=items, count=count, vote=vote, assign=assign)
        session = VoteSession(read, to_record, cfg, SceneGate(row.get('scene_polygon')), log=print,
                              blank_read=registry.blank_read(model))
    print(f'replay {path} at {fps:.1f} fps, {"vote" if session else f"one read every {a.every:g} s"}, resample {a.resample}')
    k, busy_until, next_read, failures = -1, 0., 0., 0
    while reads[0] < a.max_reads:
        ok, frame = cap.read()
        if not ok:
            break
        k += 1
        t = k / fps
        if t < busy_until:
            continue  # arrived while the engine was busy: the worker only keeps the newest frame
        meta = dict(stream_id='replay', session_id=session_id, config_epoch=0, seq=k,
                    capture_monotonic_us=int(t * 1e6), keyframe=False)
        frame = resample(frame, row, a.resample)
        before, started = reads[0], time.monotonic()
        try:
            if session:
                record = session.step(frame, meta)
            elif t >= next_read:
                record, next_read = registry.to_record(read(frame, meta), meta, True, tracker), t + a.every
            else:
                continue
        except Exception as exc:
            print(f't={t:6.1f}s FAIL {type(exc).__name__}: {exc}')
            failures += 1
            busy_until = t + 2.
            continue
        if reads[0] > before:
            busy_until = t + (time.monotonic() - started)
        if record is None or record.get('engine', {}).get('vote', {}).get('heartbeat'):
            continue
        P.validate_result(dict(record, v=1, frame=dict(width=1920, height=1080),
                               **{key: meta[key] for key in ('stream_id', 'session_id', 'config_epoch', 'seq', 'capture_monotonic_us')}))
        vote = record['engine'].get('vote', {})
        kind = record.get('count', {}).get('kind', 'single')
        flags = [s.get('check') or ('warmup' if s.get('warmup') else '') for s in record['stacks']]
        print(f"t={t:6.1f}s {kind:<11} read {vote.get('read', 1)}/{vote.get('of', 1)} state={vote.get('state', '-'):<7} "
              f"total={record.get('count', {}).get('value')} islands={[s['shown'] for s in record['stacks']]} "
              f"tracks={[s['track'] for s in record['stacks']]} flags={flags}")
    print(f'{reads[0]} engine reads' + (f'; vote stats {session.stats}' if session else ''))
    return 1 if failures else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--frame', help='image file (BGR via cv2.imread), e.g. a 1080p or 4K PNG')
    source.add_argument('--video', help='video file, or a recording folder (its first video file)')
    ap.add_argument('--vote', action='store_true', help='--video: run the worker vote session (model vote, or the default 3-read vote)')
    ap.add_argument('--every', type=float, default=4.0, help='--video without --vote: seconds of video between reads')
    ap.add_argument('--max-reads', type=int, default=12, help='--video: stop after this many engine reads (default 12)')
    ap.add_argument('--resample', choices=('area', 'cubic'), default='area', help='downscale for frames larger than the model input')
    ap.add_argument('--model', help='full id engine_<name>_<model>; default: the first enabled engine row')
    ap.add_argument('--frames', type=int, default=1, choices=range(1, 6), metavar='1..5', help='reads to send (default 1)')
    ap.add_argument('--no-counter', action='store_true', help='map as with the counter switched off')
    ap.add_argument('--save', help='write the last record (as sent to the edge) to this JSON file')
    a = ap.parse_args(argv)

    import cv2
    registry = EngineRegistry.from_env()
    if not registry.clients:
        sys.exit('HOLOMED_ENGINES is empty; e.g. HOLOMED_ENGINES=trayvision=http://127.0.0.1:8781')
    rows = registry.catalog(force=True)
    print('catalog:')
    for r in rows:
        print(f"  {r['id']}: enabled={r['enabled']} input={r.get('input')} counting={r.get('counting')} "
              f"classes={len(r.get('classes', []))} reason={r.get('reason')!r}")
    for name in registry.clients:
        info = registry.info(name)
        health = {k: v for k, v in (info['health'] or {}).items() if k != 'log_tail'}
        print(f"health {name} {info['version']}: {json.dumps(health)[:400]}")
    model = a.model or next((r['id'] for r in rows if r['enabled']), None)
    if not model:
        sys.exit('no enabled engine model')
    if a.video:
        return replay(registry, model, a)
    frame = resample(cv2.imread(a.frame, cv2.IMREAD_COLOR), registry.specs[model], a.resample)
    if frame is None:
        sys.exit(f'cannot read {a.frame}')
    print(f'model {model}; frame {frame.shape[1]}x{frame.shape[0]}')

    raws = []
    infer_raw = EngineClient.infer_raw

    def capture(self, *args, **kwargs):  # keep the validated engine response to compare counts
        raw = infer_raw(self, *args, **kwargs)
        raws.append(raw)
        return raw
    EngineClient.infer_raw = capture

    tracker, session, failures, record = IslandTracker(), str(uuid.uuid4()), 0, None
    for seq in range(a.frames):
        meta = dict(stream_id='probe', session_id=session, config_epoch=0, seq=seq,
                    capture_monotonic_us=int(time.monotonic() * 1e6), keyframe=seq == 0)
        started = time.monotonic()
        try:
            record = registry.infer(model, frame, meta, counter=not a.no_counter, tracker=tracker)
        except Exception as exc:
            print(f'FAIL read {seq}: {type(exc).__name__}: {exc}')
            failures += 1
            continue
        wall = time.monotonic() - started
        attach(record, registry.specs.get(model))
        wire = dict(record, v=1, frame=dict(width=1920, height=1080),
                    **{k: meta[k] for k in ('stream_id', 'session_id', 'config_epoch', 'seq', 'capture_monotonic_us')})
        try:
            P.validate_result(wire)
            valid = 'passes P.validate_result'
        except ValueError as exc:
            valid = f'FAILS P.validate_result: {exc}'
            failures += 1
        raw = raws[-1]
        size = len(json.dumps(wire, separators=(',', ':')))
        print(f"\nread {seq}: {wall:.2f} s wall, record {size / 1024:.0f} KiB, {valid}")
        print(f"  sent {record['engine']['sent_wh']}, {record['n_inst']} instances {record['classes']}, "
              f"counter={record['counter']} heads={record['counter_heads']}")
        print(f"  timings_ms {json.dumps({k: round(v, 1) for k, v in record['t_ms'].items()})}")
        by_id = {i['id']: i for i in raw['instances']}
        for inst in record['instances']:
            stack = next((s for s in record['stacks'] if s['track'] == inst['track']), None)
            src = by_id[inst['source_instance_id']]
            shown = stack['shown'] if stack else '-'
            engine_count = src['count']['value'] if isinstance(src.get('count'), dict) else '-'
            print(f"  track {inst['track']:>2} {inst['name']:<18} score {inst['score']:.3f} shown {shown!s:>4} "
                  f"engine {engine_count!s:>4} polys {len(inst['polys'])}x{max((len(p) for p in inst['polys']), default=0)}pts "
                  f"xyxy {[round(v) for v in inst['xyxy']]}")
        display = record.get('display')
        if display:
            h = display['headline']
            print(f"  display: {h['label']} {h['value']} ({h['state']}), "
                  f"{len(display.get('rows', []))} rows, {len(display.get('shapes', []))} shapes, "
                  f"{len(display.get('banners', []))} banners")
        else:
            print('  display: none')
        engine_counts = [i['count']['value'] for i in raw['instances'] if isinstance(i.get('count'), dict)]
        shown = [s['shown'] for s in record['stacks']]
        if record['counter'] and shown != engine_counts:
            print(f'  FAIL per-island shown {shown} != engine count.value {engine_counts}')
            failures += 1
        elif record['counter']:
            print(f'  per-island shown == engine count.value: {shown}')
        if 'count' in record:
            print(f"  image count {record['count']} (sum of island ints {sum(v for v in shown if v is not None)})")
    if a.save and record is not None:
        with open(a.save, 'w') as f:
            json.dump(wire, f)
        print(f'saved {a.save}')
    print('\nOK' if not failures else f'\n{failures} failure(s)')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
