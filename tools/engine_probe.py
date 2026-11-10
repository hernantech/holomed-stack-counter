"""Feed a frame through a live engine with EngineRegistry.infer and check the record.

    ssh -N -L 8781:127.0.0.1:8781 <engine host> &          # read-only tunnel
    HOLOMED_ENGINES=trayvision=http://127.0.0.1:8781 python tools/engine_probe.py --frame frame.png

Prints the catalog rows, /health, the per-island counts the clients would show
next to the engine's own count values, and whether the record passes the worker
protocol (P.validate_result). Exits 1 on any contract violation, protocol
failure or count mismatch. Each --frames read is one real /infer call.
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

from offload import protocol as P  # noqa: E402
from offload.engines import EngineClient, EngineRegistry, IslandTracker  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--frame', required=True, help='image file (BGR via cv2.imread), e.g. a 1080p or 4K PNG')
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
    frame = cv2.imread(a.frame, cv2.IMREAD_COLOR)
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
