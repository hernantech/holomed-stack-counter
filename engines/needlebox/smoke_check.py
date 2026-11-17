"""Send pictures through a running needlebox v1.35 engine the way the worker does, and check what comes back.

    HOLOMED_ENGINES=needlebox=http://127.0.0.1:8785 python engines/needlebox/smoke_check.py [--worker] FOLDER_OR_PICTURE...

Run it with the worker's Python from the repo root (rollout_cloud.sh runs it inside the worker image). Each picture
(1920x1080 or 3840x2160) and one blank frame go through EngineRegistry, the display builder and the result validator.
Prints one JSON report; exits non-zero when the model identity, the weights, the notice or the blank-frame answer is
not what v1.35 must give. Counts are reported, not judged.

--worker also drives the worker's own per-feed object (offload.inference.InferenceEngine) with the environment it is
given: a feed that selects the v1.35 model must become ready and return records with the notice, the model menu must
list the v1.35 row and not the older needle_count id on this engine, and a feed that still asks for the older id must
be refused with the new id named.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, '.')
from offload import display, protocol  # noqa: E402
from offload.engines import EngineRegistry  # noqa: E402

MODEL, NOTICE = 'engine_needlebox_needle_count_v135', 'needlebox-v135-visible-count'
WEIGHTS = '676272129e1203d140cb5bb4bc9ae11199d65cd244da3e187e9e598af2fd5cb0'


OLD = 'engine_needlebox_needle_count'


def worker_check(frames):
    """What the worker does for one feed, without the link: configure, infer, state."""
    from offload.inference import InferenceEngine
    engine = InferenceEngine()

    def stream(model, epoch):
        return dict(v=1, stream_id='smoke', session_id='11111111-2222-4333-8444-555555555555', config_epoch=epoch, codec='hevc',
                    width=3840, height=2160, fps=20, frame=dict(width=1920, height=1080),
                    settings=dict(power='running', mask_model=model, counter_heads='pool_v1', counter=True, masks=True, min_rings=4,
                                  n=9, count_period=0., mask_period=2., device='cuda'))
    engine.configure(stream(MODEL, 0))
    assert engine.ready and engine.error is None, engine.error
    out = []
    for seq, (name, frame) in enumerate(frames):
        meta = dict(stream_id='smoke', session_id='11111111-2222-4333-8444-555555555555', config_epoch=0, seq=seq, capture_monotonic_us=seq)
        record = engine.infer(frame, meta)
        protocol.validate_result(dict(record, v=1, frame=dict(width=1920, height=1080), **meta))
        assert record['mask_model'] == MODEL and record['engine']['version'] == 'v1.35'
        assert [(b['id'], b.get('notify')) for b in record['display']['banners']] == [(NOTICE, True)] and 'actions' not in record['display']
        out.append(dict(frame=name, count=record['count'], headline=record['display']['headline']))
    state = engine.state()
    mask = state['models']['mask']
    rows = {o['id']: o for o in mask['options']}
    assert rows[MODEL]['enabled'] and mask['active'] == MODEL and mask['selected'] == MODEL, (mask['active'], mask['selected'])
    assert OLD not in rows, 'the older needle_count row is still on the menu'
    engine.configure(stream(OLD, 1))
    refused = engine.error or ''
    assert not engine.ready and "does not advertise model 'needle_count'" in refused and 'needle_count_v135' in refused, refused
    assert engine.infer(frames[0][1], dict(stream_id='smoke', session_id='11111111-2222-4333-8444-555555555555', config_epoch=1, seq=0,
                                           capture_monotonic_us=0)) is None
    return dict(records=out, served_as=dict(active=mask['active'], counter=state['models']['counter'].get('active')),
                engine_rows=[dict(id=o['id'], label=o.get('label'), enabled=o.get('enabled'), version=o.get('engine_version'),
                                  reason=o.get('reason') or None) for o in mask['options'] if o.get('service') == 'engine'],
                menu_size=len(mask['options']), old_id_refused=refused)


def main(paths):
    with_worker = '--worker' in paths
    paths = [p for p in paths if p != '--worker']
    registry = EngineRegistry.from_env()
    row = next((r for r in registry.catalog(force=True) if r['id'] == MODEL), None)
    assert row and row['enabled'], f'{MODEL} is not an enabled row: {registry.catalog()}'
    health = registry.info('needlebox')['health']
    assert row['engine_version'] == 'v1.35' and row['artifacts']['weights_sha256'] == WEIGHTS == health.get('weights_sha256'), (row, health)
    assert row['artifacts']['count_mode'] == 'framewise_visible' and not row['actions'] and not row['vote']
    files = [f for p in map(Path, paths) for f in (sorted(p.iterdir()) if p.is_dir() else [p])]
    frames = [(f.name, cv2.imread(str(f))) for f in files] + [('blank', np.zeros((1080, 1920, 3), np.uint8))]
    report = dict(ok=False, device=health.get('device'), row={k: row[k] for k in ('id', 'label', 'engine_version', 'artifacts', 'qualification')},
                  results=[])
    for seq, (name, frame) in enumerate(frames * 2):          # twice: the second pass is warm
        assert frame is not None, f'cannot read {name}'
        meta = dict(stream_id='smoke', session_id='11111111-2222-4333-8444-555555555555', config_epoch=0, seq=seq,
                    capture_monotonic_us=seq * 1000000)
        record = display.attach(registry.infer(MODEL, frame, meta))
        protocol.validate_result(dict(record, v=1, frame=dict(width=1920, height=1080), **meta))
        shown, needle = record['display'], record['engine']['metadata']['needlebox']
        assert record['mask_model'] == MODEL and record['engine']['version'] == 'v1.35' and record['engine']['model_id'] == 'needle_count_v135'
        assert [(b['id'], b.get('notify')) for b in shown['banners']] == [(NOTICE, True)] and 'actions' not in shown
        assert not any(s.get('held') or s.get('provisional') for s in record['stacks'])
        if name == 'blank':
            assert record['count'] == dict(value=None, kind='unknown', source='engine') and not record['instances'], record['count']
        report['results'].append(dict(frame=name, size=[frame.shape[1], frame.shape[0]], count=record['count'], headline=shown['headline'],
                                      grid_seen=needle['grid_seen'], cells_not_detected=needle['cells_not_detected'],
                                      numbering_ok=needle['numbering_ok'], n_inst=record['n_inst'], ms=round(record['t_ms']['total'], 1)))
    if with_worker:
        report['worker'] = worker_check(frames)
    report['ok'] = True
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main(sys.argv[1:])
