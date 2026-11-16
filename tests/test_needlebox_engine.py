"""v1.35 engine: real HTTP contract and frame-wise semantics, without GPU weights."""
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from engines.needlebox import server as NB
from engines.needlebox.fetch_model import install
from offload import display, protocol
from offload.engines import EngineRegistry, validate_catalog


def output(n=2, fit=True, undetected=0):
    """n needle cells, then class 0 ("empty": no visible needle) ones; the last `undetected` lattice slots got no
    detection (the postprocessor calls that state not_visible)."""
    if not fit:                 # no lattice: the postprocessor assigns no cell and its raw count is 0
        n, undetected = 0, 40
    cells = []
    for i in range(40):
        x, y = 300 + (i // 10) * 70, 100 + (i % 10) * 70
        if i >= 40 - undetected:
            cells.append(dict(number=i + 1, state='not_visible', conf=None, box=None))
            continue
        cells.append(dict(number=i + 1, state='needle' if i < n else 'empty', conf=.9,
                          box=[[x, y], [x + 50, y], [x + 50, y + 50], [x, y + 50]]))
    return dict(count=n, cells=cells, fit={'inliers': 40 - undetected} if fit else None,
                numbering_ok=fit, seen=fit, src='zoom', ms=5.)


class FakeCounter:
    def __init__(self):
        self.results = [output(2), output(0), output(fit=False)]
        self.shapes = []
        self.started = threading.Event()
        self.release = None

    def frame(self, frame):
        self.shapes.append(frame.shape)
        self.started.set()
        if self.release:
            assert self.release.wait(5)
        return self.results.pop(0)


@pytest.fixture
def running():
    detector = FakeCounter()
    server = NB.make_server(detector, port=0, device='cpu')
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield detector, server, f'http://127.0.0.1:{server.server_port}'
    server.shutdown()
    server.server_close()
    thread.join()


def meta(seq=0, session='11111111-2222-4333-8444-555555555555', epoch=0):
    return dict(stream_id='cam102', session_id=session, config_epoch=epoch, seq=seq, capture_monotonic_us=seq * 1000000)


def served(url, detector, results, metas=None):
    """Records for `results` (detector outputs) through the worker's own transport, validation and display."""
    detector.results = list(results)
    registry = EngineRegistry.from_env({'HOLOMED_ENGINES': f'needlebox={url}'})
    records = []
    for seq in range(len(results)):
        m = metas[seq] if metas else meta(seq)
        record = display.attach(registry.infer(NB.FULL_MODEL_ID, np.zeros((1080, 1920, 3), np.uint8), m))
        protocol.validate_result(dict(record, v=1, frame=dict(width=1920, height=1080), **m))
        records.append(record)
    return records


def test_catalog_is_versioned_and_has_no_temporal_vote():
    catalog = validate_catalog(NB.catalog())
    row = catalog['models'][0]
    assert catalog['engine']['name'] == 'needlebox'
    assert catalog['engine']['version'] == 'v1.35'
    assert row['id'] == 'needle_count_v135'
    assert row['vote'] is None
    assert row['artifacts']['weights_sha256'] == '676272129e1203d140cb5bb4bc9ae11199d65cd244da3e187e9e598af2fd5cb0'


def test_catalog_says_what_the_count_means():
    row = EngineRegistry._row('needlebox', 'v1.35', validate_catalog(NB.catalog())['models'][0])
    # A new id, never the v1.3/v1.4 one: the old id meant a permanent record with carried counts.
    assert row['id'] == 'engine_needlebox_needle_count_v135' != 'engine_needlebox_needle_count'
    assert row['label'] == 'Needlebox v1.35 · visible count'
    assert row['artifacts']['count_mode'] == 'framewise_visible' and row['artifacts']['count_memory'] == 'none'
    reason = row['qualification']['reason']                 # the model picker shows this text beside the label
    assert 'visible in each frame' in reason and 'hidden cells are not counted' in reason and 'nothing is carried' in reason
    assert row['classes'] == ['needle_box', 'needle']       # no needle_removed / check: no record and no cross-check
    assert row['actions'] == [] and row['vote'] is None and not row['deployable']


def test_http_through_deployment_counts_current_frame_and_draws_cells(running):
    detector, _, url = running
    registry = EngineRegistry.from_env({'HOLOMED_ENGINES': f'needlebox={url}'})
    assert registry.catalog()[0]['enabled']
    for seq, expected in enumerate((2, 0, None)):
        record = registry.infer(NB.FULL_MODEL_ID, np.zeros((1080, 1920, 3), np.uint8), meta(seq))
        display.attach(record)
        protocol.validate_result(dict(record, v=1, frame=dict(width=1920, height=1080), **meta(seq)))
        assert record['count']['value'] == expected
        assert record['display']['headline']['label'] == 'Visible needles'
        assert not record['display'].get('actions')
        assert sum(i['name'] == 'needle' for i in record['instances']) == (expected or 0)
        if expected is not None:
            assert record['stacks'][0]['shown'] == expected
            assert not record['stacks'][0].get('held')
    assert detector.shapes == [(1080, 1920, 3)] * 3


def test_4k_coordinates_and_model_input_stay_native(running):
    detector, _, url = running
    registry = EngineRegistry.from_env({'HOLOMED_ENGINES': f'needlebox={url}'})
    record = registry.infer(NB.FULL_MODEL_ID, np.zeros((2160, 3840, 3), np.uint8), meta())
    assert detector.shapes == [(2160, 3840, 3)]
    assert record['count']['value'] == 2
    needle = next(i for i in record['instances'] if i['name'] == 'needle')
    assert needle['xyxy'] == [150., 50., 175., 75.]


def test_busy_health_and_invalid_requests(running):
    detector, _, url = running
    detector.release = threading.Event()
    request = urllib.request.Request(url + '/infer', data=bytes(1920 * 1080 * 3), headers={
        'X-Model-ID': NB.MODEL_ID, 'X-Frame-Identity': 'test', 'X-Frame-Width': '1920', 'X-Frame-Height': '1080'})
    result = []
    thread = threading.Thread(target=lambda: result.append(urllib.request.urlopen(request).status))
    thread.start()
    try:
        assert detector.started.wait(3)
        assert json.load(urllib.request.urlopen(url + '/health', timeout=1))['ready']
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        assert error.value.code == 503
        assert json.load(error.value)['error'] == 'inference_busy'
    finally:
        detector.release.set()
        thread.join()
    assert result == [200]
    for headers, data, code in [({'X-Model-ID': 'old'}, b'', 400),
                                ({'X-Frame-Width': '7'}, b'', 400), ({}, b'bad', 400)]:
        h = dict(request.headers)
        h.update(headers)
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(urllib.request.Request(url + '/infer', data=data, headers=h))
        assert error.value.code == code


def test_product_hash_failure_is_before_model_load(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)):
        NB.verify_product(tmp_path)


def test_archive_mismatch_never_creates_product(tmp_path):
    archive = tmp_path / 'wrong.tgz'
    archive.write_bytes(b'not the release')
    with pytest.raises(ValueError, match='archive SHA256 mismatch'):
        install(archive, tmp_path / 'product')
    assert not (tmp_path / 'product').exists()


NOTICE = dict(id='needlebox-v135-visible-count', level='info', notify=True,
              text='Needlebox v1.35 counts the needles visible in this frame. Hidden cells are not counted '
                   'and no count is carried over.')


def test_every_record_carries_the_same_notice_so_clients_notify_once(running):
    detector, _, url = running
    # Frames, a no-box frame, a new edge session and a reconfiguration: the banner and its id never change,
    # so a tablet (one notification per feed and banner id) tells the user once and not per frame.
    metas = [meta(0), meta(1), meta(2), meta(0, session='99999999-2222-4333-8444-555555555555'), meta(1, epoch=7)]
    records = served(url, detector, [output(2), output(fit=False), output(0), output(5), output(5, undetected=3)], metas)
    for record in records:
        assert record['display']['banners'] == [NOTICE]
        assert record['engine']['version'] == 'v1.35' and record['engine']['model_id'] == 'needle_count_v135'
        assert record['mask_model'] == 'engine_needlebox_needle_count_v135'
        assert 'actions' not in record['display']           # nothing to reset: "New box" is not offered
        assert 'alerts' not in record                       # no removal alerts or cross-check flags from this model


def test_a_covered_cell_read_as_class_0_is_not_counted_and_cannot_be_told_from_an_empty_one(running):
    detector, _, url = running
    # v1.35's class 0 means "no visible needle": an empty cell and a cell under a hand both get it. Two of six
    # needle cells are covered and come back as class 0: the count drops to 4, and nothing in the answer or on
    # the screen claims to know that cells were hidden.
    full, covered = served(url, detector, [output(6), output(4)])
    assert full['count'] == dict(value=6, kind='visible', source='engine')
    assert covered['count']['value'] == 4 and covered['stacks'][0]['shown'] == 4          # never the earlier 6
    for record in (full, covered):
        assert record['engine']['metadata']['needlebox']['cells_not_detected'] == 0
        assert 'note' not in record['display']['headline'] and 'note' not in record['display']['rows'][0]
        assert 'hidden' not in json.dumps(record['display']['headline']).lower()
    assert not covered['stacks'][0].get('held') and not covered['stacks'][0].get('provisional')


def test_lattice_slots_without_a_detection_are_reported_as_not_detected(running):
    detector, _, url = running
    # Twelve slots of the fitted lattice got no detection at all. That is all the number says: it is not a
    # measurement of what a hand covers.
    record, = served(url, detector, [output(4, undetected=12)])
    needlebox = record['engine']['metadata']['needlebox']
    assert needlebox['cells_not_detected'] == 12 and 'cells_not_visible' not in needlebox
    assert sum(c['state'] == 'not_visible' for c in needlebox['cells']) == 12             # the postprocessor's own state name
    headline = record['display']['headline']
    assert (headline['label'], headline['value'], headline['state']) == ('Visible needles', '4', 'ok')
    assert headline['note'] == record['display']['rows'][0]['note'] == '12 of 40 cells not detected'


def test_cell_ids_are_lattice_slots_and_the_screen_shows_no_cell_numbers(running):
    detector, _, url = running
    # numbering_ok only says the fit spans the grid; the half-turn is unresolved, so ids are not printed numbers.
    record, = served(url, detector, [output(3)])
    assert record['engine']['metadata']['needlebox']['numbering_ok'] is True
    assert sorted(i['source_instance_id'] for i in record['instances'] if i['name'] == 'needle') == [1, 2, 3]
    points = [s for s in record['display']['shapes'] if s['kind'] == 'point']
    assert len(points) == 3 and not any('label' in s for s in points)


def test_no_box_is_unknown_never_zero_and_nothing_is_carried(running):
    detector, _, url = running
    seen, lost, empty = served(url, detector, [output(7), output(fit=False), output(0)])
    assert seen['display']['headline']['value'] == '7'
    # The box is not found: no count at all (the v1.3/v1.4 engine would have held 7 for ten seconds).
    assert lost['count'] == dict(value=None, kind='unknown', source='engine')
    assert lost['stacks'] == [] and lost['instances'] == []
    headline = lost['display']['headline']
    assert (headline['value'], headline['state'], headline['note']) == ('–', 'unknown', 'Box not found in this frame')
    assert lost['engine']['metadata']['needlebox']['grid_seen'] is False
    assert lost['engine']['metadata']['needlebox']['raw_count'] == 0      # diagnostic only, not a count
    # A found box with no needles is a real zero.
    assert empty['count']['value'] == 0 and empty['display']['headline']['value'] == '0'
    assert empty['display']['headline']['state'] == 'ok' and 'note' not in empty['display']['headline']


def test_the_old_needle_model_id_is_refused_not_served_by_v135(running):
    detector, _, url = running
    registry = EngineRegistry.from_env({'HOLOMED_ENGINES': f'needlebox={url}'})
    registry.catalog()
    with pytest.raises(RuntimeError) as error:
        registry.infer('engine_needlebox_needle_count', np.zeros((1080, 1920, 3), np.uint8), meta())
    # Says what to pick instead; no frame reached the model under the old name.
    assert "does not advertise model 'needle_count'" in str(error.value) and 'needle_count_v135' in str(error.value)
    assert detector.shapes == []


def test_worker_refuses_a_saved_old_selection_and_serves_the_new_one(running, monkeypatch):
    from test_offload_protocol import stream
    from offload.inference import InferenceEngine
    detector, _, url = running
    detector.results = [output(3)]
    monkeypatch.setenv('HOLOMED_ENGINES', f'needlebox={url}')
    monkeypatch.setenv('HOLOMED_WORKER_MODE', 'engines')
    for default in ('engine_needlebox_needle_count', None):         # a stale default never falls through to v1.35
        if default:
            monkeypatch.setenv('HOLOMED_ENGINE_DEFAULT_MODEL', default)
        else:
            monkeypatch.delenv('HOLOMED_ENGINE_DEFAULT_MODEL')
        worker = InferenceEngine()
        old = stream()
        old['settings'].update(mask_model='engine_needlebox_needle_count', counter=True)
        worker.configure(old)
        assert not worker.ready and "does not advertise model 'needle_count'" in worker.error
        assert worker.infer(np.zeros((1080, 1920, 3), np.uint8), meta()) is None
    assert detector.shapes == []
    new = stream()
    new['settings'].update(mask_model=NB.FULL_MODEL_ID, counter=True)
    worker.configure(new)
    assert worker.ready and worker.error is None
    m = dict(meta(), stream_id=new['stream_id'], session_id=new['session_id'])
    record = worker.infer(np.zeros((1080, 1920, 3), np.uint8), m)
    assert record['mask_model'] == NB.FULL_MODEL_ID and record['count']['value'] == 3
    assert record['display']['banners'] == [NOTICE]
    state = worker.state()
    assert [o['id'] for o in state['models']['mask']['options']] == [NB.FULL_MODEL_ID]
