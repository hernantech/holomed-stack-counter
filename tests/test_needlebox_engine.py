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


def output(n=2, fit=True):
    cells = []
    for i in range(40):
        x, y = 300 + (i // 10) * 70, 100 + (i % 10) * 70
        cells.append(dict(number=i + 1, state='needle' if i < n else 'empty', conf=.9,
                          box=[[x, y], [x + 50, y], [x + 50, y + 50], [x, y + 50]]))
    return dict(count=n, cells=cells if fit else [], fit={'inliers': 40} if fit else None,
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


def meta(seq=0):
    return dict(stream_id='cam102', session_id='11111111-2222-4333-8444-555555555555',
                config_epoch=0, seq=seq, capture_monotonic_us=seq * 1000000)


def test_catalog_is_versioned_and_has_no_temporal_vote():
    catalog = validate_catalog(NB.catalog())
    row = catalog['models'][0]
    assert catalog['engine']['name'] == 'needlebox'
    assert catalog['engine']['version'] == 'v1.35'
    assert row['id'] == 'needle_count_v135'
    assert row['vote'] is None
    assert row['artifacts']['weights_sha256'] == '676272129e1203d140cb5bb4bc9ae11199d65cd244da3e187e9e598af2fd5cb0'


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
