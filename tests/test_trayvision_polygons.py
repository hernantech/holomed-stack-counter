"""TrayVision adapter outlines: every polygon the engine sends must pass the worker's own contract check."""
import importlib.util
import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from offload.engines import EngineRegistry, validate_catalog, validate_response

ROOT = Path(__file__).resolve().parents[1]


def load_server(monkeypatch=None, **env):
    """engines/trayvision/server.py as a module (it starts nothing at import)."""
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    spec = importlib.util.spec_from_file_location('tv_server_under_test', ROOT / 'engines/trayvision/server.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = load_server()


def ok(polys):
    return all(3 <= len(p) <= 4096 and all(len(pt) == 2 and all(isinstance(v, int) for v in pt) for pt in p) for p in polys)


# (simplification setting, the strip's rows and columns). 2 px x 22 px breaks the deployed default of 1.5 px;
# 3 px x 12 px needs 2 px. Each has a contour area above the size filter's 20 and four corner points.
THIN = [('1.5', (5, 27, 5, 7)), ('2', (5, 17, 5, 8))]


@pytest.mark.parametrize('eps,box', THIN)
def test_thin_fragment_that_simplifies_to_a_line_is_still_a_polygon(monkeypatch, eps, box):
    # approxPolyDP returns only the strip's two end points. That 2-point "polygon" is what the worker rejected on the
    # live feed on 2026-11-17 ("polygon must have 3..4096 finite [x, y] points").
    server = load_server(monkeypatch, TV_POLY_APPROX_PX=eps)
    y0, y1, x0, x1 = box
    m = np.zeros((40, 40), np.uint8); m[y0:y1, x0:x1] = 1
    contour = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    assert cv2.contourArea(contour) >= 20 and len(contour) == 4
    assert len(cv2.approxPolyDP(contour, server.APPROX_PX, True)) == 2                 # the failure, reproduced
    polys = server.polygons(m)
    assert len(polys) == 1 and ok(polys)
    assert sorted(map(tuple, polys[0])) == [(x0, y0), (x0, y1 - 1), (x1 - 1, y0), (x1 - 1, y1 - 1)]   # the strip's own corners


@pytest.mark.parametrize('eps', ['0.5', '1.5', '2', '6'])
def test_no_simplification_setting_can_produce_a_degenerate_outline(monkeypatch, eps):
    server = load_server(monkeypatch, TV_POLY_APPROX_PX=eps)
    rng = np.random.default_rng(7)
    for _ in range(40):                      # thin strips, slivers and small blobs at random places and angles
        m = np.zeros((120, 160), np.uint8)
        x, y = int(rng.integers(10, 120)), int(rng.integers(10, 90))
        cv2.line(m, (x, y), (x + int(rng.integers(-9, 30)), y + int(rng.integers(4, 28))), 1, int(rng.integers(1, 5)))
        assert ok(server.polygons(m))


def test_ordinary_outline_is_unchanged():
    m = np.zeros((200, 300), np.uint8); cv2.ellipse(m, (150, 100), (90, 40), 20, 0, 360, 1, -1)
    contour = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    expected = [[int(x), int(y)] for x, y in cv2.approxPolyDP(contour, S.APPROX_PX, True).reshape(-1, 2)]
    assert S.polygons(m) == [expected] and len(expected) > 8


def comb():
    """One connected shape whose outline has far more than 4096 corners that survive a 1.5 px simplification."""
    m = np.zeros((1080, 1920), np.uint8)
    m[40:1040, 20:60] = 1                                    # the spine
    for y in range(60, 1040, 100):                           # ten bars, each with 20 px teeth above and below
        m[y:y + 30, 20:1900] = 1
        for x in range(70, 1890, 6):
            m[y - 20:y + 50, x:x + 3] = 1
    return m


@pytest.mark.parametrize('eps', ['1.5', '0'])
def test_very_long_outline_is_simplified_to_the_limit_not_rejected(monkeypatch, eps):
    server = load_server(monkeypatch, TV_POLY_APPROX_PX=eps)
    m = comb()
    contour = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=len)
    assert len(cv2.approxPolyDP(contour, server.APPROX_PX, True)) > 4096
    done = []
    worker = threading.Thread(target=lambda: done.append(server.polygons(m)), daemon=True)
    worker.start(); worker.join(30)          # must return for every setting, 0 (no simplification) included
    assert done, 'polygons() did not return'
    assert len(done[0]) == 1 and ok(done[0]) and len(done[0][0]) == 4096      # thinned evenly, shape kept
    kept = np.array(done[0][0])
    assert kept[:, 0].min() == 20 and kept[:, 0].max() >= 1890 and kept[:, 1].min() == 40 and kept[:, 1].max() >= 1000


@pytest.mark.parametrize('bad', ['-1', 'nan', 'inf'])
def test_a_negative_or_non_finite_simplification_setting_stops_the_engine_at_start(monkeypatch, bad):
    with pytest.raises(ValueError, match='TV_POLY_APPROX_PX'):
        load_server(monkeypatch, TV_POLY_APPROX_PX=bad)


def test_many_fragments_keep_the_largest_256():
    m = np.zeros((600, 800), np.uint8)
    for k in range(400):                     # 400 separate fragments; fragment k is 6 x (5 + k % 20) px
        m[10 + (k // 40) * 50:10 + (k // 40) * 50 + 5 + k % 20, 10 + (k % 40) * 19:16 + (k % 40) * 19] = 1
    polys = S.polygons(m)
    assert len(polys) == 256 and ok(polys)
    smallest_kept = min(cv2.contourArea(np.array(p, np.int32)) for p in polys)
    assert smallest_kept >= 20


def test_answer_with_a_thin_fragment_passes_the_workers_contract_check():
    """A live_loop result whose island mask has a thin stray fragment, through to_contract and validate_response."""
    mask = np.zeros((1080, 1920), np.uint8)
    cv2.rectangle(mask, (400, 300), (700, 800), 255, -1)
    mask[100:122, 900:902] = 255             # the stray fragment: 2 px x 22 px, a line after simplification
    area = int((mask > 0).sum())
    d = dict(islands=[dict(roi=[400, 100, 903, 800], area=area)], orientation=[dict(count=8, centre=[550, 550])],
             hinge_islands=[dict(n=8)], namer_islands=[dict(cls='forceps', p_forceps=.97)], final=8, timing_s=dict(sam3=.4),
             _masks={1: mask})
    raw = json.loads(json.dumps(S.to_contract(d, 'frame-1', 1920, 1080, 1.2)))
    catalog = validate_catalog(dict(schema=S.SCHEMA, engine=S.ENGINE, models=[S.MODEL]))
    row = EngineRegistry._row('trayvision', catalog['engine']['version'], catalog['models'][0])    # as the worker holds it
    validate_response(raw, row, S.MODEL_ID, 'frame-1', 1920, 1080)        # the worker's check, unchanged
    assert [len(p) for p in raw['instances'][0]['polys']] == [4, 4] and raw['instances'][0]['count']['value'] == 8


def test_engine_name_version_label_and_scene_come_from_the_environment(monkeypatch, tmp_path):
    polygon = tmp_path / 'full.json'
    polygon.write_text(json.dumps(dict(polygon=[[0, 0], [1, 0], [1, 1], [0, 1]], note='full frame')))
    server = load_server(monkeypatch, TV_ENGINE_NAME='trayvision1117', TV_ENGINE_VERSION='tv_20261117',
                         TV_MODEL_LABEL='TrayVision (Sean, Jetson 2026-11-17)', TV_TRAY_POLYGON=str(polygon),
                         TV_SOURCE_SNAPSHOT='jetson ~/tv 2026-11-17')
    catalog = validate_catalog(dict(schema=server.SCHEMA, engine=dict(server.ENGINE, source='x'), models=[server.MODEL]))
    assert catalog['engine'] == dict(name='trayvision1117', version='tv_20261117', source='x')
    row = catalog['models'][0]
    assert row['id'] == 'tv_h229a' and row['label'] == 'TrayVision (Sean, Jetson 2026-11-17)'
    assert row['scene_polygon'] == [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    assert row['artifacts'] == dict(source_snapshot='jetson ~/tv 2026-11-17', tray_polygon='full.json')
    # Defaults are the existing engine's identity, unchanged.
    assert S.ENGINE == dict(name='trayvision', version='tv_20261109') and S.MODEL['label'].startswith('TrayVision (Sean) — ')
