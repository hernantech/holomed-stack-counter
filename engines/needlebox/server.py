"""Frozen v1.35 visible-cell detector behind holomed-engine/1 (no temporal state)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / 'model.json').read_text())
SCHEMA, VERSION = 'holomed-engine/1', MANIFEST['version']
MODEL_ID = MANIFEST['model_id']
FULL_MODEL_ID = 'engine_needlebox_' + MODEL_ID
ACCEPTS = [[1920, 1080], [3840, 2160]]
MAX_FRAME = 3840 * 2160 * 3
WEIGHTS = 'models/nbf_v1_35/weights/best.pt'
# Unlike needle_count (v1.3/v1.4), nothing is remembered: no permanent record, no carried count, no removal alerts.
SEMANTICS = 'Counts the needles visible in each frame: hidden cells are not counted and nothing is carried between frames.'
VALIDATION = 'Checked on 230 held-out frames of one capture; an independent capture is pending.'


def verify_product(product):
    product = Path(product)
    for name, spec in MANIFEST['files'].items():
        path = product / name
        if path.stat().st_size != spec['size'] or hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
            raise ValueError(f'v1.35 product hash mismatch: {name}')
    return product


def load_counter(product, device):
    # Verify before unpickling. This release's auxiliary training head is not an inference dependency.
    product = verify_product(product)
    from .vendor.detector.counter import DetectorCounter
    threshold = json.loads((product / 'params/detector/params.json').read_text())['thr']
    return DetectorCounter(product / WEIGHTS, product / 'params/replica_slots_standing.json',
                           thr=threshold, device=device)


def catalog():
    return dict(schema=SCHEMA, engine=dict(name='needlebox', version=VERSION, source='engines/needlebox'),
                models=[dict(id=MODEL_ID, label='Needlebox v1.35 · visible count', task='count',
                             input=dict(accepts=ACCEPTS, color='bgr8'), classes=['needle_box', 'needle'],
                             counting=dict(per_instance=True, image=True), enabled=True, reason='',
                             # Clients show this reason beside the model; it states what the count means (docs/engines.md).
                             qualification=dict(status='development validation', deployable=False, reason=SEMANTICS + ' ' + VALIDATION),
                             artifacts=dict(weights_sha256=MANIFEST['files'][WEIGHTS]['sha256'],
                                            epoch_index=str(MANIFEST['epoch_index']), count_mode='framewise_visible',
                                            count_memory='none'))])


def _polygon(points, w, h):
    if points is None:
        return None
    p = np.asarray(points, dtype=float)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        return None
    p = np.clip(p, [0, 0], [w, h])
    if np.ptp(p[:, 0]) <= 0 or np.ptp(p[:, 1]) <= 0:
        return None
    return p.tolist()


def _instance(iid, name, polygon, score):
    p = np.asarray(polygon)
    return dict(id=iid, class_name=name, score=float(score),
                xyxy=[*p.min(0).tolist(), *p.max(0).tolist()], polys=[polygon])


def response(out, identity, w, h, elapsed):
    # A missing grid is unknown, not evidence of zero needles. Keep the raw result for diagnostics.
    seen = out.get('fit') is not None
    count = int(out['count']) if seen else None
    cells = out.get('cells', [])
    polygons = [(c, _polygon(c.get('box'), w, h)) for c in cells]
    polygons = [(c, p) for c, p in polygons if p is not None]
    instances = []
    if seen and polygons:
        points = np.concatenate([p for _, p in polygons])
        x0, y0 = points.min(0).tolist()
        x1, y1 = points.max(0).tolist()
        box = _instance(0, 'needle_box', [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                        max(float(c['conf']) for c, _ in polygons))
        box['count'] = dict(value=count, source='framewise_visible', held=False, provisional=False)
        instances.append(box)
        for cell, polygon in polygons:
            if cell['state'] == 'needle':
                instances.append(_instance(int(cell['number']), 'needle', polygon, cell['conf']))
    return dict(schema=SCHEMA, model_id=MODEL_ID, frame_identity=identity,
                metadata=dict(coordinate_space='input_pixels', input_wh=[w, h],
                              needlebox=dict(count_mode='framewise_visible', grid_seen=seen,
                                             raw_count=int(out['count']), numbering_ok=bool(out.get('numbering_ok')),
                                             # Lattice slots with no detection. Not an occlusion measure: a covered
                                             # cell is normally read as class 0, like an empty one.
                                             cells_not_detected=sum(c.get('state') == 'not_visible' for c in cells),
                                             crop_source=out.get('src'), fit=out.get('fit'), cells=cells)),
                instances=instances, count=dict(value=count, kind='visible' if seen else 'unknown'),
                timings_ms=dict(engine_wall=elapsed), engine=dict(name='needlebox', version=VERSION))


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def send_json(self, status, value):
        body = json.dumps(value, allow_nan=False, separators=(',', ':')).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        if status == 503:
            self.send_header('Retry-After', '1')
        # Keep the transport stateless between requests, like the frame-wise model.
        self.send_header('Connection', 'close')
        self.end_headers()
        self.close_connection = True
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def error(self, status, code, detail=''):
        return self.send_json(status, dict(error=code, detail=detail[:300]))

    def do_GET(self):
        if self.path == '/models':
            return self.send_json(200, catalog())
        if self.path == '/health':
            return self.send_json(200, dict(schema=SCHEMA, ready=True, error=None, device=self.server.device,
                                           models={MODEL_ID: dict(ready=True, error=None)},
                                           version=VERSION, frames=self.server.frames,
                                           weights_sha256=MANIFEST['files'][WEIGHTS]['sha256']))
        return self.error(404, 'not_found')

    def do_POST(self):
        if self.path != '/infer':
            return self.error(404, 'not_found')
        if self.headers.get('X-Model-ID') != MODEL_ID:
            return self.error(400, 'unknown_model')
        identity = self.headers.get('X-Frame-Identity', '')
        try:
            w, h = int(self.headers['X-Frame-Width']), int(self.headers['X-Frame-Height'])
            size = int(self.headers['Content-Length'])
        except (ValueError, TypeError, KeyError):
            return self.error(400, 'bad_request', 'missing or invalid frame headers')
        if [w, h] not in ACCEPTS:
            return self.error(400, 'bad_frame_size')
        if not identity or len(identity) > 512 or not 0 < size <= MAX_FRAME or size != w * h * 3:
            return self.error(400, 'bad_request', 'expected identity and width*height*3 BGR bytes')
        # Drain the bounded upload before refusing it, so clients receive the 503
        # rather than a broken pipe while they are still writing the frame.
        self.connection.settimeout(30)
        try:
            body = self.rfile.read(size)
        except OSError:
            return self.error(400, 'bad_request', 'frame upload timed out')
        if len(body) != size:
            return self.error(400, 'bad_request', 'truncated frame')
        if not self.server.busy.acquire(blocking=False):
            return self.error(503, 'inference_busy')
        try:
            started = time.monotonic()
            frame = np.frombuffer(body, dtype=np.uint8).reshape(h, w, 3)
            out = self.server.counter.frame(frame)
            result = response(out, identity, w, h, (time.monotonic() - started) * 1000)
            self.send_json(200, result)
            self.server.frames += 1
        except Exception as exc:
            print(f'needlebox inference failed: {exc}', flush=True)
            self.error(500, 'inference_failed', str(exc))
        finally:
            self.server.busy.release()


def make_server(counter, port=8785, device='cpu', host='127.0.0.1'):
    if host not in ('127.0.0.1', 'localhost'):
        raise ValueError('needlebox engine must listen on IPv4 loopback')
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.counter, server.device = counter, device
    server.frames, server.busy = 0, threading.Lock()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--product', type=Path, default=Path(os.environ.get('NB_PRODUCT', ROOT / 'product')))
    parser.add_argument('--device', default=os.environ.get('NB_DEVICE', 'cuda:0'))
    parser.add_argument('--port', type=int, default=int(os.environ.get('NB_ENGINE_PORT', '8785')))
    args = parser.parse_args()
    import cv2
    import torch
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    counter = load_counter(args.product, args.device)
    # Exercise the model and postprocessor before advertising readiness.
    counter.frame(np.zeros((1080, 1920, 3), dtype=np.uint8))
    server = make_server(counter, args.port, args.device)
    print(f'{FULL_MODEL_ID} ready at http://127.0.0.1:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
