"""Reference engine for the holomed-engine/1 contract (stdlib only, no numpy/cv2).

One model, `ref_islands`: three fixed islands with per-island counts 5/8/1 and
an image count, whatever the frame shows. Tests inject faults through the
server's `behaviour` dict (it may be changed between requests):

    status, error, detail, retry_after  answer /infer with this error instead
    delay                                sleep this long inside /infer
    mutate(response, headers)            edit the response dict in place, or
                                         return a dict or raw bytes to send
    ready                                /health readiness (default True)

`vote` / `scene` (make_server or --vote) add the optional counting.vote and scene.polygon
blocks (spec 6.1) so the worker runs its multi-read vote over this model.

Run: python -m engines.reference.server --port 8799 [--vote]
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCHEMA = 'holomed-engine/1'
MODEL_ID = 'ref_islands'
CLASSES = ['forceps_stack', 'other']
ACCEPTS = [[1920, 1080]]
VOTE = dict(reads=3, interval_s=1.0, match=0.08, floor=1, fixed_sources=['fixed_other'], recheck=dict(equal=3, cap=9))
SCENE = dict(polygon=[[0.06, 0.04], [0.95, 0.05], [0.94, 0.97], [0.05, 0.96]])
MAX_FRAME = 3840 * 2160 * 3
# (class, score, box, count) in 1920x1080 input pixels.
ISLANDS = [('forceps_stack', .95, (300, 300, 600, 700), 5),
           ('forceps_stack', .9, (800, 250, 1150, 750), 8),
           ('other', .6, (1400, 400, 1600, 600), 1)]


def catalog(name, vote=None, scene=None, version='ref_1', actions=None):
    counting = dict(per_instance=True, image=True)
    if vote is not None:
        counting['vote'] = vote
    model = dict(id=MODEL_ID, label='Reference islands (fixed 5/8/1)', task='count',
                 input=dict(accepts=ACCEPTS, color='bgr8'), output=dict(grid_wh=[1920, 1080]),
                 classes=CLASSES, counting=counting, enabled=True, reason='', qualification='test fixture; not a model')
    if actions is not None:
        model['actions'] = actions
    if scene is not None:
        model['scene'] = scene
    return dict(schema=SCHEMA, engine=dict(name=name, version=version, source='engines/reference'), models=[model])


def islands(w, h):
    sx, sy = w / 1920, h / 1080
    rows = []
    for k, (name, score, (x0, y0, x1, y1), count) in enumerate(ISLANDS):
        x0, y0, x1, y1 = x0 * sx, y0 * sy, x1 * sx, y1 * sy
        cx, cy, dx, dy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 4, (y1 - y0) / 4
        # An octagon inside the box, so polygons differ from the box outline.
        poly = [[x0 + dx, y0], [x1 - dx, y0], [x1, y0 + dy], [x1, y1 - dy],
                [x1 - dx, y1], [x0 + dx, y1], [x0, y1 - dy], [x0, y0 + dy]]
        rows.append(dict(id=k, class_name=name, class_id=CLASSES.index(name), score=score, xyxy=[x0, y0, x1, y1],
                         polys=[poly], centre=[cx, cy], area=round((x1 - x0) * (y1 - y0) * .875, 1),
                         count=dict(value=count, source='fixed'), attrs=dict(fixture=True)))
    return rows


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def _send(self, status, body, headers=None):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):  # client gave up (e.g. bounded read)
            self.close_connection = True

    def _error(self, status, code, detail='', headers=None):
        self._send(status, dict(error=code, detail=detail[:300]), headers)

    def do_GET(self):
        server = self.server
        if self.path == '/models':
            return self._send(200, catalog(server.engine_name, server.vote, server.scene, server.version, server.actions))
        if self.path == '/health':
            ready = server.behaviour.get('ready', True)
            return self._send(200, dict(schema=SCHEMA, ready=ready, error=None if ready else 'warming up',
                                        process_alive=True, warmup_s=0.0, frames=server.frames, device='cpu',
                                        versions=dict(reference='1'), models={MODEL_ID: dict(ready=ready, error=None)},
                                        log_tail=[]))
        self._error(404, 'not_found')

    def do_POST(self):
        server, b = self.server, self.server.behaviour
        if self.path == '/action' and server.actions is not None:
            try:
                size = int(self.headers.get('Content-Length', '-1'))
                if not 0 <= size <= 16384:
                    raise ValueError('action size')
                body = json.loads(self.rfile.read(size))
            except (ValueError, TypeError):
                self.close_connection = True
                return self._error(400, 'bad_request')
            server.actions_received.append(dict(body=body, headers=dict(self.headers)))
            return self._send(200, b.get('action_reply') or dict(schema=SCHEMA, ok=True, message='done'))
        if self.path != '/infer':
            return self._error(404, 'not_found')
        try:
            size = int(self.headers.get('Content-Length', '-1'))
        except ValueError:
            size = -1
        if not 0 <= size <= MAX_FRAME:
            self.close_connection = True
            return self._error(400, 'bad_request', 'Content-Length missing or too large')
        body = self.rfile.read(size)
        if not server.busy.acquire(blocking=False):
            return self._error(503, 'inference_busy', headers={'Retry-After': '1'})
        try:
            if b.get('delay'):
                time.sleep(b['delay'])
            if b.get('status'):
                headers = {'Retry-After': str(b['retry_after'])} if 'retry_after' in b else None
                return self._error(b['status'], b.get('error', 'engine_error'), b.get('detail', ''), headers)
            model = self.headers.get('X-Model-ID')
            identity = self.headers.get('X-Frame-Identity', '')
            if model != MODEL_ID:
                return self._error(400, 'unknown_model', str(model))
            try:
                w, h = int(self.headers['X-Frame-Width']), int(self.headers['X-Frame-Height'])
            except (KeyError, TypeError, ValueError):
                return self._error(400, 'bad_request', 'frame size headers missing')
            if [w, h] not in ACCEPTS:
                return self._error(400, 'bad_frame_size', f'{w}x{h}')
            if len(body) != w * h * 3:
                return self._error(400, 'bad_request', 'body is not width*height*3 bytes')
            server.received.append(dict(headers=dict(self.headers.items()), body=body))
            del server.received[:-2]
            server.frames += 1
            inst = islands(w, h)
            response = dict(schema=SCHEMA, model_id=model, frame_identity=identity,
                            metadata=dict(coordinate_space='input_pixels', input_wh=[w, h], output_hw=[h, w], off_tray=0),
                            instances=inst, count=dict(value=sum(i['count']['value'] for i in inst), kind='single_read_sum'),
                            timings_ms=dict(engine_wall=1.0), engine=dict(name=server.engine_name, version=server.version))
            if b.get('mutate'):
                changed = b['mutate'](response, dict(self.headers.items()))
                response = response if changed is None else changed
            self._send(200, response)
        finally:
            server.busy.release()


def make_server(port=0, name='reference', behaviour=None, host='127.0.0.1', vote=None, scene=None, version='ref_1', actions=None):
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.engine_name, server.vote, server.scene, server.version = name, vote, scene, version
    server.behaviour = behaviour if behaviour is not None else {}
    server.busy = threading.Lock()
    server.frames = 0
    server.actions, server.actions_received = actions, []
    server.received = []  # the last two accepted /infer requests: headers + raw body
    return server


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--port', type=int, default=8799)
    ap.add_argument('--name', default='reference')
    ap.add_argument('--vote', action='store_true', help='advertise the 3-read vote and a scene polygon')
    a = ap.parse_args(argv)
    server = make_server(a.port, a.name, vote=VOTE if a.vote else None, scene=SCENE if a.vote else None)
    print(f'reference engine {a.name!r} on http://127.0.0.1:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
