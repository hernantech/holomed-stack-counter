#!/usr/bin/env python
"""app.py - local web GUI: live PTZ camera feed (or a local file) + the pool v1 stack counter overlay.

  mac/gui/run_gui.sh [--source cam102|cam129|file:<path>|none] [--port 8765] [--no-open]

Flask serves an MJPEG stream plus a control page on 127.0.0.1. Frames come from an ffmpeg subprocess (VideoToolbox decode),
counting runs on a background worker on the newest frame. View only: no PTZ / zoom / focus / settings commands are sent.
"""
import argparse
import os
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MAC = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, MAC)        # macshim
os.environ.setdefault('PYTHONNOUSERSITE', '1')

from flask import Flask, Response, jsonify, request, send_from_directory  # noqa: E402

import pipeline as P  # noqa: E402
import recorder as REC  # noqa: E402
import sources as S  # noqa: E402


def make_app(pl):
    app = Flask(__name__, static_folder=None)

    @app.get('/')
    def index():
        return send_from_directory(HERE, 'index.html')

    @app.get('/favicon.ico')
    def favicon():
        return '', 204

    @app.get('/stream.mjpg')
    def stream():
        return Response(pl.mjpeg(), mimetype='multipart/x-mixed-replace; boundary=frame',
                        headers={'Cache-Control': 'no-store'})

    @app.get('/api/state')
    def state():
        return jsonify(pl.state())

    @app.post('/api/source')
    def source():
        j = request.get_json(force=True)
        kind = j.get('kind')
        if kind not in (*S.CAMS, 'file', 'none'):
            return jsonify(error=f'bad source {kind!r}'), 400
        if kind == 'file':
            path = os.path.abspath(os.path.expanduser(j.get('path', '')))
            if not os.path.exists(path):
                return jsonify(error=f'not found: {path}'), 400
            pl.set_source('file', path)
        else:
            pl.set_source(kind)
        return jsonify(ok=True)

    @app.post('/api/toggle')
    def toggle():
        j = request.get_json(force=True)
        pl.toggle(**{k: j[k] for k in ('counter', 'masks', 'overlay', 'instances', 'boxes', 'points', 'heat', 'minp') if k in j})
        return jsonify(ok=True)

    @app.post('/api/select')
    def select():
        """{mask: <registry id>, counter: <counter id>, device: cpu|metal}: any of them. A mask model loads in the background and a
        device switch reloads the counter in the worker (both return at once)."""
        j = request.get_json(force=True)
        try:
            if j.get('mask') is not None:
                pl.set_mask_model(str(j['mask']))
            if j.get('counter') is not None:
                pl.set_counter(str(j['counter']))
            if j.get('device') is not None:
                pl.set_device(str(j['device']))
        except ValueError as e:
            return jsonify(error=str(e)), 400
        return jsonify(ok=True, switch=pl.switch)

    @app.get('/api/models')
    def models():
        return jsonify(pl.models_state())

    @app.post('/api/power')
    def power():
        """{state: 'running'|'paused'|'off'}: the power switch (paused = models in RAM, no inference; off = unloaded)."""
        j = request.get_json(force=True)
        try:
            pl.set_power(str(j.get('state')))
        except ValueError as e:
            return jsonify(error=str(e)), 400
        return jsonify(ok=True, power=pl.state()['power'])

    @app.post('/api/relay')
    def relay():
        """{on: bool, bind: 'localhost'|'tailscale'|'all', port: int}: the "Forward to clients" relay (mac/gui/relay.py). Returns
        at once; `relay` in /api/state shows pending / on / error and the client URLs."""
        j = request.get_json(force=True)
        try:
            pl.set_relay(j.get('on'), bind=j.get('bind'), port=j.get('port'))
        except ValueError as e:
            return jsonify(error=str(e)), 400
        return jsonify(ok=True, relay=pl.relay.status())

    @app.post('/api/snapshot')
    def snapshot():
        try:
            return jsonify(pl.snapshot())
        except Exception as e:
            return jsonify(error=str(e)), 400

    @app.post('/api/record')
    def record():
        """{on: bool, raw: bool, video: bool, res: '1080p'|'720p'|'540p', fps: 'source'|'24'|'30'}: any subset. Settings apply
        to the next recording (labels are always written); `on` starts / stops one for the current source. Returns the
        recorder's status (also in /api/state as `recording`)."""
        j = request.get_json(force=True)
        try:
            pl.record_config(**{k: j[k] for k in ('res', 'fps', 'raw', 'video') if k in j})
            if 'on' in j:
                pl.record(bool(j['on']))
        except (ValueError, REC.RecordError) as e:
            return jsonify(error=str(e), recording=pl.rec.status()), 400
        return jsonify(ok=True, recording=pl.rec.status())

    @app.get('/out/<path:name>')
    def out(name):
        return send_from_directory(P.OUT, name)

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--no-open', action='store_true', help="don't open the browser")
    P.add_args(ap)
    ap.add_argument('--stream-fps', type=float, default=15.0)
    ap.add_argument('--stream-w', type=int, default=1280, help='width of the MJPEG sent to the browser')
    a = ap.parse_args()

    pl = P.Pipeline(a)
    if a.source.startswith('file:'):
        pl.set_source('file', os.path.abspath(os.path.expanduser(a.source[5:])))   # absolute: macshim chdirs into the CoLSR repo
    elif a.source != 'none':
        pl.set_source(a.source)

    done = threading.Event()

    def bye(*_):
        done.set()
    signal.signal(signal.SIGINT, bye)
    signal.signal(signal.SIGTERM, bye)

    app = make_app(pl)
    import socket
    probe = socket.socket()
    try:
        probe.bind(('127.0.0.1', a.port))                # a busy port would only kill the server thread and leave a headless app behind
    except OSError as e:
        pl.shutdown()
        raise SystemExit(f'port {a.port} is in use ({e.strerror}): another instance? use --port')
    finally:
        probe.close()
    srv = threading.Thread(target=lambda: app.run(host='127.0.0.1', port=a.port, threaded=True, use_reloader=False), daemon=True)
    srv.start()
    url = f'http://127.0.0.1:{a.port}/'
    S.log(f'serving {url}  (Ctrl-C to quit)')
    if not a.no_open:
        subprocess.Popen(['open', url])
    done.wait()
    S.log('shutting down')
    summary = pl.shutdown()
    if summary:
        import resmon
        S.log(resmon.fmt(summary))
    time.sleep(0.3)
    S.cancel_forwards()
    os._exit(0)


if __name__ == '__main__':
    main()
