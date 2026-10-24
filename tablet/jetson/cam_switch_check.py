#!/usr/bin/env python
"""cam_switch_check.py - switch the server's camera through the tablet link (cam102 -> cam129 -> cam102 by default) and count the
Orin's RTSP sessions to each camera every 0.1 s meanwhile (established TCP to port 554, from `ss`): at most one per camera at
any time is the rule. Prints the switch times, what the server reports on each camera, and the pile gate's records.

  python tablet/jetson/cam_switch_check.py HOST:PORT --token-file F [--hold 30] [--cams cam129,cam102]
"""
import argparse
import collections
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import link_check as LC  # noqa: E402

CAM_IP = {'cam102': '192.168.1.102', 'cam129': '192.168.1.129'}


def sessions():
    """{camera ip: established TCP connections from this machine to its port 554}."""
    out = subprocess.run(['ss', '-tnH', 'state', 'established', '( dport = :554 )'], capture_output=True, text=True).stdout
    n = collections.Counter()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 4:
            n[parts[3].rsplit(':', 1)[0]] += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('target')
    ap.add_argument('--token-file', required=True)
    ap.add_argument('--cams', default='cam129,cam102')
    ap.add_argument('--hold', type=float, default=30.0, help='seconds on each camera')
    a = ap.parse_args()
    host, port = a.target.rsplit(':', 1)
    c = LC.Client(host, int(port), token=open(a.token_file).read().strip())
    c.wait(lambda s: True, 15)
    peak, stop = collections.Counter(), threading.Event()

    def sample():
        while not stop.is_set():
            for ip, k in sessions().items():
                peak[ip] = max(peak[ip], k)
            time.sleep(0.1)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    print(f"start: {c.state['source']['label']}, sessions now {dict(sessions())}", flush=True)
    for cam in a.cams.split(','):
        n_lab = len(c.labels)
        t0 = time.monotonic()
        r = c.cmd('source', kind=cam)
        ok, _ = c.wait(lambda s, cam=cam: s['source']['kind'] == cam and s['source']['status'] == 'live', 40)
        dt_live = time.monotonic() - t0
        n0 = c.state.get('updates') or 0
        ok_u, dt_u = LC.updates_after(c, n0, 40)
        LC.check(r.get('ok') and ok, f'{cam}: live {dt_live:.1f} s after the command, first update {dt_u + dt_live:.1f} s after it')
        with c.cv:
            v0 = c.videos
        time.sleep(max(0.0, a.hold - (time.monotonic() - t0)))
        st = c.state
        src, res = st['source'], st.get('result') or {}
        LC.check(c.videos > v0, f"{cam}: video {c.videos - v0} AUs, source {src['label']} {src['fps']} fps, decode errors "
                                f"{src.get('decode_errors_total')}, update {res.get('t_ms', {}).get('total')} ms, sessions now {dict(sessions())}")
        for lab in list(c.labels)[n_lab:][-2:]:
            print(f"  labels seq {lab['seq']} ({lab.get('source')}): " + '; '.join(
                f"#{s.get('track')} shown {s.get('shown')} pool {s.get('pool')} rings {s.get('rings')} "
                f"{'skipped' if s.get('skipped') else ''}{' single' if s.get('single') else ''}" for s in lab['stacks']), flush=True)
    stop.set()
    th.join(1)
    pk = {cam: peak.get(ip, 0) for cam, ip in CAM_IP.items()}
    LC.check(all(v <= 1 for v in pk.values()), f'peak RTSP sessions per camera during the test: {pk}')
    c.p.close()
    print('CAM SWITCH ' + ('PASSED' if not LC.FAILS else f'FAILED: ' + '; '.join(LC.FAILS)), flush=True)
    sys.exit(1 if LC.FAILS else 0)


if __name__ == '__main__':
    main()
