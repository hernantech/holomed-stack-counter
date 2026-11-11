#!/usr/bin/env python3
"""Replay Sean's recorded live frames through the engine API and compare with what his live app logged for the same frames."""
import glob, json, os, sys, time, urllib.request
import cv2
GATED_ONLY = len(sys.argv) > 1 and sys.argv[1] == 'gated'   # `replay.py gated`: only reads where live_loop dropped (GATED) an island
N = 10**9 if GATED_ONLY else int(sys.argv[1]) if len(sys.argv) > 1 else 12; R = os.path.expanduser(os.environ.get('TV_REPLAY_RUNS', '~/tv/runs'))
URL = os.environ.get('TV_ENGINE_URL', 'http://127.0.0.1:8781')   # container test: TV_ENGINE_URL=http://127.0.0.1:8782
stems = [os.path.basename(p)[:-5] for p in sorted(glob.glob(R + '/counts/*.json'), key=os.path.getmtime) if os.path.exists(f'{R}/count_frames/{os.path.basename(p)[:-5]}.png')
         and (not GATED_ONLY or '"GATED"' in open(p).read())][-N:]
ok_tot = ok_isl = n_isl = 0
for s in stems:
    ref = json.load(open(f'{R}/counts/{s}.json')); img = cv2.imread(f'{R}/count_frames/{s}.png'); h, w = img.shape[:2]
    req = urllib.request.Request(URL + '/infer', data=img.tobytes(), headers={'X-Model-ID': 'tv_h229a', 'X-Frame-Identity': s, 'X-Frame-Width': str(w), 'X-Frame-Height': str(h)})
    t = time.time(); got = json.load(urllib.request.urlopen(req, timeout=300)); dt = time.time() - t
    a = [o.get('count') for o in ref.get('orientation', [])]; b = [i['count']['value'] for i in got['instances']]
    na = [x.get('cls') for x in ref.get('namer_islands', [])]; nb = [i['attrs']['namer']['cls'] for i in got['instances']]
    same = a == b and ref.get('final') == got['count']['value']; ok_tot += same; n_isl += max(len(a), len(b)); ok_isl += sum(x == y for x, y in zip(a, b))
    print(f"{'MATCH' if same else 'DIFF '} {s}: sean {ref.get('final')} {a} | engine {got['count']['value']} {b} | namer same {na == nb} | {dt:.1f}s", flush=True)
print(f'== {ok_tot}/{len(stems)} frames identical; islands {ok_isl}/{n_isl} identical')
