"""qt_view.py - the view model of the Qt GUI: turns Pipeline.state() into the rows, strings and series the QML shows.

Every formatting and wording decision lives here (pure Python, no Qt), so the QML contains no script: it only binds to these
values. Colours are the Theme.qml palette, repeated here because Python hands them to the QML as data.
"""

import os

ACCENT, WARN, BAD, MUTED, FAINT, TEXT = '#3fb6a8', '#e0a84a', '#e5736a', '#9a9da3', '#686b71', '#ecece9'
BAD_BG, QUIET_BG = '#3a2523', '#26282b'
MINP = ('0.05', '0.1', '0.2', '0.3', '0.5')
RES_CHIPS = ('1080p', '720p', '540p')          # == recorder.RES, in the order of the Record tab's chips
FPS_CHIPS = ('source', '24', '30')             # == recorder.FPS_MODES
CAMERAS = {'cam102': ('Wide view', '192.168.1.102'), 'cam129': ('Zoom', '192.168.1.129')}
MAX_RINGS = 40


def f(v, d=0):
    return '–' if v is None else f'{v:.{d}f}'


def row(label, value, tint=TEXT):
    return dict(label=label, value=str(value), tint=tint)


# ---------------------------------------------------------------------- Count tab
def stack_rows(st):
    """One entry per counted stack: the number, what it is made of, one plain-language state, and a ring per instrument."""
    r = st.get('result')
    out = []
    for x in (r['stacks'] if r else []):
        if x.get('skipped'):
            continue
        shown = x.get('shown')
        if x.get('occluded'):
            note, tint, bg = 'Obstructed, holding the last count', BAD, BAD_BG
        elif x.get('rebaseline'):
            note, tint, bg = 'Scene changed, counting afresh', WARN, QUIET_BG
        elif x.get('warmup'):
            note, tint, bg = 'First reading, still settling', MUTED, QUIET_BG
        else:
            note, tint, bg = '', MUTED, QUIET_BG
        rings = x.get('rings')
        out.append(dict(number='–' if shown is None else str(shown), numberTint=MUTED if x.get('occluded') else TEXT,
                        title=f"Stack {x['track']}",
                        detail=f"Raw reading {f(x.get('pool'), 2)}" + ('' if rings is None else f", {rings} rings found"),
                        note=note, noteTint=tint, noteBg=bg, noteVisible=bool(note),
                        ringCount=min(MAX_RINGS, shown or 0), ringTint=MUTED if x.get('occluded') else ACCENT))
    return out


def empty_note(st):
    """Shown when there is no counted stack."""
    tg, r = st.get('toggles') or {}, st.get('result')
    power = (st.get('power') or {}).get('state', 'running')
    if tg.get('masks') is False:
        return 'Segmentation is off. Turn it on in Layers.'
    if not tg.get('counter'):
        return 'The counter is off.'
    if not r:
        return {'paused': 'Paused. Press Run (Ctrl+P) to count.', 'off': 'The models are off. Press Run to load them.'}.get(power, 'Waiting for the first count.')
    return '' if any(not x.get('skipped') for x in r['stacks']) else 'No stack in view.'


def update_rows(st):
    r = st.get('result')
    if not r:
        return [row('Updated', 'not yet', MUTED)]
    t = r['t_ms']
    return [row('Updated', f"{r['age_s']:.0f} s ago"), row('Took', f"{(t.get('total') or 0) / 1000:.1f} s"),
            row('Mode', 'Counter' if r['counter'] else 'Masks only'), row('Instruments seen', r['n_inst'])]


def evidence_rows(st):
    r = st.get('result')
    vz = (r or {}).get('viz') or []
    rows = []
    for v in vz:
        p = f"Stack {v['track']}: " if len(vz) > 1 else ''
        rows += [row(p + 'CoLSR rings', f"{v['rings']} of {v['boxes']} boxes")]
        rows += [row(p + name, val) for name, val in (('Quinn heads', v['set_quinn']), ('Quentin heads', v['set_quentin'])) if val is not None]
        rows += [row(p + 'Density map', v['dens_sum'])]
    return rows or [row('', 'Nothing counted yet', MUTED)]


def classes_note(st):
    r = st.get('result')
    if not r or not r.get('classes'):
        return ''
    return 'Also in view: ' + ', '.join(f'{k} {v}' for k, v in r['classes'].items())


# ---------------------------------------------------------------------- System tab
def resource_rows(st):
    R = st.get('resources')
    if not R:
        return [row('Monitor', 'unavailable', WARN)]
    L = R.get('latest') or {}
    used, avail = L.get('sys_mem_used_gb'), L.get('sys_mem_avail_gb')
    tot = None if used is None or avail is None else used + avail
    cpu, load = L.get('proc_cpu_pct'), L.get('load1')
    rows = [row('App processor', f"{f(cpu)} % of {f(None if cpu is None else cpu / 100, 1)} cores"),
            row('App memory', f"{f(L.get('proc_rss_gb'), 2)} GB"),
            row('Machine processor', f"{f(L.get('sys_cpu_pct'))} % (performance {f(L.get('sys_cpu_p'))}, efficiency {f(L.get('sys_cpu_e'))})"),
            row('Machine memory', f"{f(used, 1)} of {f(tot)} GB, swap {f(L.get('swap_used_gb'), 1)} GB"),
            row('Graphics', f"{f(L.get('gpu_util_pct'))} %, {f(L.get('gpu_mem_gb'), 2)} GB"),
            row('Load average', f(load, 1), WARN if load is not None and load > 10 else TEXT)]
    rows += overlap_rows(st)
    rows += decoder_rows(st)
    return rows


def overlap_rows(st):
    """System tab: the overlap (next frame's masks during the CoLSR forward), the update period and the result latency."""
    o = st.get('overlap')
    if not o:
        return []
    if not o['on']:
        rows = [row('Overlap', 'off: the masks, then the count', MUTED)]
    else:
        rows = [row('Overlap', f"on: each frame's masks run beside {o['where']}"),
                row('Counts', f"{o['parallel']} in parallel, {o['sequential']} sequential"
                    + (f", {o['wasted']} early forwards unused (no stack)" if o['wasted'] else ''))]
        if o['forward_s']:
            rows.append(row('Forward / masks', f"{f(o['forward_s'], 2)} s / {f(o['masks_s'], 2)} s, waited {f(o['wait_s'], 2)} s"))
    rows += [row('Update period', f"{f(o['period_s'], 2)} s" if o['period_s'] else '–'),
             row('Result latency', f"{f(o['latency_s'], 2)} s from frame capture (max {f(o['latency_max_s'], 2)} s)" if o['latency_s'] else '–')]
    return rows


def decoder_rows(st):
    """A camera's decoder health (System tab): frames per second out of ffmpeg, where the 4K -> 1080p scaling runs, decode
    errors (broken GOPs) and unplanned restarts. Nothing for a file or no source."""
    src = st.get('source') or {}
    if src.get('hw_scale') is None:
        return []
    fps, nom = src.get('decode_fps'), src.get('nominal_fps') or 0
    errs, total, restarts = src.get('decode_errors') or 0, src.get('decode_errors_total') or 0, src.get('restarts') or 0
    slow = fps is not None and nom and fps < 0.75 * nom
    rows = [row('Decoder', ('measuring…' if fps is None else f"{fps:.1f} of {nom:g} fps") + f", scaled on the {'GPU' if src.get('hw_scale') else 'CPU'}",
                WARN if slow else TEXT)]
    if total or restarts:
        rows.append(row('Stream health', f"{errs} decode errors this session, {total} in all, {restarts} unplanned restart{'s' if restarts != 1 else ''}",
                        WARN if errs else MUTED))
    return rows


def tablet_rows(st):
    """System tab: the tablet link (--tablet): where a tablet connects, the pairing code, the certificate, who is connected."""
    T = st.get('tablet')
    if not T:
        return []
    port, addrs = T.get('port'), T.get('addresses') or []
    code = T.get('code') or ''
    rows = [row('Connect to', ', '.join(f'{a}:{port}' for a in addrs) or f"{T.get('host')}:{port}"),
            row('Pairing code', f'{code[:3]} {code[3:]}' if code else '–', ACCENT),
            row('Certificate', (T.get('fingerprint') or '')[:23] + '…', MUTED),
            row('Paired tablets', T.get('paired', 0), MUTED)]
    for c in T.get('clients') or []:
        rows.append(row(c.get('name') or 'Tablet', f"{f(c.get('video_fps'))} fps video, {c.get('dropped') or 0} dropped, "
                                                  f"connected {fmt_elapsed(c.get('since_s'))}"))
    E = T.get('encoder') or {}
    if E.get('error'):
        rows.append(row('Encoder', str(E['error'])[:120], BAD))
    return rows


def active_mask(st):
    mk = (st.get('models') or {}).get('mask') or {}
    return next((o for o in mk.get('options', []) if o['id'] == mk.get('active')), None)


def runtime_rows(st):
    """The Models tab's 'Running now' list: the active mask model and counter, how they loaded, and any problem."""
    rt, M = st.get('runtime') or {}, st.get('models') or {}
    m, c = str(rt.get('masker')), rt.get('counter')
    mk, ct, act = M.get('mask') or {}, M.get('counter') or {}, active_mask(st)
    rows = [row('Device', rt.get('device') or '–'),
            row('Segmentation', rt.get('masker') or '–', ACCENT if m.startswith('ready') else BAD if m == 'failed' else WARN)]
    if act:
        rows += [row('Mask model', act['id']), row('Resolution', f"{act['res']} px"),
                 row('Classes', ', '.join(act['classes']) if len(act['classes']) < 4 else f"{len(act['classes'])} classes"),
                 row('Threshold', act['tau']),
                 row('Loaded in', f"{f(act['load_s'], 1)} s, first run {f(act['warm_s'], 1)} s")]
    ld = next((o for o in mk.get('options', []) if o['state'] == 'loading'), None)
    if ld:
        rows.append(row('Loading', f"{ld['id']}, {f(ld.get('loading_s'), 0)} s so far", WARN))
    rows += [row('Counter', c or '–', ACCENT if c == 'ready' else BAD if c == 'failed' else WARN),
             row('Heads averaged', ct.get('label') or '–'), row('Updates so far', st.get('updates', '–'))]
    if rt.get('threads'):
        rows.append(row('Threads', rt['threads']))
    sw = M.get('last_switch')
    if sw:
        took = 'loading…' if sw.get('active_ms') is None else f"active after {sw['active_ms']:.0f} ms"
        rows.append(row('Last switch', f"{sw['kind']} to {sw['id']}, {took}, {sw['ago_s']:.0f} s ago"))
    if mk.get('error'):
        rows.append(row('Load failed', str(mk['error'])[:200], BAD))
    elif rt.get('error'):
        rows.append(row('Problem', str(rt['error'])[:200], BAD))
    return rows


# ---------------------------------------------------------------------- the two selectors
def mask_option_note(o, active=False):
    """One line under a mask model: why it is disabled, or its resolution, classes, threshold and load state."""
    if not o['enabled']:
        r = o['reason']
        if r.startswith('file missing: '):
            r = 'Not exported yet: …/' + '/'.join(r[len('file missing: '):].split('/')[-2:])
        return r[0].upper() + r[1:]
    bits = [f"{o['res']} px", 'one class' if len(o['classes']) == 1 else f"{len(o['classes'])} classes", f"threshold {o['tau']}"]
    if o.get('deployable') is False:
        bits.append('research checkpoint')
    if o['state'] == 'loading':
        bits.append('loading…')
    elif o['state'] == 'failed':
        bits.append('last load failed')
    elif o.get('cached') and not active:
        bits.append('loaded, switches at once')
    return ', '.join(bits[:3]) + ''.join(' · ' + b for b in bits[3:])


def mask_options(st):
    mk = (st.get('models') or {}).get('mask') or {}
    return [dict(optLabel=o['label'], optOk=bool(o['enabled']), optTint=TEXT if o['enabled'] else FAINT, optNote=mask_option_note(o, o['id'] == mk.get('active')),
                 optNoteVisible=True, optActive=o['id'] == mk.get('active')) for o in mk.get('options', [])]


def counter_options(st):
    ct = (st.get('models') or {}).get('counter') or {}
    return [dict(optLabel=o['label'], optOk=True, optTint=TEXT, optNote=', '.join(o['heads']) if len(o['heads']) < 6 else 'all six heads',
                 optNoteVisible=True, optActive=o['id'] == ct.get('selected')) for o in ct.get('options', [])]


def device_options(st):
    dv = (st.get('models') or {}).get('device') or {}
    return [dict(optLabel=o['label'], optOk=o.get('available') is not False, optTint=TEXT if o.get('available') is not False else FAINT,
                 optNote=o['note'] if o.get('available') is not False else f"Not available here: {o.get('reason') or 'no Metal GPU'}",
                 optNoteVisible=True, optActive=o['id'] == dv.get('running')) for o in dv.get('options', [])]


def device_note(st):
    """The line under the device drop-down: what the counter runs on, a switch in progress, or why metal fell back."""
    dv = (st.get('models') or {}).get('device') or {}
    sel, run = dv.get('selected'), dv.get('running')
    label = {o['id']: o['label'] for o in dv.get('options', [])}
    if dv.get('note'):
        return dv['note'][0].upper() + dv['note'][1:], WARN
    if run is None:
        return (f"The counter loads on the {label.get(sel, sel)} with the first count.", FAINT)
    if run != sel:
        return f"Moving the counter to the {label.get(sel, sel)}… the video keeps playing.", WARN
    warm = f", GPU warm-up {f(dv['warm_up_s'], 1)} s" if dv.get('warm_up_s') is not None else ''
    return (f"Running on the {label.get(run, run)}{warm}." + (" CoLSR's forward is on the GPU; the rest stays on the CPU within the "
            "thread budget." if run == 'metal' else '')), FAINT


def select_state(st):
    """objectName -> the index its drop-down should show (the selection, not necessarily what is running yet)."""
    M = st.get('models') or {}
    mk, ct, dv = M.get('mask') or {}, M.get('counter') or {}, M.get('device') or {}
    ids = [o['id'] for o in mk.get('options', [])]
    cids = [o['id'] for o in ct.get('options', [])]
    dids = [o['id'] for o in dv.get('options', [])]
    return dict(selMask=ids.index(mk['selected']) if mk.get('selected') in ids else -1,
                selCounter=cids.index(ct['selected']) if ct.get('selected') in cids else -1,
                selDevice=dids.index(dv['selected']) if dv.get('selected') in dids else -1)


def model_notes(st):
    """Texts under the two drop-downs and in the footer."""
    M = st.get('models') or {}
    mk, ct = M.get('mask') or {}, M.get('counter') or {}
    opts = {o['id']: o for o in mk.get('options', [])}
    act, sel = opts.get(mk.get('active')), opts.get(mk.get('selected'))
    ld = next((o for o in opts.values() if o['state'] == 'loading'), None)
    if mk.get('error'):
        note, tint = f"Could not load: {str(mk['error'])[:160]}", BAD
    elif ld:
        note, tint = f"Loading {ld['id']}… {f(ld.get('loading_s'), 0)} s. {act['id'] + ' keeps running.' if act else ''}", WARN
    elif act:
        note, tint = f"Running {act['id']}: {mask_option_note(act, True)}. Loaded in {f(act['load_s'], 1)} s.", FAINT
    else:
        note, tint = 'Loading the first mask model…', WARN
    short = next((o.get('short') for o in ct.get('options', []) if o['id'] == ct.get('selected')), '') or ''
    if ld:
        foot, ftint = f"Loading {ld['id']}…  ·  {short}", WARN
    elif mk.get('error'):
        foot, ftint = f"Mask model failed to load  ·  {short}", BAD
    else:
        foot, ftint = (f"Masks: {act['id']}  ·  Counter: {short}" if act else 'Loading the mask model…'), MUTED
    heads = ct.get('heads') or []
    dnote, dtint = device_note(st)
    return dict(maskNote=note, maskNoteTint=tint, counterNote=('Averaging ' + ', '.join(heads)) if heads else '',
                deviceNote=dnote, deviceNoteTint=dtint, modelText=foot, modelTint=ftint)


def sparklines(st):
    """[(name, label, value text, times, values, marks, colour, fixed max)] for the four resource plots."""
    R = st.get('resources')
    if not R:
        return []
    L, H, M = R.get('latest') or {}, R['history'], R['marks']
    return [('spCpu', 'App processor', f"{f(L.get('proc_cpu_pct'))} %", H['t'], H['proc_cpu_pct'], M, ACCENT, 0.0),
            ('spRam', 'App memory', f"{f(L.get('proc_rss_gb'), 2)} GB", H['t'], H['proc_rss_gb'], M, MUTED, 0.0),
            ('spMcpu', 'Machine processor', f"{f(L.get('sys_cpu_pct'))} %", H['t'], H['sys_cpu_pct'], M, MUTED, 100.0),
            ('spGpu', 'Graphics', f"{f(L.get('gpu_util_pct'))} %", H['t'], H['gpu_util_pct'], M, MUTED, 100.0)]


# ---------------------------------------------------------------------- recording
def fmt_size(b):
    b = b or 0
    return f'{b / 2 ** 30:.2f} GB' if b >= 2 ** 30 else f'{b / 2 ** 20:.0f} MB'


def fmt_elapsed(s):
    s = int(s or 0)
    return f'{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}' if s >= 3600 else f'{s // 60}:{s % 60:02d}'


def rec_sizes(R):
    """'raw 410 MB · video 12 MB · labels 0.2 MB' from a session's sizes."""
    sz = R.get('sizes') or {}
    bits = [(k, sz[k]) for k in ('raw', 'video', 'labels') if k in sz]
    return ' · '.join(f'{k} {fmt_size(v) if v >= 2 ** 20 else f"{v / 1024:.0f} KB"}' for k, v in bits)


def rec_chrome(st):
    """The header's Record / Stop button, the red dot and the running time and sizes next to it; the 'Source' chip's label."""
    R = st.get('recording') or {}
    on = bool(R.get('on'))
    status = f"{fmt_elapsed(R.get('elapsed_s'))} · {rec_sizes(R)}" if on else ''
    sf = R.get('src_fps')
    return dict(recText='Stop' if on else 'Record', recOn=on, recStatus=status, recTint=BAD if on else FAINT,
                recSourceFps=f'Source · {sf:g}' if sf else 'Source')


def rec_what(R):
    """'the camera stream, the labels and the labelled video (720p, 20 fps)' for a running recording."""
    bits = []
    if R.get('raw_wanted'):
        bits.append('the camera stream')
    bits.append('the labels')
    if R.get('res'):
        bits.append(f"the labelled video ({R['res']}, {R.get('fps')} fps)")
    return ', '.join(bits[:-1]) + (' and ' if len(bits) > 1 else '') + bits[-1]


def rec_note(st):
    """One line of status for the Record tab (text, tint)."""
    R = st.get('recording') or {}
    if R.get('on'):
        if R.get('raw_wanted') and R.get('raw_error'):
            return f"Recording {rec_what(R)}. The camera stream reconnected: {str(R['raw_error'])[:100]}", WARN
        tail = '' if R.get('kind') in CAMERAS else ' The input file is the raw.'
        return f"Recording {rec_what(R)}.{tail}", ACCENT
    if R.get('error'):
        return f"Stopped: {str(R['error'])[:160]}", BAD
    return 'Not recording. Press Record (Ctrl+R). A source switch starts a new folder.', MUTED


def rec_rows(st):
    """Record tab: the running recording's numbers, else the last one's."""
    R = st.get('recording') or {}
    L = R if R.get('on') else R.get('last')
    if not L:
        be = R.get('backend')
        return [row('Video encoder', {'ffmpeg': 'ffmpeg, Apple hardware H.264', 'cv2': 'AVFoundation (no ffmpeg found)'}.get(be, 'none available'),
                    TEXT if be == 'ffmpeg' else WARN)]
    sz = L.get('sizes') or {}
    rows = [] if R.get('on') else [row('Last recording', os.path.basename(L['dir']))]
    rows.append(row('Length', fmt_elapsed(L.get('elapsed_s'))))
    if L.get('raw_wanted'):
        s = L.get('stream') or {}
        what = f"{s.get('codec_name', '?')} {s.get('width', '?')}x{s.get('height', '?')}" if s else 'as sent'
        parts = f", {L['raw_parts']} parts" if (L.get('raw_parts') or 0) > 1 else ''
        state = '' if L.get('raw_on') or not R.get('on') else ', stopped'
        rows.append(row('Camera stream', f"{what}, {fmt_size(sz.get('raw'))}{parts}{state}", WARN if state else TEXT))
        if L.get('restart_gap_s') is not None:
            rows.append(row('Restart hitch', f"{L['restart_gap_s']:.1f} s without video"))
    rows.append(row('Labels', f"{L.get('labels', 0)} updates, {(sz.get('labels') or 0) / 1024:.0f} KB"))
    if L.get('res'):
        rows.append(row('Labelled video', f"{L.get('frames', 0)} frames at {L.get('fps')} fps, {L.get('repeated', 0)} repeated, "
                        f"{L.get('dropped', 0)} dropped, {fmt_size(sz.get('video'))}"
                        + (f", {L['gaps']} gap{'s' if L['gaps'] != 1 else ''} cut" if L.get('gaps') else '')))
        if L.get('ms_per_frame') is not None:
            rows.append(row('Cost', f"{L['ms_per_frame']:.1f} ms per frame on the recorder thread"))
        rows.append(row('Video encoder', L.get('encoder') or '–'))
    if L.get('error'):
        rows.append(row('Problem', str(L['error'])[:200], BAD))
    return rows


def rec_files(st):
    """The folder and the files of the running / last recording."""
    R = st.get('recording') or {}
    L = R if R.get('on') else R.get('last') or {}
    F = L.get('files') or {}
    lines = [f"Folder: {L.get('dir') or R.get('dir', '')}"]
    raw = F.get('raw')
    if raw:
        lines.append('Camera stream: ' + ', '.join(os.path.basename(p) for p in raw))
    for key, name in (('labels', 'Labels'), ('video', 'Labelled video')):
        if key in F:
            lines.append(f'{name}: {os.path.basename(F[key])}')
    return '\n'.join(lines)


# ---------------------------------------------------------------------- the power switch
def power_chrome(st):
    """The text next to the Run / Pause / Off control (empty while simply running) and its colour."""
    P = st.get('power') or {}
    state, since = P.get('state', 'running'), P.get('since_s') or 0
    if state == 'paused':
        return dict(powerText='Paused: models in memory, no counting', powerTint=WARN)
    if state == 'off':
        if P.get('unload_s') is None:                     # the worker unloads once the update in flight is done (up to one update)
            return dict(powerText='Turning the models off after the update in flight…', powerTint=WARN)
        freed = (P.get('rss_before_gb') or 0) - (P.get('rss_after_gb') or 0)
        return dict(powerText='Models off' + (f', {freed:.1f} GB freed' if P.get('rss_after_gb') is not None and freed > 0.05 else ''), powerTint=MUTED)
    if P.get('loading'):
        return dict(powerText=f'Loading models… {since:.0f} s', powerTint=WARN)
    if P.get('pending') == 'resume':
        return dict(powerText='Resuming…', powerTint=ACCENT)
    if P.get('first_update_s') is not None and since < 20:
        what = 'reloaded' if P.get('load_s') is not None else 'resumed'
        return dict(powerText=f"Counting again {P['first_update_s']:.1f} s after {what}", powerTint=ACCENT)
    return dict(powerText='', powerTint=FAINT)


# ---------------------------------------------------------------------- header and footer
def chrome(st):
    """Texts and colours for the header status and the footer."""
    src, tg, r = st.get('source') or {}, st.get('toggles') or {}, st.get('result')
    status, kind = src.get('status') or 'none', src.get('kind')
    if status == 'live':
        status_text, status_tint = f"Live, {(src.get('fps') or 0):.0f} frames a second", ACCENT
    elif status in ('connecting', 'reconnecting', 'starting', 'tunnel down'):
        status_text, status_tint = {'tunnel down': 'Reconnecting to the site network'}.get(status, status.capitalize() + '…'), WARN
    elif status == 'none':
        status_text, status_tint = 'No source', FAINT
    else:
        status_text, status_tint = status.capitalize(), BAD
    if kind in CAMERAS:
        name, detail = CAMERAS[kind]
    else:
        name = (src.get('label') or 'No source').split(':', 1)[-1]
        detail = ''
    power = (st.get('power') or {}).get('state', 'running')
    if r:
        age = r['age_s']
        update_text = f"{'Count' if r['counter'] else 'Masks'} updated {age:.0f} s ago, {(r['t_ms'].get('total') or 0) / 1000:.1f} s per update"
        update_tint = ACCENT if age < 12 else WARN if age < 30 else BAD
        if power != 'running':
            update_text, update_tint = f"{'Paused' if power == 'paused' else 'Off'}, last count {age:.0f} s ago", MUTED
    else:
        update_text = 'Counter off' if not tg.get('counter') else 'Waiting for the first count'
        if power != 'running':
            update_text = 'Paused' if power == 'paused' else 'Models off'
        update_tint = FAINT
    note, note_tint = rec_note(st)
    if (st.get('relay') or {}).get('fallback'):
        status_text, status_tint = status_text + ' · relay failed, reading the camera directly', BAD
    return dict(statusText=status_text, statusTint=status_tint, sourceName=name, sourceDetail=detail, tabletVisible=bool(st.get('tablet')),
                updateText=update_text, updateTint=update_tint, recNote=note, recNoteTint=note_tint, recFiles=rec_files(st),
                **model_notes(st), **rec_chrome(st), **power_chrome(st), **relay_chrome(st))


# ---------------------------------------------------------------------- the relay (System tab, "Forward to clients")
RELAY_ROWS = 4          # cam102, cam102_sub, cam129, cam129_sub: fixed rows with a Copy button each (Backend.copy_relay)


def relay_chrome(st):
    """Status line, tint, and the four client URLs with their reader counts."""
    R = st.get('relay') or {}
    on = bool(R.get('on'))
    n = R.get('readers') or 0
    if R.get('pending'):
        status, tint = ('Starting the relay…' if R['pending'] == 'starting' else 'Stopping the relay…'), WARN
    elif R.get('fallback'):
        status, tint = f"Relay failed, this app reads the camera directly (one session, as with the option off); clients get nothing. {R.get('error') or ''}", BAD
    elif R.get('error'):
        status, tint = f"Relay: {R['error']}", BAD
    elif on:
        status = f"Serving on {R.get('host')}:{R.get('port')} ({ {'localhost': 'this Mac only', 'tailscale': 'Tailscale', 'all': 'every interface'}.get(R.get('bind'), R.get('bind'))}), " \
                 f"{n} reader{'s' if n != 1 else ''} connected; this app reads its camera through it"
        tint = WARN if R.get('warning') else ACCENT
        if R.get('warning'):
            status += f". {R['warning'][0].upper()}{R['warning'][1:]}"
    elif not R.get('available'):
        status, tint = 'Unavailable: mediamtx not found (brew install mediamtx; the packaged app bundles it)', MUTED
    else:
        status, tint = f"Off. Clients log in with the user and password in {R.get('auth_file')}", MUTED
    out = dict(relayStatus=status, relayTint=tint, relayOn=on)
    paths = R.get('paths') or []
    for i in range(RELAY_ROWS):
        p = paths[i] if i < len(paths) else None
        out[f'relayUrl{i}'] = (p.get('url') or '') if p and on else ''
        out[f'relayNote{i}'] = (f"{p['readers']} reader{'s' if p['readers'] != 1 else ''}" + (', pulling' if p.get('ready') else '')) if p and on else ''
    return out


def widget_state(st):
    """objectName -> the value its QML control should show (checked / active)."""
    tg, src, R = st.get('toggles') or {}, st.get('source') or {}, st.get('recording') or {}
    kind, minp = src.get('kind'), str(tg.get('minp'))
    power = (st.get('power') or {}).get('state', 'running')
    w = dict(tgCounter=bool(tg.get('counter')), tgMasks=bool(tg.get('masks')), tgInstances=bool(tg.get('instances')),
             tgOverlay=bool(tg.get('overlay')), tgBoxes=bool(tg.get('boxes')), tgPoints=bool(tg.get('points')),
             tgHeat=bool(tg.get('heat')), segCam102=kind == 'cam102', segCam129=kind == 'cam129', segFile=kind == 'file',
             tgRecRaw=bool(R.get('raw', True)), tgRecVideo=bool(R.get('video')),
             pwRun=power == 'running', pwPause=power == 'paused', pwOff=power == 'off')
    RL = st.get('relay') or {}
    w.update(tgRelay=bool(RL.get('on') or RL.get('pending') == 'starting'), rbLocal=RL.get('bind') == 'localhost',
             rbTailscale=RL.get('bind') == 'tailscale', rbAll=RL.get('bind') == 'all')
    for i, v in enumerate(MINP):
        w[f'pChip{i}'] = v == minp
    for i, v in enumerate(RES_CHIPS):
        w[f'rChip{i}'] = v == R.get('res')
    for i, v in enumerate(FPS_CHIPS):
        w[f'fChip{i}'] = v == str(R.get('fps_mode'))
    return w
