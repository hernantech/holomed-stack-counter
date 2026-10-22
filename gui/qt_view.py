"""qt_view.py - the view model of the Qt GUI: turns Pipeline.state() into the rows, strings and series the QML shows.

Every formatting and wording decision lives here (pure Python, no Qt), so the QML contains no script: it only binds to these
values. Colours are the Theme.qml palette, repeated here because Python hands them to the QML as data.
"""

ACCENT, WARN, BAD, MUTED, FAINT, TEXT = '#3fb6a8', '#e0a84a', '#e5736a', '#9a9da3', '#686b71', '#ecece9'
BAD_BG, QUIET_BG = '#3a2523', '#26282b'
MINP = ('0.05', '0.1', '0.2', '0.3', '0.5')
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
    if tg.get('masks') is False:
        return 'Segmentation is off. Turn it on in Layers.'
    if not tg.get('counter'):
        return 'The counter is off.'
    if not r:
        return 'Waiting for the first count.'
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
    return [row('App processor', f"{f(cpu)} % of {f(None if cpu is None else cpu / 100, 1)} cores"),
            row('App memory', f"{f(L.get('proc_rss_gb'), 2)} GB"),
            row('Machine processor', f"{f(L.get('sys_cpu_pct'))} % (performance {f(L.get('sys_cpu_p'))}, efficiency {f(L.get('sys_cpu_e'))})"),
            row('Machine memory', f"{f(used, 1)} of {f(tot)} GB, swap {f(L.get('swap_used_gb'), 1)} GB"),
            row('Graphics', f"{f(L.get('gpu_util_pct'))} %, {f(L.get('gpu_mem_gb'), 2)} GB"),
            row('Load average', f(load, 1), WARN if load is not None and load > 10 else TEXT)]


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


def select_state(st):
    """objectName -> the index its drop-down should show (the selection, not necessarily what is running yet)."""
    M = st.get('models') or {}
    mk, ct = M.get('mask') or {}, M.get('counter') or {}
    ids = [o['id'] for o in mk.get('options', [])]
    cids = [o['id'] for o in ct.get('options', [])]
    return dict(selMask=ids.index(mk['selected']) if mk.get('selected') in ids else -1,
                selCounter=cids.index(ct['selected']) if ct.get('selected') in cids else -1)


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
    return dict(maskNote=note, maskNoteTint=tint, counterNote=('Averaging ' + ', '.join(heads)) if heads else '',
                modelText=foot, modelTint=ftint)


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
    if r:
        age = r['age_s']
        update_text = f"{'Count' if r['counter'] else 'Masks'} updated {age:.0f} s ago, {(r['t_ms'].get('total') or 0) / 1000:.1f} s per update"
        update_tint = ACCENT if age < 12 else WARN if age < 30 else BAD
    else:
        update_text = 'Counter off' if not tg.get('counter') else 'Waiting for the first count'
        update_tint = FAINT
    return dict(statusText=status_text, statusTint=status_tint, sourceName=name, sourceDetail=detail,
                updateText=update_text, updateTint=update_tint, **model_notes(st))


def widget_state(st):
    """objectName -> the value its QML control should show (checked / active)."""
    tg, src = st.get('toggles') or {}, st.get('source') or {}
    kind, minp = src.get('kind'), str(tg.get('minp'))
    w = dict(tgCounter=bool(tg.get('counter')), tgMasks=bool(tg.get('masks')), tgInstances=bool(tg.get('instances')),
             tgOverlay=bool(tg.get('overlay')), tgBoxes=bool(tg.get('boxes')), tgPoints=bool(tg.get('points')),
             tgHeat=bool(tg.get('heat')), segCam102=kind == 'cam102', segCam129=kind == 'cam129', segFile=kind == 'file')
    for i, v in enumerate(MINP):
        w[f'pChip{i}'] = v == minp
    return w
