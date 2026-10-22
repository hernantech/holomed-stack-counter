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
        rows += [row(p + 'CoLSR rings', f"{v['rings']} of {v['boxes']} boxes"), row(p + 'Quinn heads', v['set_quinn']),
                 row(p + 'Quentin heads', v['set_quentin']), row(p + 'Density map', v['dens_sum'])]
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


def runtime_rows(st):
    rt = st.get('runtime') or {}
    m, c = str(rt.get('masker')), rt.get('counter')
    rows = [row('Device', rt.get('device') or '–'),
            row('Segmentation', rt.get('masker') or '–', ACCENT if m.startswith('ready') else BAD if m == 'failed' else WARN),
            row('Counter', c or '–', ACCENT if c == 'ready' else BAD if c == 'failed' else WARN),
            row('Updates so far', st.get('updates', '–'))]
    if rt.get('error'):
        rows.append(row('Problem', str(rt['error'])[:200], BAD))
    return rows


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
                updateText=update_text, updateTint=update_tint)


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
