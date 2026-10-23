#!/usr/bin/env python
"""tegra_summary.py - summarise a `sudo tegrastats --interval 500 --logfile X` log (JetPack 5 line format).

  python tegra_summary.py LOG [LOG ...]   -> JSON per log: n samples, GR3D % mean/max, rails mW mean/max (VDD_GPU_SOC,
  VDD_CPU_CV, VIN_SYS_5V0, VDDQ_VDD2_1V8AO, sum), RAM MB max, GPU temp max. 'active' = samples with GR3D > 0 % after the
  first one (the load phase), so model-load idle at the start does not dilute the means.
"""
import json, re, sys

RAILS = ('VDD_GPU_SOC', 'VDD_CPU_CV', 'VIN_SYS_5V0', 'VDDQ_VDD2_1V8AO')


def parse(p):
    out = []
    for l in open(p):
        g = re.search(r'GR3D_FREQ (\d+)%', l)
        ram = re.search(r'RAM (\d+)/(\d+)MB', l)
        if not g:
            continue
        r = dict(gr3d=int(g.group(1)), ram=int(ram.group(1)) if ram else None)
        for k in RAILS:
            m = re.search(rf'{k} (\d+)mW', l)
            r[k] = int(m.group(1)) if m else None
        t = re.search(r'gpu@([\d.]+)C', l, re.I)
        r['gpu_c'] = float(t.group(1)) if t else None
        out.append(r)
    return out


def summ(rows):
    import statistics as st
    act = [r for r in rows[1:] if r['gr3d'] > 0] or rows
    S = dict(n=len(rows), n_active=len(act), gr3d_mean=round(st.mean(r['gr3d'] for r in act), 1), gr3d_max=max(r['gr3d'] for r in rows),
             ram_mb_max=max((r['ram'] or 0) for r in rows), gpu_c_max=max((r['gpu_c'] or 0) for r in rows))
    for k in RAILS:
        v = [r[k] for r in act if r[k] is not None]
        if v:
            S[f'{k}_mw_mean'], S[f'{k}_mw_max'] = round(st.mean(v)), max(v)
    s = [sum(r[k] for k in RAILS if r[k] is not None) for r in act]
    S['sum4_mw_mean'], S['sum4_mw_max'] = round(st.mean(s)), max(s)
    return S


if __name__ == '__main__':
    print(json.dumps({p: summ(parse(p)) for p in sys.argv[1:]}, indent=1))
