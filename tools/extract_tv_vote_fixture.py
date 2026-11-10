"""Extract the vote parity fixture from a TrayVision run's history.json (run once; the fixture is committed).

    python tools/extract_tv_vote_fixture.py ~/work/holomed/trayvision_thor_20261109/tv/runs/history.json \
        tests/fixtures/tv_vote_history_20261109.json

Per final (kinds auto/snapshot): n_reads, total, and per island the measured values (`hinge_new_reads`), whether the
namer called it non-forceps (`nm_other`, the fixed "counts 1" rule), the shown count and the CHECK flag (`disagree`).
Per re-check: each island's value sequence and outcome. Centres are not in history.json, so matching is not covered.
"""
import json
import sys


def main(src, dst):
    history = json.load(open(src))
    finals = [dict(kind=x['kind'], n_reads=x['n_reads'], total=x['total'],
                   islands=[dict(h=[v for v in (e.get('hinge_new_reads') or []) if v is not None],
                                 fixed=bool(e.get('nm_other')), shown=e['shown'], check=bool(e.get('disagree')))
                            for e in x['islands']])
              for x in history if x.get('kind') in ('auto', 'snapshot')]
    rechecks = [dict(why=x['why'], extra_reads=x['extra_reads'], islands=[dict(reads=i['reads'], final=i['final']) for i in x['islands']])
                for x in history if x.get('kind') == 'recheck']
    out = dict(source='trayvision_thor_20261109/tv/runs/history.json (TrayVision 0.5.1 live run 2026-11-09)',
               finals=finals, rechecks=rechecks)
    with open(dst, 'w') as f:
        json.dump(out, f, separators=(',', ':'))
        f.write('\n')
    print(f'{len(finals)} finals, {sum(len(f["islands"]) for f in finals)} islands, '
          f'{len(rechecks)} re-checks, {sum(len(r["islands"]) for r in rechecks)} re-check islands -> {dst}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
