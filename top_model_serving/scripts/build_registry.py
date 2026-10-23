"""registry.json for the model selector (deployment/mac_select/modelzoo.py) from the smoke / export / ORT-1.16.3 / bench JSONs.

  python build_registry.py      -> top_model_serving/registry.json  (+ prints a summary table)

Entry contract (modelzoo._entry): id, label, path (relative to this folder), res, classes, cls_cols, tau, kind, deployable, sha256,
group, note; everything else is kept as `extra`. NOTE modelzoo disables every id starting with 'z1' (pipeline not supported), so the
Z1 global checkpoints (= T1s run1 fold models, fine standalone) are listed as t1s_run1_L*; only the specialists / pipelines keep 'z1'.
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_lib as S

RID = {'z1_global_L1': 't1s_run1_L1', 'z1_global_L2': 't1s_run1_L2'}
ORDER = ['t1s_all', 't1s_all_nop1_3k', 'k1_r1296_L1', 'k1_r1296_L2', 'ctrl3k_L1', 'ctrl3k_L2', 'z1_global_L1', 'z1_global_L2',
         'z1_spec_L1', 'z1_spec_L2']
NOTE = {
    't1s_all': 'Currently deployed segcls model (T1s-all, 6k steps, all 7 Mayo clips). The deployable one.',
    't1s_all_nop1_3k': 'Candidate trained on all clips without phase-1 tiles; README: below T1s-all on every report-only set, NOT recommended.',
    'k1_r1296_L1': 'K1 r1296 (adopted recipe) but a FOLD research checkpoint (held out clips 041+042). No all-clip 1296 model exists yet.',
    'k1_r1296_L2': 'K1 r1296 (adopted recipe) but a FOLD research checkpoint (held out clip 040). No all-clip 1296 model exists yet.',
    'ctrl3k_L1': 'Ctrl3k (T1s recipe at 3k steps), FOLD research checkpoint (held out 041+042). Fewer merges than 6k.',
    'ctrl3k_L2': 'Ctrl3k (T1s recipe at 3k steps), FOLD research checkpoint (held out 040).',
    'z1_global_L1': 'T1s run1 fold model (held out 041+042) = stage 1 of the Z1 pipeline; works standalone.',
    'z1_global_L2': 'T1s run1 fold model (held out 040) = stage 1 of the Z1 pipeline; works standalone.',
    'z1_spec_L1': 'Z1 crop specialist (stage 2 only): trained on zoomed native crops; not a full-frame model.',
    'z1_spec_L2': 'Z1 crop specialist (stage 2 only): trained on zoomed native crops; not a full-frame model.',
}
LEAD = {'k1_r1296_L2': '8d261c98054df899e7fbb05b4ffaa588ef759ee89e19d97bdb83946f4badee63'}   # lead's export, sha256 of the file
HELD = {'L1': ['GX010041', 'GX010042'], 'L2': ['GX010040'], 'ALL': []}


def j(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


bench = j(f'{S.SERVE}/smoke/bench_mac_cpu.json') or {}
rows, table, pending = [], [], []
for mid in ORDER:
    M = S.models([mid])[0]
    sm, ex, o9 = j(f'{S.SERVE}/smoke/{mid}.json'), j(f'{S.SERVE}/smoke/export_{mid}.json'), j(f'{S.SERVE}/smoke/ort1163_{mid}.json')
    if mid in LEAD:   # exported by the lead (not by export_check.py); sha256 read from the file, nothing re-run
        rows.append(dict(id=mid, label=M['label'], path=os.path.relpath(M['onnx'], S.SERVE), res=M['res'], classes=['instrument'],
                         cls_cols=[0], tau=S.TAU, kind='onnx', deployable=M['deployable'], sha256=LEAD[mid], group=['instrument'],
                         note='exported by lead with rfdetr 1.7.1 opset 16, no parity check; smoke IoU vs exact 0.72/0.83/0.83',
                         role=M['role'], fold='L2', held_out_clips=HELD['L2'], source_pth=f"top_model/{M['folder']}/{M['file']}",
                         opset=16, verified=dict(export_parity_torch=False, ort_1_16_3=False),
                         smoke_stack_iou=dict(lead_reported=[0.72, 0.83, 0.83], old432=[S.OLD_IOU[k] for k in S.FRAMES],
                                              frames=list(S.FRAMES), stacks=[5, 8, 13])))
        table.append((mid, M['res'], M['deployable'], 'lead export', '-', [0.72, 0.83, 0.83], None, None))
        continue
    if not (ex and os.path.isfile(M['onnx'])):   # not exported + parity-checked by export_check.py: keep it out of the selectable list
        written = os.path.isfile(M['onnx'])
        pending.append(dict(id=RID.get(mid, mid), source_pth=f"top_model/{M['folder']}/{M['file']}", res=M['res'],
                            torch_smoke_done=bool(sm),
                            reason=('ONNX file written (onnx/' + os.path.relpath(M['onnx'], S.SERVE + '/onnx') + ') but NOT parity-checked: '
                                    'run stopped by the lead') if written else 'not exported (readiness work stopped by the user)'))
        continue
    fold = 'ALL' if M['file'].startswith('ALL') else M['file'][:2]
    # decoded criteria (raw max |diff| can be large on a top-k near-tie, see README): same instance count at tau, decoded score
    # within 0.02, every paired instance mask IoU > 0.99, stack IoU within 0.002
    ok_export = bool(ex and os.path.isfile(M['onnx']) and all(
        f['decoded']['n_torch'] == f['decoded']['n_ort'] and f['decoded']['score_maxabs'] < 0.02 and f['decoded']['inst_mask_iou_min'] > 0.99
        and abs(f['decoded']['stack_iou_ort'] - f['decoded']['stack_iou_torch_rfpost']) <= 0.002 for f in ex['frames'].values()))
    ok_1163 = bool(o9 and all(f['n_inst'] == f['n_inst_torch'] and (f['score_maxabs_decoded'] or 0) < 0.02
                              and abs(f['stack_iou'] - f['stack_iou_torch']) <= 0.002 for f in o9['frames'].values()))
    b = (bench.get('models') or {}).get(mid, {})
    e = dict(id=RID.get(mid, mid), label=M['label'], path=os.path.relpath(M['onnx'], S.SERVE), res=M['res'], classes=['instrument'],
             cls_cols=[0], tau=S.TAU, kind='onnx', deployable=M['deployable'], sha256=ex and ex.get('onnx_sha256'),
             group=['instrument'], note=NOTE[mid],
             role=M['role'], fold=fold, held_out_clips=HELD[fold], source_pth=f"top_model/{M['folder']}/{M['file']}",
             logit_columns='0 = instrument, 1 = no-object (dropped; never above 0.01 on the smoke frames)',
             onnx_io=dict(input='input float32 [1,3,%d,%d] RGB ImageNet-normalised, direct resize (no letterbox)' % (M['res'], M['res']),
                          dets='[1,200,4] cxcywh 0-1', labels='[1,200,2] raw logits', masks='[1,200,%d,%d] raw logits' % (M['res'] // 4, M['res'] // 4)),
             opset=16, verified=dict(export_parity_torch=ok_export, ort_1_16_3=ok_1163),
             smoke_stack_iou=dict(serving_path=ex and [ex['frames'][k]['decoded']['stack_iou_ort'] for k in S.FRAMES],
                                  rfdetr_predict=sm and [sm['frames'][k]['iou'] for k in S.FRAMES], old432=[S.OLD_IOU[k] for k in S.FRAMES],
                                  frames=list(S.FRAMES), stacks=[5, 8, 13]),
             mac_cpu_ms=b.get('total_ms_median'))
    if mid.startswith('z1_spec') and sm:
        e['smoke_stack_iou']['z1_crop_specialist'] = [sm['frames'][k].get('z1_crop', {}).get('iou') for k in S.FRAMES]
    rows.append(e)
    table.append((e['id'], e['res'], e['deployable'], ok_export, ok_1163, e['smoke_stack_iou']['serving_path'], e['smoke_stack_iou']['rfdetr_predict'], e['mac_cpu_ms']))
for f in ('L1', 'L2'):
    g, s = S.models([f'z1_global_{f}'])[0], S.models([f'z1_spec_{f}'])[0]
    if not all(os.path.isfile(f'{S.SERVE}/smoke/export_{x}.json') for x in (f'z1_global_{f}', f'z1_spec_{f}')):
        pass   # stage ONNX not verified yet; the entry stays (kind pipeline = disabled in the selector anyway)
    rows.append(dict(id=f'z1_pipeline_{f}', label=f'Z1 zoom + crop specialist pipeline, fold {f} (2 models)', path='', res=864,
                     classes=['instrument'], cls_cols=[0], kind='pipeline', deployable=False, sha256=None, group=['instrument'],
                     tau=None, note='Needs the routing / crop / merge glue from segcls/mayo/p1/z1_eval.py (route, square_box, infer, merge '
                     'rule "contained") and native 4K frames; tau_cal for the pipeline is not 0.385 and is not local. See README "Z1".',
                     stages=dict(global_onnx=os.path.relpath(g['onnx'], S.SERVE), specialist_onnx=os.path.relpath(s['onnx'], S.SERVE)),
                     fold=f, held_out_clips=HELD[f]))
reg = dict(_doc='Class-agnostic RF-DETR seg-medium (rfdetr 1.7.1) exports of top_model/, opset 16, for the live stack-mask path. '
                'Decode with rfdetr_post (HOLOMED_RES=<res>, HOLOMED_CLASSES=instrument, conf=tau) and group with '
                'live_masks.stack_components(inst, classes=("instrument",)). See README.md.',
           generated_by='scripts/build_registry.py', models=rows, pending=pending)
json.dump(reg, open(f'{S.SERVE}/registry.json', 'w'), indent=1)
for t in table:
    print(*t)
