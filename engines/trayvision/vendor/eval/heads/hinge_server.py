"""hinge_server.py - the H45 single-class CoLSR HINGE head as a persistent subprocess for live_loop (2026-10-29).
Runs under the APP's python (transformers 4.39.1 pins; the CoLSR repo is imported read-only from the app bundle), loads the released CoLSR
weights + the fine-tune delta ONCE, then reads one crop path per stdin line and answers one JSON line: {"n": count, "boxes": [[x0,y0,x1,y1,score]...]}
with score >= thr (no NMS, as the app and h45 scoring: count = queries whose max token sigmoid over the phrase >= thr).
Same model build / transform / span logic as colsr_ft_eval.py colsr(). CPU 2.5-3.5 s per crop (4 threads).
  PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 /Applications/HolomedStackCounter.app/Contents/Resources/python/bin/python3 \
    hinge_server.py --delta <hinge_delta_e11.pth> [--thr 0.40] [--device cpu|mps|cuda|auto] [--prompt '...']
0.5.0 (2026-11-06): --device auto = cuda > mps > cpu. H218 timing on 250 rig_cam102 crops, fp32: see results/h218_speed/hinge_timing.json."""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.environ.get('HM_COLSR_APP', '/Applications/HolomedStackCounter.app/Contents/Resources/app'); REPO = os.environ.get('HM_COLSR_REPO', os.path.join(APP, 'colsr', 'CoLSR'))   # Thor port: point these at a CUDA build of the CoLSR repo
SUPPORT = os.environ.get('HM_COLSR_SUPPORT', os.path.expanduser('~/Library/Application Support/HolomedStackCounter/colsr'))
RELEASED = os.path.join(SUPPORT, 'weights', 'colsr_released_model_only.pth'); BERT = os.path.join(SUPPORT, 'CoLSR', 'checkpoints', 'bert-base-uncased')
PROMPT = 'narrow hinge junction where two shanks converge with dark seams, sometimes with a small etched square code'
TOPK = 300


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--delta', required=True); ap.add_argument('--thr', type=float, default=0.40)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--prompt', default=PROMPT); a = ap.parse_args()
    sys.dont_write_bytecode = True; sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(APP, 'mac'))
    cwd = os.getcwd(); os.chdir(REPO)
    import torch; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    from PIL import Image
    from main import build_model_main, get_args_parser
    os.environ.pop('CUDA_LAUNCH_BLOCKING', None)
    import datasets.transforms as T
    import util.misc as utils
    from util.misc import nested_tensor_from_tensor_list
    from util.slconfig import SLConfig
    from groundingdino.util.utils import clean_state_dict
    os.chdir(cwd)
    p = argparse.ArgumentParser(parents=[get_args_parser()])
    args = p.parse_args(['-c', os.path.join(REPO, 'config', 'cfg_surgcount_vit_b.py'), '--datasets', os.path.join(REPO, 'config', 'datasets_surgcount.json'),
                         '--pretrain_model_path', RELEASED, '--options', f'text_encoder_type={BERT}', '--eval', '--output_dir', '/tmp'])
    utils.setup_distributed(args)
    cfg = SLConfig.fromfile(args.config_file); cfg.merge_from_dict(args.options)
    for k, v in cfg._cfg_dict.to_dict().items(): setattr(args, k, v)
    args.debug = False; args.device = 'cpu'
    model, _c, _p = build_model_main(args)
    state = clean_state_dict(torch.load(RELEASED, map_location='cpu')['model'])
    d = torch.load(a.delta, map_location='cpu', weights_only=False); state.update(clean_state_dict(d['model']))
    model.load_state_dict(state, strict=False); model.eval(); dev = torch.device('cpu')
    if a.device == 'auto': a.device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')   # 0.5.0: cuda > mps > cpu
    if a.device == 'mps' and torch.backends.mps.is_available():
        import metal; dev = torch.device('mps'); model.to(dev); metal.patch_colsr_mps(model)   # metal.py: the one MPS op that drifts (in-place masked_fill on a transposed view) is bypassed exactly
    elif a.device == 'cuda' and torch.cuda.is_available():
        dev = torch.device('cuda'); model.to(dev)   # Thor path: UNVERIFIED on this Mac (no CUDA here); fp32, no patch needed (the masked_fill bug is MPS-only)
    tf = T.Compose([T.RandomResize([max(args.data_aug_scales)], max_size=args.data_aug_max_size), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    cap = a.prompt + ' .'; enc = model.tokenizer(cap, return_offsets_mapping=True)
    s0, e0 = 0, len(a.prompt); toks = [j for j, (o0, o1) in enumerate(enc['offset_mapping']) if o1 > o0 and o0 >= s0 and o1 <= e0]
    sys.stdout.write(json.dumps(dict(ready=True, delta=a.delta, epoch=d.get('epoch'), thr=a.thr, device=str(dev))) + '\n'); sys.stdout.flush()
    for line in sys.stdin:
        path = line.strip()
        if not path: continue
        try:
            img = Image.open(path).convert('RGB'); W, H = img.size; x, _ = tf(img, None)
            samples = nested_tensor_from_tensor_list([x]).to(dev)
            with torch.no_grad(): o = model(samples, [torch.tensor([]).to(dev)], [torch.tensor([0]).to(dev)], captions=[cap])
            lg = o['pred_logits'].sigmoid()[0].float().cpu(); bx = o['pred_boxes'][0].float().cpu()
            s = lg[:, toks].max(1).values; top = torch.argsort(s, descending=True)[:TOPK]
            boxes = [[round(float((bx[q, 0] - bx[q, 2] / 2) * W), 1), round(float((bx[q, 1] - bx[q, 3] / 2) * H), 1), round(float((bx[q, 0] + bx[q, 2] / 2) * W), 1), round(float((bx[q, 1] + bx[q, 3] / 2) * H), 1), round(float(s[q]), 5)] for q in top if float(s[q]) >= a.thr]
            sys.stdout.write(json.dumps(dict(n=len(boxes), boxes=boxes)) + '\n')
        except Exception as e:
            sys.stdout.write(json.dumps(dict(error=str(e)[:200])) + '\n')
        sys.stdout.flush()


if __name__ == '__main__':
    main()
