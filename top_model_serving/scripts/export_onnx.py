"""Export one class-agnostic RF-DETR seg-medium checkpoint (top_model/*.pth) to ONNX, opset 16 (the Orin's ORT 1.16), static
1x3xRESxRES. Export only, no parity check (export_check.py does the full check). Needs the segcls-serve env (rfdetr 1.7.1).

  OMP_NUM_THREADS=8 <segcls-serve>/bin/python export_onnx.py --pth top_model/1_k1_r1296_1296px/L1_s42_final_ema.pth --res 1296 \
      --out top_model_serving/onnx/1_k1_r1296_1296px/L1_s42_final_ema.onnx
"""
import argparse, glob, os, shutil, tempfile

ap = argparse.ArgumentParser()
ap.add_argument('--pth', required=True)
ap.add_argument('--res', type=int, required=True, help='864, or 1296 for K1')
ap.add_argument('--out', required=True)
ap.add_argument('--num-classes', type=int, default=1)
a = ap.parse_args()

import rfdetr  # noqa: E402
m = rfdetr.RFDETRSegMedium(num_classes=a.num_classes, resolution=a.res, pretrain_weights=os.path.abspath(a.pth), device='cpu')
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(a.out))) as td:
    m.export(output_dir=td, opset_version=16)
    shutil.move(glob.glob(os.path.join(td, '*.onnx'))[0], a.out)
print('->', a.out, os.path.getsize(a.out))
