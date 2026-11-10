r"""train_det_tower.py — landmark detector (ring_metal / ring_hole / shank_flat / shank_profile / boxlock / tip) on the R9700.
usage: python train_det_tower.py <data.yaml> <run_name> [model=yolo11m.pt] [epochs=40] [imgsz=1024] [batch=8] [workers=8]
Same ROCm recipe as train_cls_tower.py: fp32 (amp off), MIOpen on, workers 8 under schtasks (needs the __main__ guard).
Rotation aug is on (degrees=180): the synth rows come at the rig geometry but real tools lie at every angle.
Verify by result: runs\<run>\results.csv must exist and metrics/mAP50(B) must climb; EXIT 0 alone proves nothing."""
import os, sys, torch
from ultralytics import YOLO
if os.environ.get("HOLOMEDX_NO_MIOPEN") == "1": torch.backends.cudnn.enabled = False
def main():
    data, run = sys.argv[1], sys.argv[2]
    model = sys.argv[3] if len(sys.argv) > 3 else "yolo11m.pt"
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 40
    imgsz = int(sys.argv[5]) if len(sys.argv) > 5 else 1024
    batch = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    workers = int(sys.argv[7]) if len(sys.argv) > 7 else 8
    freeze = int(sys.argv[8]) if len(sys.argv) > 8 else 0   # 10 = freeze the COCO backbone (3D chat 2026-10-26: +67 % synth mAP50 on 264 images vs full fine-tune)
    print(f"[train_det_tower] miopen={torch.backends.cudnn.enabled} data={data} run={run} model={model} epochs={epochs} imgsz={imgsz} batch={batch} workers={workers} freeze={freeze}", flush=True)
    m = YOLO(model)
    m.train(data=data, epochs=epochs, imgsz=imgsz, batch=batch, workers=workers, device=0, amp=False, freeze=(freeze or None),
            project=os.environ.get("HOLOMEDX_RUNS", r"C:\HoloScan_work\runs"), name=run, exist_ok=True, plots=True, patience=int(os.environ.get("HOLOMEDX_PATIENCE", "12")),   # env override (2026-10-27: 12 stopped the 120-epoch runs at 13/33)
            fliplr=0.5, flipud=0.5, degrees=180, scale=0.3, translate=0.1, hsv_h=0.01, hsv_s=0.4, hsv_v=0.4,
            mosaic=1.0, close_mosaic=8, mixup=0.0, erasing=0.0)
    print("DONE", run, flush=True)

if __name__ == "__main__":
    main()
