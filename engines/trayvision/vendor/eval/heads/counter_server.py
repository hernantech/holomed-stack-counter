"""counter_server.py — the delivered counter (pool v1: CoLSR ring boxes + QSet heads) kept LOADED between frames.

Run under the delivered app's own python with cwd = its `mac/` folder (nothing in /Applications is edited or copied):
  /Applications/HolomedStackCounter.app/Contents/Resources/python/bin/python3 <this file> [--device metal]
Protocol, one JSON object per line:
  stdin : {"image": abs_path, "masks": [abs_png, ...], "out": abs_dir}
  stdout: {"ok": true, "json": "<out>/<stem>_count.json", "secs": 1.23}   (or {"ok": false, "error": "..."})
The written <stem>_count.json has the same keys as `qq.py image` (image, device, stacks, t, info), so live_loop's
replay path (`--qq-json`) and run_qq's parser read it unchanged. Differences from `qq.py image`, by design:
  - the model loads once and the first-call warm-up runs once (qq.py image warms up on EVERY call);
  - no annotated _count.jpg is drawn (the app draws its own overlay).
Parity with `qq.py image` is checked by live_loop's caller on the same frame + masks (see _eval/app/README.md).
"""
import json, os, sys, time, traceback

QQ_DIR = "/Applications/HolomedStackCounter.app/Contents/Resources/app/mac"


def main():
    dev_arg = "metal"
    if "--device" in sys.argv:
        dev_arg = sys.argv[sys.argv.index("--device") + 1]
    os.environ.setdefault("KMP_BLOCKTIME", "0")
    proto = os.fdopen(os.dup(1), "w")      # private reply channel; the counter's libraries print to stdout, so fd 1 -> stderr
    os.dup2(2, 1); sys.stdout = sys.stderr
    sys.path.insert(0, QQ_DIR)
    import qq  # the delivered entry point's helpers (read_mask) — imported, not modified
    import macshim
    import cv2
    LC, dev = macshim.install(dev_arg)   # chdirs into the CoLSR repo: all paths in requests must be absolute
    lc = LC.LiveCounter(device=dev)
    shape = (LC.SIZE[1], LC.SIZE[0])
    warmed = False
    proto.write(json.dumps({"ready": True, "device": dev}) + "\n"); proto.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        t0 = time.time()
        try:
            req = json.loads(line)
            img = req["image"]; out = req["out"]
            bgr = cv2.imread(img, cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"cannot read {img}")
            bgr = cv2.resize(bgr, LC.SIZE, interpolation=cv2.INTER_AREA) if bgr.shape[:2] != shape else bgr
            masks = [qq.read_mask(p, shape) for p in req["masks"]]
            if not masks:
                raise RuntimeError("no masks")
            if not warmed:
                lc.count(bgr, masks[:1], 0); warmed = True   # same warm-up qq.py image does, once
            r = lc.count(bgr, masks, 0)
            stacks = [dict(s, viz={k: v for k, v in s["viz"].items() if k not in ("density", "dens_heads")}) if s and "viz" in s else s
                      for s in r["stacks"]]
            os.makedirs(out, exist_ok=True)
            stem = os.path.splitext(os.path.basename(img))[0]
            jp = os.path.join(out, f"{stem}_count.json")
            json.dump(dict(image=img, device=dev, stacks=stacks, t=r["t"], info=r["info"]), open(jp, "w"), indent=1, default=float)
            proto.write(json.dumps({"ok": True, "json": jp, "secs": round(time.time() - t0, 3)}) + "\n")
        except Exception as e:
            proto.write(json.dumps({"ok": False, "error": f"{e}", "trace": traceback.format_exc()[-800:]}) + "\n")
        proto.flush()


if __name__ == "__main__":
    main()
