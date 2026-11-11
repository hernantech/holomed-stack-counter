"""zoom_probe.py — PTZ zoom probe for the .129 camera (H40 real test / H50 active zoom). ONVIF GotoPreset only (no login,
ContinuousMove is not repeatable, no pose readback: the OSD burns P/T/Z into the frame). Never touches .102.
  goto(preset)                      -> HTTP code
  grab(n, settle_s, out_dir, tag)   -> list of saved 4K frame paths (+ a 1920-wide copy and the OSD strip crop for each)
  ladder(presets, settle, frames)   -> {preset: [paths]} and returns the camera to wide (preset 2)
  home()                            -> goto(2)
CLI: python3 zoom_probe.py test | ladder <out_dir> [--presets 2,8,9,1] [--settle 6] [--frames 3] [--wide-ref]
Every command is logged to <out_dir>/probe.log with wall-clock times (round-trip measurements come from that log)."""
import argparse, os, subprocess, sys, time, urllib.request

CAM = "192.168.1.129"; RTSP = f"rtsp://{CAM}:554/media/live/1/1"; WIDE_RTSP = "rtsp://192.168.1.102:554/media/live/1/1"
PTZ = f"http://{CAM}/onvif/ptz_service"; WIDE_PRESET = "2"
PRESETS = {"1": "THIS (Sean's framing / max zoom)", "2": "MarkA wide", "7": "Tips", "8": "MiddleForceps", "9": "RingHandles"}
LOG = [None]

def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {time.time():.3f} {msg}"; print(line, flush=True)
    if LOG[0]: LOG[0].write(line + "\n"); LOG[0].flush()

def goto(preset):
    body = (f'<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"><s:Body><GotoPreset xmlns="http://www.onvif.org/ver20/ptz/wsdl">'
            f'<ProfileToken>000</ProfileToken><PresetToken>{preset}</PresetToken></GotoPreset></s:Body></s:Envelope>').encode()
    req = urllib.request.Request(PTZ, data=body, headers={"Content-Type": "application/soap+xml"})
    t0 = time.time()
    try: code = urllib.request.urlopen(req, timeout=6).getcode()
    except urllib.error.HTTPError as e: code = e.code
    log(f"goto preset {preset} ({PRESETS.get(str(preset), '?')}) -> HTTP {code} in {time.time() - t0:.2f}s"); return code

def home(): return goto(WIDE_PRESET)

def _grab_one(url, path):
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-rtsp_transport", "tcp", "-i", url, "-frames:v", "1", "-q:v", "2", path]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=25).returncode == 0

def grab(n=3, settle_s=6.0, out_dir=".", tag="p", wide_ref=False):
    """Wait settle_s (autofocus), then grab n frames ~0.7 s apart. Each frame also gets a 1920-wide copy (the counter's frame width)
    and an OSD strip crop (bottom 90 px at 4K) for pose readback. Optionally one simultaneous wide-camera reference frame."""
    os.makedirs(out_dir, exist_ok=True); log(f"settle {settle_s}s for AF"); time.sleep(settle_s); paths = []
    for k in range(n):
        p = os.path.join(out_dir, f"{tag}_{k:02d}_4k.jpg"); ok = _grab_one(RTSP, p)
        log(f"grab {p} -> {'ok' if ok else 'FAIL'}")
        if ok:
            subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", p, "-vf", "scale=1920:-2", "-q:v", "2", p.replace("_4k.jpg", "_1920.jpg")], capture_output=True)
            subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", p, "-vf", "crop=iw:90:0:ih-90", "-q:v", "3", p.replace("_4k.jpg", "_osd.jpg")], capture_output=True)
            paths.append(p)
        if wide_ref and k == 0:
            w = os.path.join(out_dir, f"{tag}_wide102_ref.jpg"); log(f"wide ref {w} -> {'ok' if _grab_one(WIDE_RTSP, w) else 'FAIL'}")
        time.sleep(0.7)
    return paths

def ladder(out_dir, presets=("2", "8", "9", "1"), settle=6.0, frames=3, wide_ref=True):
    os.makedirs(out_dir, exist_ok=True); LOG[0] = open(os.path.join(out_dir, "probe.log"), "a"); res = {}; t0 = time.time()
    log(f"LADDER start presets={list(presets)} settle={settle} frames={frames}")
    try:
        for p in presets:
            tp = time.time(); goto(p); res[str(p)] = grab(frames, settle, os.path.join(out_dir, f"preset{p}"), f"p{p}", wide_ref)
            log(f"preset {p} done in {time.time() - tp:.1f}s ({len(res[str(p)])} frames)")
    finally:
        home(); log(f"LADDER end, back to wide; total {time.time() - t0:.1f}s")
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("test", "ladder", "home", "goto")); ap.add_argument("out", nargs="?", default="results/zoom_probe_2026-10-30/plumbing")
    ap.add_argument("--presets", default="2,8,9,1"); ap.add_argument("--settle", type=float, default=6.0); ap.add_argument("--frames", type=int, default=3); ap.add_argument("--preset", default="2")
    a = ap.parse_args()
    if a.cmd == "home": home()
    elif a.cmd == "goto": goto(a.preset)
    elif a.cmd == "test": print(ladder(a.out, presets=("2", "8", "2"), settle=4, frames=1))
    else: print({k: len(v) for k, v in ladder(a.out, presets=tuple(a.presets.split(",")), settle=a.settle, frames=a.frames).items()})
