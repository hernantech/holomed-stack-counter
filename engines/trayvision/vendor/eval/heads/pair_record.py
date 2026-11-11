"""pair_record.py — sidecar: when the HolomedStackCounter app starts a recording (one folder <recordings>/<stamp>_<source>/ with
labels.jsonl), copy the OTHER camera's RTSP stream unchanged into the same folder as raw_<cam>.mp4; stop when the app writes its
'end' line. The app is never touched; this only reads its recordings folder and writes one extra file per recording.
Usage: python3 pair_record.py [--dir <recordings dir>] [--cam cam129] [--url rtsp://...] [--log file]"""
import argparse, json, os, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=os.path.expanduser("~/Library/Application Support/HolomedStackCounter/out/recordings"))
ap.add_argument("--cam", default="cam129"); ap.add_argument("--url", default="rtsp://192.168.1.129:554/media/live/1/1")
ap.add_argument("--log", default=""); ap.add_argument("--poll", type=float, default=0.5)
a = ap.parse_args()
logf = open(a.log, "a") if a.log else None
def log(m):
    s = time.strftime("%Y-%m-%d %H:%M:%S ") + m
    print(s, flush=True)
    if logf: logf.write(s + "\n"); logf.flush()

def ended(folder):
    p = os.path.join(folder, "labels.jsonl")
    try:
        with open(p, "rb") as fh:
            fh.seek(0, 2); n = fh.tell(); fh.seek(max(0, n - 4096)); tail = fh.read().decode("utf-8", "ignore")
        for line in reversed(tail.strip().splitlines()):
            try: return json.loads(line).get("type") == "end"
            except Exception: continue
    except FileNotFoundError: return False
    return False

seen = set(os.listdir(a.dir)) if os.path.isdir(a.dir) else set()
active = {}   # folder -> ffmpeg Popen
log(f"watching {a.dir} for new recordings; partner {a.cam} = {a.url}")
while True:
    try:
        now = set(os.listdir(a.dir)) if os.path.isdir(a.dir) else set()
        for name in sorted(now - seen):
            folder = os.path.join(a.dir, name)
            if not os.path.isdir(folder) or a.cam in name: seen.add(name); continue
            if not os.path.exists(os.path.join(folder, "labels.jsonl")): continue   # folder made, jsonl not yet: look again next poll
            seen.add(name)
            out = os.path.join(folder, f"raw_{a.cam}.mp4")
            wav = os.path.join(folder, f"audio_{a.cam}.wav")   # the cameras carry pcm_alaw 8 kHz mono: Sean speaks the true count per stack
            cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-rtsp_transport", "tcp", "-i", a.url,
                   "-map", "0:v:0", "-c:v", "copy", "-movflags", "+frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", out,
                   "-map", "0:a:0?", "-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1", "-f", "wav", wav]
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=open(out + ".ffmpeg.log", "w"))
            t0 = time.time(); active[folder] = (p, t0)
            json.dump(dict(cam=a.cam, url=a.url, wall_start=round(t0, 3), iso=time.strftime("%Y-%m-%dT%H:%M:%S%z")), open(out + ".start.json", "w"))
            log(f"START {name}: {a.cam} -> {out} (pid {p.pid})")
        for folder in list(active):
            p, t0 = active[folder]
            if p.poll() is not None:
                log(f"ffmpeg exited early for {os.path.basename(folder)} (code {p.returncode}); see .ffmpeg.log"); del active[folder]; continue
            if ended(folder):
                p.terminate()
                try: p.wait(10)
                except subprocess.TimeoutExpired: p.kill()
                sz = os.path.getsize(os.path.join(folder, f"raw_{a.cam}.mp4")) / 2**20
                log(f"STOP  {os.path.basename(folder)}: {time.time() - t0:.1f} s, {sz:.1f} MB"); del active[folder]
        time.sleep(a.poll)
    except KeyboardInterrupt:
        for p, _ in active.values(): p.terminate()
        break
