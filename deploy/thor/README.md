# Thor deploy

`deploy.sh` ships a commit to the Thor: the camera-side portal (`holomed-portal.service`, a systemd user service) and the local box (one container with the engine-only worker and the TrayVision engine). Run it from a checkout on a machine that can SSH to the Thor (`THOR` defaults to `user@thor.example`). The header of the script has the layout on the Thor and what is and is not built.

```
deploy/thor/deploy.sh [REV] [--no-box] [--keep-boot]   ship REV (default HEAD), switch, restart, verify
deploy/thor/deploy.sh --status                         what is deployed and whether it is healthy
deploy/thor/deploy.sh --rollback [--no-box]            back to the previous release (and its box image)
```

| Option | Effect | Without it (default) |
|---|---|---|
| `--no-box` | Does not build or start the local box container, and does not check the engine image. The portal's single worker slot stays free for a remote worker such as the H100. Writes no `box.env`. | Builds `holomed-box:<sha>` and starts it; it takes the worker slot. |
| `--keep-boot` | Leaves `holomed-portal.service`'s enable/disable state as it is (the service is still restarted into the new release). | `systemctl --user enable` runs, so the portal starts at boot. |

Use `--no-box` on `--rollback` too if the box must stay off; a rollback after a `--no-box` deploy needs no `box.env.prev`.

## Circle mode: moving the 20x camera (`--ptz`)

Off by default. The portal moves the 20x camera only when it is given the flag, in `site.env` for the service:

```
PORTAL_ARGS="--mode single --priority-feed ptz20x --primary-profile native --infer-feed ptz20x --ptz ptz20x=http://192.168.1.129/onvif/PTZ,profile=0001,home_preset=1,hold_s=90"
```

| Part | Meaning |
|---|---|
| `ptz20x=URL` | the camera's ONVIF PTZ service (`http://192.168.1.129/onvif/PTZ`). Only `ptz20x` can be configured; the 5x camera's address (192.168.1.102) is refused. The URL comes only from this flag, never from a message. Repeating the flag for one feed is an error. |
| `profile=0001` | the ONVIF media profile token (default `0001`). |
| `home_preset=1` | the camera preset Back and the auto return go to, 1 to 255 (default 1, the full-tray view, "CURRENT"). No preset is ever written: there is no `SetPreset` anywhere. |
| `hold_s=90` | seconds after a move ends before the Thor sends the camera home by itself, 3 to 3600 (default 90, under the camera's own 120 s idle return). |
| `invert=pan+tilt+zoom` | optional: flips those axes on the wire if the camera is mounted or wired the other way round. The servo always speaks ONVIF signs. |

`--ptz-dry-run` logs the exact SOAP envelopes (`ptz DRY-RUN (not sent) ContinuousMove <?xml ...`) and sends nothing; without it, every SOAP call is logged with its HTTP result in `portal.log`.

**Safety.**

- *Kill switch*: while `~/holomed/state/live/portal/ptz.lock` exists (any content) every move is refused, including Back and the auto return; Stop is always accepted. `touch` it to freeze the feature, `rm` it to resume. The tablet shows the controls disabled.
- *Limits*: velocity capped at 0.3, at most 10 PTZ commands a second, a move session of at most 30 s and then a forced Stop.
- *Deadman*: every move is a `ContinuousMove` with `Timeout` equal to `ttl_ms` (at most 1 s; the servo sends 500 ms at 4 Hz), so the camera stops itself if the H100, the link or the portal dies. The Thor also sends its own Stop shortly after the last command's time runs out, and at once when the worker link drops. A Stop from anything else (for example another script) only pauses a move until the next command, 250 ms later.
- *Auto return*: the camera has no position feedback, so after a move ends the Thor itself sends `GotoPreset home_preset` after `hold_s` seconds. This is what tells the H100 when the view changed; counts stay paused until then plus settle time. A new move cancels the timer, the next Stop restarts it. If the Thor restarts while the camera is away, it sends the camera home `hold_s` seconds after the restart (the flag is kept in `~/holomed/state/live/portal/ptz_ptz20x.json`).
- The H100 side needs nothing new: no environment variable, no flag (OpenCV is already in the cloud image; PyAV decodes the feed when it is not an inference feed).

**Status.** The portal state row of the feed carries `ptz: {enabled, away, moving, locked, error, mode, home_preset, hold_s, return_in_s?, home_age_s?}`; `mode` is `live`, `dry-run` or `sim`. The tablet's view of it is described in `docs/display.md` (Circle mode).

### Try it without a camera (simulator, end to end)

`--ptz-sim IMAGE` replaces the `ptz20x` source with frames cropped from a large still (16:9, 3840 px wide or more; any texture, for example a photo of a tray), moved and zoomed by the same velocity commands with simple dynamics and 0.3 s of latency. The SOAP is only logged, never sent, so it is safe anywhere. Options after the path: `,kp=.25` (pan speed, still widths per second at full velocity), `,kz=1` (zoom speed, ln units per second), `,latency=.3`, `,lag=.15`; the truth for every frame is appended to `<folder>/ptz_sim_truth.jsonl` (frame index = video `seq`, camera centre `cx`, `cy`, width `fw` in still units).

Needs ffmpeg and OpenCV on the machine running the portal, and PyAV for the worker. On one machine:

```bash
S=/tmp/circle-sim; mkdir -p $S; (umask 077; python3 -c 'import secrets;print(secrets.token_hex(32))' > $S/token)
python3 -u -m offload.portal --mode single --priority-feed ptz20x --infer-feed ptz20x --folder $S/thor \
  --worker-token-file $S/token --viewer-port 18770 --worker-port 18771 \
  --ptz ptz20x=http://192.0.2.129/onvif/PTZ,hold_s=10 --ptz-sim /path/to/still4k.jpg &
FP=$(openssl x509 -in $S/thor/viewers/link_cert.pem -noout -fingerprint -sha256 | cut -d= -f2)
python3 -u -m offload.worker --edge 127.0.0.1:18771 --fingerprint "$FP" --token-file $S/token --synthetic \
  --viewers 18772 --viewer-folder $S/cloud &
```

(`192.0.2.129` is a documentation address that nothing answers on; with `--ptz-sim` the SOAP never leaves the process anyway.) Pair a tablet, or a small client, with the pairing code the worker prints (`tablet link: pairing code ...`), then send the commands of `docs/display.md`:

```python
import sys, time; sys.path.insert(0, 'mac/gui'); import tablet_link as TL
p = TL.Probe('127.0.0.1', 18772); p.send(dict(t='pair', code='123456', device='probe', name='sim'))   # the code the worker printed
t0, seq, sent, last = time.time(), 0, False, None
while time.time() - t0 < 50:
    kind, m = p.recv(5)
    if kind == 'video': seq = m['seq']                  # the frame number the circle refers to
    elif m.get('t') == 'reply': print(m)
    elif m.get('t') == 'state':
        now = (m.get('ptz'), (m.get('power') or {}).get('state'))
        if now != last: print(round(time.time() - t0), *now)
        last = now
    if not sent and time.time() - t0 > 5:
        p.send(dict(t='cmd', id=1, op='ptz', args=dict(feed='ptz20x', do='circle', box=[.54, .14, .76, .36], duration_s=8, seq=seq)))
        sent = True
```

Expected: `idle` becomes `moving` (and `power` `paused`), about 8 to 10 s later `zoomed` with `Back to full tray in N s`, then after `hold_s` (10 here) `returning` and, five seconds later, `idle` and `running` again. `ptz_sim_truth.jsonl` shows the crop converging (`fw` shrinking to the circled width, `cx`, `cy` to its centre) and returning to the start pose. Kill the worker mid-move and the crop stops within about a second (the Thor's Stop when the link drops, else the 500 ms timeout).
