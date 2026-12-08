# Thor deploy

`deploy.sh` ships a commit to the Thor: the camera-side portal (`holomed-portal.service`, a systemd user service) and the local box (one container with the engine-only worker and the TrayVision engine). Run it from a checkout on a machine that can SSH to the Thor. The target is `THOR` if set, else `HOLOMED_THOR` from the site config (see the top-level README); the script stops and names the key if neither is set. The header of the script has the layout on the Thor and what is and is not built.

The counter's PCA assets and head configs are not in git. Fetch them into the checkout first (`python3 tools/fetch_models.py --group pool`, with a team AWS key); `deploy.sh` ships them with the `git archive`. Before shipping it runs `bash tools/moved_files.sh --check pool`, which stops with that command if a file is missing. The TrayVision namer model is not needed here: the box image is built by `engines/trayvision/build_on_thor.sh`, which checks and ships it.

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

Off by default. The portal moves the 20x camera only when it is given the flag, in the portal's own settings file on the Thor (`~/holomed/state/live/site.env`, not the site config of the top-level README):

```
PORTAL_ARGS="--mode single --priority-feed ptz20x --primary-profile native --infer-feed ptz20x --ptz ptz20x=http://192.168.1.129/onvif/PTZ,profile=0001,home_preset=1,hold_s=90,split=1,zoom_min=0.1,zoom_max=0.2"
```

| Part | Meaning |
|---|---|
| `ptz20x=URL` | the camera's ONVIF PTZ service (`http://192.168.1.129/onvif/PTZ`). Only `ptz20x` can be configured; the 5x camera's address (192.168.1.102) is refused. The URL comes only from this flag, never from a message. Repeating the flag for one feed is an error. |
| `profile=0001` | the ONVIF media profile token (default `0001`). |
| `home_preset=1` | the camera preset Back and the auto return go to, 1 to 255 (default 1, the full-tray view, "CURRENT"). No preset is ever written: there is no `SetPreset` anywhere. |
| `hold_s=90` | seconds after a move ends before the Thor sends the camera home by itself, 3 to 3600 (default 90, under the camera's own 120 s idle return). |
| `invert=pan+tilt+zoom` | optional: flips those axes on the wire if the camera is mounted or wired the other way round. The servo always speaks ONVIF signs. |
| `split=1` | default **on**: a `ContinuousMove` never carries `PanTilt` and `Zoom` together (the 20x takes one action per command and ignores Zoom when PanTilt is in the same one). The H100 servo works in phases (centre first, then zoom); the Thor enforces it as a safety net (a command asking for both sends pan/tilt unless it is tiny, then zoom) and sends only the elements that move. `split=0` sends all three together, for a camera that takes them. |
| `zoom_max=0.2` | zoom speed cap, 0 to 0.3 (default 0.2): the camera's autofocus keeps up with a slow zoom and blurs the picture for seconds when it is fast. Pan and tilt stay capped at 0.3. |
| `zoom_min=0.1` | a non-zero zoom below this is raised to it, keeping the sign (default 0.1, at most `zoom_max`): the zoom motor does not start at tiny speeds. |

`--ptz-dry-run` logs the exact SOAP envelopes (`ptz DRY-RUN (not sent) ContinuousMove <?xml ...`) and sends nothing; without it, every SOAP call is logged with its HTTP result in `portal.log`.

**Safety.**

- *Kill switch*: while `~/holomed/state/live/portal/ptz.lock` exists (any content) every move is refused, including Back and the auto return; Stop is always accepted. `touch` it to freeze the feature, `rm` it to resume. The tablet shows the controls disabled.
- *Limits*: pan and tilt capped at 0.3, zoom at `zoom_max`, at most 10 PTZ commands a second from the H100, a move session of at most 30 s and then a forced Stop.
- *Deadman*: every move is a `ContinuousMove` with `Timeout` equal to `ttl_ms` (at most 2 s; the servo sends 1200 ms at 4 Hz), so the camera stops itself if the H100, the link or the portal dies. The Thor also sends its own Stop in case the camera ignores `Timeout`, but only when the servo has gone silent (no command for `ttl_ms`) **and** `ttl_ms` plus 0.3 s have passed since the last `ContinuousMove` *finished* on the camera. It counts from the end of the camera call, not from when the command arrived: a motor call takes about 0.4 s, and an earlier Stop in mid-move holds the camera for another 0.4 s. When the worker link drops, a Stop goes out at once. A Stop from anything else (for example another script) pauses a move until the next send to the camera, about half a second later.
- *Pacing*: the Thor keeps the newest velocity and sends it to the camera only when it changed meaningfully (an axis by 0.02, or to or from zero) or half the `ttl_ms` has passed, and at most twice a second (every motor call, `ContinuousMove`, `Stop` or `GotoPreset`, takes about 0.40 s on the 20x; read-only calls 13 to 55 ms). Calls are made one at a time over one kept-alive HTTP connection that is reopened on error. Every SOAP call is logged in `portal.log` with its velocities and how long it took, for example `ptz SOAP ContinuousMove pan=0.120 tilt=- zoom=- timeout=1.20s -> HTTP 200 (0.401 s)` (`-`: that element was not sent).
- *Auto return*: the camera has no position feedback, so after a move ends the Thor itself sends `GotoPreset home_preset` after `hold_s` seconds. This is what tells the H100 when the view changed; counts stay paused until then plus settle time. A new move cancels the timer, the next Stop restarts it. If the Thor restarts while the camera is away, it sends the camera home `hold_s` seconds after the restart (the flag is kept in `~/holomed/state/live/portal/ptz_ptz20x.json`).
- The H100 side needs nothing new: no environment variable, no flag (OpenCV is already in the cloud image; PyAV decodes the feed when it is not an inference feed).

**Status.** The portal state row of the feed carries `ptz: {enabled, away, moving, locked, error, mode, home_preset, hold_s, split, zoom_min, zoom_max, return_in_s?, home_age_s?}`; `mode` is `live`, `dry-run` or `sim`; the servo reads `split`, `zoom_min` and `zoom_max`. The tablet's view of it is described in `docs/display.md` (Circle mode).

### Try it without a camera (simulator, end to end)

`--ptz-sim IMAGE` replaces the `ptz20x` source with frames cropped from a large still (16:9, 3840 px wide or more; any texture, for example a photo of a tray), moved and zoomed by the same velocity commands with simple dynamics. The SOAP is only logged, never sent, so it is safe anywhere. Options after the path: `,kp=.25` (pan speed, still widths per second at full velocity), `,kz=1.1` (zoom speed, ln units per second per unit velocity: about 3x in 2 s at 0.5, like the real 20x), `,latency=.3`, `,lag=.15`, `,call=.4` (seconds every motor call takes, like the real camera; try `.9` for a slow one), `,blur=0` (pixels of Gaussian blur per unit of autofocus error, which builds up with zoom speed and decays with `,af=1.5` seconds; 40 is a camera that struggles, 150 a very bad one), `,exclusive=1` (ignore Zoom when PanTilt is in the same `ContinuousMove`, as the real camera does: with `split=0` the circle then ends with "the camera did not respond: no zoom seen"); the truth for every frame is appended to `<folder>/ptz_sim_truth.jsonl` (frame index = video `seq`, camera centre `cx`, `cy`, width `fw` in still units).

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

Expected: `idle` becomes `moving` (and `power` `paused`), about 8 to 10 s later `zoomed` with `Back to full tray in N s`, then after `hold_s` (10 here) `returning` and, five seconds later, `idle` and `running` again. `ptz_sim_truth.jsonl` shows the crop converging (`fw` shrinking to the circled width, `cx`, `cy` to its centre) and returning to the start pose. Kill the worker mid-move and the crop stops within about 1.5 s (the Thor's Stop when the link drops, 0.4 s of call and the simulated latency included; else the camera's own `Timeout` of 1.2 s).

### Timing: what to expect, and what to look at in the logs

- The H100 servo ticks at 4 Hz whatever the link or the camera does: each tick queues its velocity and returns; a sender thread puts it on the worker link, one in flight, the newest replacing older waiting ones (`velocity replies: N sent, M replaced by a newer one; reply time median .. max ..` every 20 commands in the worker log). Stop and Back go out at once and are waited for (2.5 s).
- The Thor to H100 worker link carries the 4K video and the replies to the commands on one TCP connection. Both ends set `TCP_NOTSENT_LOWAT` (128 KB, Linux; `HOLOMED_LINK_NOTSENT_LOWAT=<bytes>` overrides, `0` turns it off), so the kernel no longer queues megabytes of video ahead of a reply (measured on an emulated 5 Mbit/s link with 80 ms delay: 1.4 MB median unsent on the Thor without it, 0.1 MB with it; replies within about a second instead of timing out). What remains is the access unit being written, about 0.1 to 0.5 s on a congested link.
- A circle takes longer than `duration_s`: each change between centring and zooming costs a camera call and about a second before the video shows it, so the servo holds a phase for at least 1 s (centring) or 2 s (zoom). Expect about 15 to 20 s for an 8 s circle on the real camera; the state stays `moving`/`settling` meanwhile.
- After a fast zoom the autofocus blurs the picture for a few seconds and the feature tracking fails. The servo then keeps zooming slowly open loop for 1.5 s, stands still until the picture is sharp (at most 4.5 s), and finds the region again; it zooms slower for the rest of that circle. If the zoom plan was complete it ends with the note "zoomed in; the picture was blurred, the centring was not checked", otherwise with `lost the region`. Log lines: `ptz-servo blind ...`.
