# Inference engines (`holomed-engine/1`)

An engine is a separate process on the worker host that runs someone else's model stack (TrayVision today, the needle box next) behind a small loopback HTTP contract. The worker sends it raw frames and turns its answers into the same update records the edge already validates and the Mac/iPad/Android clients already draw. Full design: `designs/engine_contract_spec.md` in the holomed workspace. Code: `offload/engines.py`; reference engine: `engines/reference/server.py`.

## Wiring

```
HOLOMED_ENGINES=trayvision=http://127.0.0.1:8781,needle=http://127.0.0.1:8782
HOLOMED_ENGINE_TIMEOUT_S=60        # optional, per /infer request
```

- Names match `[a-z][a-z0-9]{0,31}` (no underscore), are unique and not `campaign`; at most 8 engines.
- URLs are `http://` on `127.0.0.1`, `localhost` or `::1` with an explicit port and nothing else. A bad entry stops the worker at start, so camera pixels never leave the host. Requests bypass system proxies.
- Unset or empty means no engines and no change in behaviour. `deploy/cloud/compose.yaml` passes both variables through with empty defaults.
- Mask-menu ids are `engine_<name>_<modelid>`, e.g. `engine_trayvision_tv_h229a`. Clients show the row's `label` and never parse ids.

## Contract summary

Every JSON body carries `"schema": "holomed-engine/1"`. Unknown keys are ignored on both sides.

| Call | Purpose |
|---|---|
| `GET /models` | `engine.name` (must equal the configured name), `engine.version`, and `models[]`: `id`, `label`, `task` (`segmentation`/`classification`/`count`), `input.accepts` (exact `[w, h]` sizes, `color: bgr8`), `classes`, `counting.per_instance`/`counting.image`, `enabled`, `reason`, `qualification`. |
| `GET /health` | `ready`, `error` required; `device`, `models`, `warmup_s`, `log_tail`, ... are passed through (trimmed) into worker state. Must answer in < 2 s even mid-frame. |
| `POST /infer` | Body = raw `h*w*3` uint8 BGR bytes. Headers: `X-Model-ID`, `X-Frame-Identity`, `X-Frame-Width`, `X-Frame-Height`. One request at a time; a concurrent one gets 503 `inference_busy`. |

`/infer` returns `model_id` and `frame_identity` echoed, `metadata.coordinate_space: "input_pixels"` with `metadata.input_wh` equal to the sent size, `instances[]` (`id`, `class_name`, optional `class_id`, `score` in [0, 1] and never null, `xyxy`, `polys`, optional `centre`/`area`, `count: {value: int|null, source}` when per-instance counting, free-form `attrs`), image `count: {value, kind}` when image counting, and `timings_ms`. NaN/Infinity anywhere, a mismatch, or a body over 16 MB rejects the whole response.

Errors are `{"error": code, "detail": text}`. 503 (`not_ready`, `inference_busy`), 500 and other 5xx, refused connections and timeouts are retryable: the feed stays up, the reason shows in state, and a newer frame is tried after 2 s or the engine's `Retry-After` (1–30 s). 4xx (`unknown_model`, `bad_frame_size`, `bad_request`, `not_found`) and contract violations are hard errors until settings change.

## What the worker does with a response

- Sends the frame as is when its size is in `accepts`, otherwise `INTER_AREA`-downscales to the largest accepted size with the same aspect ratio. It never upscales: a 720p feed on a 1080p-only model is refused with a message to pick the Native or 1080p forwarding profile.
- Rescales coordinates to the 1920×1080 overlay grid and gives each island a stable `track` (IoU, then centre distance; reset on every reconfigure).
- With the counter on, every counted instance becomes a legacy-shaped `stacks[]` row (`track`, `shown`, `pool`, `polys`), so deployed clients draw the outline, count pill and panel row with no client change. The image total goes to `record.count`. With the counter off, only `instances[]` are sent.
- Pause/Off and masks-off send no requests. The engine process lifecycle is outside the worker.

## Adding an engine

1. Run it as its own process on the worker host, listening on `127.0.0.1:<port>`, implementing the three calls above. `engines/reference/server.py` (stdlib only) is a complete minimal example: `python -m engines.reference.server --port 8799`.
2. Pick a name, add `name=http://127.0.0.1:<port>` to `HOLOMED_ENGINES`, restart the worker. The models appear in the mask menu after the campaign rows; a down engine shows as a disabled "(offline)" row.
3. Check it against the contract before pointing a feed at it: `HOLOMED_ENGINES=name=http://127.0.0.1:<port> python tools/engine_probe.py --frame some_1080p.png` prints the catalog, health, one validated record and the per-island counts.
4. Tests: `python -m pytest -q tests/test_engine_bridge.py tests/test_engine_tracker.py` (no GPU).
