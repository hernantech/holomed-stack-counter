# Tablet UX: next features for scrub nurses / techs (review, 2026-10-23)

This came from a UX review (Fable) of the app as it is today: the README, DESIGN.md, MainView.qml, the Mac app, and the counter's accuracy notes.

**Facts behind it:**
- Counts are validated only on 5 / 8 / 13 stacks with exact masks; above 13 and live masks are untested.
- The Count digit is 88 px; staleness is 14 px footer text.
- The labels already carry track, shown, count_raw, occluded / warmup / rebaseline, polygons and timestamps, so most items here are C++ wording plus QML `State`s.

## Low-hanging fruit, by value for effort

| # | feature | problem it solves | effort |
|---|---|---|---|
| 1 | **Staleness takes over the screen** | The link drops or the counter stalls and a confident number stays up. After 2 missed updates the digits go grey, with "as of 10:41:52" under each. A lost link adds dashed outlines and a banner across the video: "No new count for 38 s". | S |
| 2 | **Near-tie and out-of-range wording** | The counter's known failure modes are x.5 roundings and stacks above 13. A raw reading within 0.15 of .5 shows "7 or 8" in amber. Above 13 or below 5 gets an "outside validated range" chip. The raw-reading detail moves behind a Details disclosure. | S |
| 3 | **Speakable stack names** | The two-person count is verbal, and track ids can't be said aloud. Use Left / Middle / Right (or A / B / C) by tray position, the same on the overlay tag and the panel; re-letter only when a stack appears or disappears. | S |
| 4 | **Glance mode** | Read from 2-3 m. After 20 s without a touch (or from a header button), the panel collapses and each stack's tag becomes a 240 px digit on the video, with one state word. A tap brings the panel back. | S-M |
| 5 | **Change pulse** | A settled count changes after a hand-off and nobody notices. One 600 ms pulse of the digit and outline when `shown` changes while unoccluded; no other motion, ever. | S |
| 6 | **Change log** | At pre-closure someone asks "when did Left go from 8 to 7?". A Log tab lists time, stack, 8 to 7, and the obstructed and link-lost spans, newest first, with a "since 10:15" filter. | M |
| 7 | **Mark (count points)** | The initial, pre-closure and final counts are moments; the app only shows now. One Mark button saves the frame, the per-stack counts and the time (the server snapshot exists), and the live view then shows "vs Initial: Left 8 to 7". | M |
| 8 | **Foot pedal / Bluetooth clicker** | Sterile hands. Any Bluetooth key maps to Mark, Run / Pause or Glance. | M |
| 9 | **Clean-screen lock** | Wiping the iPad with disinfectant hits Off or Record. A padlock locks input until a 2 s long-press; it locks on its own when Glance mode starts. | S |
| 10 | **Bright-light theme** | The graphite UI mirrors the room under surgical lights. A light, high-contrast palette (the Theme colours then come from C++). | M |

## Not (yet)

- **A "verified" checkbox, a digital count sheet or count-point reminders.** These would make the app part of the regulated count record and nudge staff to skip the audible count. AORN: adjunct technology supplements the manual count.
- **A total across stacks as the headline.** Summing estimates compounds error; validation is per stack.
- **Voice control.** Masks, suction and music cause false triggers. The pedal covers no-touch use.
- **Tones for count changes, or continuous animation.** Alarm fatigue, and IEC 60601-1-8 territory. At most one sound for a lost link, off by default.
- **Auto-recording of every case** until there is a PHI / consent policy.
- **Raw pools, rings or heads shown by default.**

## Glanceability

- The iPad Pro 12.9" is 264 ppi. Reading at 2.5 m needs about a 150 px cap height. Count digits should be 220-260 px, with a 60 px state word, in Glance mode. Today's 88 px digit reads to about 1.5 m, and the 14 px footer to about 40 cm.
- Use Regular or Medium weight digits; ExtraLight thins out under glare.
- Never use colour alone:

  | state | look |
  |---|---|
  | settled | teal, solid outline |
  | settling | amber, hollow digits |
  | held | coral, dashed outline, "Obstructed, holding 8" |
  | stale | grey, a bar through the digit, "as of hh:mm:ss" |

- Touch targets at least 60 px; Mark and Run / Pause 88 px. No swipe gestures; prefer automatic behaviours.
- **Apple Pencil / S Pen** (2026-11-17) acts as a finger: a press exits Glance and resets the idle clock, and the zoom chips (+, -, reset; 56 px, top right of the video, not in Glance) work with it. While the Pencil is down, or within 1.5 s of its last event (hover counts), a finger that lands on the video is ignored (a resting palm); fingers on buttons and the panel always work. On iPad a double tap on the Pencil cycles the zoom 1x, 2x, 4x about where it last touched the video.
- **Circle mode, 20x PTZ camera** (2026-11-17): on the `ptz20x` feed with PTZ enabled, a Circle chip (56 px, top right of the video, not in Glance) turns on one-stroke capture: draw a loop around a region with the Pencil or a finger and the camera slowly centres and zooms on it; Back returns it, Stop halts it, and a word beside the chips says what it is doing. Pinch, pan and tap on the video are off meanwhile; once a Pencil has been used only the Pencil draws, and a second finger cancels the stroke.

- **Island notes** (2026-11-17, H100 viewer link only): a Note chip (56 px, top right of the video, not in Glance) turns on Note mode. Tap an island (the nearest within 24 px counts) and a number pad with 88 px keys opens on the far side of the video: a big readout, "<island> · model N", Send, Cancel, Clear, and Remove note when the island already has one. The note shows as an accent pill "✎ 7" beside the model's own count and in a Notes list (time, island, value, model's value, who) under the rows; it never changes the model's count. Nothing shows until the server confirms.
- **Drawing** (2026-11-17, H100 viewer link only): a Draw chip turns on freehand ink with the Pencil (a finger only before any Pencil use). Each stroke is sent on pen-up and shows on every tablet in the same place on the picture, whatever the zoom. Undo and Clear chips (Clear asks first) and "N marks · by ..." appear while drawing; the ink stays visible in every mode, Glance too. Circle, Note and Draw are one mode at a time; Back leaves the mode.

## Safety and trust

- Every screen says "Estimate" once. Tags do not say "count".
- A number never appears without its state, and the state changes the glyph, not only a note.
- Staleness is tiered by missed updates and always carries a clock time.
- The validated range is shown in the UI.
- Relevant norms:
  - the AORN guideline on unretrieved surgical items;
  - IEC 62366-1: use-related risk analysis, formative tests with scrub and circulating nurses, a summative test of the stale and obstructed states;
  - ANSI/AAMI HE75;
  - IEC 62304, if it ships as a medical device;
  - FDA CDS guidance.

## Build order

1. Items 1 + 2 + 3: one to two days, all C++ wording and `State`s.
2. Glance mode (4) with the change pulse (5).
3. The Log (6).
4. Mark plus the pedal (7 + 8), as one count-point feature.
5. The clean lock (9) and the light theme (10), next to the pinch-zoom work.
- **Stats tab** (2026-11-17): the fifth tab (wider than the others, hidden in Glance), collected on the tablet with no server change. It shows model estimates as observations, never as a record: the latest per-island estimates with the age of the measurement, discrete timelines that stop at every gap (stale, paused, camera away, link lost, island renumbering), observed estimate changes between completed votes, what is waiting on a check or unread, operator notes beside the model's reading, and the share of time the tablet was observing. "Start session" / "End session" bracket one surgery on this tablet; Initial count, Cavity closure and Final count snapshot the estimates beside an optional manual total. Export CSV goes through the share sheet. Never shown: "safe to close", a retained-item probability, dwell times, rankings, time saved or an accuracy percentage; state is always in words as well as colour. Count points and "Count confirmed" revisit the "Not (yet)" list above only as a tablet-side record of the team's own entry, labelled "not a count record": nothing is ever marked verified, and the model's estimate is never graded against the manual total.
