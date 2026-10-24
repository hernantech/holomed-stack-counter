# Brand sources

Everything here comes from the Holomed company site repo, `~/work/holomed/site` (HoloMedX, Next.js; read only, nothing there was changed).

## Copied

| File here | Original path | Size | What it is |
|---|---|---|---|
| `brand-mark.png` | `~/work/holomed/site/public/brand/brand-mark.png` | 3000 x 3000 px, 8-bit RGBA, 3.6 MB, sha256 `213340f6...5ce07a79` | The logo mark only (no wordmark): a chrome-blue "H" of two slanted glass panels circled by an orbit ring. Transparent background, hard edges (no glow). The drawing occupies 2627 x 1940 px at offset +204+509, so it is wider than tall (about 1.35 : 1). Unchanged copy. |

There is no real vector source. The site's `public/brand/parallax-h.svg`, `parallax-h-ivory.svg` and `src/app/icon.svg` are 135-byte SVG wrappers that only embed `/brand/brand-mark.png` (absolute site path), so they are not usable on their own. The site itself uses this PNG for its favicon (`icon.svg`), the Apple touch icon (`apple-icon.tsx`: mark at 144 of 180 px on `#080D17`) and the OG image.

## Not copied (available if the app needs a splash or About screen)

All under `~/work/holomed/site/public/brand/`:

| File | Size | What it is |
|---|---|---|
| `full-logo.png` | 3000 x 3000 RGBA, 1.7 MB | Mark stacked above the "HOLO-MEDX" wordmark (content 2159 x 1510) |
| `header-logo.png` (identical copy: `header-logo-v2.png`) | 2172 x 724 RGBA, 463 KB | Horizontal lockup, mark left of wordmark |
| `header-wordmark.png` | 1601 x 262 RGBA, 274 KB | Wordmark only |
| `mark-paper.png` | 93 x 112 RGBA, 19 KB | Flat ivory, paper-textured "H" (no ring), used in the site nav. Low resolution, not for an app icon. |

There is no dark/light or monochrome variant of the chrome mark. The site draws the wordmark in text (`HOLO-MED` plus an `X` in `#66a1dc`, see `src/components/brand/Mark.tsx`).

## Brand colours (hex, where defined)

Defined as Tailwind v4 `@theme` tokens in `~/work/holomed/site/src/app/globals.css` (no tailwind config file, no manifest):

| Token | Hex | Use |
|---|---|---|
| `--color-ink-900` | `#080d17` | Page ground, also the site's Apple touch icon background. **Used as the app icon background.** |
| `--color-ink-850` / `800` / `700` / `600` | `#0b1220` / `#121a2a` / `#1c2738` / `#2c3a4f` | Dark ramp |
| `--color-on-ink` / `-2` / `-3` | `#edeae3` / `#a7aebb` / `#717b8c` | Text on dark |
| `--color-ivory-50` / `100` / `200` / `300` | `#f8f6f1` / `#f1eee7` / `#e5e1d7` / `#cfc9bc` | Light ramp |
| `--color-ink` / `-2` / `-3`, `--color-hairline` | `#172321` / `#4a5160` / `#7a8190`, `#ddd8cd` | Text and rules on light |
| `--color-accent` / `--color-accent-ink` | `#4d65ff` / `#2a3bd1` | The single UI accent |
| `--color-drape` | `#3d8ec4` | Material colour in figures |
| `--color-state-ok` / `-unsettled` / `-missing` | `#7fd1a0` / `#e2b556` / `#d1453b` | Product states, figures only |

Also in code, not in tokens: wordmark "X" `#66a1dc` (`Mark.tsx`, `opengraph-image.tsx`); OG gradient `#080d17` -> `#0c182b` -> `#12304f` (`opengraph-image.tsx`).
Colours inside the mark itself (sampled): outline `#2C4460`, mid blue `#436D9B` / `#6995C2`, highlights `#A7C4E1`.

## Fonts

- Brand wordmark font: Michroma Regular, `~/work/holomed/site/public/fonts/Michroma-Regular.ttf` (62,968 bytes; identical copy at `src/app/Michroma-Regular.ttf`). Loaded via `@font-face` in `globals.css`. A Google Fonts family; no licence file is in the repo.
- Body and UI: Geist, Geist Mono, Newsreader, loaded through `next/font/google` in `src/app/layout.tsx` (no font files in the repo).

## Generated icons (`tablet/platform/icons/`, script: `make_icons.py`)

- Icon background: `#080D17` (`--color-ink-900`). For the Android adaptive icon, set the background layer to this colour (`<color name="ic_launcher_background">#080D17</color>`).
- `ios/AppIcon-1024.png`: 1024 x 1024, RGB with no alpha channel; mark 676 px wide (66 %), centred.
- `android/mipmap-{m,h,xh,xxh,xxxh}dpi/ic_launcher.png` (48 / 72 / 96 / 144 / 192 px): rounded square (22 % radius), transparent corners, same mark proportions. `ic_launcher_round.png` is a circular variant for `android:roundIcon` (extra, delete if unused).
- `android/ic_launcher_foreground.png`: 432 x 432, transparent; the mark is 253 px wide and every opaque pixel sits inside the 264 px (66 dp) safe-zone circle.
- `preview.png`: iOS icon with iOS corner mask, Android adaptive under circle and rounded-square masks, the safe zone outlined, and the legacy sizes as shipped.
