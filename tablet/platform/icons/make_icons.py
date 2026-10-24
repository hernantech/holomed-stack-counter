"""make_icons.py - build the tablet app icon set from the HoloMedX brand mark.

Reads  ../../assets/brand/brand-mark.png (3000x3000 RGBA, transparent background, copied unchanged from the site)
Writes ios/AppIcon-1024.png, android/mipmap-*/ic_launcher{,_round}.png, android/ic_launcher_foreground.png, preview.png

Needs Pillow + numpy only. Run:  PYTHONNOUSERSITE=1 python make_icons.py
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / 'assets' / 'brand' / 'brand-mark.png'

BG = (0x08, 0x0D, 0x17)          # site --color-ink-900, the same ground the site's apple-icon uses
IOS_MARK_W = 0.66                # mark width as a fraction of the 1024 canvas (iOS + legacy Android)
SAFE_ZONE_PX = 264               # adaptive icon: 66 dp safe-zone circle on the 432 px (108 dp x 4) layer
LEGACY = {'mdpi': 48, 'hdpi': 72, 'xhdpi': 96, 'xxhdpi': 144, 'xxxhdpi': 192}


def load_mark():
    """The mark cropped to its pixels (2627x1940 for the current file) and its alpha as a float array."""
    im = Image.open(SRC).convert('RGBA')
    return im.crop(im.getchannel('A').point(lambda a: 255 if a > 8 else 0).getbbox())


def scaled(mark, width):
    return mark.resize((width, round(mark.height * width / mark.width)), Image.LANCZOS)


def centred(canvas, layer):
    canvas.alpha_composite(layer, ((canvas.width - layer.width) // 2, (canvas.height - layer.height) // 2))


def rounded_mask(n, radius_frac, ss=4):
    m = Image.new('L', (n * ss, n * ss), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, n * ss - 1, n * ss - 1), radius=radius_frac * n * ss, fill=255)
    return m.resize((n, n), Image.LANCZOS)


def circle_mask(n, ss=4):
    m = Image.new('L', (n * ss, n * ss), 0)
    ImageDraw.Draw(m).ellipse((0, 0, n * ss - 1, n * ss - 1), fill=255)
    return m.resize((n, n), Image.LANCZOS)


def tile(n, mark, mask=None):
    """Brand-ground tile of n px with the mark centred; mask (L image) makes the corners transparent."""
    im = Image.new('RGBA', (n, n), BG + (255,))
    centred(im, scaled(mark, round(n * IOS_MARK_W)))
    if mask is not None:
        im.putalpha(mask)
    return im


def foreground(mark):
    """432x432 adaptive layer: transparent, every opaque pixel of the mark inside the 264 px safe-zone circle."""
    a = np.asarray(mark.getchannel('A')) > 128
    ys, xs = np.nonzero(a)
    cy, cx = (mark.height - 1) / 2, (mark.width - 1) / 2
    r_max = float(np.hypot(xs - cx, ys - cy).max())
    width = int(mark.width * (SAFE_ZONE_PX / 2 - 2) / r_max)          # 2 px of margin inside the circle
    layer = Image.new('RGBA', (432, 432), (0, 0, 0, 0))
    centred(layer, scaled(mark, width))
    return layer, width


def main():
    mark = load_mark()
    print('mark', mark.size)

    # iOS: opaque RGB, no alpha channel
    ios = tile(1024, mark).convert('RGB')
    (HERE / 'ios').mkdir(exist_ok=True)
    ios.save(HERE / 'ios' / 'AppIcon-1024.png', optimize=True)

    # Android legacy (pre-8.0) launcher icons: rounded square, transparent corners; round variant for roundIcon
    master = tile(1024, mark, rounded_mask(1024, 0.22))
    master_round = tile(1024, mark, circle_mask(1024))
    for d, n in LEGACY.items():
        out = HERE / 'android' / f'mipmap-{d}'
        out.mkdir(parents=True, exist_ok=True)
        master.resize((n, n), Image.LANCZOS).save(out / 'ic_launcher.png', optimize=True)
        master_round.resize((n, n), Image.LANCZOS).save(out / 'ic_launcher_round.png', optimize=True)

    # Android adaptive foreground (background colour is BG, set in the resource XML)
    fg, fg_w = foreground(mark)
    fg.save(HERE / 'android' / 'ic_launcher_foreground.png', optimize=True)
    print('foreground mark width', fg_w, 'px of 432 (safe-zone circle', SAFE_ZONE_PX, 'px)')

    # preview: iOS (rounded as iOS draws it) | Android adaptive in a circle mask | adaptive in a squircle-ish mask | legacy sizes
    ss = 512
    ios_p = ios.resize((ss, ss), Image.LANCZOS).convert('RGBA')
    ios_p.putalpha(rounded_mask(ss, 0.2237))
    adaptive = Image.new('RGBA', (432, 432), BG + (255,))
    adaptive.alpha_composite(fg)
    ad = adaptive.resize((ss, ss), Image.LANCZOS)
    ad_round = ad.copy()
    ad_round.putalpha(circle_mask(ss))
    ad_sq = ad.copy()
    ad_sq.putalpha(rounded_mask(ss, 0.30))
    safe = ad.copy()                                                     # adaptive layer with the safe-zone circle outlined
    d = ImageDraw.Draw(safe)
    r = SAFE_ZONE_PX / 432 * ss / 2
    d.ellipse((ss / 2 - r, ss / 2 - r, ss / 2 + r, ss / 2 + r), outline=(255, 80, 80), width=2)
    W, H, pad = 4 * ss + 5 * 40, ss + 420, 40
    sheet = Image.new('RGBA', (W, H), (221, 224, 229, 255))
    try:
        font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 22)
    except OSError:
        font = ImageFont.load_default()
    dr = ImageDraw.Draw(sheet)
    for i, (im, label) in enumerate([(ios_p, 'iOS 1024 (iOS corner mask)'), (ad_round, 'Android adaptive, circle mask'),
                                      (ad_sq, 'Android adaptive, rounded-square mask'), (safe, 'adaptive layer + 66 dp safe zone')]):
        x = pad + i * (ss + pad)
        sheet.alpha_composite(im, (x, pad))
        dr.text((x, pad + ss + 12), label, fill=(40, 44, 52), font=font)
    x = pad
    y = pad + ss + 60
    for d_name, n in LEGACY.items():
        for src in ('ic_launcher.png', 'ic_launcher_round.png'):
            im = Image.open(HERE / 'android' / f'mipmap-{d_name}' / src).convert('RGBA')
            sheet.alpha_composite(im, (x, y + (192 - n)))
            x += n + 16
        x += 10
    dr.text((pad, y + 192 + 14), 'legacy launcher PNGs as shipped: 48 / 72 / 96 / 144 / 192 px, square + round', fill=(40, 44, 52), font=font)
    sheet.convert('RGB').save(HERE / 'preview.png', optimize=True)


if __name__ == '__main__':
    main()
