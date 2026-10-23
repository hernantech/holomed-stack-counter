"""make_icon.py OUT.icns - draw the app icon (a stack of ring handles on graphite, the Theme.qml colours) with Qt, offscreen.
build_app.sh runs it with the bundled Python; iconutil turns the PNG set into an .icns."""
import os
import shutil
import subprocess
import sys
import tempfile

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PySide6.QtCore import QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QGuiApplication, QImage, QLinearGradient, QPainter, QPainterPath, QPen  # noqa: E402


def draw(n):
    img = QImage(n, n, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing, True)
    k = n / 1024.0
    body = QRectF(100 * k, 100 * k, 824 * k, 824 * k)              # macOS icon grid: 824 px body, ~185 px corner radius
    g = QLinearGradient(0, body.top(), 0, body.bottom())
    g.setColorAt(0, QColor('#2a2c30'))
    g.setColorAt(1, QColor('#18191b'))
    path = QPainterPath()
    path.addRoundedRect(body, 185 * k, 185 * k)
    p.fillPath(path, g)
    p.setPen(QPen(QColor('#2e3136'), max(1.0, 4 * k)))
    p.drawPath(path)
    r = 118 * k                                                      # five ring handles, stacked on a diagonal
    for i in range(5):
        c = QPointF((330 + 92 * i) * k, (330 + 92 * i) * k)
        col = QColor('#3fb6a8')
        col.setAlphaF(0.35 + 0.65 * (i + 1) / 5)
        p.setPen(QPen(col, 34 * k))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(c, r, r)
    p.end()
    return img


def main(out):
    QGuiApplication(['make_icon'])
    tmp = tempfile.mkdtemp()
    try:
        iconset = os.path.join(tmp, 'AppIcon.iconset')
        os.makedirs(iconset)
        for size in (16, 32, 128, 256, 512):
            for scale in (1, 2):
                name = f'icon_{size}x{size}' + ('@2x' if scale == 2 else '') + '.png'
                assert draw(size * scale).save(os.path.join(iconset, name)), name
        subprocess.run(['iconutil', '-c', 'icns', iconset, '-o', out], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main(sys.argv[1])
