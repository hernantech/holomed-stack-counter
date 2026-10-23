#!/usr/bin/env python
"""qt_app.py - Qt/QML desktop GUI: live PTZ camera feed (or a local file) + the pool v1 stack counter overlay.

  mac/gui/run_qt.sh [--source cam102|cam129|file:<path>|none] [--no-counter] [--grab out.png --grab-after 40]

Same backend as the web app (pipeline.py / sources.py: ffmpeg decode, newest-frame counting worker, overlay layers,
resource monitor). The QML (qml/) holds no JavaScript: all logic is Python.
  - qt_view.py turns Pipeline.state() into rows / strings / series (pure Python);
  - Backend (here) puts them into list models the QML binds to, paints the video (FrameItem) and the plots (SparklineItem)
    as Python-drawn items, keeps the QML controls in sync (checked / active / currentIndex) and connects every control's
    signal to a Python slot (Backend.bind), so the QML has no signal handlers either.
View only: no PTZ / zoom / focus / settings commands are sent.
"""
import argparse
import os
import signal
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
MAC = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, MAC)        # macshim, resmon
os.environ.setdefault('PYTHONNOUSERSITE', '1')

import numpy as np  # noqa: E402
from PySide6.QtCore import (QAbstractListModel, QMetaObject, QModelIndex, QObject, QPointF, QRectF, Qt, QTimer, QUrl,  # noqa: E402
                            SIGNAL, Property, Signal, Slot)
from PySide6.QtGui import (QColor, QFont, QGuiApplication, QImage, QFontMetrics, QLinearGradient, QPainter,  # noqa: E402
                           QPainterPath, QPen)
from PySide6.QtQml import QmlElement, QQmlApplicationEngine  # noqa: E402
from PySide6.QtQuick import QQuickPaintedItem  # noqa: E402
from PySide6.QtQuickControls2 import QQuickStyle  # noqa: E402

import pipeline as P  # noqa: E402
import qt_view as V  # noqa: E402
import sources as S  # noqa: E402

QML_IMPORT_NAME = 'HoloGui'
QML_IMPORT_MAJOR_VERSION = 1

TOGGLES = dict(tgCounter='counter', tgMasks='masks', tgInstances='instances', tgOverlay='overlay', tgBoxes='boxes',
               tgPoints='points', tgHeat='heat')
CHIPS = tuple(f'pChip{i}' for i in range(len(V.MINP)))
SELECTS = ('selMask', 'selCounter')
OBJECTS = (*TOGGLES, *CHIPS, *SELECTS, 'segCam102', 'segCam129', 'segFile', 'fileMenu', 'miVideo', 'miFolder', 'miPath', 'btnSnap', 'pathField',
           'pathDlg', 'fileDlg', 'folderDlg', 'scSnap', 'scCam1', 'scCam2', 'frame', 'spCpu', 'spRam', 'spMcpu', 'spGpu')


@QmlElement
class FrameItem(QQuickPaintedItem):
    """Paints the newest video frame, letterboxed into the item, then the labels the pipeline asks for (count tags, names)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._img, self._tags = None, []
        self.setRenderTarget(QQuickPaintedItem.FramebufferObject)

    def paint(self, painter):
        img = self._img
        if img is None:
            return
        w, h = self.width(), self.height()
        k = min(w / img.width(), h / img.height())
        tw, th = img.width() * k, img.height() * k
        ox, oy = (w - tw) / 2, (h - th) / 2
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.drawImage(QRectF(ox, oy, tw, th), img)
        for t in self._tags:
            self._tag(painter, ox + t['x'] * tw, oy + t['y'] * th, t, (ox, oy, tw, th))

    @staticmethod
    def _tag(p, x, y, t, box):
        ox, oy, tw, th = box
        big = t['kind'] == 'count'
        font = QFont(QGuiApplication.font())
        font.setPixelSize(22 if big else 11)
        font.setWeight(QFont.DemiBold if big else QFont.Normal)
        p.setFont(font)
        fm = QFontMetrics(font)
        pad_x, pad_y = (11, 4) if big else (6, 2)
        w, h = fm.horizontalAdvance(t['text']) + 2 * pad_x, fm.height() + 2 * pad_y
        rx = min(max(ox + 4, x), ox + tw - w - 4)
        ry = min(max(oy + 4, y - h - (8 if big else 3)), oy + th - h - 4)       # sits just above its object, kept inside the frame
        rect = QRectF(rx, ry, w, h)
        p.setPen(QPen(QColor(t['color']), 2) if big else Qt.NoPen)
        p.setBrush(QColor(24, 25, 27, 225 if big else 150))
        p.drawRoundedRect(rect, h / 2 if big else 4, h / 2 if big else 4)
        p.setPen(QColor(236, 236, 233) if big else QColor(236, 236, 233, 215))
        p.drawText(rect, Qt.AlignCenter, t['text'])

    def setImage(self, img, tags=()):
        self._img, self._tags = img, list(tags)
        self.update()


@QmlElement
class SparklineItem(QQuickPaintedItem):
    """One resource plot: name and current value above, the last 2 minutes below, a tick where each count update started."""
    WINDOW_S = 120.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._d = None

    def setSeries(self, label, value, ts, ys, marks, colour, fixed_max):
        self._d = (label, value, list(ts or []), list(ys or []), list(marks or []), QColor(colour), fixed_max)
        self.update()

    def paint(self, p):
        if self._d is None:
            return
        label, value, ts, ys, marks, col, fmax = self._d
        w, h, top = self.width(), self.height(), 18.0
        p.setRenderHint(QPainter.Antialiasing, True)
        font = QFont(QGuiApplication.font())
        font.setPixelSize(12)
        p.setFont(font)
        p.setPen(QColor(V.MUTED))
        p.drawText(QRectF(0, 0, w, top), Qt.AlignLeft | Qt.AlignVCenter, label)
        p.setPen(QColor(V.TEXT))
        p.drawText(QRectF(0, 0, w, top), Qt.AlignRight | Qt.AlignVCenter, value)
        plot = QRectF(0, top + 2, w, h - top - 2)
        p.fillRect(QRectF(0, h - 1, w, 1), QColor('#2e3136'))              # baseline
        pts = [(t, y) for t, y in zip(ts, ys) if y is not None]
        if not pts or w < 2 or plot.height() < 4:
            return
        t0 = ts[-1] - self.WINDOW_S
        top_v = fmax if fmax > 0 else max(y for _, y in pts) * 1.15 or 1.0
        x_of = lambda t: (t - t0) / self.WINDOW_S * w
        y_of = lambda v: plot.bottom() - 2 - min(1.0, v / top_v) * (plot.height() - 4)
        for a, _b, counting in marks:                                       # a hairline where each update started
            if a >= t0:
                p.fillRect(QRectF(round(x_of(a)), plot.top(), 1, plot.height()), QColor(255, 255, 255, 38 if counting else 18))
        line = QPainterPath()
        for i, (t, y) in enumerate(pts):
            (line.moveTo if i == 0 else line.lineTo)(QPointF(x_of(t), y_of(y)))
        area = QPainterPath(line)
        area.lineTo(QPointF(x_of(pts[-1][0]), plot.bottom()))
        area.lineTo(QPointF(x_of(pts[0][0]), plot.bottom()))
        area.closeSubpath()
        grad = QLinearGradient(0, plot.top(), 0, plot.bottom())
        top_c, bot_c = QColor(col), QColor(col)
        top_c.setAlpha(70)
        bot_c.setAlpha(0)
        grad.setColorAt(0, top_c)
        grad.setColorAt(1, bot_c)
        p.fillPath(area, grad)
        p.setPen(QPen(col, 1.5))
        p.drawPath(line)


class RowsModel(QAbstractListModel):
    """A list of dicts as a Qt model; rows are updated in place so the QML delegates are not rebuilt every poll."""

    def __init__(self, roles, parent=None):
        super().__init__(parent)
        self._roles, self._rows = list(roles), []

    def roleNames(self):
        return {Qt.UserRole + 1 + i: r.encode() for i, r in enumerate(self._roles)}

    def rowCount(self, parent=QModelIndex()):
        return len(self._rows)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or role < Qt.UserRole + 1:
            return None
        return self._rows[index.row()].get(self._roles[role - Qt.UserRole - 1])

    def setRows(self, rows):
        if rows == self._rows:
            return
        if len(rows) == len(self._rows):
            self._rows = rows
            self.dataChanged.emit(self.index(0), self.index(len(rows) - 1))
        else:
            self.beginResetModel()
            self._rows = rows
            self.endResetModel()


class Backend(QObject):
    toastChanged = Signal()
    chromeChanged = Signal()
    frameReady = Signal()

    def __init__(self, args):
        super().__init__()
        self._toast, self._item, self._w, self._state = '', None, {}, {}
        self._latest, self._pending, self._lock = None, False, threading.Lock()
        kv = ('label', 'value', 'tint')
        stk = ('number', 'numberTint', 'title', 'detail', 'note', 'noteTint', 'noteBg', 'noteVisible', 'ringCount', 'ringTint')
        opt = ('optLabel', 'optOk', 'optTint', 'optNote', 'optNoteVisible', 'optActive')
        self._models = dict(update=RowsModel(kv, self), evidence=RowsModel(kv, self), resources=RowsModel(kv, self),
                            runtime=RowsModel(kv, self), stacks=RowsModel(stk, self), mask=RowsModel(opt, self),
                            counter=RowsModel(opt, self))
        self._c = dict(statusText='', statusTint=V.FAINT, sourceName='', sourceDetail='', updateText='', updateTint=V.FAINT,
                       emptyNote='', classesNote='', maskNote='', maskNoteTint=V.FAINT, counterNote='', modelText='', modelTint=V.MUTED)
        self._ids = dict(selMask=[], selCounter=[])                  # drop-down index -> id, from the last state
        self.frameReady.connect(self._deliver)                       # emitted from the publisher thread -> queued to this one
        self.pl = P.Pipeline(args, frame_cb=self._on_frame)
        if args.source.startswith('file:'):
            self.pl.set_source('file', os.path.abspath(os.path.expanduser(args.source[5:])))   # absolute: macshim chdirs
        elif args.source != 'none':
            self.pl.set_source(args.source)
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._poll)
        self._timer.start()

    # ---------------------------------------------------------------- models and texts the QML binds to
    @Property(QObject, constant=True)
    def updateModel(self): return self._models['update']

    @Property(QObject, constant=True)
    def evidenceModel(self): return self._models['evidence']

    @Property(QObject, constant=True)
    def resourcesModel(self): return self._models['resources']

    @Property(QObject, constant=True)
    def runtimeModel(self): return self._models['runtime']

    @Property(QObject, constant=True)
    def stacksModel(self): return self._models['stacks']

    @Property(QObject, constant=True)
    def maskOptions(self): return self._models['mask']

    @Property(QObject, constant=True)
    def counterOptions(self): return self._models['counter']

    # header / footer / notes: plain strings and colours, re-read by the QML whenever chromeChanged fires
    statusText = Property(str, lambda s: s._c['statusText'], notify=chromeChanged)
    statusTint = Property(str, lambda s: s._c['statusTint'], notify=chromeChanged)
    sourceName = Property(str, lambda s: s._c['sourceName'], notify=chromeChanged)
    sourceDetail = Property(str, lambda s: s._c['sourceDetail'], notify=chromeChanged)
    updateText = Property(str, lambda s: s._c['updateText'], notify=chromeChanged)
    updateTint = Property(str, lambda s: s._c['updateTint'], notify=chromeChanged)
    maskNote = Property(str, lambda s: s._c['maskNote'], notify=chromeChanged)
    maskNoteTint = Property(str, lambda s: s._c['maskNoteTint'], notify=chromeChanged)
    counterNote = Property(str, lambda s: s._c['counterNote'], notify=chromeChanged)
    modelText = Property(str, lambda s: s._c['modelText'], notify=chromeChanged)
    modelTint = Property(str, lambda s: s._c['modelTint'], notify=chromeChanged)
    emptyNote = Property(str, lambda s: s._c['emptyNote'], notify=chromeChanged)
    classesNote = Property(str, lambda s: s._c['classesNote'], notify=chromeChanged)
    emptyVisible = Property(bool, lambda s: bool(s._c['emptyNote']), notify=chromeChanged)
    classesVisible = Property(bool, lambda s: bool(s._c['classesNote']), notify=chromeChanged)

    @Property(str, notify=toastChanged)
    def toast(self): return self._toast

    def _say(self, msg):
        self._toast = msg
        self.toastChanged.emit()

    # ---------------------------------------------------------------- frames (publisher thread -> GUI thread)
    def _on_frame(self, bgr, tags=()):
        h, w = bgr.shape[:2]
        bgr = np.ascontiguousarray(bgr)
        img = QImage(bgr.data, w, h, bgr.strides[0], QImage.Format_BGR888).copy()   # deep copy: bgr is reused / freed
        with self._lock:
            self._latest = (img, tags)
            fire, self._pending = not self._pending, True
        if fire:                                                     # at most one delivery in flight: never queue a backlog
            self.frameReady.emit()

    def _deliver(self):
        with self._lock:
            latest, self._pending = self._latest, False
        if self._item is not None and latest is not None:
            self._item.setImage(*latest)

    # ---------------------------------------------------------------- state -> view
    def _poll(self):
        try:
            self._state = st = self.pl.state()
            self._models['update'].setRows(V.update_rows(st))
            self._models['evidence'].setRows(V.evidence_rows(st))
            self._models['resources'].setRows(V.resource_rows(st))
            self._models['runtime'].setRows(V.runtime_rows(st))
            self._models['stacks'].setRows(V.stack_rows(st))
            self._models['mask'].setRows(V.mask_options(st))
            self._models['counter'].setRows(V.counter_options(st))
            M = st.get('models') or {}
            self._ids = dict(selMask=[o['id'] for o in (M.get('mask') or {}).get('options', [])],
                             selCounter=[o['id'] for o in (M.get('counter') or {}).get('options', [])])
            chrome = dict(V.chrome(st), emptyNote=V.empty_note(st), classesNote=V.classes_note(st))
            if chrome != self._c:
                self._c = chrome
                self.chromeChanged.emit()
            for name, label, value, ts, ys, marks, colour, fmax in V.sparklines(st):
                self._w[name].setSeries(label, value, ts, ys, marks, colour, fmax)
            for name, want in V.select_state(st).items():           # the drop-downs show the selection (a failed load reverts it)
                if want >= 0 and self._w[name].property('currentIndex') != want:
                    self._w[name].setProperty('currentIndex', want)
            for name, want in V.widget_state(st).items():           # the controls show what the pipeline really is
                prop = 'checked' if name in TOGGLES else 'active'
                if self._w[name].property(prop) != want:
                    self._w[name].setProperty(prop, want)
        except Exception as e:                                       # keep the UI alive
            S.log(f'view update failed: {e!r}')

    # ---------------------------------------------------------------- wiring: Python owns every control's signals
    def bind(self, root):
        """Find the QML controls by objectName, connect their signals to Python, and show the first state."""
        self._root = root           # keep the wrapper: looked-up child wrappers are invalidated when their parent's is collected
        self._w = {n: root.findChild(QObject, n) for n in OBJECTS}
        missing = [n for n, o in self._w.items() if o is None]
        if missing:
            raise SystemExit(f'QML objects not found: {missing}')
        w = self._w
        on = lambda name, sig, fn: QObject.connect(w[name], SIGNAL(sig), fn)
        on('segCam102', 'clicked()', lambda *_: self.setSource('cam102'))
        on('segCam129', 'clicked()', lambda *_: self.setSource('cam129'))
        on('scCam1', 'activated()', lambda *_: self.setSource('cam102'))
        on('scCam2', 'activated()', lambda *_: self.setSource('cam129'))
        on('segFile', 'clicked()', lambda *_: QMetaObject.invokeMethod(w['fileMenu'], 'popup'))
        on('miVideo', 'triggered()', lambda *_: QMetaObject.invokeMethod(w['fileDlg'], 'open'))
        on('miFolder', 'triggered()', lambda *_: QMetaObject.invokeMethod(w['folderDlg'], 'open'))
        on('miPath', 'triggered()', lambda *_: QMetaObject.invokeMethod(w['pathDlg'], 'open'))
        on('fileDlg', 'accepted()', lambda *_: self.loadUrl(w['fileDlg'].property('selectedFile')))
        on('folderDlg', 'accepted()', lambda *_: self.loadUrl(w['folderDlg'].property('selectedFolder')))
        on('pathDlg', 'accepted()', lambda *_: self.loadPath(w['pathField'].property('text')))
        on('pathField', 'accepted()', lambda *_: QMetaObject.invokeMethod(w['pathDlg'], 'accept'))
        on('btnSnap', 'clicked()', lambda *_: self.snapshot())
        on('scSnap', 'activated()', lambda *_: self.snapshot())
        on('selMask', 'activated(int)', lambda i, *_: self.pick('mask', i))
        on('selCounter', 'activated(int)', lambda i, *_: self.pick('counter', i))
        for i, name in enumerate(CHIPS):
            on(name, 'clicked()', lambda *_, v=V.MINP[i]: self.setMinP(float(v)))
        for name, key in TOGGLES.items():
            on(name, 'toggled()', lambda *_, n=name, k=key: self.toggle(k, bool(w[n].property('checked'))))
        self._item = w['frame']
        self._poll()

    # ---------------------------------------------------------------- actions
    def setSource(self, kind):
        self.pl.set_source(kind)
        self._say('')
        self._poll()

    def loadPath(self, text):
        path = QUrl(text).toLocalFile() if text.startswith('file:') else text
        path = os.path.abspath(os.path.expanduser(path.strip()))
        if not os.path.exists(path):
            self._say(f'not found: {path}')
            return
        self.pl.set_source('file', path)
        self._say('')
        self._poll()

    def loadUrl(self, url):
        self.loadPath(url.toLocalFile())

    def pick(self, which, index):
        """A drop-down row was chosen: switch the mask model / the counter heads. A mask model may load in the background."""
        ids = self._ids['selMask' if which == 'mask' else 'selCounter']
        if not 0 <= index < len(ids):
            return
        try:
            (self.pl.set_mask_model if which == 'mask' else self.pl.set_counter)(ids[index])
            self._say('')
        except ValueError as e:
            self._say(str(e))
        self._poll()

    def toggle(self, name, value):
        self.pl.toggle(**{name: value})
        self._poll()

    def setMinP(self, v):
        self.pl.toggle(minp=v)
        self._poll()

    def snapshot(self):
        try:
            r = self.pl.snapshot()
            self._say(f"saved {r['dir']}/{r['name']}_*")
        except Exception as e:
            self._say(f'snapshot failed: {e}')

    def shutdown(self):
        summary = self.pl.shutdown()
        if summary:
            import resmon
            S.log(resmon.fmt(summary))
        S.cancel_forwards()


def build(argv=None):
    ap = argparse.ArgumentParser()
    P.add_args(ap)
    ap.add_argument('--stream-fps', type=float, default=15.0, help='max frame rate handed to the window')
    ap.add_argument('--stream-w', type=int, default=1600, help='width of the composed frame handed to the window')
    ap.add_argument('--grab', default='', help='save a screenshot of the window to this png after --grab-after s, then quit')
    ap.add_argument('--grab-after', type=float, default=40.0)
    a, qt_argv = ap.parse_known_args(argv)
    a.clean_overlay = True                                          # outlines on the video; labels are drawn by Qt (FrameItem)
    os.environ.pop('QT_QPA_PLATFORM_PLUGIN_PATH', None)             # an opencv wheel can point Qt at its own plugins
    QQuickStyle.setStyle('Basic')                                    # the native macOS style ignores custom colours
    app = QGuiApplication(['qt_app'] + qt_argv)
    app.setApplicationName('Stack counter')
    font = QFont('Avenir Next')                                      # one humanist family for the whole UI
    font.setPixelSize(13)
    app.setFont(font)
    backend = Backend(a)
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty('backend', backend)
    engine.load(QUrl.fromLocalFile(os.path.join(HERE, 'qml', 'main.qml')))
    if not engine.rootObjects():
        backend.shutdown()
        raise SystemExit('QML failed to load')
    backend.bind(engine.rootObjects()[0])
    app.aboutToQuit.connect(backend.shutdown)
    return a, app, engine, backend


def main():
    a, app, engine, backend = build()

    def on_signal(sig, _frame):
        S.log(f'signal {signal.Signals(sig).name}: quitting')
        app.quit()
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    app.lastWindowClosed.connect(lambda: S.log('last window closed: quitting'))
    tick = QTimer()                                                  # lets Python run its signal handlers inside the Qt loop
    tick.start(250)
    tick.timeout.connect(lambda: None)
    if a.grab:
        def grab():
            root = engine.rootObjects()[0]
            ok = root.grabWindow().save(a.grab)
            S.log(f'window grab -> {a.grab} ({"ok" if ok else "FAILED"})')
            app.quit()
        QTimer.singleShot(int(a.grab_after * 1000), grab)
    S.log('Qt window up (Ctrl-C or close the window to quit)')
    code = app.exec()
    os._exit(code)          # daemon worker threads + torch: don't wait for interpreter teardown


if __name__ == '__main__':
    main()
