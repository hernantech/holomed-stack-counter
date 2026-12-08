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

While the weights it needs are missing (macshim.missing_weights), the app opens a setup screen instead (qml/Setup.qml, class
Setup): what is missing, where it goes (the data root, macshim.ROOT), the fetch command, and a button that runs it. The models
download with the team member's AWS key; without one (or after S3 refused it) the setup screen first opens a small key window
(KEY_QML) that stores the key with fetch_models.py --setup-s3, then runs the download.
--selftest imports every module, parses the CoLSR config and loads the screens (setup, its key window, main; no weights, camera
or network needed; works with QT_QPA_PLATFORM=offscreen), then exits 0, or 1 with the error.
"""
import argparse
import os
import shlex
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MAC = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, MAC)        # macshim, resmon
os.environ.setdefault('PYTHONNOUSERSITE', '1')

import numpy as np  # noqa: E402
from PySide6.QtCore import (QAbstractListModel, QMetaObject, QModelIndex, QObject, QPointF, QRectF, Qt, QTimer, QUrl,  # noqa: E402
                            SIGNAL, Property, Signal, Slot)
from PySide6.QtGui import (QColor, QDesktopServices, QFont, QGuiApplication, QImage, QFontMetrics, QLinearGradient,  # noqa: E402
                           QPainter, QPainterPath, QPen)
from PySide6.QtQml import QmlElement, QQmlApplicationEngine  # noqa: E402
from PySide6.QtQuick import QQuickPaintedItem  # noqa: E402
from PySide6.QtQuickControls2 import QQuickStyle  # noqa: E402

import pipeline as P  # noqa: E402
import qt_view as V  # noqa: E402
import recorder as REC  # noqa: E402
import relay as RELAY  # noqa: E402
import sources as S  # noqa: E402
import macshim  # noqa: E402  (already imported by pipeline: paths, data root)
import modelzoo  # noqa: E402

QML_IMPORT_NAME = 'HoloGui'
QML_IMPORT_MAJOR_VERSION = 1

TOGGLES = dict(tgCounter='counter', tgMasks='masks', tgInstances='instances', tgOverlay='overlay', tgBoxes='boxes',
               tgPoints='points', tgHeat='heat')
REC_TOGGLES = dict(tgRecRaw='raw', tgRecVideo='video')               # what to record (Pipeline.record_config); labels are always on
CHIPS = tuple(f'pChip{i}' for i in range(len(V.MINP)))
RCHIPS = tuple(f'rChip{i}' for i in range(len(V.RES_CHIPS)))
FCHIPS = tuple(f'fChip{i}' for i in range(len(V.FPS_CHIPS)))
SELECTS = ('selMask', 'selCounter', 'selDevice')
POWER = dict(pwRun='running', pwPause='paused', pwOff='off')         # the power switch's segments (Pipeline.set_power)
RELAY_BINDS = dict(rbLocal='localhost', rbTailscale='tailscale', rbAll='all')   # the relay's bind segments (Pipeline.set_relay)
OBJECTS = (*TOGGLES, *REC_TOGGLES, *CHIPS, *RCHIPS, *FCHIPS, *SELECTS, *POWER, 'segCam102', 'segCam129', 'segFile', 'fileMenu', 'miVideo',
           'miFolder', 'miPath', 'btnSnap', 'btnRec', 'btnRec2', 'btnReveal', 'pathField', 'pathDlg', 'fileDlg', 'folderDlg', 'scSnap', 'scRec',
           'scPause', 'scOff', 'scCam1', 'scCam2', 'frame', 'spCpu', 'spRam', 'spMcpu', 'spGpu',
           'tgRelay', *RELAY_BINDS, 'relayPort', *(f'cpRelay{i}' for i in range(V.RELAY_ROWS)))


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

    def __init__(self, args, pipeline=None):
        super().__init__()
        self._toast, self._item, self._w, self._state = '', None, {}, {}
        self._latest, self._pending, self._lock = None, False, threading.Lock()
        kv = ('label', 'value', 'tint')
        stk = ('number', 'numberTint', 'title', 'detail', 'note', 'noteTint', 'noteBg', 'noteVisible', 'ringCount', 'ringTint')
        opt = ('optLabel', 'optOk', 'optTint', 'optNote', 'optNoteVisible', 'optActive')
        self._models = dict(update=RowsModel(kv, self), evidence=RowsModel(kv, self), resources=RowsModel(kv, self),
                            runtime=RowsModel(kv, self), stacks=RowsModel(stk, self), mask=RowsModel(opt, self),
                            counter=RowsModel(opt, self), device=RowsModel(opt, self), rec=RowsModel(kv, self),
                            tablet=RowsModel(kv, self))
        self._c = dict(statusText='', statusTint=V.FAINT, sourceName='', sourceDetail='', updateText='', updateTint=V.FAINT,
                       emptyNote='', classesNote='', maskNote='', maskNoteTint=V.FAINT, counterNote='', deviceNote='',
                       deviceNoteTint=V.FAINT, modelText='', modelTint=V.MUTED,
                       recText='Record', recOn=False, recStatus='', recTint=V.FAINT, recNote='', recNoteTint=V.MUTED, recFiles='',
                       recSourceFps='Source', powerText='', powerTint=V.FAINT, relayStatus='', relayTint=V.FAINT, relayOn=False, tabletVisible=False,
                       **{f'relayUrl{i}': '' for i in range(V.RELAY_ROWS)}, **{f'relayNote{i}': '' for i in range(V.RELAY_ROWS)})
        self._ids = dict(selMask=[], selCounter=[], selDevice=[])    # drop-down index -> id, from the last state
        self.frameReady.connect(self._deliver)                       # emitted from the publisher thread -> queued to this one
        self.pl = pipeline if pipeline is not None else P.Pipeline(args, frame_cb=self._on_frame)
        if args.source.startswith('file:'):
            self.pl.set_source('file', os.path.abspath(os.path.expanduser(args.source[5:])))   # absolute: macshim chdirs
        elif args.source != 'none':
            self.pl.set_source(args.source)
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        if getattr(args, 'record', False) and args.source != 'none':
            self._auto_t0 = time.monotonic()
            QTimer.singleShot(300, self._auto_record)                # --record: start as soon as the source object exists

    def _auto_record(self):
        try:
            self.pl.record(True)
            S.log('recording started (--record)')
        except REC.RecordError as e:
            if 'no source' in str(e) and time.monotonic() - self._auto_t0 < 30:
                QTimer.singleShot(300, self._auto_record)
            else:
                S.log(f'--record: {e}')
                self._say(str(e))

    # ---------------------------------------------------------------- models and texts the QML binds to
    @Property(QObject, constant=True)
    def updateModel(self): return self._models['update']

    @Property(QObject, constant=True)
    def evidenceModel(self): return self._models['evidence']

    @Property(QObject, constant=True)
    def resourcesModel(self): return self._models['resources']

    @Property(QObject, constant=True)
    def tabletModel(self): return self._models['tablet']

    @Property(QObject, constant=True)
    def runtimeModel(self): return self._models['runtime']

    @Property(QObject, constant=True)
    def stacksModel(self): return self._models['stacks']

    @Property(QObject, constant=True)
    def maskOptions(self): return self._models['mask']

    @Property(QObject, constant=True)
    def counterOptions(self): return self._models['counter']

    @Property(QObject, constant=True)
    def deviceOptions(self): return self._models['device']

    @Property(QObject, constant=True)
    def recordModel(self): return self._models['rec']

    # the recorder: the header button's text, the red dot, time and size; the Record tab's status line and file names
    recText = Property(str, lambda s: s._c['recText'], notify=chromeChanged)
    recOn = Property(bool, lambda s: bool(s._c['recOn']), notify=chromeChanged)
    recStatus = Property(str, lambda s: s._c['recStatus'], notify=chromeChanged)
    recTint = Property(str, lambda s: s._c['recTint'], notify=chromeChanged)
    recNote = Property(str, lambda s: s._c['recNote'], notify=chromeChanged)
    recNoteTint = Property(str, lambda s: s._c['recNoteTint'], notify=chromeChanged)
    recFiles = Property(str, lambda s: s._c['recFiles'], notify=chromeChanged)
    recSourceFps = Property(str, lambda s: s._c['recSourceFps'], notify=chromeChanged)
    powerText = Property(str, lambda s: s._c['powerText'], notify=chromeChanged)
    powerTint = Property(str, lambda s: s._c['powerTint'], notify=chromeChanged)
    tabletVisible = Property(bool, lambda s: bool(s._c['tabletVisible']), notify=chromeChanged)
    powerVisible = Property(bool, lambda s: bool(s._c['powerText']), notify=chromeChanged)
    relayStatus = Property(str, lambda s: s._c['relayStatus'], notify=chromeChanged)
    relayTint = Property(str, lambda s: s._c['relayTint'], notify=chromeChanged)
    relayOn = Property(bool, lambda s: bool(s._c['relayOn']), notify=chromeChanged)
    relayUrl0 = Property(str, lambda s: s._c['relayUrl0'], notify=chromeChanged)
    relayUrl1 = Property(str, lambda s: s._c['relayUrl1'], notify=chromeChanged)
    relayUrl2 = Property(str, lambda s: s._c['relayUrl2'], notify=chromeChanged)
    relayUrl3 = Property(str, lambda s: s._c['relayUrl3'], notify=chromeChanged)
    relayNote0 = Property(str, lambda s: s._c['relayNote0'], notify=chromeChanged)
    relayNote1 = Property(str, lambda s: s._c['relayNote1'], notify=chromeChanged)
    relayNote2 = Property(str, lambda s: s._c['relayNote2'], notify=chromeChanged)
    relayNote3 = Property(str, lambda s: s._c['relayNote3'], notify=chromeChanged)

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
    deviceNote = Property(str, lambda s: s._c['deviceNote'], notify=chromeChanged)
    deviceNoteTint = Property(str, lambda s: s._c['deviceNoteTint'], notify=chromeChanged)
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
            self._models['device'].setRows(V.device_options(st))
            self._models['rec'].setRows(V.rec_rows(st))
            self._models['tablet'].setRows(V.tablet_rows(st))
            M = st.get('models') or {}
            self._ids = dict(selMask=[o['id'] for o in (M.get('mask') or {}).get('options', [])],
                             selCounter=[o['id'] for o in (M.get('counter') or {}).get('options', [])],
                             selDevice=[o['id'] for o in (M.get('device') or {}).get('options', [])])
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
                prop = 'checked' if name in TOGGLES or name in REC_TOGGLES else 'active'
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
        on('btnRec', 'clicked()', lambda *_: self.record_toggle())
        on('btnRec2', 'clicked()', lambda *_: self.record_toggle())
        on('scRec', 'activated()', lambda *_: self.record_toggle())
        on('btnReveal', 'clicked()', lambda *_: self.reveal())
        for name, state in POWER.items():
            on(name, 'clicked()', lambda *_, s=state: self.power(s))
        on('scPause', 'activated()', lambda *_: self.power('running' if self.pl.power == 'paused' else 'paused'))
        on('scOff', 'activated()', lambda *_: self.power('running' if self.pl.power == 'off' else 'off'))
        on('tgRelay', 'toggled()', lambda *_: self.relay(on=bool(w['tgRelay'].property('checked'))))
        for name, b in RELAY_BINDS.items():
            on(name, 'clicked()', lambda *_, b=b: self.relay(bind=b))
        on('relayPort', 'accepted()', lambda *_: self.relay(port=w['relayPort'].property('text')))
        for i in range(V.RELAY_ROWS):
            on(f'cpRelay{i}', 'clicked()', lambda *_, i=i: self.copy_relay(i))
        on('selMask', 'activated(int)', lambda i, *_: self.pick('mask', i))
        on('selCounter', 'activated(int)', lambda i, *_: self.pick('counter', i))
        on('selDevice', 'activated(int)', lambda i, *_: self.pick('device', i))
        for i, name in enumerate(CHIPS):
            on(name, 'clicked()', lambda *_, v=V.MINP[i]: self.setMinP(float(v)))
        for i, name in enumerate(RCHIPS):
            on(name, 'clicked()', lambda *_, v=V.RES_CHIPS[i]: self.record_config(res=v))
        for i, name in enumerate(FCHIPS):
            on(name, 'clicked()', lambda *_, v=V.FPS_CHIPS[i]: self.record_config(fps=v))
        for name, key in TOGGLES.items():
            on(name, 'toggled()', lambda *_, n=name, k=key: self.toggle(k, bool(w[n].property('checked'))))
        for name, key in REC_TOGGLES.items():
            on(name, 'toggled()', lambda *_, n=name, k=key: self.record_config(**{k: bool(w[n].property('checked'))}))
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
        """A drop-down row was chosen: switch the mask model / the counter heads / the counter's device. A mask model loads in
        the background; a device switch reloads the counter in the worker."""
        name, fn = dict(mask=('selMask', self.pl.set_mask_model), counter=('selCounter', self.pl.set_counter),
                        device=('selDevice', self.pl.set_device))[which]
        ids = self._ids[name]
        if not 0 <= index < len(ids):
            return
        try:
            fn(ids[index])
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

    def record_toggle(self):
        """Record / Stop (the header button, the Record tab's button, Ctrl+R)."""
        try:
            st = self.pl.record(not self.pl.rec.on)
            self._say('' if st.get('on') else f"saved {st['last']['dir']}" if st.get('last') else '')
        except REC.RecordError as e:
            self._say(f'cannot record: {e}')
        self._poll()

    def record_config(self, **kw):
        try:
            self.pl.record_config(**kw)
        except ValueError as e:
            self._say(str(e))
        self._poll()

    def power(self, state):
        """Run / Pause / Off (the header control, Ctrl+P, Ctrl+Shift+P)."""
        try:
            self.pl.set_power(state)
            self._say('')
        except ValueError as e:
            self._say(str(e))
        self._poll()

    def relay(self, on=None, bind=None, port=None):
        """The System tab's "Forward to clients" switch, bind segments and port field (Pipeline.set_relay)."""
        try:
            if port is not None:
                port = int(str(port).strip()) if str(port).strip() else None
            self.pl.set_relay(on, bind=bind, port=port)
            self._say('')
        except ValueError as e:
            self._say(str(e))
        self._poll()

    def copy_relay(self, i):
        """Copy a client URL (login included) to the clipboard."""
        url = self._c.get(f'relayUrl{i}', '')
        if url:
            QGuiApplication.clipboard().setText(url)
            self._say('Client URL copied')

    def reveal(self):
        """Open the running / last recording's folder in the Finder, else the recordings folder."""
        R = self._state.get('recording') or {}
        d = (R if R.get('on') else R.get('last') or {}).get('dir')
        if not d or not os.path.isdir(d):
            d = R.get('dir') or P.OUT
            os.makedirs(d, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(d))

    def shutdown(self):
        summary = self.pl.shutdown()
        if summary:
            import resmon
            S.log(resmon.fmt(summary))
        S.cancel_forwards()


# ==================================================================== first run: the setup screen
FETCH = os.path.join(macshim.DEPLOYMENT, 'tools', 'fetch_models.py')
sys.path.insert(0, os.path.dirname(FETCH))
import model_bundle as MB  # noqa: E402


def fetch_command(option='--bundle'):
    """The terminal command that fetches what the app needs into the data root (or, with '--setup-s3', stores the AWS key)."""
    if macshim.BUNDLED:    # code root = HolomedStackCounter.app/Contents/Resources/app
        cmd = shlex.quote(os.path.join(os.path.dirname(os.path.dirname(macshim.DEPLOYMENT)), 'MacOS', 'fetch-models'))
        default = macshim.APP_SUPPORT
    else:
        cmd = f'cd {shlex.quote(macshim.DEPLOYMENT)} && python tools/fetch_models.py'
        default = macshim.DEPLOYMENT
    cmd += ' ' + option
    if option == '--bundle' and os.path.realpath(macshim.ROOT) != os.path.realpath(default):
        cmd += ' --dest ' + shlex.quote(macshim.ROOT)
    return cmd


# The setup screen's key window, loaded as if it were qml/SetupKey.qml (so Theme, Btn and Heading resolve). Declarative only,
# like Setup.qml: its texts come from `setup`, and Setup.bind_key reads the fields and connects the buttons by objectName.
KEY_QML = '''import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ApplicationWindow {
    width: 600
    height: 440
    minimumWidth: 520
    minimumHeight: 420
    visible: false
    flags: Qt.Dialog
    modality: Qt.ApplicationModal
    title: "Stack counter: team AWS key"
    color: Theme.bg

    palette {
        window: Theme.bg
        windowText: Theme.text
        base: Theme.surface
        text: Theme.text
        button: Theme.surface
        buttonText: Theme.text
        highlight: Theme.accent
        highlightedText: "#0c1f1c"
        mid: Theme.line
        placeholderText: Theme.faint
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 28
        spacing: 12

        Text { text: "Team AWS key"; color: Theme.text; font.pixelSize: 20; font.weight: Font.DemiBold }
        Text { text: setup.keyNote; color: Theme.muted; font.pixelSize: 13; wrapMode: Text.Wrap; Layout.fillWidth: true }
        Heading { text: "Access key ID"; Layout.topMargin: 6 }
        TextField { objectName: "keyId"; font.pixelSize: 13; Layout.fillWidth: true }
        Heading { text: "Secret access key" }
        TextField { objectName: "keySecret"; echoMode: TextInput.Password; font.pixelSize: 13; Layout.fillWidth: true }
        Text { text: setup.keyStore; color: Theme.faint; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
        Item { Layout.fillHeight: true }
        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            Btn { objectName: "btnKeySave"; text: "Save key and download" }
            Item { Layout.fillWidth: true }
            Btn { objectName: "btnKeyCancel"; text: "Cancel" }
        }
    }
}
'''
GETPASS_NOISE = ('GetPassWarning', 'fallback_getpass(', 'Password input may be echoed')   # --setup-s3 reads a pipe, not a tty


class Setup(QObject):
    """qml/Setup.qml: which weights are missing and where they go, the fetch command, and Fetch models, which runs
    tools/fetch_models.py --bundle --dest <data root> and shows its progress. The download needs the team member's AWS key:
    with none set up (MB.credentials()), or after S3 refused it, Fetch models opens the key window (KEY_QML) instead, which
    stores the key with fetch_models.py --setup-s3 (the key goes through its stdin, never argv), then runs the download.
    Once the complete runtime set is verified, on_ready() opens the main window. Quitting stops the worker and removes its
    download and staging files."""
    changed = Signal()
    INTRO = ('Setting up the models for first use: all six mask models and the pool v1 counter. '
             'The counter opens automatically when setup finishes. Later launches use the saved models.')
    SOURCES = ("The models download from the team's private S3 release archive with your team AWS key: AWS_ACCESS_KEY_ID / "
               'AWS_SECRET_ACCESS_KEY, else the AWS profile AWS_PROFILE (default holomed) in ~/.aws/credentials. If none is set '
               'up, setup asks for it first. Setup checks the archive and every model, installs them in the data folder, then '
               'removes the download and temporary files.')
    KEY_NOTE = ('The models are available to team members with an AWS key. Enter your access key ID and secret access key '
                '(a team admin can create them for you); setup then downloads the models.')
    KEY_REFUSED = ('S3 refused the download with the AWS key from {source}. Enter a team key that can read the model '
                   'bundle, or Cancel to keep this one and retry later.')
    KEY_STORE = ('The key is stored as AWS profile [{profile}] in ~/.aws/credentials, readable only by you, the same way '
                 'fetch-models --setup-s3 stores it.')
    KEY_BUTTON = 'Enter AWS key…'

    def __init__(self, missing, on_ready, parent=None):
        super().__init__(parent)
        self.on_ready, self._rows = on_ready, RowsModel(('label', 'path'), self)
        self._proc, self._lines, self._lock, self._t0, self._w = None, [], threading.Lock(), 0.0, {}
        self._job, self._need_key, self._key_root, self._k, self._missing, self._kid = None, False, None, {}, [], ''
        self._reader = None
        self._c = dict(statusText='Preparing model setup…', statusTint=V.FAINT, logText='', logOpacity=0.0, fetchText='Download models',
                       fetchEnabled=True, fetchOpacity=1.0, missingTitle='', keyNote=self.KEY_NOTE)
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._tick)
        self._show(missing)

    rootPath = Property(str, lambda s: macshim.ROOT, constant=True)
    command = Property(str, lambda s: fetch_command(), constant=True)
    intro = Property(str, lambda s: s.INTRO, constant=True)
    sourcesNote = Property(str, lambda s: s.SOURCES, constant=True)
    keyStore = Property(str, lambda s: s.KEY_STORE.format(profile=MB.aws_profile()), constant=True)
    keyNote = Property(str, lambda s: s._c['keyNote'], notify=changed)
    statusText = Property(str, lambda s: s._c['statusText'], notify=changed)
    statusTint = Property(str, lambda s: s._c['statusTint'], notify=changed)
    logText = Property(str, lambda s: s._c['logText'], notify=changed)
    logOpacity = Property(float, lambda s: s._c['logOpacity'], notify=changed)
    fetchText = Property(str, lambda s: s._c['fetchText'], notify=changed)
    fetchEnabled = Property(bool, lambda s: s._c['fetchEnabled'], notify=changed)
    fetchOpacity = Property(float, lambda s: s._c['fetchOpacity'], notify=changed)
    missingTitle = Property(str, lambda s: s._c['missingTitle'], notify=changed)

    @Property(QObject, constant=True)
    def missingModel(self): return self._rows

    def _set(self, **kw):
        self._c.update(kw)
        self.changed.emit()

    def _show(self, missing):
        self._missing = list(missing)
        self._rows.setRows([dict(label=m['label'], path=os.path.relpath(m['path'], macshim.ROOT)) for m in missing])
        self._set(missingTitle=f'Required models missing: {len(missing)}' if missing else 'Verifying the runtime model set')

    def bind(self, root):
        self._root = root
        self._w = {n: root.findChild(QObject, n) for n in ('btnFetch', 'btnCopy', 'btnOpen', 'btnCheck', 'btnQuit')}
        missing = [n for n, o in self._w.items() if o is None]
        if missing:
            raise SystemExit(f'QML objects not found: {missing}')
        on = lambda name, fn: QObject.connect(self._w[name], SIGNAL('clicked()'), fn)
        on('btnFetch', lambda *_: self.fetch())
        on('btnCopy', lambda *_: (QGuiApplication.clipboard().setText(fetch_command()), self._set(statusText='Command copied.')))
        on('btnOpen', lambda *_: self.open_root())
        on('btnCheck', lambda *_: self.check())
        on('btnQuit', lambda *_: QGuiApplication.quit())

    def bind_key(self, root):
        """The key window (KEY_QML): two fields and two buttons, connected here like bind() does for the setup screen."""
        self._key_root = root
        self._k = {n: root.findChild(QObject, n) for n in ('keyId', 'keySecret', 'btnKeySave', 'btnKeyCancel')}
        missing = [n for n, o in self._k.items() if o is None]
        if missing:
            raise SystemExit(f'QML objects not found in the AWS key window: {missing}')
        QObject.connect(self._k['btnKeySave'], SIGNAL('clicked()'), lambda *_: self.save_key())
        QObject.connect(self._k['keySecret'], SIGNAL('accepted()'), lambda *_: self.save_key())   # Return in the secret field
        QObject.connect(self._k['btnKeyCancel'], SIGNAL('clicked()'), lambda *_: self.cancel_key())

    def ask_key(self, note):
        """Open the key window; the setup screen's button reopens it until a key is stored (or Cancel keeps the current one)."""
        self._set(keyNote=note, statusText='Model setup needs your team AWS key: enter it in the AWS key window.',
                  statusTint=V.WARN, fetchText=self.KEY_BUTTON, fetchEnabled=True, fetchOpacity=1.0)
        if self._key_root is not None:
            self._key_root.show()
            self._key_root.raise_()
            self._key_root.requestActivate()

    def save_key(self):
        if self._proc is not None:
            return
        kid, secret = (str(self._k[n].property('text') or '').strip() for n in ('keyId', 'keySecret'))
        if not kid or not secret or any(c.isspace() for c in kid + secret):
            self._set(keyNote=self.KEY_NOTE + ' Fill in both fields, without spaces.')
            return
        self._k['keySecret'].setProperty('text', '')
        self._key_root.hide()
        self._kid = kid
        # fetch_models --setup-s3 asks for the key ID (input), the secret (getpass: no tty here, so it reads stdin) and, if the
        # profile already exists, whether to replace it (y). Its exit code is its access check over models.json's S3 objects,
        # not the bundle's; whether the key was stored is checked afterwards (_tick), and the download then tests the key.
        self._start([sys.executable, '-u', FETCH, '--setup-s3'], 'key', fetch_command('--setup-s3'), feed=f'{kid}\n{secret}\ny\n')

    def cancel_key(self):
        self._k['keySecret'].setProperty('text', '')
        self._key_root.hide()
        self._need_key = False
        if MB.credentials():
            self._set(statusText='Model setup can retry with the current AWS key.', statusTint=V.WARN, fetchText='Retry setup')
        else:
            self._set(statusText=f'Model setup needs your team AWS key. Click {self.KEY_BUTTON} when you have one.',
                      statusTint=V.WARN, fetchText=self.KEY_BUTTON)

    def open_root(self):
        os.makedirs(macshim.ROOT, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(macshim.ROOT))

    def check(self):
        """Look again; open the main window if everything is there."""
        if self._proc is not None:
            return False
        missing = macshim.missing_weights()
        self._show(missing)
        if missing:
            self._set(statusText=f'Still missing {len(missing)}.', statusTint=V.WARN)
            return False
        if not MB.installed(macshim.ROOT):
            self._set(statusText='Runtime models still need verification. Retry model setup.', statusTint=V.WARN)
            return False
        self._set(statusText='All models are in place. Opening the counter…', statusTint=V.ACCENT)
        QTimer.singleShot(700, self.on_ready)
        return True

    def fetch(self):
        """Download models. Open the key window instead after S3 refused the key, or when weights are missing (so the bundle
        must download) and no team AWS key is set up. With every weight present the install only verifies them, keyless."""
        if self._proc is not None:
            return
        if self._need_key or (self._missing and not MB.credentials()):
            self.ask_key(self._c['keyNote'] if self._need_key else self.KEY_NOTE)
            return
        os.makedirs(macshim.ROOT, exist_ok=True)
        self._start([sys.executable, '-u', FETCH, '--bundle', '--dest', macshim.ROOT], 'install', fetch_command())

    def _start(self, cmd, job, shown, feed=None):
        """Run fetch_models.py (job 'install' or 'key') and show its output; feed goes to its stdin (the key, never argv)."""
        S.log('fetch: ' + ' '.join(shlex.quote(c) for c in cmd))
        self._lines, self._job = ['$ ' + shown], job
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          stdin=subprocess.PIPE if feed else subprocess.DEVNULL,
                                          start_new_session=True, env=dict(os.environ, PYTHONNOUSERSITE='1'))
        except OSError as e:
            self._set(statusText=f'Could not start model setup: {e}. Retry to continue.', statusTint=V.BAD)
            return
        if feed:
            try:
                self._proc.stdin.write(feed.encode())
                self._proc.stdin.close()
            except OSError:
                pass                                                     # it already exited; its output says why
        self._reader = threading.Thread(target=self._read, args=(self._proc,), daemon=True)
        self._reader.start()
        self._t0 = time.monotonic()
        self._set(fetchText='Storing the key…' if job == 'key' else 'Setting up…', fetchEnabled=False, fetchOpacity=0.45,
                  logOpacity=1.0, statusTint=V.WARN)
        self._timer.start()
        self._tick()

    def _read(self, proc):
        for raw in proc.stdout:
            line = raw.decode('utf-8', 'replace').rstrip()
            if any(n in line for n in GETPASS_NOISE):
                continue
            with self._lock:
                self._lines = (self._lines + [line])[-200:]

    def _tick(self):
        p = self._proc
        if p is None:
            return
        code = p.poll()
        if code is not None:
            self._reader.join(timeout=2)            # its last lines (the error that decides what to do next) follow the exit
        with self._lock:
            lines = list(self._lines)
        log = '\n'.join(lines[-16:])
        t = int(time.monotonic() - self._t0)
        if code is None:
            label = 'Storing the AWS key' if self._job == 'key' else 'Model setup'
            self._set(logText=log, statusText=f'{label}: {t // 60} min {t % 60:02d} s. ' + (log.splitlines()[-1] if log else 'Preparing…'))
            return
        self._timer.stop()
        self._proc = None
        self._set(logText=log, fetchText='Retry setup', fetchEnabled=True, fetchOpacity=1.0)
        if self._job == 'key':
            cred = MB.credentials()
            if cred and cred['key'] == self._kid:
                self._need_key = False
                self._set(statusText='AWS key saved. Downloading the models…', statusTint=V.WARN)
                self.fetch()
            else:
                self._need_key = True
                why = ('AWS_ACCESS_KEY_ID in the environment takes precedence' if cred and cred['source'] == 'environment variables'
                       else f'the log below says why (exit {code})')
                self._set(statusText=f'The new AWS key is not in use: {why}. Click {self.KEY_BUTTON} to try again.',
                          statusTint=V.BAD, fetchText=self.KEY_BUTTON)
            return
        if code == 0 and self.check():
            return
        if any(MB.ACCESS_HINT in line for line in lines):                # no key, or S3 refused it (BundleAccessError)
            self._need_key = True
            cred = MB.credentials()
            if cred:
                self.ask_key(self.KEY_REFUSED.format(source=cred['source']))
                self._set(statusText='S3 refused the model download with this AWS key. Enter a team key in the AWS key '
                                     'window, or Cancel and retry later.', statusTint=V.BAD)
            else:
                self.ask_key(self.KEY_NOTE)
            return
        self._set(statusText=f'Model setup did not finish (exit {code}). Check your connection and free disk space, '
                             'then retry. Downloaded temporary files are removed automatically.', statusTint=V.BAD)

    def stop(self):
        """Quitting: stop a running fetch and everything it started."""
        p = self._proc
        if p is not None and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            except OSError:
                pass


# ==================================================================== the screens
class Ui:
    """Opens the setup screen while required weights are missing, else (or once they are there) the main window."""

    def __init__(self, a, app, engine):
        self.a, self.app, self.engine = a, app, engine
        self.backend = self.setup = self.root = self.setup_root = self.key_root = None

    def needed(self):
        return macshim.missing_weights(mask=self.a.mask_model == modelzoo.DEFAULT_ID, counter=self.a.counter)

    def start(self):
        missing = self.needed()
        if missing or (macshim.BUNDLED and not MB.installed(macshim.ROOT)):
            S.log(f'{len(missing)} required weight files missing under {macshim.ROOT}: setup screen')
            self.show_setup(missing)
            QTimer.singleShot(0, self.setup.fetch)
        else:
            self.show_main()

    def _load(self, name, text=None):
        """Load qml/<name>, or the QML source `text` as if it were that file (its directory's types resolve the same way)."""
        n = len(self.engine.rootObjects())
        url = QUrl.fromLocalFile(os.path.join(HERE, 'qml', name))
        if text is None:
            self.engine.load(url)
        else:
            self.engine.loadData(text.encode('utf-8'), url)
        if len(self.engine.rootObjects()) == n:
            raise SystemExit(f'QML failed to load: {name}')
        return self.engine.rootObjects()[-1]

    def show_setup(self, missing):
        self.setup = Setup(missing, self.show_main)
        self.engine.rootContext().setContextProperty('setup', self.setup)
        self.root = self.setup_root = self._load('Setup.qml')
        self.setup.bind(self.root)
        self.key_root = self._load('SetupKey.qml', KEY_QML)             # hidden until Setup.ask_key
        self.setup.bind_key(self.key_root)
        self.app.aboutToQuit.connect(self.setup.stop)

    def show_main(self, pipeline=None):
        if self.backend is not None:
            return
        self.backend = Backend(self.a, pipeline)
        self.engine.rootContext().setContextProperty('backend', self.backend)
        try:
            root = self._load('main.qml')
        except SystemExit:
            self.backend.shutdown()
            raise
        self.backend.bind(root)
        self.app.aboutToQuit.connect(self.backend.shutdown)
        self.root = root
        if self.key_root is not None:
            self.key_root.hide()
        if self.setup_root is not None:
            self.setup_root.close()                                  # after the main window is up: closing the last one quits


def build(argv=None):
    ap = argparse.ArgumentParser()
    P.add_args(ap)
    ap.add_argument('--stream-fps', type=float, default=15.0, help='max frame rate handed to the window')
    ap.add_argument('--stream-w', type=int, default=1600, help='width of the composed frame handed to the window')
    ap.add_argument('--grab', default='', help='save a screenshot of the window to this png after --grab-after s, then quit')
    ap.add_argument('--grab-after', type=float, default=40.0)
    ap.add_argument('--record', action='store_true', help='start recording as soon as the source is set (see --record-video / --no-record-raw)')
    ap.add_argument('--quit-after', type=float, default=0.0, help='quit after this many seconds (unattended runs)')
    ap.add_argument('--selftest', action='store_true', help='import everything, load the screens, exit 0 (or 1); no weights needed')
    a, qt_argv = ap.parse_known_args(argv)
    a.clean_overlay = True                                          # outlines on the video; labels are drawn by Qt (FrameItem)
    os.environ.pop('QT_QPA_PLATFORM_PLUGIN_PATH', None)             # an opencv wheel can point Qt at its own plugins
    QQuickStyle.setStyle('Basic')                                    # the native macOS style ignores custom colours
    app = QGuiApplication(['qt_app'] + qt_argv)
    app.setApplicationName('Stack counter')
    font = QFont('Avenir Next')                                      # one humanist family for the whole UI
    font.setPixelSize(13)
    app.setFont(font)
    engine = QQmlApplicationEngine()
    return a, app, engine, Ui(a, app, engine)


# ==================================================================== --selftest
class IdlePipeline(P.Pipeline):
    """Pipeline's state(), toggles and selectors over no source and no loaded model: the main window's data for --selftest.
    No worker or publisher thread; the resource monitor runs so the plots have data."""

    def __init__(self, a):                                           # noqa: the parts of Pipeline.__init__ that state() reads
        import resmon
        self.a, self.frame_cb = a, None
        self.classes = tuple(c for c in a.classes.split(',') if c)
        self.src = self.src_kind = None
        self.gen, self.result = 0, None
        self.counter_on, self.masks_on, self.overlay_on, self.inst_on = a.counter, True, True, True
        self.boxes_on, self.points_on, self.heat_on, self.minp = True, True, False, 0.2
        self.rt = dict(masker='not loaded (selftest)', counter='off', device=None, error=None, load_s={})
        self.counter_sel = a.counter_heads
        self.device_sel = (a.device or macshim.app_device_name()).strip().lower()
        self.dev_opts, self._dev_req, self._trim_req = macshim.devices(), False, False
        self.threads = P.thread_budget(a)
        self.overlap, self._spec, self._ov_masker, self._last_comps = bool(a.overlap), None, None, True
        self.ov_stats = dict(parallel=0, sequential=0, wasted=0, mismatch=0, wait_s=[], fwd_s=[], masks_s=[])
        self.res_t, self.lat_s = [], []
        self.upd_ms = []
        self.entries, _ = modelzoo.load_registry(a.registry, self.classes)
        self.mm = modelzoo.MaskerManager(self.entries)
        self.switch, self.stream_ts, self.n_updates, self.marks, self.last_snapshot, self.lc = None, [], 0, [], None, None
        self.link = None
        self.rec = REC.Recorder(os.path.join(macshim.OUT, 'recordings'), ffmpeg=S.FFMPEG, backend=a.record_backend, log=S.log)
        self.rec.configure(res=a.record_res, fps=a.record_fps, raw=a.record_raw, video=a.record_video)
        self.power, self.run_ev, self._unload_req, self._power_t0, self._raw = 'running', threading.Event(), False, None, None
        self.run_ev.set()
        self.power_info = dict(state='running', since=time.time(), pending=None, first_update_s=None, unload_s=None,
                               rss_before_gb=None, rss_after_gb=None, load_s=None)
        self.relay, self._relay_lock, self._fixed_urls, self.relay_fallback = RELAY.Relay(S.CAMS, S.cam_rtsp_url, log=S.log), threading.Lock(), set(), None
        self._relay_req, self._relay_want, self._relay_dirty, self._relay_busy = threading.Lock(), False, False, False
        self.mon = resmon.ResourceMonitor(interval=0.25).start()

    def set_source(self, kind, path=None):
        self.src_kind = None if kind == 'none' else kind

    def shutdown(self):
        self.rec.stop('app closed')
        return self.mon.stop() if self.mon else None


def selftest(a, app, ui):
    """Everything the app imports, the CoLSR config the counter parses, the registry, and the QML screens (setup, its AWS
    key window, main) bound and rendered once. Weights are reported, not required. Returns the exit code."""
    import importlib
    import tempfile
    import traceback
    t0 = time.monotonic()
    say = lambda *x: print('[selftest]', *x, flush=True)
    try:
        say(f'python {sys.version.split()[0]} ({sys.executable}), Qt platform {QGuiApplication.platformName()}')
        say(f'code root {macshim.DEPLOYMENT} (bundled: {macshim.BUNDLED}); data root {macshim.ROOT}')
        for m in ('numpy', 'scipy', 'cv2', 'PIL', 'torch', 'torchvision', 'transformers', 'tokenizers', 'timm', 'safetensors',
                  'onnxruntime', 'psutil', 'pycocotools', 'matplotlib', 'addict', 'yapf', 'supervision', 'resmon'):
            importlib.import_module(m)
        LC, dev = macshim.install('auto')                            # torch + the CoLSR repo (colsr_infer chdirs into it) + patches
        for m in ('live_feed', 'live_masks', 'live_count', 'infer_real', 'build_tokens', 'cache_colsr_feats', 'orient_field',
                  'real_v2', 'build_field_cache', 'train_qset', 'train_head', 'rfdetr_post'):
            importlib.import_module(m)
        import torch
        import onnxruntime as ort
        BT, CI = sys.modules['build_tokens'], sys.modules['colsr_infer']
        args = CI.build_args(BT.CFG, BT.DATASETS, macshim.CKPT, tempfile.mkdtemp(prefix='holomed_selftest_'))  # exec's the .py config
        from models.registry import MODULE_BUILD_FUNCS                # CoLSR's model registry (the repo is on sys.path now)
        assert args.modelname in MODULE_BUILD_FUNCS._module_dict, args.modelname
        say(f'imports ok; torch {torch.__version__} on {dev}, onnxruntime {ort.__version__}; CoLSR config ok '
            f'(model {args.modelname}, caption {args.val_label_list[0]!r}, text encoder {args.text_encoder_type})')
        x = torch.nn.functional.conv2d(torch.ones(1, 3, 8, 8), torch.ones(4, 3, 3, 3))
        assert float(x.sum()) == 4 * 36 * 27 and 'CPUExecutionProvider' in ort.get_available_providers()
        entries, problem = modelzoo.load_registry(a.registry)
        say(f'registry {modelzoo.REGISTRY}: {len(entries)} mask models, {sum(e["enabled"] for e in entries)} with files here'
            + (f'; {problem}' if problem else ''))
        missing = macshim.missing_weights()
        say(f'weights: {len(macshim.required_weights()) - len(missing)} of {len(macshim.required_weights())} present'
            + (f'; missing {", ".join(m["label"] for m in missing)}' if missing else ''))

        def render(root, name):
            for _ in range(20):
                app.processEvents()
                time.sleep(0.02)
            img = root.grabWindow()
            assert not img.isNull() and img.width() > 100, f'{name}: empty grab'
            if a.grab:
                path = a.grab.replace('.png', f'_{name}.png')
                img.save(path)
                say(f'{name}: grabbed {img.width()}x{img.height()} -> {path}')
            else:
                say(f'{name}: rendered {img.width()}x{img.height()}')

        ui.show_setup(missing or [dict(label='(example) ' + lab, path=p) for lab, p, _ in macshim.required_weights()[:2]])
        render(ui.setup_root, 'setup')
        ui.setup.ask_key(ui.setup.KEY_NOTE)                          # the AWS key window: loaded, bound, shown and rendered
        render(ui.key_root, 'key')
        ui.setup.cancel_key()
        assert not ui.key_root.isVisible(), 'AWS key window still open after Cancel'
        ui.show_main(IdlePipeline(a))                               # also closes the setup window
        render(ui.root, 'main')
        ui.backend.toggle('heat', True)                              # a Python slot round trip: pipeline -> view model -> QML
        ui.backend.pick('counter', 1)
        assert ui.backend.pl.counter_sel == macshim.COUNTERS[1]['id']
        gpu_ok = macshim.gpu_available()[0]                          # the device selector: metal where the GPU is usable, else refused
        ids = [d['id'] for d in macshim.DEVICES]
        ui.backend.pick('device', ids.index('cpu'))
        assert ui.backend.pl.device_sel == 'cpu'
        ui.backend.pick('device', ids.index('metal'))
        assert ui.backend.pl.device_sel == ('metal' if gpu_ok else 'cpu'), (ui.backend.pl.device_sel, ui.backend.toast)
        say(f"app default device {macshim.app_device_name()} -> {macshim.app_default_device()} here")
        say(f"device selector ok ({', '.join(d['id'] + ('' if d['available'] else ' (n/a)') for d in macshim.devices())})")
        ui.backend.power('paused')                                   # the power switch's round trip (no models to unload here)
        assert ui.backend.pl.power == 'paused' and not ui.backend.pl.run_ev.is_set()
        ui.backend.power('running')
        assert ui.backend.pl.power == 'running' and ui.backend.pl.run_ev.is_set() and ui.backend.pl.power_info['pending'] == 'resume'
        ui.backend.record_config(res='720p', fps='30', video=True)
        ui.backend.record_toggle()                                   # no source: the toast says so, nothing starts
        assert not ui.backend.pl.rec.on and (ui.backend.pl.rec.res, ui.backend.pl.rec.fps_mode, ui.backend.pl.rec.want_video) == ('720p', '30', True) \
            and 'no source' in ui.backend.toast, ui.backend.toast
        ui.backend.shutdown()
        rec_dir = tempfile.mkdtemp(prefix='holomed_selftest_rec_')    # the recorder itself: 2 s of synthetic frames + labels per encoder
        ff, _ = REC.find_ffmpeg(S.FFMPEG)
        backends = (['ffmpeg'] if ff and REC.has_videotoolbox(ff) else []) + ['cv2']
        for be in backends:
            say('recorder ' + REC.selfcheck(rec_dir, ffmpeg=S.FFMPEG, backend=be))
        say('recorder ' + REC.selfcheck(rec_dir, ffmpeg=S.FFMPEG, backend=backends[0], fps_mode='30'))   # 15 fps source -> 30 fps file
        say(RELAY.selfcheck(log=lambda *x: None))                       # the bundled relay starts, answers on its API, stops (or is reported missing)
        if not ff:
            say('recorder: ffmpeg not found; labelled videos would use the cv2 fallback (not crash-safe), and a camera cannot be copied')
        import shutil
        shutil.rmtree(rec_dir, ignore_errors=True)
        say(f'ok in {time.monotonic() - t0:.1f} s')
        return 0
    except BaseException:                                            # SystemExit from a missing QML object counts as a failure
        traceback.print_exc()
        say('FAILED')
        return 1


def main():
    a, app, engine, ui = build()
    if a.selftest:
        os._exit(selftest(a, app, ui))
    ui.start()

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
            ok = ui.root.grabWindow().save(a.grab)                    # the window that is up: setup screen or main window
            S.log(f'window grab -> {a.grab} ({"ok" if ok else "FAILED"})')
            app.quit()
        QTimer.singleShot(int(a.grab_after * 1000), grab)
    if a.quit_after > 0:
        QTimer.singleShot(int(a.quit_after * 1000), lambda: (S.log(f'--quit-after {a.quit_after:g} s: quitting'), app.quit()))
    S.log('Qt window up (Ctrl-C or close the window to quit)')
    code = app.exec()
    os._exit(code)          # daemon worker threads + torch: don't wait for interpreter teardown


if __name__ == '__main__':
    main()
