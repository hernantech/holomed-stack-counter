// The Apple Pencil / S Pen as a finger. On iOS and Android Qt delivers the stylus as QTabletEvent (never as touch) and
// Qt Quick hands tablet events to pointer handlers only, so the controls (Button, Chip) never see the Pencil and a tap on a
// chip lying over the video is taken by the video's handlers. This app-wide event filter turns each Pencil press, drag and
// release into a QMouseEvent that carries the same device, and consumes the tablet event; hover moves (no button) pass
// through untouched. macOS (cocoa) already synthesises mouse events from a tablet, so the filter is installed on iOS and
// Android only (Backend::bind).
#pragma once

#include <QElapsedTimer>
#include <QObject>
#include <QPointF>
#include <QPointer>
#include <QQuickItem>

class QTouchEvent;

// Palm rejection: while the Pencil is down, or within kPalmMs of its last event (hover counts), a finger touch that STARTS
// inside the video viewport is dropped, whole sequence, until all its fingers lift: it does not exit Glance and pans and
// pinches nothing. Touches that start outside the viewport (buttons, the panel) pass through.
constexpr int kPalmMs = 1500;

class PenInput : public QObject {
    Q_OBJECT
public:
    explicit PenInput(QObject *parent = nullptr);

    bool down() const { return m_down; }                       // the Pencil is touching the screen
    qint64 sinceLastMs() const;                                // ms since the last Pencil event of any kind; -1 if none yet
    bool hasTouch() const { return m_hasTouch; }
    QPointF lastTouch() const { return m_touch; }              // where the Pencil last pressed or dragged, window coordinates
    void setViewport(QQuickItem *viewport) { m_viewport = viewport; }    // the video's rectangle: where a palm is rejected

protected:
    bool eventFilter(QObject *obj, QEvent *ev) override;

private:
    bool penNear() const;                                      // down, or within kPalmMs of the last Pencil event
    bool palmTouch(QTouchEvent *te);                           // true: drop this touch event
    QPointer<QQuickItem> m_viewport;
    bool m_dropTouch = false;                                  // the current touch sequence started in the viewport near the Pencil
    QElapsedTimer m_clock;                                     // monotonic; started at construction
    qint64 m_lastMs = -1;                                      // m_clock time of the last Pencil event
    bool m_down = false;
    bool m_hasTouch = false;
    QPointF m_touch;
};
