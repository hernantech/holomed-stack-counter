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

class PenInput : public QObject {
    Q_OBJECT
public:
    explicit PenInput(QObject *parent = nullptr);

    bool down() const { return m_down; }                       // the Pencil is touching the screen
    qint64 sinceLastMs() const;                                // ms since the last Pencil event of any kind; -1 if none yet
    bool hasTouch() const { return m_hasTouch; }
    QPointF lastTouch() const { return m_touch; }              // where the Pencil last pressed or dragged, window coordinates

protected:
    bool eventFilter(QObject *obj, QEvent *ev) override;

private:
    QElapsedTimer m_clock;                                     // monotonic; started at construction
    qint64 m_lastMs = -1;                                      // m_clock time of the last Pencil event
    bool m_down = false;
    bool m_hasTouch = false;
    QPointF m_touch;
};
