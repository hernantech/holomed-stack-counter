// The stroke layer over the video, for the video modes that take a stroke (circle: a loop around a region; draw: freehand ink;
// note: a tap on an island). One pointer draws a stroke; the item reports it when the pointer lifts.
//
//   Pencil / S Pen   arrives as the mouse events PenInput makes of it (device type Stylus); a desktop mouse likewise.
//   Finger           touch events, so that a second finger can cancel the stroke. Once a Pencil has been used in this
//                    session (PenInput knows) a finger draws nothing: the hand holding the Pencil is not a stroke.
//                    Not so with `tapMode` (note mode): a tap is deliberate, so a finger may tap after the Pencil too;
//                    PenInput's palm rejection still drops a finger that lands while the Pencil is near.
//
// Everything is in this item's own coordinates (it fills the video's viewport). The item draws nothing itself: Circle.qml
// draws `stroke` live and the fitted `box` dashed; Backend maps the stroke to the source frame and sends it.
#pragma once

#include <QList>
#include <QPointF>
#include <QPolygonF>
#include <QQuickItem>

class PenInput;
class QMouseEvent;
class QTouchEvent;

class CircleCapture : public QQuickItem {
    Q_OBJECT
    QML_ELEMENT
    Q_PROPERTY(QList<QPointF> stroke READ stroke NOTIFY strokeChanged)       // the stroke being drawn
    Q_PROPERTY(QList<QPointF> box READ box NOTIFY boxChanged)                // the fitted region, a closed outline
    Q_PROPERTY(qreal boxOpacity READ boxOpacity NOTIFY boxOpacityChanged)    // 1 while shown, 0 once it should fade
    Q_PROPERTY(bool tapMode READ tapMode WRITE setTapMode NOTIFY tapModeChanged)    // note mode: a finger may stroke after the Pencil

public:
    CircleCapture();

    void setPen(const PenInput *pen) { m_pen = pen; }       // iOS / Android: has the Pencil been used in this session
    QList<QPointF> stroke() const { return m_stroke; }
    QList<QPointF> box() const { return m_box; }
    qreal boxOpacity() const { return m_boxOpacity; }
    bool drawing() const { return m_drawing; }
    bool tapMode() const { return m_tapMode; }
    void setTapMode(bool on);

    void showBox(const QPolygonF &outline);                 // a closed outline in this item's coordinates, fully opaque
    void hideBox();                                         // opacity to 0 (the QML fades it)
    void cancel();                                          // drop the stroke being drawn, if any

signals:
    void strokeStarted();
    void strokeFinished(const QPolygonF &stroke);           // the pointer lifted
    void strokeChanged();
    void boxChanged();
    void boxOpacityChanged();
    void tapModeChanged();

protected:
    void mousePressEvent(QMouseEvent *e) override;
    void mouseMoveEvent(QMouseEvent *e) override;
    void mouseReleaseEvent(QMouseEvent *e) override;
    void mouseUngrabEvent() override;
    void touchEvent(QTouchEvent *e) override;
    void touchUngrabEvent() override;
    void itemChange(ItemChange change, const ItemChangeData &value) override;

private:
    enum class Source { None, Mouse, Touch };
    bool penUsed() const;
    void begin(Source src, const QPointF &p);
    void add(const QPointF &p);
    void finish(const QPointF &p);

    const PenInput *m_pen = nullptr;                        // owned by Backend, which outlives this item
    bool m_tapMode = false;
    bool m_stylusSeen = false;                              // a stylus-device mouse event reached this item (desktop tablets)
    QPolygonF m_stroke;
    QPolygonF m_box;
    qreal m_boxOpacity = 0;
    bool m_drawing = false;
    Source m_src = Source::None;
    int m_touchId = -1;
    bool m_touchDead = false;                               // this touch sequence draws nothing (2nd finger, or a finger after the Pencil)
};
