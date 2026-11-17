#include "circlecapture.h"

#include "peninput.h"

#include <QEventPoint>
#include <QInputDevice>
#include <QMouseEvent>
#include <QPointingDevice>
#include <QTouchEvent>
#include <cmath>

namespace {
constexpr double kMinStepPx = 2.0;                          // a point only when the pointer moved this far (a smoother, shorter path)
constexpr int kMaxPoints = 4000;
}

CircleCapture::CircleCapture()
{
    setAcceptedMouseButtons(Qt::LeftButton);
    setAcceptTouchEvents(true);
}

bool CircleCapture::penUsed() const
{
    return m_stylusSeen || (m_pen && m_pen->sinceLastMs() >= 0);
}

void CircleCapture::setTapMode(bool on)
{
    if (on == m_tapMode)
        return;
    m_tapMode = on;
    emit tapModeChanged();
}

void CircleCapture::begin(Source src, const QPointF &p)
{
    m_src = src;
    m_drawing = true;
    m_stroke.clear();
    m_stroke << p;
    emit strokeChanged();
    emit strokeStarted();
}

void CircleCapture::add(const QPointF &p)
{
    if (!m_drawing || m_stroke.isEmpty())
        return;
    const QPointF d = p - m_stroke.last();
    if (std::hypot(d.x(), d.y()) < kMinStepPx)
        return;
    if (m_stroke.size() >= kMaxPoints)
        m_stroke.last() = p;                                // a very long scribble: keep the end moving, not the memory growing
    else
        m_stroke << p;
    emit strokeChanged();
}

void CircleCapture::finish(const QPointF &p)
{
    if (!m_drawing)
        return;
    add(p);
    const QPolygonF s = m_stroke;
    m_drawing = false;
    m_src = Source::None;
    m_stroke.clear();
    emit strokeChanged();
    emit strokeFinished(s);
}

void CircleCapture::cancel()
{
    if (!m_drawing && m_stroke.isEmpty())
        return;
    m_drawing = false;
    m_src = Source::None;
    m_stroke.clear();
    emit strokeChanged();
}

void CircleCapture::showBox(const QPolygonF &outline)
{
    m_box = outline;
    emit boxChanged();
    if (m_boxOpacity != 1) {
        m_boxOpacity = 1;
        emit boxOpacityChanged();
    }
}

void CircleCapture::hideBox()
{
    if (m_boxOpacity != 0) {
        m_boxOpacity = 0;
        emit boxOpacityChanged();
    }
}

// ---------------------------------------------------------------------- mouse: the Pencil (as PenInput makes it) and a desktop mouse
void CircleCapture::mousePressEvent(QMouseEvent *e)
{
    const auto *dev = e->pointingDevice();
    const auto type = dev ? dev->type() : QInputDevice::DeviceType::Mouse;
    // A finger is handled by touchEvent(); the mouse event Qt synthesises from one must not start a second stroke.
    if (e->button() != Qt::LeftButton || e->source() == Qt::MouseEventSynthesizedByQt
        || (type != QInputDevice::DeviceType::Stylus && type != QInputDevice::DeviceType::Mouse
            && type != QInputDevice::DeviceType::Puck && type != QInputDevice::DeviceType::Airbrush)) {
        e->ignore();
        return;
    }
    if (type == QInputDevice::DeviceType::Stylus)
        m_stylusSeen = true;
    if (m_drawing)                                          // a second pointer while one draws: not a stroke
        cancel();
    begin(Source::Mouse, e->position());
    e->accept();
}

void CircleCapture::mouseMoveEvent(QMouseEvent *e)
{
    if (m_drawing && m_src == Source::Mouse)
        add(e->position());
    e->accept();
}

void CircleCapture::mouseReleaseEvent(QMouseEvent *e)
{
    if (m_drawing && m_src == Source::Mouse)
        finish(e->position());
    e->accept();
}

void CircleCapture::mouseUngrabEvent()
{
    if (m_src == Source::Mouse)
        cancel();
}

// ---------------------------------------------------------------------- touch: one finger draws; a second finger cancels
void CircleCapture::touchEvent(QTouchEvent *e)
{
    const QList<QEventPoint> &pts = e->points();
    switch (e->type()) {
    case QEvent::TouchBegin: {
        if (m_drawing)
            cancel();
        m_touchDead = pts.size() != 1 || (penUsed() && !m_tapMode);    // after the Pencil, a finger draws nothing (the palm, the other hand)
        if (!m_touchDead) {
            m_touchId = pts.first().id();
            begin(Source::Touch, pts.first().position());
        }
        e->accept();                                        // taken either way: it must not reach anything below
        return;
    }
    case QEvent::TouchUpdate:
    case QEvent::TouchEnd: {
        if (!m_touchDead && m_drawing && m_src == Source::Touch) {
            const QEventPoint *mine = nullptr;
            bool other = pts.size() > 1;
            for (const QEventPoint &p : pts) {
                if (p.id() == m_touchId)
                    mine = &p;
                else
                    other = true;
            }
            if (other) {                                    // a second finger
                cancel();
                m_touchDead = true;
            } else if (mine) {
                if (e->type() == QEvent::TouchEnd || mine->state() == QEventPoint::Released)
                    finish(mine->position());
                else
                    add(mine->position());
            }
        }
        if (e->type() == QEvent::TouchEnd) {                // every finger is up: the next touch starts afresh
            m_touchDead = false;
            m_touchId = -1;
            if (m_drawing && m_src == Source::Touch)
                cancel();
        }
        e->accept();
        return;
    }
    case QEvent::TouchCancel:
        if (m_src == Source::Touch)
            cancel();
        m_touchDead = false;
        m_touchId = -1;
        e->accept();
        return;
    default:
        QQuickItem::touchEvent(e);
    }
}

void CircleCapture::touchUngrabEvent()
{
    if (m_src == Source::Touch)
        cancel();
    m_touchDead = false;
    m_touchId = -1;
}

void CircleCapture::itemChange(ItemChange change, const ItemChangeData &value)
{
    if (change == ItemVisibleHasChanged && !value.boolValue) {      // circle mode left: nothing half-drawn stays
        cancel();
        m_touchDead = false;
        m_touchId = -1;
    }
    QQuickItem::itemChange(change, value);
}
