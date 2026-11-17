#include "peninput.h"

#include <QCoreApplication>
#include <QMouseEvent>
#include <QQuickItem>
#include <QTabletEvent>
#include <QTouchEvent>
#include <QWindow>

PenInput::PenInput(QObject *parent) : QObject(parent)
{
    m_clock.start();
}

qint64 PenInput::sinceLastMs() const
{
    return m_lastMs < 0 ? -1 : m_clock.elapsed() - m_lastMs;
}

bool PenInput::penNear() const
{
    return m_down || (m_lastMs >= 0 && m_clock.elapsed() - m_lastMs < kPalmMs);
}

bool PenInput::palmTouch(QTouchEvent *te)
{
    const QEvent::Type t = te->type();
    if (t == QEvent::TouchBegin) {                             // the first finger of a sequence decides for the whole sequence
        m_dropTouch = false;
        if (m_viewport && penNear()) {
            const QRectF vp(m_viewport->mapToScene(QPointF(0, 0)), m_viewport->size());
            for (const QEventPoint &p : te->points())
                if (vp.contains(p.scenePosition()))
                    m_dropTouch = true;
        }
    }
    const bool drop = m_dropTouch;
    if (t == QEvent::TouchEnd || t == QEvent::TouchCancel)     // all fingers are up
        m_dropTouch = false;
    if (drop)
        te->accept();                                          // taken: no mouse event is made of it either
    return drop;
}

bool PenInput::eventFilter(QObject *obj, QEvent *ev)
{
    const QEvent::Type t = ev->type();
    if (t == QEvent::TouchBegin || t == QEvent::TouchUpdate || t == QEvent::TouchEnd || t == QEvent::TouchCancel)
        return qobject_cast<QWindow *>(obj) && palmTouch(static_cast<QTouchEvent *>(ev));
    if (t == QEvent::TabletEnterProximity || t == QEvent::TabletLeaveProximity) {      // the Pencil came near / went away
        m_lastMs = m_clock.elapsed();
        m_down = false;
        return false;
    }
    if (t != QEvent::TabletPress && t != QEvent::TabletMove && t != QEvent::TabletRelease)
        return false;
    auto *win = qobject_cast<QWindow *>(obj);
    if (!win)
        return false;
    auto *tab = static_cast<QTabletEvent *>(ev);
    m_lastMs = m_clock.elapsed();
    if (t == QEvent::TabletPress)
        m_down = true;
    else if (t == QEvent::TabletRelease || tab->buttons() == Qt::NoButton)
        m_down = false;
    if (tab->buttons() != Qt::NoButton || t == QEvent::TabletRelease) {
        m_touch = tab->position();
        m_hasTouch = true;
    }
    if (t == QEvent::TabletMove && tab->buttons() == Qt::NoButton)
        return false;                                          // hover: left to Qt

    const QEvent::Type mt = t == QEvent::TabletPress ? QEvent::MouseButtonPress
                          : t == QEvent::TabletRelease ? QEvent::MouseButtonRelease : QEvent::MouseMove;
    QMouseEvent me(mt, tab->position(), tab->scenePosition(), tab->globalPosition(), tab->button(), tab->buttons(),
                   tab->modifiers(), tab->pointingDevice());
    me.setTimestamp(tab->timestamp());
    QCoreApplication::sendEvent(win, &me);
    ev->accept();
    return true;                                               // the tablet event is consumed: no second, synthesised mouse event
}
