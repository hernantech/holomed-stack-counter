#include "peninput.h"

#include <QCoreApplication>
#include <QMouseEvent>
#include <QTabletEvent>
#include <QWindow>

PenInput::PenInput(QObject *parent) : QObject(parent)
{
    m_clock.start();
}

qint64 PenInput::sinceLastMs() const
{
    return m_lastMs < 0 ? -1 : m_clock.elapsed() - m_lastMs;
}

bool PenInput::eventFilter(QObject *obj, QEvent *ev)
{
    const QEvent::Type t = ev->type();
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
