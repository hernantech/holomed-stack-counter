// The operators' freehand ink over the picture (docs/display.md (f)). Strokes are fractions of the source frame, so they are
// placed like the labels: on the picture's rectangle, inside the item the tablet zooms and pans. 3 px wide on the glass.
#include "overlay.h"

#include <QPolygonF>

void Overlay::setInk(const QList<ink::Stroke> &strokes)
{
    m_strokes = strokes;
    rebuildInk();
}

void Overlay::rebuildInk()
{
    if (m_view.isEmpty() || m_strokes.isEmpty()) {
        m_ink->setRows({});
        return;
    }
    const double w = m_view.width(), h = m_view.height(), width = 3.0 / m_zoom;        // as the labels: constant on screen
    QList<QColor> colors;
    QList<QList<QPolygonF>> paths;                       // one row per colour, in the order the colours first appear
    for (const ink::Stroke &s : m_strokes) {
        if (s.pts.size() < 2)
            continue;
        const QColor c = ink::color(s.color);
        int at = colors.indexOf(c);
        if (at < 0) {
            at = int(colors.size());
            colors.append(c);
            paths.append(QList<QPolygonF>());
        }
        QPolygonF poly;
        for (const QPointF &p : s.pts)
            poly << QPointF(p.x() * w, p.y() * h);
        paths[at].append(poly);
    }
    QList<QVariantMap> rows;
    for (int i = 0; i < colors.size(); ++i)
        rows.append({{QStringLiteral("paths"), QVariant::fromValue(paths[i])}, {QStringLiteral("color"), colors[i]},
                     {QStringLiteral("width"), width}});
    m_ink->setRows(rows);
}
