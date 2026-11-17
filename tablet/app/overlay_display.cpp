#include "overlay.h"
#include "viewmodel.h"
#include <QFont>
#include <QFontMetricsF>
#include <QGuiApplication>
#include <QPolygonF>
#include <algorithm>
#include <cmath>

void Overlay::rebuildDisplay()
{
    const double sx = m_view.width() / m_frame.width(), sy = m_view.height() / m_frame.height();
    const double iz = 1.0 / m_zoom, margin = 4 * iz;
    const bool struck = m_tier != QLatin1String("fresh"), lost = m_tier == QLatin1String("lost");
    const QColor grey(QStringLiteral("#9a9da3")), text(QStringLiteral("#ecece9")), bg(QStringLiteral("#18191b"));
    struct Group { QColor color; int style, drawOrder, lastOrder; QList<QPolygonF> paths; };
    QList<Group> groups;
    QList<QVariantMap> shapes, dots, tags, glance;
    QFont big = QGuiApplication::font(), small = big;
    big.setPixelSize(17); big.setWeight(QFont::DemiBold); small.setPixelSize(11);
    const QFontMetricsF fmBig(big), fmSmall(small);
    auto bounded = [&](QPointF p, double w, double h) {
        return QPointF(std::clamp(p.x(), margin, std::max(margin, m_view.width() - w - margin)),
                       std::clamp(p.y(), margin, std::max(margin, m_view.height() - h - margin)));
    };
    const QColor accent(QString::fromLatin1(vm::ACCENT));
    const double notePillH = (fmBig.height() + 8) * iz, notePillGap = 6 * iz;
    m_targets.clear();
    int drawOrder = 0;
    for (const auto &s : m_display.shapes) {
        const int order = drawOrder++;
        if (m_hiddenLayers.contains(s.layer) || s.pts.isEmpty()) continue;
        QPolygonF poly;
        for (const auto &pt : s.pts) poly << QPointF(pt.x() * sx, pt.y() * sy);
        const bool point = s.kind == QLatin1String("point");
        const QColor tint = struck ? grey : disp::color(s.color);
        if (s.kind == QLatin1String("box") && poly.size() == 2) {
            const QRectF rect = QRectF(poly[0], poly[1]).normalized();
            poly = QPolygonF(rect);
        }
        const QRectF box = poly.boundingRect();
        if (s.kind == QLatin1String("polygon") || s.kind == QLatin1String("box")) {
            if (poly.first() != poly.last()) poly << poly.first();
            const int style = s.dash || lost ? 2 : 1;
            // Only coalesce adjacent styles: preserve the server's outline order.
            if (groups.isEmpty() || groups.last().color != tint || groups.last().style != style || groups.last().lastOrder != order - 1)
                groups.append({tint, style, order, order, {}});
            groups.last().paths.append(poly);
            groups.last().lastOrder = order;
        } else if (point) {
            const auto pt = poly.first();
            const double radius = 4 * iz;
            dots.append({{QStringLiteral("x"), pt.x() - radius}, {QStringLiteral("y"), pt.y() - radius},
                         {QStringLiteral("d"), 2 * radius}, {QStringLiteral("r"), radius}, {QStringLiteral("fill"), tint},
                         {QStringLiteral("border"), tint}, {QStringLiteral("borderWidth"), 1.0 * iz}, {QStringLiteral("drawOrder"), order}});
        }
        // an operator note: an accent pill with a pencil, beside the label pill (room is kept for it when the label is bounded)
        const QString noteText = s.note.isEmpty() ? QString() : QString(QChar(0x270E)) + QLatin1Char(' ') + s.note;
        const double noteW = noteText.isEmpty() ? 0.0 : fmBig.horizontalAdvance(noteText) * iz + 2 * 11 * iz;
        RowTarget target;
        if (!s.row.isEmpty()) {
            target.row = s.row;
            target.poly = poly;
            target.area = !point;
        }
        QRectF labelPill;
        if (!s.label.isEmpty()) {
            const auto &fm = point ? fmSmall : fmBig;
            const double pad = (point ? 6 : 11) * iz, h = (fm.height() + (point ? 4 : 8)) * iz;
            const double w = fm.horizontalAdvance(s.label) * iz + 2 * pad;
            const auto at = bounded(point ? poly.first() + QPointF(8 * iz, -h / 2)
                                          : QPointF(box.left(), box.top() - h - 6 * iz), w + (noteW > 0 ? notePillGap + noteW : 0), h);
            labelPill = QRectF(at, QSizeF(w, h));
            const QColor border = struck ? grey : disp::color(s.labelState.isEmpty() ? s.color : s.labelState);
            tags.append({{QStringLiteral("x"), at.x()}, {QStringLiteral("y"), at.y()}, {QStringLiteral("w"), w}, {QStringLiteral("h"), h},
                         {QStringLiteral("text"), s.label}, {QStringLiteral("big"), !point}, {QStringLiteral("color"), border},
                         {QStringLiteral("textColor"), struck ? grey : text}, {QStringLiteral("bg"), bg},
                         {QStringLiteral("fontSize"), (point ? 11 : 17) * iz}, {QStringLiteral("padX"), pad},
                         {QStringLiteral("radius"), point ? 3 * iz : h / 2}, {QStringLiteral("bw"), (point ? 1 : 2) * iz},
                         {QStringLiteral("weight"), int(point ? QFont::Normal : QFont::DemiBold)},
                         {QStringLiteral("struck"), struck}, {QStringLiteral("track"), -1}});
        }
        if (!noteText.isEmpty()) {
            const QPointF at = !labelPill.isNull() ? QPointF(labelPill.right() + notePillGap, labelPill.center().y() - notePillH / 2)
                : bounded(point ? poly.first() + QPointF(8 * iz, -notePillH / 2) : QPointF(box.left(), box.top() - notePillH - 6 * iz), noteW, notePillH);
            const QRectF pill(at, QSizeF(noteW, notePillH));
            tags.append({{QStringLiteral("x"), pill.x()}, {QStringLiteral("y"), pill.y()}, {QStringLiteral("w"), pill.width()}, {QStringLiteral("h"), pill.height()},
                         {QStringLiteral("text"), noteText}, {QStringLiteral("big"), true}, {QStringLiteral("color"), accent},
                         {QStringLiteral("textColor"), bg}, {QStringLiteral("bg"), accent}, {QStringLiteral("fontSize"), 17 * iz},
                         {QStringLiteral("padX"), 11 * iz}, {QStringLiteral("radius"), pill.height() / 2}, {QStringLiteral("bw"), 2 * iz},
                         {QStringLiteral("weight"), int(QFont::DemiBold)}, {QStringLiteral("struck"), false}, {QStringLiteral("track"), -1}});
            if (!target.row.isEmpty())
                target.pills.append(pill);
        }
        if (!target.row.isEmpty()) {
            if (!labelPill.isNull())
                target.pills.append(labelPill);
            m_targets.append(target);
        }
    }
    for (const auto &g : groups)
        shapes.append({{QStringLiteral("paths"), QVariant::fromValue(g.paths)}, {QStringLiteral("color"), g.color},
                       {QStringLiteral("width"), 2 * iz}, {QStringLiteral("style"), g.style}, {QStringLiteral("drawOrder"), g.drawOrder}});
    if (m_glanceOn && m_display.headline.present) {
        const auto &h = m_display.headline;
        const QString line = h.label + (h.note.isEmpty() ? QString() : QStringLiteral(" · ") + h.note);
        QFont digits = big, label = big;
        digits.setPixelSize(120); digits.setWeight(QFont::Medium); label.setPixelSize(28);
        const double natural = std::max(QFontMetricsF(digits).horizontalAdvance(h.value), QFontMetricsF(label).horizontalAdvance(line));
        const double scale = std::min(1.0, std::max(1.0, m_view.width() - 64 * iz) / std::max(1.0, natural * iz));
        const double w = (natural * scale + 48) * iz;
        const double height = ((QFontMetricsF(digits).height() + QFontMetricsF(label).height()) * scale + 28) * iz;
        const auto at = bounded(QPointF((m_view.width() - w) / 2, 24 * iz), w, height);
        glance.append({{QStringLiteral("x"), at.x()}, {QStringLiteral("y"), at.y()}, {QStringLiteral("w"), w}, {QStringLiteral("h"), height},
                       {QStringLiteral("digits"), h.value}, {QStringLiteral("line"), line}, {QStringLiteral("color"), struck ? grey : disp::color(h.state)},
                       {QStringLiteral("textColor"), struck ? grey : text}, {QStringLiteral("struck"), struck},
                       {QStringLiteral("digitPx"), 120 * scale * iz}, {QStringLiteral("linePx"), 28 * scale * iz}});
    }
    m_shapes->setRows(shapes);
    m_dots->setRows(dots);
    m_tags->setRows(tags);
    m_glance->setRows(glance);
    m_heat->setRows({});
    m_pulses->setRows({});
    m_tagRect.clear();
    m_provider->replace({});
}

bool Overlay::hasRowTargets() const
{
    return m_display.present && m_opt.overlay && !m_rec.isEmpty() && !m_view.isEmpty() && !m_targets.isEmpty();
}

namespace {
double polygonArea(const QPolygonF &p)
{
    double a = 0;
    for (int i = 0; i < p.size(); ++i) {
        const QPointF &u = p[i], &v = p[(i + 1) % p.size()];
        a += u.x() * v.y() - v.x() * u.y();
    }
    return std::abs(a) / 2;
}
double distToSegment(const QPointF &p, const QPointF &a, const QPointF &b)
{
    const QPointF d = b - a;
    const double len2 = d.x() * d.x() + d.y() * d.y();
    const double t = len2 > 0 ? std::clamp(((p.x() - a.x()) * d.x() + (p.y() - a.y()) * d.y()) / len2, 0.0, 1.0) : 0.0;
    const QPointF q = a + t * d;
    return std::hypot(p.x() - q.x(), p.y() - q.y());
}
double distToRect(const QPointF &p, const QRectF &r)
{
    const double dx = std::max({r.left() - p.x(), 0.0, p.x() - r.right()}), dy = std::max({r.top() - p.y(), 0.0, p.y() - r.bottom()});
    return std::hypot(dx, dy);
}
}

QRectF Overlay::rowBounds(const QString &row) const
{
    QRectF r;
    if (!hasRowTargets())
        return r;
    for (const RowTarget &t : m_targets)
        if (t.row == row) {
            r = r.united(t.poly.boundingRect());
            for (const QRectF &p : t.pills)
                r = r.united(p);
        }
    return r;
}

QString Overlay::rowAt(const QPointF &local, double zoom, double tolPx) const
{
    if (!hasRowTargets())
        return {};
    const RowTarget *inside = nullptr;                   // the smallest outline that contains the point
    double smallest = 0;
    for (const RowTarget &t : m_targets) {
        if (!t.area || !t.poly.containsPoint(local, Qt::OddEvenFill))
            continue;
        const double a = polygonArea(t.poly);
        if (!inside || a < smallest) {
            inside = &t;
            smallest = a;
        }
    }
    if (inside)
        return inside->row;
    const double tol = tolPx / std::max(zoom, 1e-6);     // overlay units: tolPx on the glass at this zoom
    const RowTarget *nearest = nullptr;
    double best = tol;
    for (const RowTarget &t : m_targets) {
        double d = 1e18;
        for (int i = 0; i + 1 < t.poly.size(); ++i)
            d = std::min(d, distToSegment(local, t.poly[i], t.poly[i + 1]));
        if (t.poly.size() == 1)
            d = std::hypot(local.x() - t.poly[0].x(), local.y() - t.poly[0].y());
        for (const QRectF &r : t.pills)
            d = std::min(d, distToRect(local, r));
        if (d <= best) {
            nearest = &t;
            best = d;
        }
    }
    return nearest ? nearest->row : QString();
}
