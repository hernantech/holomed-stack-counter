#include "overlay.h"
#include <QFont>
#include <QFontMetricsF>
#include <QGuiApplication>
#include <QPolygonF>
#include <algorithm>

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
        if (!s.label.isEmpty()) {
            const auto &fm = point ? fmSmall : fmBig;
            const double pad = (point ? 6 : 11) * iz, h = (fm.height() + (point ? 4 : 8)) * iz;
            const double w = fm.horizontalAdvance(s.label) * iz + 2 * pad;
            const auto at = bounded(point ? poly.first() + QPointF(8 * iz, -h / 2)
                                          : QPointF(box.left(), box.top() - h - 6 * iz), w, h);
            const QColor border = struck ? grey : disp::color(s.labelState.isEmpty() ? s.color : s.labelState);
            tags.append({{QStringLiteral("x"), at.x()}, {QStringLiteral("y"), at.y()}, {QStringLiteral("w"), w}, {QStringLiteral("h"), h},
                         {QStringLiteral("text"), s.label}, {QStringLiteral("big"), !point}, {QStringLiteral("color"), border},
                         {QStringLiteral("textColor"), struck ? grey : text}, {QStringLiteral("bg"), bg},
                         {QStringLiteral("fontSize"), (point ? 11 : 17) * iz}, {QStringLiteral("padX"), pad},
                         {QStringLiteral("radius"), point ? 3 * iz : h / 2}, {QStringLiteral("bw"), (point ? 1 : 2) * iz},
                         {QStringLiteral("weight"), int(point ? QFont::Normal : QFont::DemiBold)},
                         {QStringLiteral("struck"), struck}, {QStringLiteral("track"), -1}});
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
