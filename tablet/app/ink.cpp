#include "ink.h"

#include "displaycore.h"
#include "viewmodel.h"

#include <QJsonArray>
#include <QStringList>
#include <algorithm>
#include <cmath>
#include <utility>

namespace ink {
namespace {

double r4(double v) { return std::round(v * 10000) / 10000; }

// Perpendicular distance of p from the segment a-b.
double distToSegment(const QPointF &p, const QPointF &a, const QPointF &b)
{
    const QPointF d = b - a;
    const double len2 = d.x() * d.x() + d.y() * d.y();
    const double t = len2 > 0 ? std::clamp(((p.x() - a.x()) * d.x() + (p.y() - a.y()) * d.y()) / len2, 0.0, 1.0) : 0.0;
    const QPointF q = a + t * d;
    return std::hypot(p.x() - q.x(), p.y() - q.y());
}

// Ramer-Douglas-Peucker, iterative (a stroke can be thousands of points): marks the points to keep.
void rdp(const QList<QPointF> &p, double eps, QList<bool> &keep)
{
    QList<std::pair<int, int>> todo{{0, int(p.size()) - 1}};
    while (!todo.isEmpty()) {
        const auto [a, b] = todo.takeLast();
        double worst = 0;
        int at = -1;
        for (int i = a + 1; i < b; ++i) {
            const double d = distToSegment(p[i], p[a], p[b]);
            if (d > worst) {
                worst = d;
                at = i;
            }
        }
        if (at >= 0 && worst > eps) {
            keep[at] = true;
            todo.append({a, at});
            todo.append({at, b});
        }
    }
}

} // namespace

State parse(const QJsonObject &state)
{
    State s;
    const QJsonValue rec = state.value(QStringLiteral("ink"));
    if (!rec.isObject())
        return s;
    const QJsonObject o = rec.toObject();
    if (!o.value(QStringLiteral("on")).isBool())
        return s;
    s.present = true;
    s.on = o.value(QStringLiteral("on")).toBool();
    s.feed = o.value(QStringLiteral("feed")).toString();
    s.rev = qint64(o.value(QStringLiteral("rev")).toDouble());
    const double max = o.value(QStringLiteral("max")).toDouble(kMaxLive);
    if (std::isfinite(max) && max >= 1 && max <= 1024)
        s.max = int(max);
    int points = 0;
    for (const QJsonValue &v : o.value(QStringLiteral("strokes")).toArray()) {
        if (s.strokes.size() >= std::max(s.max, kMaxLive))
            break;
        if (!v.isObject())
            continue;
        const QJsonObject x = v.toObject();
        Stroke st;
        st.id = x.value(QStringLiteral("id")).toString();
        st.by = x.value(QStringLiteral("by")).toString();
        st.ts = x.value(QStringLiteral("ts")).toString();
        st.color = x.value(QStringLiteral("color")).toString(QStringLiteral("accent"));
        const QJsonArray pts = x.value(QStringLiteral("points")).toArray();
        if (pts.size() < 2 || pts.size() > 1024 || points + pts.size() > 2 * kMaxPointsAll)
            continue;
        bool valid = true;
        for (const QJsonValue &pv : pts) {
            const QJsonArray p = pv.toArray();
            if (p.size() != 2 || !p.at(0).isDouble() || !p.at(1).isDouble()) { valid = false; break; }
            const double px = p.at(0).toDouble(), py = p.at(1).toDouble();
            if (!std::isfinite(px) || !std::isfinite(py) || px < -1e-6 || px > 1 + 1e-6 || py < -1e-6 || py > 1 + 1e-6) { valid = false; break; }
            st.pts.append(QPointF(std::clamp(px, 0.0, 1.0), std::clamp(py, 0.0, 1.0)));
        }
        if (!valid)
            continue;
        points += pts.size();
        s.strokes.append(st);
    }
    return s;
}

QColor color(const QString &name)
{
    const QColor accent(QString::fromLatin1(vm::ACCENT));
    if (name.isEmpty() || name == QLatin1String("accent"))
        return accent;
    const dispcore::Rgb c = dispcore::colorOf(name.toStdString());
    return c.ok ? QColor(c.r, c.g, c.b) : accent;
}

QString hint(const State &s)
{
    if (s.strokes.isEmpty())
        return QString();
    QStringList names;
    for (const Stroke &st : s.strokes)
        if (!st.by.isEmpty() && !names.contains(st.by))
            names.append(st.by);
    QString out = s.strokes.size() == 1 ? QStringLiteral("1 mark") : QStringLiteral("%1 marks").arg(s.strokes.size());
    if (names.size() == 1)
        out += QStringLiteral(" · by ") + names.first();
    else if (names.size() > 1)
        out += QStringLiteral(" · by %1 tablets").arg(names.size());
    return out;
}

QList<QPointF> prepare(const QPolygonF &stroke)
{
    QList<QPointF> p;
    for (const QPointF &pt : stroke) {
        const QPointF c(r4(std::clamp(pt.x(), 0.0, 1.0)), r4(std::clamp(pt.y(), 0.0, 1.0)));
        if (p.isEmpty() || p.last() != c)                        // repeated points carry nothing
            p.append(c);
    }
    if (p.size() < 2)
        return {};
    // Over the limit: simplify at a growing tolerance (in frame fractions: 0.0005 is about one pixel of a 2K frame) until it fits.
    for (double eps = 0.0005; p.size() > kStrokePoints; eps *= 1.6) {
        QList<bool> keep(p.size(), false);
        keep.first() = keep.last() = true;
        rdp(p, eps, keep);
        QList<QPointF> q;
        for (int i = 0; i < p.size(); ++i)
            if (keep[i])
                q.append(p[i]);
        p = q;
    }
    return p;
}

QVariantMap addArgs(const QString &feed, const QList<QList<QPointF>> &strokes, qint64 seq)
{
    QVariantList out;
    for (const auto &stroke : strokes) {
        QVariantList pts;
        for (const QPointF &p : stroke)
            pts.append(QVariant(QVariantList{p.x(), p.y()}));        // QVariant(): append(QList) would splice the pair in
        out.append(QVariant(pts));
    }
    QVariantMap args{{QStringLiteral("feed"), feed}, {QStringLiteral("do"), QStringLiteral("add")}, {QStringLiteral("strokes"), out},
                     {QStringLiteral("color"), QStringLiteral("accent")}};
    if (seq >= 0)
        args.insert(QStringLiteral("seq"), seq);
    return args;
}

QVariantMap doArgs(const QString &feed, const QString &what)
{
    return {{QStringLiteral("feed"), feed}, {QStringLiteral("do"), what}};
}

} // namespace ink
