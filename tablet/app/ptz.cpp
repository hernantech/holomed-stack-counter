#include "ptz.h"

#include <QJsonArray>
#include <QJsonValue>
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace ptz {

Camera parse(const QJsonObject &state, const QString &feed)
{
    Camera c;
    const QJsonValue rec = state.value(QStringLiteral("ptz")).toObject().value(feed);
    if (!rec.isObject())
        return c;
    const QJsonObject o = rec.toObject();
    c.present = true;
    c.enabled = o.value(QStringLiteral("enabled")).toBool(false);
    c.state = o.value(QStringLiteral("state")).toString(QStringLiteral("idle"));
    c.backSaved = o.value(QStringLiteral("back_saved")).toBool(false);
    c.msg = o.value(QStringLiteral("msg")).toString().trimmed();
    for (const QJsonValue &v : o.value(QStringLiteral("durations")).toArray())
        if (v.isDouble() && v.toDouble() > 0 && v.toDouble() < 3600 && std::floor(v.toDouble()) == v.toDouble())
            c.durations.append(int(v.toDouble()));
    return c;
}

bool canBack(const Camera &c) { return c.backSaved || c.state == QLatin1String("zoomed"); }
bool canStop(const Camera &c) { return c.state == QLatin1String("moving") || c.state == QLatin1String("returning"); }
bool isError(const Camera &c) { return c.state == QLatin1String("error"); }

QString statusWord(const Camera &c)
{
    const QString &s = c.state;
    if (s == QLatin1String("moving"))
        return QStringLiteral("Zooming…");
    if (s == QLatin1String("settling"))
        return QStringLiteral("Settling…");
    if (s == QLatin1String("returning"))
        return QStringLiteral("Returning…");
    if (s == QLatin1String("zoomed"))
        return c.msg.isEmpty() ? QStringLiteral("Zoomed in") : c.msg;
    if (s == QLatin1String("error"))
        return c.msg.isEmpty() ? QStringLiteral("Camera error") : c.msg;
    return c.msg;                                              // idle: the server's last word (e.g. "Lost the region"), or none
}

QList<int> durationChoices(const Camera &c)
{
    QList<int> out;
    for (int d : {4, 8, 15})
        if (c.durations.isEmpty() || c.durations.contains(d))
            out.append(d);
    if (out.isEmpty()) {                                       // the server takes none of 4 / 8 / 15: offer what it does
        out = c.durations;
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        while (out.size() > 3)
            out.removeLast();
    }
    return out;
}

int pickDuration(int wanted, const QList<int> &choices)
{
    if (choices.isEmpty() || choices.contains(wanted))
        return wanted;
    int best = choices.first();
    for (int d : choices)
        if (std::abs(d - wanted) < std::abs(best - wanted) || (std::abs(d - wanted) == std::abs(best - wanted) && d < best))
            best = d;
    return best;
}

QRectF bounds(const QPolygonF &stroke)
{
    return stroke.isEmpty() ? QRectF() : stroke.boundingRect();
}

QRectF fitToFrame(const QRectF &r)
{
    const double side = std::min(1.0, std::max(r.width(), r.height()));
    const QPointF c = r.center();
    const double x0 = std::clamp(c.x() - side / 2, 0.0, 1.0 - side), y0 = std::clamp(c.y() - side / 2, 0.0, 1.0 - side);
    return QRectF(x0, y0, side, side);
}

} // namespace ptz
