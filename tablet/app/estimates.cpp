#include "estimates.h"

#include <QSet>
#include <algorithm>
#include <cmath>

namespace est {

namespace {
const QColor kSettled(0x3F, 0xB6, 0xA8), kSettling(0xE0, 0xA8, 0x4A), kHeld(0xE5, 0x73, 0x6A), kGrey(0x9A, 0x9D, 0xA3);
constexpr int kValidMin = 5, kValidMax = 13;       // the stacks the counter was validated on (5 / 8 / 13)
constexpr double kTie = 0.15;                       // within this of an x.5: say both counts
const QChar kDash(0x2013);

bool counted(const QJsonObject &x)
{
    return !x.value(QStringLiteral("skipped")).toBool();
}
} // namespace

QRectF bboxOf(const QJsonArray &polys)
{
    double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (const auto &p : polys)
        for (const auto &pt : p.toArray()) {
            const QJsonArray a = pt.toArray();
            const double x = a.at(0).toDouble(), y = a.at(1).toDouble();
            x0 = std::min(x0, x), y0 = std::min(y0, y), x1 = std::max(x1, x), y1 = std::max(y1, y);
        }
    return x1 < x0 ? QRectF() : QRectF(x0, y0, x1 - x0, y1 - y0);
}

static QRectF stackBox(const QJsonObject &x)
{
    QRectF bb = bboxOf(x.value(QStringLiteral("polys")).toArray());
    if (bb.isNull()) {
        const QJsonArray roi = x.value(QStringLiteral("roi")).toArray();
        if (roi.size() >= 4)
            bb = QRectF(QPointF(roi.at(0).toDouble(), roi.at(1).toDouble()), QPointF(roi.at(2).toDouble(), roi.at(3).toDouble()));
    }
    return bb;
}

QHash<int, QString> assignNames(const QJsonArray &stacks, const QHash<int, QString> &previous, double frameWidth)
{
    struct S { int track; double cx; };
    QList<S> ss;
    for (const auto &v : stacks) {
        const QJsonObject x = v.toObject();
        if (!counted(x))
            continue;
        const QRectF bb = stackBox(x);
        ss.append(S{x.value(QStringLiteral("track")).toInt(), bb.isNull() ? frameWidth / 2 : bb.center().x()});
    }
    QSet<int> now, before(previous.keyBegin(), previous.keyEnd());
    for (const S &s : ss)
        now.insert(s.track);
    if (now == before)
        return previous;                                // same stacks: same names
    std::sort(ss.begin(), ss.end(), [](const S &a, const S &b) { return a.cx < b.cx; });
    QHash<int, QString> out;
    static const char *const kThirds[] = {"Left", "Middle", "Right"};
    QHash<int, int> perThird;
    for (const S &s : ss)
        ++perThird[std::clamp(int(3 * s.cx / std::max(1.0, frameWidth)), 0, 2)];
    const bool thirds = std::all_of(perThird.cbegin(), perThird.cend(), [](int n) { return n == 1; });
    for (int i = 0; i < ss.size(); ++i) {
        if (thirds)
            out.insert(ss[i].track, QString::fromLatin1(kThirds[std::clamp(int(3 * ss[i].cx / std::max(1.0, frameWidth)), 0, 2)]));
        else
            out.insert(ss[i].track, QString(QChar('A' + std::min(i, 25))));
    }
    return out;
}

QList<StackEst> build(const QJsonObject &labels, const QHash<int, QString> &names, const QString &tier, const QString &asOf,
                      QHash<int, int> *prevShown)
{
    QList<StackEst> out;
    const bool counter = labels.value(QStringLiteral("counter")).toBool(true);
    if (!counter)
        return out;
    const bool fresh = tier == QLatin1String("fresh");
    for (const auto &v : labels.value(QStringLiteral("stacks")).toArray()) {
        const QJsonObject x = v.toObject();
        if (!counted(x))
            continue;
        StackEst e;
        e.track = x.value(QStringLiteral("track")).toInt();
        e.name = names.value(e.track, QStringLiteral("Stack"));
        e.bbox = stackBox(x);
        e.pool = x.value(QStringLiteral("pool")).toDouble(qQNaN());
        e.rings = x.value(QStringLiteral("rings")).isDouble() ? x.value(QStringLiteral("rings")).toInt() : -1;
        const QJsonValue sv = x.value(QStringLiteral("shown"));
        const bool hasShown = sv.isDouble();
        const int shown = hasShown ? sv.toInt() : 0;
        e.held = x.value(QStringLiteral("occluded")).toBool();
        const bool settling = !hasShown || x.value(QStringLiteral("warmup")).toBool()
                              || (x.contains(QStringLiteral("confirmed")) && !x.value(QStringLiteral("confirmed")).toBool());
        const bool rebase = x.value(QStringLiteral("rebaseline")).toBool();

        // near tie: the reading sits within 0.15 of the .5 between the shown count and a neighbour
        bool tie = false;
        int lo = shown, hi = shown;
        if (hasShown && std::isfinite(e.pool)) {
            const double f = std::floor(e.pool);
            if (std::abs(e.pool - f - 0.5) < kTie && (shown == int(f) || shown == int(f) + 1))
                tie = true, lo = int(f), hi = int(f) + 1;
        }
        e.digits = !hasShown ? QStringLiteral("–") : tie ? QStringLiteral("%1%2%3").arg(lo).arg(kDash).arg(hi) : QString::number(shown);
        if (hasShown && (shown < kValidMin || shown > kValidMax))
            e.rangeNote = QStringLiteral("Outside the validated range (%1–%2)").arg(kValidMin).arg(kValidMax);

        if (tier == QLatin1String("lost")) {
            e.word = QStringLiteral("Connection lost"), e.note = QStringLiteral("Connection lost · as of %1").arg(asOf), e.color = kGrey;
        } else if (tier == QLatin1String("paused")) {
            e.word = QStringLiteral("Paused"), e.note = QStringLiteral("Counting paused · as of %1").arg(asOf), e.color = kGrey;
        } else if (tier == QLatin1String("stale")) {
            e.word = QStringLiteral("Stale"), e.note = QStringLiteral("No new count · as of %1").arg(asOf), e.color = kGrey;
        } else if (e.held) {
            e.word = QStringLiteral("Obstructed");
            e.note = hasShown ? QStringLiteral("Obstructed, holding %1").arg(e.digits) : QStringLiteral("Obstructed");
            e.color = kHeld;
        } else if (rebase) {
            e.word = QStringLiteral("Re-counting"), e.note = QStringLiteral("Scene changed, counting afresh"), e.color = kSettling;
        } else if (settling) {
            e.word = QStringLiteral("Settling"), e.note = QStringLiteral("First readings, still settling"), e.color = kSettling;
        } else if (tie) {
            e.word = QStringLiteral("%1 or %2").arg(lo).arg(hi);
            e.note = QStringLiteral("Between %1 and %2: the reading sits near the halfway point").arg(lo).arg(hi);
            e.color = kSettling;
        } else {
            e.word = QStringLiteral("Settled"), e.color = kSettled;
        }
        e.struck = !fresh;
        if (prevShown) {                                // the pulse: a settled count that changed while unobstructed
            const auto it = prevShown->constFind(e.track);
            if (fresh && hasShown && !e.held && it != prevShown->cend() && it.value() != shown)
                e.changed = true;
            if (hasShown && !e.held)
                prevShown->insert(e.track, shown);
        }
        out.append(e);
    }
    return out;
}

} // namespace est
