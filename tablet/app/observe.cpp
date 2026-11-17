#include "observe.h"

#include "islandtotal.h"

#include <QJsonArray>

namespace stats {

namespace {

QString text(const QJsonObject &o, const char *k)
{
    const QJsonValue v = o.value(QLatin1String(k));
    return v.isString() ? v.toString() : v.isDouble() ? QString::number(v.toDouble(), 'g', 15) : QString();
}

} // namespace

Obs observe(const QJsonObject &labels, const disp::Display &d, qint64 wallMs, qint64 monoMs)
{
    Obs o;
    o.ts = wallMs;
    o.mono = monoMs;
    o.feed = labels.value(QStringLiteral("feed_id")).toString();
    o.model = labels.value(QStringLiteral("mask_model")).toString();
    const QJsonObject engine = labels.value(QStringLiteral("engine")).toObject();
    const QJsonObject vote = engine.value(QStringLiteral("vote")).toObject();
    o.version = engine.value(QStringLiteral("version")).toString();
    o.epoch = engine.value(QStringLiteral("islands_epoch")).toString();
    o.heartbeat = vote.value(QStringLiteral("heartbeat")).toBool();                  // a repeat of the last completed result
    if (!vote.isEmpty() && vote.value(QStringLiteral("state")).isString())
        o.vote = QStringLiteral("%1 %2/%3").arg(vote.value(QStringLiteral("state")).toString(), text(vote, "read"), text(vote, "of"));
    o.seq = labels.value(QStringLiteral("seq")).isDouble() ? qint64(labels.value(QStringLiteral("seq")).toDouble()) : -1;
    o.uid = text(labels, "uid");
    for (const QJsonValue &a : labels.value(QStringLiteral("alerts")).toArray()) {   // only what the record itself carries
        const QJsonObject x = a.toObject();
        const QString t = x.value(QStringLiteral("text")).toString();
        if (!t.isEmpty())
            o.alerts.append(x.value(QStringLiteral("level")).toString() + QStringLiteral(": ") + t);
    }
    if (d.present) {
        if (!d.headline.present && d.rows.isEmpty())
            return Obs();                                                            // nothing to observe
        if (d.headline.present) {
            o.head = d.headline.label;
            o.headValue = d.headline.value;
            o.headState = d.headline.state;
            o.headNote = d.headline.note;
        }
        for (const disp::Row &r : d.rows) {
            Island i;
            i.id = r.id;
            i.title = r.title;
            i.value = r.value;
            i.state = r.state;
            i.numeric = parseCount(r.value, nullptr, nullptr);
            i.counted = i.numeric && r.state == QLatin1String("ok");
            i.island = islands::isIsland(r.id);
            o.islands.append(i);
        }
        const islands::Total t = islands::total(d);
        if (t.present) {
            o.totalValue = t.value;
            o.totalState = t.state;
            o.totalNote = t.note;
        }
        const QString name = engine.value(QStringLiteral("name")).toString();
        if (islands::hasIslands(d))
            o.series = QStringLiteral("tray");
        else if (name == QLatin1String("needlebox") || o.model.contains(QLatin1String("needle"), Qt::CaseInsensitive))
            o.series = QStringLiteral("needle");
        else
            o.series = QStringLiteral("other");
        return o;
    }
    // an older server: no display, only the stack estimates
    qint64 sum = 0;
    int read = 0;
    for (const QJsonValue &v : labels.value(QStringLiteral("stacks")).toArray()) {
        const QJsonObject s = v.toObject();
        if (s.value(QStringLiteral("skipped")).toBool())
            continue;
        Island i;
        i.id = QStringLiteral("s%1").arg(s.value(QStringLiteral("track")).toInt());
        i.title = s.value(QStringLiteral("name")).toString();
        const bool has = s.value(QStringLiteral("shown")).isDouble();
        i.numeric = has;
        i.value = has ? QString::number(s.value(QStringLiteral("shown")).toInt()) : QString(QChar(0x2013));
        i.state = !has ? QStringLiteral("unknown") : s.value(QStringLiteral("held")).toBool() ? QStringLiteral("held")
                  : s.value(QStringLiteral("warmup")).toBool() ? QStringLiteral("settling") : QStringLiteral("ok");
        if (has) {
            sum += s.value(QStringLiteral("shown")).toInt();
            ++read;
        }
        o.islands.append(i);
    }
    if (o.islands.isEmpty())
        return Obs();
    o.head = QStringLiteral("Stack estimates");
    o.headValue = !read ? QString(QChar(0x2013)) : read < o.islands.size() ? QString(QChar(0x2265)) + QString::number(sum) : QString::number(sum);   // never 0 for unread
    o.headState = read == o.islands.size() ? QStringLiteral("ok") : QStringLiteral("unknown");
    o.series = QStringLiteral("tray");
    return o;
}

} // namespace stats
