#include "notes.h"

#include <QDateTime>
#include <QJsonArray>
#include <cmath>

namespace notes {
namespace {

bool wholeNumber(const QJsonValue &v, int lo, int hi, int *out)
{
    if (!v.isDouble())
        return false;
    const double d = v.toDouble();
    if (!std::isfinite(d) || std::floor(d) != d || d < lo || d > hi)
        return false;
    *out = int(d);
    return true;
}

} // namespace

State parse(const QJsonObject &state)
{
    State s;
    const QJsonValue rec = state.value(QStringLiteral("notes"));
    if (!rec.isObject())
        return s;
    const QJsonObject o = rec.toObject();
    if (!o.value(QStringLiteral("on")).isBool())
        return s;
    s.present = true;
    s.on = o.value(QStringLiteral("on")).toBool();
    int max = kMaxValue;
    if (wholeNumber(o.value(QStringLiteral("max")), 1, kMaxValue, &max))
        s.max = max;
    for (const QJsonValue &v : o.value(QStringLiteral("recent")).toArray()) {
        if (s.recent.size() >= kMaxRecent)
            break;
        if (!v.isObject())
            continue;
        const QJsonObject x = v.toObject();
        Entry e;
        e.ts = x.value(QStringLiteral("ts")).toString();
        e.island = x.value(QStringLiteral("island")).toString();
        e.title = x.value(QStringLiteral("title")).toString();
        e.by = x.value(QStringLiteral("by")).toString();
        if (e.island.isEmpty())
            continue;
        e.hasValue = wholeNumber(x.value(QStringLiteral("value")), 0, kMaxValue, &e.value);
        e.hasModel = wholeNumber(x.value(QStringLiteral("model")), 0, 1000000, &e.model);
        s.recent.append(e);
    }
    return s;
}

QString clockText(const QString &ts)
{
    const QDateTime t = QDateTime::fromString(ts, Qt::ISODateWithMs);
    return t.isValid() ? t.toLocalTime().toString(QStringLiteral("HH:mm:ss")) : QString();
}

QList<QVariantMap> listRows(const State &s)
{
    QList<QVariantMap> out;
    for (const Entry &e : s.recent) {
        QString detail = e.hasModel ? QStringLiteral("model %1").arg(e.model) : QStringLiteral("model \u2013");
        if (!e.by.isEmpty())
            detail += QStringLiteral(" \u00b7 ") + e.by;
        out.append({{QStringLiteral("time"), clockText(e.ts)},
                    {QStringLiteral("title"), e.title.isEmpty() ? e.island : e.title},
                    {QStringLiteral("value"), e.hasValue ? QString::number(e.value) : QStringLiteral("cleared")},
                    {QStringLiteral("cleared"), !e.hasValue},
                    {QStringLiteral("detail"), detail}});
    }
    return out;
}

QVariantMap annotateArgs(const QString &feed, const QString &island, const QVariant &value, qint64 seq)
{
    QVariantMap args{{QStringLiteral("feed"), feed}, {QStringLiteral("island"), island},
                     {QStringLiteral("value"), value.isValid() && !value.isNull() ? value : QVariant::fromValue(nullptr)}};
    if (seq >= 0)
        args.insert(QStringLiteral("seq"), seq);
    return args;
}

QString padTitle(const QString &rowTitle, const QString &rowValue)
{
    return rowTitle + QStringLiteral(" · model ") + (rowValue.isEmpty() ? QStringLiteral("–") : rowValue);
}

} // namespace notes
