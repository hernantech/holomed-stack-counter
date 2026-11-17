#include "display.h"
#include "viewmodel.h"
#include <QDebug>
#include <QJsonArray>
#include <QJsonObject>
#include <QRegularExpression>
#include <QSet>
#include <cmath>

namespace disp {
namespace {
bool str(const QJsonObject &o, const QString &key, int min, int max, bool optional = false)
{
    const auto v = o.value(key);
    if (v.isUndefined()) return optional;
    if (!v.isString()) return false;
    const auto size = v.toString().toUcs4().size();
    return size >= min && size <= max;
}
bool boolean(const QJsonObject &o, const QString &key)
{
    return !o.contains(key) || o.value(key).isBool();
}
bool number(const QJsonValue &v) { return v.isDouble() && std::isfinite(v.toDouble()); }
bool state(const QString &s)
{
    return s == QLatin1String("ok") || s == QLatin1String("settling") || s == QLatin1String("check")
        || s == QLatin1String("held") || s == QLatin1String("unknown") || s == QLatin1String("alert");
}
bool identifier(const QString &s, bool layer)
{
    static const QRegularExpression layerId(QStringLiteral("\\A[a-z][a-z0-9_]{0,31}\\z"));
    static const QRegularExpression actionId(QStringLiteral("\\A[a-z0-9][a-z0-9_.-]{0,63}\\z"));
    return (layer ? layerId : actionId).match(s).hasMatch();
}
}
QColor color(const QString &name)
{
    const auto c = dispcore::colorOf(name.toStdString());
    return c.ok ? QColor(c.r, c.g, c.b) : QColor(QStringLiteral("#9a9da3"));
}
Display parse(const QJsonValue &display, bool stateScope)
{
    Display d;
    if (!display.isObject()) return d;
    const auto o = display.toObject();
    if (!o.value(QStringLiteral("v")).isDouble() || o.value(QStringLiteral("v")).toDouble() != 1) {
        qWarning("display: unsupported version");
        return d;
    }
    d.present = true;
    const auto h = o.value(QStringLiteral("headline")).toObject();
    if (str(h, QStringLiteral("label"), 1, 40) && str(h, QStringLiteral("value"), 0, 12)
        && state(h.value(QStringLiteral("state")).toString()) && str(h, QStringLiteral("note"), 0, 120, true))
        d.headline = {true, h.value(QStringLiteral("label")).toString(), h.value(QStringLiteral("value")).toString(),
                      h.value(QStringLiteral("state")).toString(), h.value(QStringLiteral("note")).toString()};
    QSet<QString> layerIds, rowIds, bannerIds, actionIds;
    if (!stateScope) {
        for (const auto &v : o.value(QStringLiteral("layers")).toArray()) {
            if (d.layers.size() >= 8) break;
            const auto x = v.toObject();
            const auto id = x.value(QStringLiteral("id")).toString();
            if (!identifier(id, true) || layerIds.contains(id) || !str(x, QStringLiteral("title"), 1, 40)
                || !x.value(QStringLiteral("on")).isBool() || !str(x, QStringLiteral("note"), 0, 100, true)) continue;
            layerIds.insert(id);
            d.layers.append({id, x.value(QStringLiteral("title")).toString(), x.value(QStringLiteral("note")).toString(), x.value(QStringLiteral("on")).toBool()});
        }
        int points = 0;
        for (const auto &v : o.value(QStringLiteral("shapes")).toArray()) {
            if (d.shapes.size() >= 400) break;
            const auto x = v.toObject();
            Shape s;
            s.kind = x.value(QStringLiteral("kind")).toString(); s.color = x.value(QStringLiteral("color")).toString();
            s.label = x.value(QStringLiteral("label")).toString(); s.labelState = x.value(QStringLiteral("label_state")).toString();
            s.layer = x.value(QStringLiteral("layer")).toString(); s.dash = x.value(QStringLiteral("dash")).toBool();
            // row and note are additive: a bad value is ignored and the outline is still drawn
            if (str(x, QStringLiteral("row"), 1, 64, true)) s.row = x.value(QStringLiteral("row")).toString();
            if (str(x, QStringLiteral("note"), 1, 12, true)) s.note = x.value(QStringLiteral("note")).toString();
            const auto pts = x.value(QStringLiteral("pts")).toArray();
            const bool countOk = (s.kind == QLatin1String("polygon") && pts.size() >= 3 && pts.size() <= 256)
                || (s.kind == QLatin1String("box") && pts.size() == 2) || (s.kind == QLatin1String("point") && pts.size() == 1);
            if (!countOk || !dispcore::colorOf(s.color.toStdString()).ok || !boolean(x, QStringLiteral("dash"))
                || !str(x, QStringLiteral("label"), 1, 24, true)
                || (x.contains(QStringLiteral("label_state")) && !state(s.labelState))
                || (x.contains(QStringLiteral("layer")) && !layerIds.contains(s.layer))) continue;
            bool valid = true;
            for (const auto &pt : pts) {
                const auto p = pt.toArray();
                if (p.size() != 2 || !number(p.at(0)) || !number(p.at(1))
                    || std::abs(p.at(0).toDouble()) > 8192 || std::abs(p.at(1).toDouble()) > 8192) { valid = false; break; }
                s.pts.append(QPointF(p.at(0).toDouble(), p.at(1).toDouble()));
            }
            if (!valid || points + pts.size() > 12000) continue;
            points += pts.size(); d.shapes.append(s);
        }
        for (const auto &v : o.value(QStringLiteral("rows")).toArray()) {
            if (d.rows.size() >= 64) break;
            const auto x = v.toObject();
            Row r;
            r.id = x.value(QStringLiteral("id")).toString(); r.title = x.value(QStringLiteral("title")).toString();
            r.value = x.value(QStringLiteral("value")).toString(); r.state = x.value(QStringLiteral("state")).toString();
            r.note = x.value(QStringLiteral("note")).toString();
            if (!str(x, QStringLiteral("id"), 1, 64) || rowIds.contains(r.id) || !str(x, QStringLiteral("title"), 1, 60)
                || !str(x, QStringLiteral("value"), 0, 12) || !state(r.state) || !str(x, QStringLiteral("note"), 0, 160, true)) continue;
            for (const auto &detail : x.value(QStringLiteral("details")).toArray()) {
                if (r.details.size() >= 6) break;
                const auto t = detail.toObject();
                if (str(t, QStringLiteral("label"), 1, 40) && str(t, QStringLiteral("text"), 0, 120))
                    r.details << t.value(QStringLiteral("label")).toString() + QStringLiteral(": ") + t.value(QStringLiteral("text")).toString();
            }
            rowIds.insert(r.id); d.rows.append(r);
        }
        for (auto &s : d.shapes)                                 // a link to a row the display does not have means nothing
            if (!s.row.isEmpty() && !rowIds.contains(s.row)) s.row.clear();
    }
    for (const auto &v : o.value(QStringLiteral("banners")).toArray()) {
        if (d.banners.size() >= 4) break;
        const auto x = v.toObject();
        const auto id = x.value(QStringLiteral("id")).toString(), level = x.value(QStringLiteral("level")).toString();
        if (!str(x, QStringLiteral("id"), 1, 64) || bannerIds.contains(id) || !str(x, QStringLiteral("text"), 1, 200)
            || !boolean(x, QStringLiteral("notify")) || (level != QLatin1String("info") && level != QLatin1String("warn") && level != QLatin1String("alert"))) continue;
        bannerIds.insert(id);
        d.banners.append({id, level, x.value(QStringLiteral("text")).toString(), x.value(QStringLiteral("notify")).toBool()});
    }
    for (const auto &v : o.value(QStringLiteral("actions")).toArray()) {
        if (d.actions.size() >= (stateScope ? 4 : 6)) break;
        const auto x = v.toObject();
        Action a;
        a.id = x.value(QStringLiteral("id")).toString(); a.label = x.value(QStringLiteral("label")).toString();
        a.confirm = x.value(QStringLiteral("confirm")).toString(); a.enabled = x.value(QStringLiteral("enabled")).toBool(true);
        if (!identifier(a.id, false) || actionIds.contains(a.id) || !str(x, QStringLiteral("label"), 1, 28)
            || !str(x, QStringLiteral("confirm"), 1, 160, true) || !boolean(x, QStringLiteral("enabled"))) continue;
        if (x.contains(QStringLiteral("input"))) {
            const auto in = x.value(QStringLiteral("input")).toObject();
            a.input.kind = in.value(QStringLiteral("kind")).toString(); a.input.label = in.value(QStringLiteral("label")).toString();
            if (!str(in, QStringLiteral("label"), 1, 60, true)) continue;
            if (a.input.kind == QLatin1String("number")) {
                auto &n = a.input.number;
                n.hasMin = in.contains(QStringLiteral("min")); n.hasMax = in.contains(QStringLiteral("max"));
                n.min = in.value(QStringLiteral("min")).toDouble(); n.max = in.value(QStringLiteral("max")).toDouble();
                n.integer = in.value(QStringLiteral("integer")).toBool();
                a.input.hasValue = in.contains(QStringLiteral("value")); a.input.value = in.value(QStringLiteral("value")).toDouble();
                if ((n.hasMin && !number(in.value(QStringLiteral("min")))) || (n.hasMax && !number(in.value(QStringLiteral("max"))))
                    || (n.hasMin && n.hasMax && n.min > n.max) || !boolean(in, QStringLiteral("integer"))
                    || (a.input.hasValue && !number(in.value(QStringLiteral("value"))))) continue;
            } else if (a.input.kind == QLatin1String("text")) {
                a.input.maxLen = in.value(QStringLiteral("max_len")).toInt(120);
                if (in.contains(QStringLiteral("max_len")) && (!number(in.value(QStringLiteral("max_len")))
                    || in.value(QStringLiteral("max_len")).toDouble() != a.input.maxLen || a.input.maxLen < 1 || a.input.maxLen > 120)) continue;
            } else if (a.input.kind == QLatin1String("choice")) {
                const auto choices = in.value(QStringLiteral("choices")).toArray();
                if (choices.isEmpty() || choices.size() > 12) continue;
                bool valid = true;
                for (const auto &cv : choices) {
                    const auto c = cv.toObject();
                    if (!str(c, QStringLiteral("value"), 1, 64) || !str(c, QStringLiteral("label"), 1, 40)) { valid = false; break; }
                    a.input.choiceValues << c.value(QStringLiteral("value")).toString();
                    a.input.choiceLabels << c.value(QStringLiteral("label")).toString();
                }
                if (!valid) continue;
            } else continue;
        }
        actionIds.insert(a.id); d.actions.append(a);
    }
    return d;
}
QList<Worker> workers(const QJsonObject &portal)
{
    QList<Worker> out;
    QSet<QString> seen;
    for (const auto &v : portal.value(QStringLiteral("workers")).toArray()) {
        if (out.size() >= 8) break;
        const auto o = v.toObject();
        Worker w{o.value(QStringLiteral("id")).toString(), o.value(QStringLiteral("label")).toString(),
                 o.value(QStringLiteral("state")).toString(), o.value(QStringLiteral("note")).toString()};
        if (w.id.isEmpty() || seen.contains(w.id)) continue;
        if (w.state != QLatin1String("active") && w.state != QLatin1String("idle") && w.state != QLatin1String("lost")) continue;
        seen.insert(w.id);
        out.append(w);
    }
    return out;
}
QList<QVariantMap> workerRows(const QList<Worker> &w)
{
    QList<QVariantMap> out;
    for (const auto &worker : w) {
        const bool active = worker.state == QLatin1String("active"), lost = worker.state == QLatin1String("lost");
        const QString note = !worker.note.isEmpty() ? worker.note : active ? QStringLiteral("Active")
            : lost ? QStringLiteral("Not connected") : QStringLiteral("Connected, idle");
        out.append({{QStringLiteral("optLabel"), worker.label}, {QStringLiteral("optOk"), true},
                    {QStringLiteral("optTint"), QString::fromLatin1(lost ? vm::BAD : vm::TEXT)},
                    {QStringLiteral("optNote"), note}, {QStringLiteral("optNoteVisible"), true}, {QStringLiteral("optActive"), active}});
    }
    return out;
}
bool sameAction(const Action &a, const Action &b)
{
    const auto &x = a.input, &y = b.input;
    const auto &n = x.number, &m = y.number;
    return a.id == b.id && a.label == b.label && a.confirm == b.confirm && a.enabled == b.enabled
        && x.kind == y.kind && x.label == y.label && x.hasValue == y.hasValue && x.value == y.value
        && x.maxLen == y.maxLen && x.choiceValues == y.choiceValues && x.choiceLabels == y.choiceLabels
        && n.hasMin == m.hasMin && n.hasMax == m.hasMax && n.integer == m.integer && n.min == m.min && n.max == m.max;
}
QVariantMap actionArgs(const Action &a, const QJsonValue &feed, const QVariant &value)
{
    QVariantMap args{{QStringLiteral("id"), a.id}};
    if (!feed.isUndefined())
        args.insert(QStringLiteral("feed"), feed.isNull() ? QVariant::fromValue(nullptr) : feed.toVariant());
    if (value.isValid() && !a.input.kind.isEmpty()) args.insert(QStringLiteral("value"), value);
    return args;
}
QList<QVariantMap> panelRows(const Display &d, const QString &tier)
{
    QList<QVariantMap> out;
    for (const auto &r : d.rows) {
        const QString tint = tier != QLatin1String("fresh") ? QString::fromLatin1(vm::FAINT)
            : r.state == QLatin1String("ok") ? QString::fromLatin1(vm::TEXT) : color(r.state).name();
        const bool red = r.state == QLatin1String("held") || r.state == QLatin1String("alert");
        out.append({{QStringLiteral("number"), r.value}, {QStringLiteral("numberTint"), tint},
                    {QStringLiteral("struck"), tier != QLatin1String("fresh")}, {QStringLiteral("title"), r.title},
                    {QStringLiteral("detail"), r.details.join(QLatin1Char('\n'))}, {QStringLiteral("note"), r.note},
                    {QStringLiteral("noteTint"), color(r.state).name()}, {QStringLiteral("noteBg"), QString::fromLatin1(red ? vm::BAD_BG : vm::QUIET_BG)},
                    {QStringLiteral("noteVisible"), !r.note.isEmpty()}, {QStringLiteral("rangeNote"), QString()},
                    {QStringLiteral("rangeVisible"), false}, {QStringLiteral("pulse"), false}});
    }
    return out;
}
QList<QVariantMap> bannerRows(const Display &global, const Display &feed)
{
    QList<QVariantMap> out;
    for (const auto *d : {&global, &feed})
        for (const auto &b : d->banners) {
            const auto level = dispcore::levelOf(b.level.toStdString());
            const char *tint = level == dispcore::Level::Alert ? vm::BAD : level == dispcore::Level::Warn ? vm::WARN : vm::ACCENT;
            out.append({{QStringLiteral("text"), b.text}, {QStringLiteral("tint"), QString::fromLatin1(tint)},
                        {QStringLiteral("bg"), QString::fromLatin1(level == dispcore::Level::Alert ? vm::BAD_BG : vm::QUIET_BG)}});
        }
    return out;
}
} // namespace disp
