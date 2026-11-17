#include "analytics.h"

#include "platform.h"
#include "statsstore.h"

#include <QDateTime>
#include <QElapsedTimer>
#include <QJsonArray>
#include <QJsonDocument>
#include <QStandardPaths>
#include <QThread>
#include <QTimer>

#include <algorithm>

namespace stats {

// ---------------------------------------------------------------------------------------------------- small helpers
qint64 monoMs()
{
    static QElapsedTimer clock = [] { QElapsedTimer t; t.start(); return t; }();
    return clock.elapsed();
}

QString dayOf(qint64 ms)
{
    return QDateTime::fromMSecsSinceEpoch(ms).date().toString(Qt::ISODate);
}

QString clockText(qint64 ms)
{
    return ms > 0 ? QDateTime::fromMSecsSinceEpoch(ms).toString(QStringLiteral("HH:mm:ss")) : QString();
}

QString spanText(qint64 ms)
{
    const qint64 s = std::max<qint64>(0, ms / 1000);
    if (s < 60)
        return QStringLiteral("%1 s").arg(s);
    if (s < 3600)
        return s % 60 ? QStringLiteral("%1 min %2 s").arg(s / 60).arg(s % 60) : QStringLiteral("%1 min").arg(s / 60);
    return (s / 60) % 60 ? QStringLiteral("%1 h %2 min").arg(s / 3600).arg((s / 60) % 60) : QStringLiteral("%1 h").arg(s / 3600);
}

bool parseCount(const QString &text, double *value, bool *partial)
{
    QString t = text.trimmed();
    bool part = false;
    if (t.startsWith(QChar(0x2265))) {                              // "≥21": a subtotal of the readable estimates
        part = true;
        t = t.mid(1);
    }
    if (t.isEmpty() || t.size() > 9)
        return false;
    for (const QChar c : t)
        if (!c.isDigit())
            return false;
    if (value)
        *value = t.toDouble();
    if (partial)
        *partial = part;
    return true;
}

QString Obs::key() const
{
    QStringList p{series, model, version, epoch, head, headValue, headState, headNote, totalValue, totalState, totalNote};
    for (const Island &i : islands)
        p << i.id << i.value << i.state;
    p += alerts;
    return p.join(QChar(0x1f));
}

bool Obs::plotValue(double *v, bool *partial) const
{
    const bool useTotal = !totalValue.isEmpty();
    return parseCount(useTotal ? totalValue : headValue, v, partial);
}

int Obs::burden(int *check, int *unread) const
{
    int c = 0, u = 0;
    for (const Island &i : islands) {
        if (i.state == QLatin1String("check"))
            ++c;
        else if (i.state == QLatin1String("unknown") || !i.numeric)
            ++u;
    }
    if (check)
        *check = c;
    if (unread)
        *unread = u;
    return c + u;
}

// ---------------------------------------------------------------------------------------------------- the file format
namespace {

void put(QJsonObject &j, const char *k, const QString &v)
{
    if (!v.isEmpty())
        j.insert(QLatin1String(k), v);
}

QString str(const QJsonObject &j, const char *k)
{
    return j.value(QLatin1String(k)).toString();
}

qint64 num(const QJsonObject &j, const char *k, qint64 def = 0)
{
    const QJsonValue v = j.value(QLatin1String(k));
    return v.isDouble() ? qint64(v.toDouble()) : def;
}

QByteArray line(const QJsonObject &j)
{
    return QJsonDocument(j).toJson(QJsonDocument::Compact) + '\n';
}

} // namespace

QByteArray toLine(const Obs &o)
{
    QJsonObject j{{QStringLiteral("k"), QStringLiteral("o")}, {QStringLiteral("ts"), double(o.ts)}, {QStringLiteral("mo"), double(o.mono)},
                  {QStringLiteral("me"), double(o.meas)}};
    put(j, "sid", o.sid); put(j, "f", o.feed); put(j, "s", o.series); put(j, "m", o.model); put(j, "v", o.version);
    put(j, "ep", o.epoch); put(j, "vt", o.vote); put(j, "hl", o.head); put(j, "hv", o.headValue); put(j, "hs", o.headState);
    put(j, "hn", o.headNote); put(j, "tv", o.totalValue); put(j, "tst", o.totalState); put(j, "tn", o.totalNote); put(j, "u", o.uid);
    if (o.seq >= 0)
        j.insert(QStringLiteral("q"), double(o.seq));
    if (o.heartbeat)
        j.insert(QStringLiteral("hb"), 1);
    if (o.repeat)
        j.insert(QStringLiteral("r"), 1);
    QJsonArray isl;
    for (const Island &i : o.islands) {
        QJsonArray a{i.id, i.value, i.state};
        if (!i.title.isEmpty())
            a.append(i.title);
        isl.append(a);
    }
    if (!isl.isEmpty())
        j.insert(QStringLiteral("i"), isl);
    if (!o.alerts.isEmpty())
        j.insert(QStringLiteral("a"), QJsonArray::fromStringList(o.alerts));
    return line(j);
}

QByteArray toLine(const Rec &r)
{
    QJsonObject j{{QStringLiteral("k"), r.k}, {QStringLiteral("ts"), double(r.ts)}, {QStringLiteral("mo"), double(r.mono)},
                  {QStringLiteral("d"), r.d}};
    put(j, "sid", r.sid);
    return line(j);
}

QByteArray toLine(const Session &s)
{
    QJsonObject j{{QStringLiteral("k"), QStringLiteral("s")}, {QStringLiteral("id"), s.id}, {QStringLiteral("start"), double(s.start)},
                  {QStringLiteral("end"), double(s.end)}, {QStringLiteral("seen"), double(s.seen)}};
    put(j, "label", s.label); put(j, "host", s.host); put(j, "server", s.server); put(j, "device", s.device); put(j, "why", s.endReason);
    return line(j);
}

char parseLine(const QByteArray &text, Obs *o, Rec *r, Session *s)
{
    QJsonParseError err{};
    const QJsonDocument doc = QJsonDocument::fromJson(text, &err);
    if (err.error != QJsonParseError::NoError || !doc.isObject())
        return 0;
    const QJsonObject j = doc.object();
    const QString k = str(j, "k");
    if (k.isEmpty())
        return 0;
    if (k == QLatin1String("o")) {
        o->ts = num(j, "ts"); o->mono = num(j, "mo"); o->meas = num(j, "me", o->ts); o->seq = num(j, "q", -1);
        o->sid = str(j, "sid"); o->feed = str(j, "f"); o->series = str(j, "s"); o->model = str(j, "m"); o->version = str(j, "v");
        o->epoch = str(j, "ep"); o->vote = str(j, "vt"); o->head = str(j, "hl"); o->headValue = str(j, "hv"); o->headState = str(j, "hs");
        o->headNote = str(j, "hn"); o->totalValue = str(j, "tv"); o->totalState = str(j, "tst"); o->totalNote = str(j, "tn");
        o->uid = str(j, "u");
        o->heartbeat = num(j, "hb") != 0;
        o->repeat = num(j, "r") != 0;
        for (const QJsonValue &v : j.value(QStringLiteral("i")).toArray()) {
            const QJsonArray a = v.toArray();
            if (a.size() < 3)
                continue;
            Island i;
            i.id = a.at(0).toString(); i.value = a.at(1).toString(); i.state = a.at(2).toString();
            i.title = a.size() > 3 ? a.at(3).toString() : QString();
            i.numeric = parseCount(i.value, nullptr, nullptr);
            i.counted = i.numeric && i.state == QLatin1String("ok");
            o->islands.append(i);
        }
        for (const QJsonValue &v : j.value(QStringLiteral("a")).toArray())
            o->alerts.append(v.toString());
        return o->ts > 0 ? 'o' : 0;
    }
    if (k == QLatin1String("s")) {
        s->id = str(j, "id"); s->label = str(j, "label"); s->host = str(j, "host"); s->server = str(j, "server");
        s->device = str(j, "device"); s->endReason = str(j, "why");
        s->start = num(j, "start"); s->end = num(j, "end"); s->seen = num(j, "seen");
        return s->id.isEmpty() ? 0 : 's';
    }
    r->k = k; r->ts = num(j, "ts"); r->mono = num(j, "mo"); r->sid = str(j, "sid"); r->d = j.value(QStringLiteral("d")).toObject();
    return r->ts > 0 ? k.at(0).toLatin1() : 0;
}

// ---------------------------------------------------------------------------------------------------- the CSV
namespace {

const QStringList kCols{"kind", "time", "mono_ms", "session", "feed", "series", "model", "version", "epoch", "island", "title",
                        "value", "state", "measured", "repeat", "tier", "before", "after", "before_time", "model_value",
                        "manual_total", "device", "detail"};

QString iso(qint64 ms)
{
    return ms > 0 ? QDateTime::fromMSecsSinceEpoch(ms).toString(Qt::ISODateWithMs) : QString();
}

// A field that starts with = + - @ would be a formula to a spreadsheet: free text gets a leading quote mark.
QString cell(const QString &v, bool freeText)
{
    QString t = v;
    if (freeText && !t.isEmpty() && QStringLiteral("=+-@\t\r").contains(t.at(0)))
        t.prepend(QLatin1Char('\''));
    if (t.contains(QLatin1Char(',')) || t.contains(QLatin1Char('"')) || t.contains(QLatin1Char('\n')) || t.contains(QLatin1Char('\r')))
        t = QLatin1Char('"') + t.replace(QLatin1Char('"'), QStringLiteral("\"\"")) + QLatin1Char('"');
    return t;
}

struct Csv {
    QByteArray out;
    int rows = 0;
    Csv() { out = kCols.join(QLatin1Char(',')).toUtf8() + "\r\n"; }
    void add(const QHash<QString, QString> &f)
    {
        QStringList cells;
        for (const QString &c : kCols) {
            const bool free = c == QLatin1String("title") || c == QLatin1String("detail") || c == QLatin1String("device")
                              || c == QLatin1String("value") || c == QLatin1String("before") || c == QLatin1String("after")
                              || c == QLatin1String("model") || c == QLatin1String("version");
            cells << cell(f.value(c), free);
        }
        out += cells.join(QLatin1Char(',')).toUtf8() + "\r\n";
        ++rows;
    }
};

QString jstr(const QJsonValue &v)
{
    if (v.isString())
        return v.toString();
    if (v.isDouble())
        return QString::number(v.toDouble(), 'g', 12);
    if (v.isBool())
        return v.toBool() ? QStringLiteral("true") : QStringLiteral("false");
    return QString();
}

} // namespace

QByteArray buildCsv(const Loaded &data, int *rowsOut)
{
    Csv csv;
    for (const Session &s : data.sessions)
        csv.add({{"kind", "session"}, {"time", iso(s.start)}, {"session", s.id}, {"title", s.label},
                 {"detail", QStringLiteral("host %1; server %2; ended %3 %4").arg(s.host, s.server, s.end ? iso(s.end) : QStringLiteral("(open)"), s.endReason)},
                 {"device", s.device}});
    for (const Obs &o : data.obs) {
        const QHash<QString, QString> base{{"time", iso(o.ts)}, {"mono_ms", QString::number(o.mono)}, {"session", o.sid}, {"feed", o.feed},
                                           {"series", o.series}, {"model", o.model}, {"version", o.version}, {"epoch", o.epoch},
                                           {"measured", iso(o.meas)}, {"repeat", o.repeat ? "1" : (o.heartbeat ? "heartbeat" : "")}};
        auto with = [&](QHash<QString, QString> f) { for (auto it = base.cbegin(); it != base.cend(); ++it) f.insert(it.key(), it.value()); return f; };
        csv.add(with({{"kind", "estimate_headline"}, {"title", o.head}, {"value", o.headValue}, {"state", o.headState}, {"detail", o.headNote}}));
        if (!o.totalValue.isEmpty())
            csv.add(with({{"kind", "estimate_total"}, {"title", "TOTAL (subtotal of the readable estimates)"}, {"value", o.totalValue},
                          {"state", o.totalState}, {"detail", o.totalNote}}));
        for (const Island &i : o.islands)
            csv.add(with({{"kind", "estimate_island"}, {"island", i.id}, {"title", i.title}, {"value", i.value}, {"state", i.state}}));
        for (const QString &a : o.alerts)
            csv.add(with({{"kind", "estimate_alert"}, {"detail", a}}));
    }
    for (const Rec &r : data.recs) {
        const QHash<QString, QString> base{{"time", iso(r.ts)}, {"mono_ms", QString::number(r.mono)}, {"session", r.sid}};
        auto with = [&](QHash<QString, QString> f) { for (auto it = base.cbegin(); it != base.cend(); ++it) f.insert(it.key(), it.value()); return f; };
        const QJsonObject &d = r.d;
        if (r.k == QLatin1String("t")) {
            csv.add(with({{"kind", "tier"}, {"tier", jstr(d["tier"])}, {"detail", jstr(d["reason"])}}));
        } else if (r.k == QLatin1String("e")) {
            csv.add(with({{"kind", "event"}, {"feed", jstr(d["feed"])}, {"state", jstr(d["cat"]) + "/" + jstr(d["type"])}, {"detail", jstr(d["text"])}}));
        } else if (r.k == QLatin1String("n")) {
            csv.add(with({{"kind", "note"}, {"island", jstr(d["island"])}, {"title", jstr(d["title"])}, {"value", jstr(d["value"])},
                          {"model_value", jstr(d["model"])}, {"device", jstr(d["by"])}, {"detail", d["own"].toBool() ? "entered on this tablet" : ""}}));
        } else if (r.k == QLatin1String("c")) {
            csv.add(with({{"kind", "change"}, {"feed", jstr(d["feed"])}, {"epoch", jstr(d["epoch"])}, {"island", jstr(d["island"])},
                          {"title", jstr(d["title"])}, {"before", jstr(d["before"])}, {"after", jstr(d["after"])},
                          {"before_time", iso(qint64(d["bts"].toDouble()))}, {"detail", "observed estimate change"}}));
        } else if (r.k == QLatin1String("l")) {
            QStringList kv;
            for (auto it = d.begin(); it != d.end(); ++it)
                kv << it.key() + "=" + jstr(it.value());
            csv.add(with({{"kind", "link"}, {"detail", kv.join(QLatin1Char(';'))}}));
        } else if (r.k == QLatin1String("p")) {
            const QString manual = d.contains("manual") ? jstr(d["manual"]) : QString();
            csv.add(with({{"kind", "countpoint"}, {"title", jstr(d["label"])}, {"state", jstr(d["kind"])}, {"tier", jstr(d["tier"])},
                          {"manual_total", manual}, {"detail", jstr(d["note"]) + (d["confirmed"].toBool() ? " [count confirmed]" : "")}}));
            for (const char *series : {"tray", "needle"}) {
                const QJsonObject s = d[QLatin1String(series)].toObject();
                if (s.isEmpty())
                    continue;
                const QString measured = iso(r.ts - qint64(s["age"].toDouble()));
                csv.add(with({{"kind", "countpoint_headline"}, {"series", series}, {"feed", jstr(s["feed"])}, {"model", jstr(s["model"])},
                              {"version", jstr(s["version"])}, {"epoch", jstr(s["epoch"])}, {"title", jstr(s["head"])},
                              {"value", jstr(s["hv"])}, {"state", jstr(s["hs"])}, {"measured", measured}, {"detail", jstr(s["hn"])}}));
                if (!jstr(s["tv"]).isEmpty())
                    csv.add(with({{"kind", "countpoint_total"}, {"series", series}, {"feed", jstr(s["feed"])}, {"value", jstr(s["tv"])},
                                  {"state", jstr(s["tst"])}, {"measured", measured}, {"detail", jstr(s["tn"])}}));
                for (const QJsonValue &v : s["islands"].toArray()) {
                    const QJsonArray a = v.toArray();
                    if (a.size() >= 4)
                        csv.add(with({{"kind", "countpoint_island"}, {"series", series}, {"feed", jstr(s["feed"])}, {"epoch", jstr(s["epoch"])},
                                      {"island", jstr(a[0])}, {"title", jstr(a[1])}, {"value", jstr(a[2])}, {"state", jstr(a[3])},
                                      {"measured", measured}}));
                }
            }
        }
    }
    if (rowsOut)
        *rowsOut = csv.rows;
    return csv.out;
}

} // namespace stats

// ---------------------------------------------------------------------------------------------------- Analytics
using namespace stats;

namespace {
qint64 nowMs() { return QDateTime::currentMSecsSinceEpoch(); }
}

namespace { QString g_dir; }

void Analytics::setDirectory(const QString &dir) { g_dir = dir; }
void Analytics::touch() { m_seenMs = nowMs(); }

Analytics::Analytics(const QString &dirArg, QObject *parent) : QObject(parent)
{
    const QString dir = dirArg.isEmpty() ? g_dir : dirArg;
    qRegisterMetaType<stats::Loaded>();
    monoMs();                                                       // the monotonic clock starts here
    const QString where = dir.isEmpty() ? QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation) + QStringLiteral("/stats") : dir;
    m_thread = new QThread(this);
    m_thread->setObjectName(QStringLiteral("stats"));
    m_store = new StatsStore(where);
    m_store->moveToThread(m_thread);
    connect(m_thread, &QThread::finished, m_store, &QObject::deleteLater);
    connect(m_store, &StatsStore::loaded, this, &Analytics::onLoaded, Qt::QueuedConnection);
    connect(m_store, &StatsStore::exported, this, &Analytics::exported, Qt::QueuedConnection);
    m_thread->start();
    m_seenMs = nowMs();
    m_timer = new QTimer(this);
    connect(m_timer, &QTimer::timeout, this, &Analytics::onTimer);
    m_timer->start(2000);                                           // at most one write batch every 2 s
    QMetaObject::invokeMethod(m_store, "start", Qt::QueuedConnection, Q_ARG(qint64, nowMs() - kWindowMs));
}

Analytics::~Analytics()
{
    shutdown();
}

QString Analytics::dir() const
{
    return m_store ? m_store->dir() : QString();
}

void Analytics::shutdown()
{
    if (m_stopped)
        return;
    m_stopped = true;
    m_timer->stop();
    if (m_tier != QLatin1String("off") && m_loaded)                // the tablet is closing: what follows is not observation time
        addRec(QStringLiteral("t"), QJsonObject{{QStringLiteral("tier"), QStringLiteral("off")}, {QStringLiteral("reason"), QStringLiteral("app closed")}});
    if (m_session.open() && !m_session.id.isEmpty())
        writeSession();
    flush();
    m_thread->quit();
    m_thread->wait();
}

void Analytics::enqueue(qint64 ts, const QByteArray &data)
{
    m_pending[dayOf(ts)] += data;
}

void Analytics::flush()
{
    if (m_pending.isEmpty() || !m_thread->isRunning())
        return;
    QVariantMap days;
    for (auto it = m_pending.cbegin(); it != m_pending.cend(); ++it)
        days.insert(it.key(), it.value());
    m_pending.clear();
    QMetaObject::invokeMethod(m_store, "append", Qt::QueuedConnection, Q_ARG(QVariantMap, days));
}

void Analytics::onTimer()
{
    flush();
    const qint64 now = nowMs();
    if (now - m_lastSessionWrite > 60000) {
        m_lastSessionWrite = now;
        if (m_session.open() && !m_session.id.isEmpty())
            writeSession();
        trim();
    }
}

void Analytics::trim()
{
    const qint64 cutoff = nowMs() - kWindowMs;
    auto o = std::find_if(m_obs.begin(), m_obs.end(), [cutoff](const Obs &x) { return x.ts >= cutoff; });
    m_obs.erase(m_obs.begin(), o);
    auto r = std::find_if(m_recs.begin(), m_recs.end(), [cutoff](const Rec &x) { return x.ts >= cutoff; });
    m_recs.erase(m_recs.begin(), r);
    auto l = std::find_if(m_links.begin(), m_links.end(), [cutoff](const Rec &x) { return x.ts >= cutoff; });
    m_links.erase(m_links.begin(), l);
    for (auto it = m_sessions.begin(); it != m_sessions.end();)
        it = (!it->open() && it->end < cutoff) ? m_sessions.erase(it) : std::next(it);
}

int Analytics::firstObs(qint64 ts) const
{
    return int(std::lower_bound(m_obs.cbegin(), m_obs.cend(), ts, [](const Obs &o, qint64 t) { return o.ts < t; }) - m_obs.cbegin());
}

void Analytics::add(const Rec &r)
{
    QList<Rec> &into = r.k == QLatin1String("l") ? m_links : m_recs;
    auto pos = std::upper_bound(into.begin(), into.end(), r.ts, [](qint64 ts, const Rec &x) { return ts < x.ts; });
    into.insert(pos, r);
    enqueue(r.ts, toLine(r));
    ++m_rev;
    emit changed();
}

void Analytics::addRec(const QString &k, const QJsonObject &d, qint64 ts)
{
    Rec r;
    r.ts = ts ? ts : nowMs();
    r.mono = monoMs();
    r.k = k;
    r.sid = m_session.id;
    r.d = d;
    add(r);
}

void Analytics::event(const QString &cat, const QString &type, const QString &text, const QString &feed)
{
    QJsonObject d{{QStringLiteral("cat"), cat}, {QStringLiteral("type"), type}, {QStringLiteral("text"), text}};
    if (!feed.isEmpty())
        d.insert(QStringLiteral("feed"), feed);
    addRec(QStringLiteral("e"), d);
}

// ---------------------------------------------------------------------------------------------------- estimates
void Analytics::observe(Obs o)
{
    if (o.series.isEmpty())
        return;
    o.sid = m_session.id;
    FeedState &f = m_feeds[o.feed];
    if (o.seq >= 0 && o.seq == f.seq && o.uid == f.uid)
        return;                                                     // a note's republish: the same record again
    f.seq = o.seq;
    f.uid = o.uid;
    if (!o.heartbeat || f.meas == 0)
        f.meas = o.ts;                                              // a heartbeat repeats the last completed result: not a new measurement
    o.meas = f.meas;
    m_latest.insert(o.feed, o);                                     // the Stats tab's "latest" and a count point's snapshot
    if (!m_feedsSeen.contains(o.feed))
        m_feedsSeen << o.feed;
    detectChanges(o);
    const QString key = o.key();
    const bool differs = key != f.key;
    if (!differs && o.mono - f.storedMono < kRepeatMs)
        return;
    o.repeat = !differs;
    f.key = key;
    f.storedMono = o.mono;
    m_obs.append(o);
    enqueue(o.ts, toLine(o));
    ++m_rev;
    emit changed();
}

void Analytics::detectChanges(const Obs &o)
{
    if (o.series != QLatin1String("tray") || o.heartbeat)
        return;
    if (m_lastObsFeed != o.feed) {                                  // another picture: nothing carries over
        m_base.clear();
        m_lastObsFeed = o.feed;
    }
    for (const Island &i : o.islands) {
        if (!i.island || !i.counted)                                // only completed, readable island estimates are compared
            continue;
        const QString key = o.feed + QLatin1Char('|') + o.epoch + QLatin1Char('|') + i.id;
        auto it = m_base.find(key);
        if (it == m_base.end()) {
            m_base.insert(key, {i.value, o.ts});
        } else if (it->value != i.value) {
            addRec(QStringLiteral("c"), QJsonObject{{QStringLiteral("feed"), o.feed}, {QStringLiteral("epoch"), o.epoch},
                                                    {QStringLiteral("island"), i.id}, {QStringLiteral("title"), i.title},
                                                    {QStringLiteral("before"), it->value}, {QStringLiteral("after"), i.value},
                                                    {QStringLiteral("bts"), double(it->ts)}}, o.ts);
            *it = {i.value, o.ts};
        } else {
            it->ts = o.ts;
        }
    }
}

void Analytics::tick(const QString &tier, const QString &reason)
{
    if (tier != m_tier) {
        addRec(QStringLiteral("t"), QJsonObject{{QStringLiteral("tier"), tier}, {QStringLiteral("reason"), reason}});
        if (tier != QLatin1String("fresh"))
            m_base.clear();                                         // never compare across a stale, paused, camera-away or lost gap
        if (tier == QLatin1String("stale"))
            event(QStringLiteral("link"), QStringLiteral("stale"), QStringLiteral("Estimates stale: %1").arg(reason));
        m_tier = tier;
    }
    if (m_session.open() && !m_session.id.isEmpty() && nowMs() - m_seenMs > kIdleMs) {
        const Session s = m_session;
        m_autoEndNote = QStringLiteral("Session \"%1\" from %2 ended by itself: no activity on this tablet for 12 h.")
                            .arg(s.label.isEmpty() ? s.id : s.label, clockText(s.start));
        endSession(QStringLiteral("no activity for 12 h"));
    }
}

void Analytics::note(const QString &ts, const QString &island, const QString &title, const QString &by, bool hasValue, int value,
                     bool hasModel, int model, bool own)
{
    const QString key = ts + QLatin1Char('|') + island + QLatin1Char('|') + by;
    if (m_noteKeys.contains(key))
        return;
    m_noteKeys.insert(key);
    const qint64 now = nowMs();
    QDateTime when = QDateTime::fromString(ts, Qt::ISODateWithMs);
    qint64 at = when.isValid() ? when.toMSecsSinceEpoch() : now;
    if (at > now + 5000)
        at = now;                                                   // a server clock ahead of this tablet's
    if (at < now - kWindowMs)
        return;                                                     // older than the stats keep
    QJsonObject d{{QStringLiteral("island"), island}, {QStringLiteral("title"), title}, {QStringLiteral("by"), by},
                  {QStringLiteral("own"), own}, {QStringLiteral("nts"), ts}};
    d.insert(QStringLiteral("value"), hasValue ? QJsonValue(value) : QJsonValue(QJsonValue::Null));
    d.insert(QStringLiteral("model"), hasModel ? QJsonValue(model) : QJsonValue(QJsonValue::Null));
    addRec(QStringLiteral("n"), d, at);
}

void Analytics::banners(const QString &scope, const QList<BannerIn> &showing)
{
    QSet<QString> now;
    for (const BannerIn &b : showing) {
        const QString key = scope + QLatin1Char('|') + b.id;
        now.insert(key);
        if (!m_banners.contains(key))
            event(QStringLiteral("counts"), QStringLiteral("banner"), QStringLiteral("%1: %2").arg(b.level, b.text),
                  scope == QLatin1String("global") ? QString() : scope);
    }
    const QString prefix = scope + QLatin1Char('|');
    for (auto it = m_banners.begin(); it != m_banners.end();)
        it = it->startsWith(prefix) && !now.contains(*it) ? m_banners.erase(it) : std::next(it);
    m_banners.unite(now);
}

void Analytics::link(const QVariantMap &sample)
{
    m_linkNow = sample;
    m_lastLink = nowMs();
    addRec(QStringLiteral("l"), QJsonObject::fromVariantMap(sample));
}

void Analytics::command(int id, const QString &op, const QString &summary, const QString &cat, bool sent)
{
    event(cat, sent ? QStringLiteral("cmd") : QStringLiteral("cmd-unsent"),
          op + (summary.isEmpty() ? QString() : QLatin1Char(' ') + summary) + (sent ? QString() : QStringLiteral(" (not sent: no link)")));
    if (!sent || id <= 0)
        return;
    if (m_pendingCmd.size() > 64) {                                 // a reply that never came
        m_pendingCmd.clear();
        m_pendingCmdAt.clear();
        m_pendingCmdCat.clear();
    }
    m_pendingCmd.insert(id, op);
    m_pendingCmdAt.insert(id, nowMs());
    m_pendingCmdCat.insert(id, cat);
}

void Analytics::reply(int id, bool ok, const QString &text)
{
    if (!m_pendingCmd.contains(id))
        return;
    const QString op = m_pendingCmd.take(id), cat = m_pendingCmdCat.take(id);
    const qint64 ms = nowMs() - m_pendingCmdAt.take(id);
    event(cat, ok ? QStringLiteral("reply") : QStringLiteral("reply-error"),
          QStringLiteral("%1: %2 (%3 ms)").arg(op, text.isEmpty() ? (ok ? QStringLiteral("ok") : QStringLiteral("refused")) : text).arg(ms));
}

// ---------------------------------------------------------------------------------------------------- sessions
QList<Session> Analytics::sessions() const
{
    QList<Session> out = m_sessions.values();
    std::sort(out.begin(), out.end(), [](const Session &a, const Session &b) { return a.start > b.start; });
    return out;
}

void Analytics::writeSession()
{
    m_session.seen = m_seenMs;                                      // the last time anyone touched the tablet: what "idle" counts from
    m_sessions.insert(m_session.id, m_session);
    enqueue(nowMs(), toLine(m_session));
}

bool Analytics::startSession(const QString &label)
{
    if (m_session.open() && !m_session.id.isEmpty())
        return false;
    if (m_resumable.open() && !m_resumable.id.isEmpty())
        endResumable();
    const qint64 now = nowMs();
    Session s;
    s.id = QStringLiteral("S") + QDateTime::fromMSecsSinceEpoch(now).toString(QStringLiteral("yyyyMMdd-HHmmss"));
    s.label = label.simplified().left(80);
    s.host = m_host;
    s.server = m_server;
    s.device = platform::deviceName();
    s.start = now;
    m_seenMs = now;
    m_session = s;
    m_autoEndNote.clear();
    writeSession();
    event(QStringLiteral("session"), QStringLiteral("start"), QStringLiteral("Session started%1").arg(s.label.isEmpty() ? QString() : QStringLiteral(": ") + s.label));
    emit sessionChanged();
    return true;
}

void Analytics::endSession(const QString &why)
{
    if (!m_session.open() || m_session.id.isEmpty())
        return;
    event(QStringLiteral("session"), QStringLiteral("end"), QStringLiteral("Session ended (%1)").arg(why));
    m_session.end = nowMs();
    m_session.endReason = why;
    writeSession();
    m_session = {};
    emit sessionChanged();
}

void Analytics::resumeSession()
{
    if (!m_resumable.open() || m_resumable.id.isEmpty() || (m_session.open() && !m_session.id.isEmpty()))
        return;
    m_session = m_resumable;
    m_resumable = {};
    m_seenMs = nowMs();
    writeSession();
    event(QStringLiteral("session"), QStringLiteral("resume"), QStringLiteral("Session resumed after a restart"));
    emit sessionChanged();
}

void Analytics::endResumable()
{
    if (!m_resumable.open() || m_resumable.id.isEmpty())
        return;
    Session s = m_resumable;
    m_resumable = {};
    s.end = std::max(s.seen, s.start);
    s.endReason = QStringLiteral("ended at the next start");
    m_sessions.insert(s.id, s);
    enqueue(nowMs(), toLine(s));
    emit sessionChanged();
}

QJsonObject Analytics::snapshot() const
{
    QJsonObject out;
    const qint64 now = nowMs();
    for (const QString series : {QStringLiteral("tray"), QStringLiteral("needle")}) {
        const Obs *best = nullptr;
        for (const Obs &o : m_latest)
            if (o.series == series && (!best || o.ts > best->ts))
                best = &o;
        if (!best)
            continue;
        QJsonArray isl;
        for (const Island &i : best->islands)
            isl.append(QJsonArray{i.id, i.title, i.value, i.state});
        QJsonObject s{{QStringLiteral("feed"), best->feed}, {QStringLiteral("model"), best->model}, {QStringLiteral("version"), best->version},
                      {QStringLiteral("epoch"), best->epoch}, {QStringLiteral("head"), best->head}, {QStringLiteral("hv"), best->headValue},
                      {QStringLiteral("hs"), best->headState}, {QStringLiteral("hn"), best->headNote}, {QStringLiteral("tv"), best->totalValue},
                      {QStringLiteral("tst"), best->totalState}, {QStringLiteral("tn"), best->totalNote},
                      {QStringLiteral("age"), double(now - best->meas)}, {QStringLiteral("seen"), double(best->ts)},
                      {QStringLiteral("islands"), isl}};
        if (!best->alerts.isEmpty())
            s.insert(QStringLiteral("alerts"), QJsonArray::fromStringList(best->alerts));
        out.insert(series, s);
    }
    return out;
}

bool Analytics::addCountPoint(const QString &kind, const QString &label)
{
    if (!m_session.open() || m_session.id.isEmpty())
        return false;
    m_seenMs = nowMs();
    QJsonObject d = snapshot();
    const QString name = kind == QLatin1String("initial") ? QStringLiteral("Initial count")
                         : kind == QLatin1String("closure") ? QStringLiteral("Cavity closure")
                         : kind == QLatin1String("final") ? QStringLiteral("Final count")
                         : (label.simplified().isEmpty() ? QStringLiteral("Other count") : label.simplified().left(60));
    d.insert(QStringLiteral("pid"), QStringLiteral("P%1").arg(nowMs()));
    d.insert(QStringLiteral("kind"), kind);
    d.insert(QStringLiteral("label"), name);
    d.insert(QStringLiteral("tier"), m_tier);
    d.insert(QStringLiteral("confirmed"), false);
    addRec(QStringLiteral("p"), d);
    event(QStringLiteral("session"), QStringLiteral("point"), QStringLiteral("Count point: %1 (tablet's estimates %2)")
          .arg(name, m_tier == QLatin1String("fresh") ? QStringLiteral("fresh") : m_tier));
    return true;
}

bool Analytics::confirmPoint(const QString &pid, int manualTotal, const QString &note)
{
    for (int i = m_recs.size() - 1; i >= 0; --i) {
        Rec &r = m_recs[i];
        if (r.k != QLatin1String("p") || r.d.value(QStringLiteral("pid")).toString() != pid)
            continue;
        if (manualTotal >= 0)
            r.d.insert(QStringLiteral("manual"), manualTotal);
        r.d.insert(QStringLiteral("note"), note.simplified().left(200));
        r.d.insert(QStringLiteral("confirmed"), true);
        r.d.insert(QStringLiteral("confirmedTs"), double(nowMs()));
        m_seenMs = nowMs();
        enqueue(r.ts, toLine(r));                                   // same ts, same pid: the later line replaces the point when read back
        event(QStringLiteral("session"), QStringLiteral("confirm"), QStringLiteral("Count confirmed: %1%2")
              .arg(r.d.value(QStringLiteral("label")).toString(), manualTotal >= 0 ? QStringLiteral(", manual total %1").arg(manualTotal) : QString()));
        ++m_rev;
        emit changed();
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------------- load, export, clear
void Analytics::onLoaded(const Loaded &l)
{
    // what the files had comes first in time; what arrived during the read stays after it
    QList<Obs> obs = l.obs;
    obs += m_obs;
    m_obs = obs;
    for (const Obs &o : l.obs)
        if (!m_feedsSeen.contains(o.feed))
            m_feedsSeen << o.feed;
    QList<Rec> recs;
    for (const Rec &r : l.recs) {
        if (r.k == QLatin1String("l"))
            m_links.append(r);
        else
            recs.append(r);
    }
    std::stable_sort(m_links.begin(), m_links.end(), [](const Rec &a, const Rec &b) { return a.ts < b.ts; });
    QHash<QString, int> point;                                      // a count point and its confirmation are one: the later line wins
    QList<Rec> merged;
    for (const Rec &r : std::as_const(recs)) {
        if (r.k == QLatin1String("p")) {
            const QString pid = r.d.value(QStringLiteral("pid")).toString();
            if (point.contains(pid)) {
                merged[point[pid]] = r;
                continue;
            }
            point.insert(pid, merged.size());
        }
        merged.append(r);
        if (r.k == QLatin1String("n"))
            m_noteKeys.insert(r.d.value(QStringLiteral("nts")).toString() + QLatin1Char('|') + r.d.value(QStringLiteral("island")).toString()
                              + QLatin1Char('|') + r.d.value(QStringLiteral("by")).toString());
    }
    merged += m_recs;
    std::stable_sort(merged.begin(), merged.end(), [](const Rec &a, const Rec &b) { return a.ts < b.ts; });
    m_recs = merged;
    if (l.latest > 0) {                                             // the time between the last run and this one was not observed
        qint64 lastTier = 0;
        QString tierThen;
        for (const Rec &r : std::as_const(l.recs))
            if (r.k == QLatin1String("t") && r.ts >= lastTier) {
                lastTier = r.ts;
                tierThen = r.d.value(QStringLiteral("tier")).toString();
            }
        if (tierThen != QLatin1String("off"))
            addRec(QStringLiteral("t"), QJsonObject{{QStringLiteral("tier"), QStringLiteral("off")}, {QStringLiteral("reason"), QStringLiteral("app was closed")}}, l.latest + 1);
    }
    QHash<QString, Session> fromFiles;
    for (const Session &s : l.sessions)
        fromFiles.insert(s.id, s);                                  // later lines replace earlier ones
    for (const Session &s : std::as_const(fromFiles))
        if (!m_sessions.contains(s.id))
            m_sessions.insert(s.id, s);
    // an open session from before: offered for resuming, or ended when it has been idle for 12 h
    QList<Session> open;
    for (const Session &s : std::as_const(fromFiles))
        if (s.open() && s.id != m_session.id)
            open << s;
    std::sort(open.begin(), open.end(), [](const Session &a, const Session &b) { return a.start > b.start; });
    const qint64 now = nowMs();
    for (int i = 0; i < open.size(); ++i) {
        Session s = open[i];
        const bool idle = now - s.seen > kIdleMs;
        if (i == 0 && !idle && !(m_session.open() && !m_session.id.isEmpty())) {
            m_resumable = s;
            continue;
        }
        s.end = std::max(s.seen, s.start);
        s.endReason = idle ? QStringLiteral("no activity for 12 h") : QStringLiteral("replaced by a newer session");
        m_sessions.insert(s.id, s);
        enqueue(now, toLine(s));
        if (i == 0 && idle)
            m_autoEndNote = QStringLiteral("Session \"%1\" from %2 ended by itself: no activity on this tablet for 12 h (last used %3).")
                                .arg(s.label.isEmpty() ? s.id : s.label, QDateTime::fromMSecsSinceEpoch(s.start).toString(QStringLiteral("MMM d HH:mm")),
                                     QDateTime::fromMSecsSinceEpoch(s.seen).toString(QStringLiteral("MMM d HH:mm")));
    }
    m_loaded = true;
    ++m_rev;
    emit sessionChanged();
    emit changed();
}

void Analytics::exportCsv(qint64 from, qint64 to, const QString &sid, const QString &path)
{
    Loaded snap;
    auto inRange = [&](qint64 ts, const QString &id) { return ts >= from && ts <= to && (sid.isEmpty() || id == sid); };
    for (const Obs &o : std::as_const(m_obs))
        if (inRange(o.ts, o.sid))
            snap.obs.append(o);
    for (const Rec &r : std::as_const(m_recs))
        if (inRange(r.ts, r.sid) || (r.k == QLatin1String("t") && sid.isEmpty() && inRange(r.ts, QString())))
            snap.recs.append(r);
    for (const Rec &r : std::as_const(m_links))
        if (inRange(r.ts, r.sid))
            snap.recs.append(r);
    for (const Session &s : sessions())
        if (sid.isEmpty() ? (s.start <= to && (s.end == 0 || s.end >= from)) : s.id == sid)
            snap.sessions.append(s);
    QMetaObject::invokeMethod(m_store, "exportCsv", Qt::QueuedConnection, Q_ARG(stats::Loaded, snap), Q_ARG(QString, path));
}

void Analytics::clearAll()
{
    m_pending.clear();
    m_obs.clear();
    m_recs.clear();
    m_links.clear();
    m_feedsSeen.clear();
    m_sessions.clear();
    m_latest.clear();
    m_feeds.clear();
    m_base.clear();
    m_noteKeys.clear();
    m_banners.clear();
    m_session = {};
    m_resumable = {};
    m_autoEndNote.clear();
    QMetaObject::invokeMethod(m_store, "clear", Qt::QueuedConnection);
    ++m_rev;
    emit sessionChanged();
    emit changed();
}
