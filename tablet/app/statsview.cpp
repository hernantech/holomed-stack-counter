#include "statsview.h"

#include "display.h"
#include "platform.h"
#include "viewmodel.h"

#include <QColor>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QPolygonF>
#include <QQmlPropertyMap>
#include <QQuickItem>
#include <QRegularExpression>
#include <QStandardPaths>

#include <algorithm>
#include <cmath>
#include <functional>
#include <tuple>

using namespace stats;

namespace {

class Relay : public QObject {
    Q_OBJECT
public:
    Relay(std::function<void()> fn, QObject *parent) : QObject(parent), m_fn(std::move(fn)) {}
public slots:
    void fire() { m_fn(); }
private:
    std::function<void()> m_fn;
};

class IntRelay : public QObject {
    Q_OBJECT
public:
    IntRelay(std::function<void(int)> fn, QObject *parent) : QObject(parent), m_fn(std::move(fn)) {}
public slots:
    void fire(int i) { m_fn(i); }
private:
    std::function<void(int)> m_fn;
};

class UiMap : public QQmlPropertyMap {
public:
    explicit UiMap(QObject *parent) : QQmlPropertyMap(this, parent) {}
};

constexpr qint64 kRanges[3] = {15 * 60 * 1000, 60 * 60 * 1000, 24 * 60 * 60 * 1000};
constexpr int kMaxEvents = 500;                                 // the event list never holds more
constexpr int kEventPage = 30;                                  // rows shown at first, and with each "Show more"
constexpr double kL = 34, kR = 10, kT = 24, kB = 22;           // the chart's margins: y labels, marker lane, x labels

qint64 nowMs() { return QDateTime::currentMSecsSinceEpoch(); }
QString H(const char *c) { return QString::fromLatin1(c); }
QString hm(qint64 ms) { return QDateTime::fromMSecsSinceEpoch(ms).toString(QStringLiteral("HH:mm")); }
QString hms(qint64 ms) { return QDateTime::fromMSecsSinceEpoch(ms).toString(QStringLiteral("HH:mm:ss")); }
QString dayTime(qint64 ms) { return QDateTime::fromMSecsSinceEpoch(ms).toString(QStringLiteral("MMM d HH:mm")); }
QString dash() { return QString(QChar(0x2013)); }
QString arrow() { return QString(QChar(0x2192)); }
QString dot() { return QStringLiteral(" · "); }
QString col(const QColor &c) { return c.name(QColor::HexArgb); }
QColor withAlpha(QColor c, int a) { c.setAlpha(a); return c; }
QString jstr(const QJsonValue &v)
{
    return v.isString() ? v.toString() : v.isDouble() ? QString::number(v.toDouble(), 'g', 12) : QString();
}

// The word for an island's state: always in words, never colour alone.
QString stateWord(const QString &state, const QString &value)
{
    if (state == QLatin1String("ok"))
        return parseCount(value, nullptr, nullptr) ? QStringLiteral("settled") : QStringLiteral("unread");
    if (state == QLatin1String("settling"))
        return QStringLiteral("settling");
    if (state == QLatin1String("check"))
        return QStringLiteral("check");
    if (state == QLatin1String("held"))
        return QStringLiteral("held");
    if (state == QLatin1String("alert"))
        return QStringLiteral("alert");
    if (state == QLatin1String("unknown"))
        return QStringLiteral("unread");
    return state;
}

QString tierWord(const QString &tier)
{
    if (tier == QLatin1String("fresh")) return QStringLiteral("observing");
    if (tier == QLatin1String("stale")) return QStringLiteral("stale");
    if (tier == QLatin1String("paused")) return QStringLiteral("paused");
    if (tier == QLatin1String("ptz")) return QStringLiteral("camera away");
    if (tier == QLatin1String("lost")) return QStringLiteral("link lost");
    if (tier == QLatin1String("off")) return QStringLiteral("not connected");
    if (tier == QLatin1String("wait")) return QStringLiteral("waiting");
    return tier;
}

QColor tierColor(const QString &tier)
{
    if (tier == QLatin1String("stale")) return withAlpha(QColor(H(vm::WARN)), 0x38);
    if (tier == QLatin1String("paused")) return withAlpha(QColor(H(vm::MUTED)), 0x38);
    if (tier == QLatin1String("ptz")) return withAlpha(QColor(QStringLiteral("#6aa6e8")), 0x38);
    if (tier == QLatin1String("lost")) return withAlpha(QColor(H(vm::BAD)), 0x40);
    return withAlpha(QColor(H(vm::FAINT)), 0x20);                    // off, wait
}

QString versionLabel(const Obs &o)
{
    return !o.version.isEmpty() ? o.version : o.model.isEmpty() ? QStringLiteral("unknown version") : o.model;
}

QString islandName(const QString &id, const QString &title)
{
    return title.isEmpty() ? id : QStringLiteral("%1 %2").arg(id, title);
}

QVariantMap rect(double x, double y, double w, double h, const QColor &color, double radius = 0, double bw = 0, const QColor &bc = QColor())
{
    return {{QStringLiteral("x"), x}, {QStringLiteral("y"), y}, {QStringLiteral("w"), std::max(0.0, w)}, {QStringLiteral("h"), std::max(0.0, h)},
            {QStringLiteral("color"), col(color)}, {QStringLiteral("radius"), radius}, {QStringLiteral("bw"), bw}, {QStringLiteral("bc"), col(bc.isValid() ? bc : color)}};
}

QVariantMap label(double x, double y, double w, const QString &text, const QColor &color, int align = 1, int px = 12)
{
    return {{QStringLiteral("x"), x}, {QStringLiteral("y"), y}, {QStringLiteral("w"), w}, {QStringLiteral("text"), text},
            {QStringLiteral("color"), col(color)}, {QStringLiteral("align"), align}, {QStringLiteral("px"), px}};
}

QVariantMap selectRow(const QString &text, bool active = false)
{
    return {{QStringLiteral("optLabel"), text}, {QStringLiteral("optOk"), true}, {QStringLiteral("optTint"), H(vm::TEXT)},
            {QStringLiteral("optNote"), QString()}, {QStringLiteral("optNoteVisible"), false}, {QStringLiteral("optActive"), active}};
}

QString csvName(const QString &s)
{
    QString out;
    for (const QChar c : s.simplified())
        out += c.isLetterOrNumber() ? c : QLatin1Char('-');
    return out.left(24);
}

} // namespace

struct StatsView::Win {
    qint64 t0 = 0, t1 = 0;                                  // the timeline's window
    qint64 s0 = 0, s1 = 0;                                  // the scope for the sums (the whole session, or the last 24 h)
    QString sid;                                            // the session (empty: all)
    Session session;
};

struct StatsView::Seg {
    qint64 a = 0, b = 0;
    QString tier, reason;
};

// ---------------------------------------------------------------------------------------------------- the chart models
StatsChart::StatsChart(QObject *parent)
    : QObject(parent),
      m_back(new RowsModel({"x", "y", "w", "h", "color", "radius", "bw", "bc"}, this)),
      m_front(new RowsModel({"x", "y", "w", "h", "color", "radius", "bw", "bc"}, this)),
      m_labels(new RowsModel({"x", "y", "w", "text", "color", "align", "px"}, this))
{
}

void StatsChart::set(const QList<QVariantMap> &back, const QList<QVariantMap> &front, const QList<QVariantMap> &labels, const QVariant &paths)
{
    m_back->setRows(back);
    m_front->setRows(front);
    m_labels->setRows(labels);
    m_paths = paths;
    emit changed();
}

// ---------------------------------------------------------------------------------------------------- StatsView
StatsView::StatsView(Analytics *a, QObject *parent)
    : QObject(parent), m_a(a), m_ui(new UiMap(this)),
      m_estimates(new RowsModel({"title", "value", "word", "age"}, this)),
      m_changes(new RowsModel({"time", "what", "span"}, this)),
      m_notes(new RowsModel({"head", "body"}, this)),
      m_points(new RowsModel({"head", "line1", "line2", "line3"}, this)),
      m_needles(new RowsModel({"head", "body"}, this)),
      m_events(new RowsModel({"time", "word", "detail", "tint"}, this)),
      m_feeds(new RowsModel({"optLabel", "optOk", "optTint", "optNote", "optNoteVisible", "optActive"}, this)),
      m_views(new RowsModel({"optLabel", "optOk", "optTint", "optNote", "optNoteVisible", "optActive"}, this)),
      m_tray(new StatsChart(this)), m_needle(new StatsChart(this))
{
    for (const char *k : {"moreText", "sessionLine", "sessionHint", "resumeText", "autoEndText", "confirmTitle", "estHead", "estTierLine", "estAge",
                          "estTotalValue", "estTotalNote", "trayTitle", "needleTitle", "legend", "changesNote", "burdenText", "pointsNote",
                          "notesNote", "availText", "availBreak", "needlesNote", "eventsNote", "diagText", "storageText"})
        m_ui->insert(QString::fromLatin1(k), QString());
    for (const char *k : {"sessionOpen", "sessionNone", "resumeVisible", "autoEndVisible", "confirmVisible", "estEmpty", "estTierVisible",
                          "estTotalVisible", "trayVisible", "needleVisible", "historyEmpty", "needlesVisible", "feedsVisible", "clearAsk",
                          "pointsListVisible", "changesListVisible", "notesListVisible", "eventsListVisible", "moreVisible"})
        m_ui->insert(QString::fromLatin1(k), false);
    m_ui->insert(QStringLiteral("sessionNone"), true);
    m_ui->insert(QStringLiteral("open"), false);
    connect(m_a, &Analytics::exported, this, &StatsView::onExported);
    connect(m_a, &Analytics::sessionChanged, this, [this] { rebuildSelectors(); buildSession(); m_chartDirty = true; });
}

QObject *StatsView::ui() const { return m_ui; }

void StatsView::setUi(const QString &k, const QVariant &v)
{
    if (m_ui->value(k) != v)
        m_ui->insert(k, v);
}

QString StatsView::text(const char *name) const
{
    QObject *o = m_controls.value(QLatin1String(name));
    return o ? o->property("text").toString().trimmed() : QString();
}

void StatsView::clearField(const char *name)
{
    if (QObject *o = m_controls.value(QLatin1String(name)))
        o->setProperty("text", QString());
}

void StatsView::setActive(const char *name, bool on)
{
    QObject *o = m_controls.value(QLatin1String(name));
    if (o && o->property("active").toBool() != on)
        o->setProperty("active", on);
}

void StatsView::on(const char *name, const char *signal, std::function<void()> fn)
{
    QObject *o = m_controls.value(QLatin1String(name));
    if (!o) {
        qWarning("StatsView: no control named %s", name);
        return;
    }
    QObject::connect(o, signal, new Relay(std::move(fn), this), SLOT(fire()));
}

void StatsView::bind(QObject *root)
{
    m_controls.clear();
    if (!root->objectName().isEmpty())
        m_controls.insert(root->objectName(), root);
    for (QObject *o : root->findChildren<QObject *>())
        if (o->objectName().startsWith(QLatin1String("st")))
            m_controls.insert(o->objectName(), o);
    m_trayArea = qobject_cast<QQuickItem *>(m_controls.value(QStringLiteral("stTrayArea")));
    m_needleArea = qobject_cast<QQuickItem *>(m_controls.value(QStringLiteral("stNeedleArea")));
    for (const QPointer<QQuickItem> &item : {m_trayArea, m_needleArea})
        if (item) {
            connect(item, &QQuickItem::widthChanged, this, [this] { m_chartDirty = true; if (m_open) refresh(); });
        }
    for (int i = 0; i < 3; ++i) {
        const QByteArray n = "stRange" + QByteArray::number(i);
        static QByteArray names[3];
        names[i] = n;
        on(names[i].constData(), SIGNAL(clicked()), [this, i] { m_range = i; m_chartDirty = true; refresh(); });
    }
    for (int i = 0; i < 5; ++i) {
        static QByteArray names[5];
        names[i] = "stFilter" + QByteArray::number(i);
        on(names[i].constData(), SIGNAL(clicked()), [this, i] { m_filter = i; m_eventLimit = kEventPage; refresh(); });
    }
    if (QObject *o = m_controls.value(QStringLiteral("stView")))
        QObject::connect(o, SIGNAL(activated(int)), new IntRelay([this](int i) {
            if (i >= 0 && i < m_viewIds.size()) {
                m_view = m_viewIds.at(i);
                m_viewTouched = true;
                m_eventLimit = kEventPage;
                m_chartDirty = true;
                refresh();
            }
        }, this), SLOT(fire(int)));
    if (QObject *o = m_controls.value(QStringLiteral("stFeed")))
        QObject::connect(o, SIGNAL(activated(int)), new IntRelay([this](int i) {
            if (i >= 0 && i < m_feedIds.size()) {
                m_feed = m_feedIds.at(i);
                m_chartDirty = true;
                refresh();
            }
        }, this), SLOT(fire(int)));
    on("stStart", SIGNAL(clicked()), [this] { startSession(); });
    on("stEnd", SIGNAL(clicked()), [this] { m_a->endSession(); });
    on("stResume", SIGNAL(clicked()), [this] { m_a->resumeSession(); });
    on("stEndOld", SIGNAL(clicked()), [this] { m_a->endResumable(); });
    on("stPtInitial", SIGNAL(clicked()), [this] { addPoint("initial"); });
    on("stPtClosure", SIGNAL(clicked()), [this] { addPoint("closure"); });
    on("stPtFinal", SIGNAL(clicked()), [this] { addPoint("final"); });
    on("stPtOther", SIGNAL(clicked()), [this] { addPoint("other"); });
    on("stConfirm", SIGNAL(clicked()), [this] { confirmPoint(); });
    on("stMore", SIGNAL(clicked()), [this] { m_eventLimit = std::min(kMaxEvents, m_eventLimit + kEventPage); refresh(); });
    on("stExport", SIGNAL(clicked()), [this] { doExport(); });
    on("stClear", SIGNAL(clicked()), [this] { m_clearAsk = true; refresh(); });
    on("stClearNo", SIGNAL(clicked()), [this] { m_clearAsk = false; refresh(); });
    on("stClearYes", SIGNAL(clicked()), [this] {
        m_clearAsk = false;
        m_a->clearAll();
        m_view.clear();
        m_viewTouched = false;
        m_chartDirty = true;
        emit toast(QStringLiteral("Stored stats deleted"), false);
        refresh();
    });
    rebuildSelectors();
    buildSession();
}

void StatsView::setOpen(bool open)
{
    m_open = open;
    m_chartDirty = true;
    setUi(QStringLiteral("open"), open);                // the panel is wider while the Stats tab shows
    if (open)
        refresh();
}

// ---------------------------------------------------------------------------------------------------- selectors and session
QString StatsView::currentFeed() const
{
    if (!m_feed.isEmpty())
        return m_feed;
    if (!m_shownFeed.isEmpty())
        return m_shownFeed;
    const auto &o = m_a->obs();
    return o.isEmpty() ? QString() : o.last().feed;
}

void StatsView::rebuildSelectors()
{
    const Session cur = m_a->session();
    if (!m_viewTouched)
        m_view = cur.open() && !cur.id.isEmpty() ? cur.id : (m_view == cur.id ? QString() : m_view);
    const QList<Session> known = m_a->sessions();
    if (m_view.isEmpty() || !std::any_of(known.cbegin(), known.cend(), [this](const Session &s) { return s.id == m_view; }))
        m_view.clear();
    m_viewIds = {QString()};
    QList<QVariantMap> rows{selectRow(QStringLiteral("Last 24 h (all sessions)"), m_view.isEmpty())};
    for (const Session &s : known) {
        const QString name = s.label.isEmpty() ? QStringLiteral("(no label)") : s.label;
        rows << selectRow(s.open() ? QStringLiteral("%1 · open since %2").arg(name, hm(s.start))
                                   : QStringLiteral("%1 · %2–%3").arg(name, dayTime(s.start), hm(s.end)), s.id == m_view);
        m_viewIds << s.id;
    }
    m_views->setRows(rows);
    if (QObject *o = m_controls.value(QStringLiteral("stView"))) {
        const int idx = std::max(0, int(m_viewIds.indexOf(m_view)));
        if (o->property("currentIndex").toInt() != idx)
            o->setProperty("currentIndex", idx);
    }
}

void StatsView::startSession()
{
    const QString label = text("stLabel");
    if (m_a->startSession(label)) {
        clearField("stLabel");
        m_viewTouched = false;
        m_view = m_a->sessionId();
        emit toast(QStringLiteral("Session started"), false);
    }
    refresh();
}

void StatsView::buildSession()
{
    const Session s = m_a->session(), r = m_a->resumable();
    const bool open = s.open() && !s.id.isEmpty();
    setUi(QStringLiteral("sessionOpen"), open);
    setUi(QStringLiteral("sessionNone"), !open);
    if (open) {
        setUi(QStringLiteral("sessionLine"), QStringLiteral("Session: %1 · started %2 (%3)%4")
              .arg(s.label.isEmpty() ? QStringLiteral("(no label)") : s.label, hm(s.start), spanText(nowMs() - s.start),
                   s.server.isEmpty() && s.host.isEmpty() ? QString() : QStringLiteral(" · server %1").arg(s.server.isEmpty() ? s.host : s.server)));
    } else {
        setUi(QStringLiteral("sessionLine"), QStringLiteral("No session open. Everything is still collected; it shows as \"no session\"."));
    }
    setUi(QStringLiteral("sessionHint"), QStringLiteral("A session is one surgery on this tablet. No patient data in labels, notes or count points."));
    const bool resumable = r.open() && !r.id.isEmpty();
    setUi(QStringLiteral("resumeVisible"), resumable);
    setUi(QStringLiteral("resumeText"), resumable ? QStringLiteral("Session \"%1\" from %2 was still open when the app closed.")
                                                       .arg(r.label.isEmpty() ? QStringLiteral("(no label)") : r.label, dayTime(r.start)) : QString());
    setUi(QStringLiteral("autoEndVisible"), !m_a->autoEndNote().isEmpty());
    setUi(QStringLiteral("autoEndText"), m_a->autoEndNote());
    // the confirm panel belongs to the newest count point of the open session
    m_confirmPid.clear();
    QString title;
    if (open)
        for (int i = m_a->recs().size() - 1; i >= 0; --i) {
            const Rec &r2 = m_a->recs().at(i);
            if (r2.k == QLatin1String("p") && r2.sid == s.id) {
                m_confirmPid = r2.d.value(QStringLiteral("pid")).toString();
                title = QStringLiteral("%1 at %2%3").arg(r2.d.value(QStringLiteral("label")).toString(), hm(r2.ts),
                                                          r2.d.value(QStringLiteral("confirmed")).toBool() ? QStringLiteral(" (confirmed)") : QString());
                break;
            }
        }
    setUi(QStringLiteral("confirmVisible"), !m_confirmPid.isEmpty());
    setUi(QStringLiteral("confirmTitle"), title);
}

void StatsView::addPoint(const char *kind)
{
    const QString label = QLatin1String(kind) == QLatin1String("other") ? text("stPtLabel") : QString();
    if (!m_a->addCountPoint(QLatin1String(kind), label)) {
        emit toast(QStringLiteral("Start a session first"), true);
        return;
    }
    if (QLatin1String(kind) == QLatin1String("other"))
        clearField("stPtLabel");
    emit toast(QStringLiteral("Count point saved (the estimates as they are now)"), false);
    refresh();
}

void StatsView::confirmPoint()
{
    if (m_confirmPid.isEmpty())
        return;
    int manual = -1;
    const QString t = text("stManual");
    if (!t.isEmpty()) {
        bool ok = false;
        manual = t.toInt(&ok);
        if (!ok || manual < 0 || manual > 9999) {
            emit toast(QStringLiteral("The manual total is a whole number"), true);
            return;
        }
    }
    if (m_a->confirmPoint(m_confirmPid, manual, text("stNote"))) {
        clearField("stManual");
        clearField("stNote");
        emit toast(QStringLiteral("Count confirmed"), false);
    }
    refresh();
}

// ---------------------------------------------------------------------------------------------------- windows
StatsView::Win StatsView::window() const
{
    Win w;
    const qint64 now = nowMs(), range = kRanges[std::clamp(m_range, 0, 2)];
    w.s0 = now - kRanges[2];
    w.s1 = now;
    w.t0 = now - range;
    w.t1 = now;
    if (!m_view.isEmpty())
        for (const Session &s : m_a->sessions())
            if (s.id == m_view) {
                w.session = s;
                w.sid = s.id;
                w.s0 = s.start;
                w.s1 = s.open() ? now : s.end;
                if (s.open()) {
                    w.t0 = std::max(s.start, now - range);
                } else {
                    w.t0 = s.start;                         // a finished session: the whole of it
                    w.t1 = std::max(s.end, s.start + 60 * 1000);
                }
                break;
            }
    return w;
}

QList<StatsView::Seg> StatsView::tierSegs(qint64 from, qint64 to) const
{
    QList<Seg> out;
    QString tier, reason;
    qint64 at = from;
    bool have = false;
    for (const Rec &r : m_a->recs()) {
        if (r.k != QLatin1String("t"))
            continue;
        const QString t = r.d.value(QStringLiteral("tier")).toString(), why = r.d.value(QStringLiteral("reason")).toString();
        if (r.ts <= from) {
            tier = t;
            reason = why;
            have = true;
            continue;
        }
        if (r.ts >= to)
            break;
        out.append({at, r.ts, have ? tier : QString(), reason});
        at = r.ts;
        tier = t;
        reason = why;
        have = true;
    }
    out.append({at, to, have ? tier : QString(), reason});
    return out;
}

// ---------------------------------------------------------------------------------------------------- the page
void StatsView::refresh()
{
    rebuildSelectors();
    buildSession();
    const Win w = window();
    const QList<Seg> tiers = tierSegs(std::min(w.t0, w.s0), std::max(w.t1, w.s1));
    for (int i = 0; i < 3; ++i) {
        static const char *names[3] = {"stRange0", "stRange1", "stRange2"};
        setActive(names[i], m_range == i);
    }
    for (int i = 0; i < 5; ++i) {
        static const char *names[5] = {"stFilter0", "stFilter1", "stFilter2", "stFilter3", "stFilter4"};
        setActive(names[i], m_filter == i);
    }
    setUi(QStringLiteral("clearAsk"), m_clearAsk);
    buildEstimates();
    static const qint64 every[3] = {1000, 3000, 10000};                    // a long range moves a pixel in minutes: rebuild it less often
    const qint64 now = nowMs();
    if (m_chartDirty || now - m_chartAt >= every[std::clamp(m_range, 0, 2)]) {
        buildCharts(w, tiers);
        m_chartAt = now;
        m_chartDirty = false;
    }
    buildChanges(w);
    buildBurden();
    buildPoints(w);
    buildNotes(w);
    buildAvailability(w);
    buildNeedles(w);
    buildEvents(w);
    buildDiagnostics();
}

// (a) the latest estimate of every island of the feed shown, its state in words, and how old the measurement is
void StatsView::buildEstimates()
{
    const QString feed = currentFeed();
    const auto latest = m_a->latest();
    QList<QVariantMap> rows;
    setUi(QStringLiteral("estTotalVisible"), false);
    if (!latest.contains(feed)) {
        setUi(QStringLiteral("estEmpty"), true);
        setUi(QStringLiteral("estHead"), QString());
        setUi(QStringLiteral("estAge"), QStringLiteral("No estimate has arrived on this tablet in this run yet."));
        setUi(QStringLiteral("estTierVisible"), false);
        m_estimates->setRows({});
        return;
    }
    const Obs &o = latest[feed];
    const qint64 now = nowMs();
    setUi(QStringLiteral("estEmpty"), false);
    setUi(QStringLiteral("estHead"), QStringLiteral("%1%2%3").arg(feed, o.version.isEmpty() ? QString() : dot() + o.version,
                                                                      o.epoch.isEmpty() ? QString() : dot() + QStringLiteral("island ids epoch ") + o.epoch.left(8)));
    const QString tier = m_a->tier();
    const bool fresh = tier == QLatin1String("fresh");
    setUi(QStringLiteral("estTierVisible"), !fresh);
    setUi(QStringLiteral("estTierLine"), QStringLiteral("Not observing: %1. These are the last estimates received, as of %2.").arg(tierWord(tier), hms(o.ts)));
    setUi(QStringLiteral("estAge"), QStringLiteral("Estimate measured %1 ago (%2)%3").arg(spanText(now - o.meas), hms(o.meas),
          o.ts - o.meas > 3000 ? QStringLiteral(" · record repeated %1 ago").arg(spanText(now - o.ts)) : QString()));
    if (!o.totalValue.isEmpty()) {
        setUi(QStringLiteral("estTotalVisible"), true);
        setUi(QStringLiteral("estTotalValue"), o.totalValue);
        setUi(QStringLiteral("estTotalNote"), o.totalNote.isEmpty() ? QStringLiteral("every island read") : o.totalNote);
    }
    if (!o.head.isEmpty() && o.islands.isEmpty())
        rows << QVariantMap{{QStringLiteral("title"), o.head}, {QStringLiteral("value"), o.headValue}, {QStringLiteral("word"), stateWord(o.headState, o.headValue)},
                            {QStringLiteral("age"), spanText(now - o.meas)}};
    for (const Island &i : o.islands)
        rows << QVariantMap{{QStringLiteral("title"), islandName(i.id, i.title)}, {QStringLiteral("value"), i.value},
                            {QStringLiteral("word"), stateWord(i.state, i.value)}, {QStringLiteral("age"), spanText(now - o.meas)}};
    m_estimates->setRows(rows);
}

// (b) the discrete timelines
void StatsView::buildCharts(const Win &w, const QList<Seg> &tiers)
{
    const QString feed = currentFeed();
    // feeds seen in the scope, for the picker
    QStringList feeds = m_a->feedsSeen();
    if (!feed.isEmpty() && !feeds.contains(feed))
        feeds << feed;
    m_feedIds = feeds;
    QList<QVariantMap> feedRows;
    for (const QString &f : feeds)
        feedRows << selectRow(f, f == feed);
    m_feeds->setRows(feedRows);
    setUi(QStringLiteral("feedsVisible"), feeds.size() > 1);
    if (QObject *o = m_controls.value(QStringLiteral("stFeed"))) {
        const int idx = std::max(0, int(feeds.indexOf(feed)));
        if (o->property("currentIndex").toInt() != idx)
            o->setProperty("currentIndex", idx);
    }

    QList<const Obs *> tray, needle;
    const auto &allObs = m_a->obs();
    for (int i = m_a->firstObs(w.t0 - kHoldMs); i < allObs.size(); ++i) {
        const Obs &o = allObs.at(i);
        if (o.ts > w.t1)
            break;
        if (!w.sid.isEmpty() && o.sid != w.sid)
            continue;
        if (!feed.isEmpty() && o.feed != feed)
            continue;
        (o.series == QLatin1String("needle") ? needle : tray).append(&o);
    }
    tray.erase(std::remove_if(tray.begin(), tray.end(), [](const Obs *o) { return o->series != QLatin1String("tray"); }), tray.end());
    // markers: count points of the session, notes, observed changes, model and camera events
    QList<std::tuple<qint64, QColor, QString, bool>> marks;
    QList<qint64> breaks;
    for (const Rec &r : m_a->recs()) {
        if (r.ts < w.t0 || r.ts > w.t1)
            continue;
        if (r.k == QLatin1String("p") && (w.sid.isEmpty() || r.sid == w.sid)) {
            const QString kind = r.d.value(QStringLiteral("kind")).toString();
            marks.append({r.ts, QColor(H(vm::ACCENT)), kind == QLatin1String("initial") ? QStringLiteral("Initial") : kind == QLatin1String("closure") ? QStringLiteral("Closure")
                          : kind == QLatin1String("final") ? QStringLiteral("Final") : r.d.value(QStringLiteral("label")).toString().left(10), true});
        } else if (r.k == QLatin1String("n")) {
            marks.append({r.ts, QColor(QStringLiteral("#e8c35a")), QString(), false});
        } else if (r.k == QLatin1String("c")) {
            marks.append({r.ts, QColor(QStringLiteral("#ff8c00")), QString(), false});
        } else if (r.k == QLatin1String("e")) {
            const QString type = r.d.value(QStringLiteral("type")).toString();
            if (type == QLatin1String("ptz"))
                marks.append({r.ts, QColor(QStringLiteral("#6aa6e8")), QString(), false});
            else if (type == QLatin1String("model"))
                marks.append({r.ts, QColor(QStringLiteral("#aa6ee6")), QString(), false});
        }
    }

    for (int which = 0; which < 2; ++which) {
        const bool isTray = which == 0;
        const QList<const Obs *> &obs = isTray ? tray : needle;
        StatsChart *chart = isTray ? m_tray : m_needle;
        const QSizeF size = areaSize(isTray ? m_trayArea : m_needleArea);
        const double W = std::max(220.0, size.width()), Hh = std::max(140.0, size.height());
        const bool lane = isTray;
        const double laneH = lane ? 12 : 0, laneGap = lane ? 6 : 0;
        const double x0 = kL, x1 = W - kR, yTop = kT, yBot = Hh - kB - laneH - laneGap;
        const double span = double(std::max<qint64>(1, w.t1 - w.t0));
        auto X = [&](qint64 t) { return x0 + std::clamp(double(t - w.t0) / span, 0.0, 1.0) * (x1 - x0); };
        const QColor mutedC(H(vm::MUTED)), gridC(withAlpha(QColor(H(vm::FAINT)), 0x55)), accent(H(vm::ACCENT));
        QList<QVariantMap> back, front, labels;
        back << rect(x0, yTop, x1 - x0, yBot - yTop + laneGap + laneH, QColor(QStringLiteral("#202225")), 4);

        // when a value counts as observed: while the tablet was observing (a fresh tier), up to 15 s past its record. The records come
        // in time order, so `si` only moves forward (each pass starts it at 0).
        int si = 0;
        auto freshEnd = [&](qint64 ts) -> qint64 {
            while (si < tiers.size() && tiers[si].b < ts)
                ++si;
            for (int k = si; k < tiers.size() && k <= si + 1; ++k)
                if (tiers[k].tier == QLatin1String("fresh") && ts >= tiers[k].a - 1500 && ts <= tiers[k].b)
                    return tiers[k].b;
            return -1;
        };
        struct Run { qint64 a, b; double v; bool partial; QString state, epoch; };
        QList<Run> runs;
        double lo = 1e18, hi = -1e18;
        QString prevEpoch;
        bool havePrev = false;
        for (int i = 0; i < obs.size(); ++i) {
            const Obs &o = *obs[i];
            double v = 0;
            bool partial = false;
            const bool value = o.plotValue(&v, &partial);
            const qint64 fe = freshEnd(o.ts);
            if (fe < 0)
                continue;
            const qint64 nextTs = i + 1 < obs.size() ? obs[i + 1]->ts : w.t1;
            const qint64 end = std::min({nextTs, o.ts + kHoldMs, fe});
            if (havePrev && !o.epoch.isEmpty() && !prevEpoch.isEmpty() && o.epoch != prevEpoch && o.ts >= w.t0)
                breaks.append(o.ts);
            prevEpoch = o.epoch;
            havePrev = true;
            if (!value)
                continue;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
            if (end < w.t0)
                continue;
            const QString state = !o.totalValue.isEmpty() ? o.totalState : o.headState;
            if (!runs.isEmpty() && runs.last().b == o.ts && runs.last().v == v && runs.last().partial == partial && runs.last().epoch == o.epoch)
                runs.last().b = end;
            else
                runs.append({o.ts, end, v, partial, state, o.epoch});
        }
        const bool any = !runs.isEmpty();
        double ylo = 0, yhi = 1;
        if (any) {
            ylo = std::floor(lo) - (lo == hi ? 1 : 0.5);
            yhi = std::ceil(hi) + (lo == hi ? 1 : 0.5);
            ylo = std::max(ylo, std::min(lo, 0.0) - 0.5);
        }
        auto Y = [&](double v) { return yBot - (v - ylo) / std::max(0.001, yhi - ylo) * (yBot - yTop); };
        // y grid and labels: whole numbers
        if (any) {
            const double range = hi - lo + 1;
            const double rawStep = std::max(1.0, std::ceil(range / 4.0));
            const double step = rawStep <= 2 ? rawStep : rawStep <= 5 ? 5 : rawStep <= 10 ? 10 : std::ceil(rawStep / 10) * 10;
            for (double v = std::ceil((ylo + 0.5) / step) * step; v <= yhi; v += step) {
                back << rect(x0, Y(v), x1 - x0, 1, gridC);
                labels << label(0, Y(v) - 8, kL - 6, QString::number(v, 'f', 0), mutedC, 2);
            }
        } else {
            labels << label(x0, (yTop + yBot) / 2 - 8, x1 - x0, QStringLiteral("no numeric estimate in this range"), mutedC, 4, 13);
        }
        // x axis
        static const qint64 steps[] = {1, 2, 5, 10, 15, 30, 60, 120, 180, 360, 720};
        qint64 stepMs = steps[10] * 60000;
        for (qint64 s : steps)
            if (double(w.t1 - w.t0) / (s * 60000.0) <= 5.5) { stepMs = s * 60000; break; }
        const qint64 off = qint64(QDateTime::fromMSecsSinceEpoch(w.t0).offsetFromUtc()) * 1000;
        for (qint64 t = ((w.t0 + off) / stepMs + 1) * stepMs - off; t < w.t1; t += stepMs) {
            back << rect(X(t), yTop, 1, yBot - yTop + laneGap + laneH, gridC);
            labels << label(X(t) - 26, Hh - kB + 4, 52, hm(t), mutedC, 4);
        }
        // the gaps: when the tablet was not observing
        for (const Seg &s : tiers) {
            if (s.tier.isEmpty() || s.tier == QLatin1String("fresh") || s.b <= w.t0 || s.a >= w.t1)
                continue;
            const double xa = X(std::max(s.a, w.t0)), xb = X(std::min(s.b, w.t1));
            if (xb - xa < 1.5)
                continue;
            back << rect(xa, yTop, xb - xa, yBot - yTop + laneGap + laneH, tierColor(s.tier));
            if (xb - xa >= 58)
                labels << label(xa, yTop + 3, xb - xa, tierWord(s.tier), mutedC, 4);
        }
        // the estimate line: steps, open at every gap, an epoch change and an unread value. When there are far more estimates than
        // pixels (a long range, a flapping value) each pixel column keeps its lowest and highest value instead.
        QList<QPolygonF> lines;
        const double plotW = x1 - x0;
        if (double(runs.size()) > 3 * plotW) {
            const int N = std::max(1, int(plotW));
            QList<double> lowV(N, 1e18), highV(N, -1e18);
            for (const Run &r : runs) {
                const int ca = std::clamp(int(X(std::max(r.a, w.t0)) - x0), 0, N - 1), cb = std::clamp(int(X(std::min(r.b, w.t1)) - x0), 0, N - 1);
                for (int c = ca; c <= cb; ++c) {
                    lowV[c] = std::min(lowV[c], r.v);
                    highV[c] = std::max(highV[c], r.v);
                }
            }
            QPolygonF cur;
            bool up = true;
            for (int c = 0; c < N; ++c) {
                if (highV[c] < lowV[c]) {                           // nothing observed in this column: the line stops
                    if (!cur.isEmpty())
                        lines << cur;
                    cur.clear();
                    continue;
                }
                const QPointF a(x0 + c + 0.5, Y(lowV[c])), b(x0 + c + 0.5, Y(highV[c]));
                if (up)
                    cur << a << b;
                else
                    cur << b << a;
                up = !up;
            }
            if (!cur.isEmpty())
                lines << cur;
        } else {
            QPolygonF cur;
            qint64 lastB = -1;
            QString lastEpoch;
            for (const Run &r : runs) {
                const double ya = Y(r.v);
                if (!cur.isEmpty() && (r.a != lastB || r.epoch != lastEpoch)) {
                    lines << cur;
                    cur.clear();
                }
                cur << QPointF(X(std::max(r.a, w.t0)), ya) << QPointF(X(std::min(r.b, w.t1)), ya);
                lastB = r.b;
                lastEpoch = r.epoch;
            }
            if (!cur.isEmpty())
                lines << cur;
        }
        // a dot at each distinct estimate: filled = settled, hollow = settling, a square = check
        for (int i = 0; i < runs.size() && runs.size() <= 60; ++i) {                // a dot each, unless the value flaps (then the line says it)
            const Run &r = runs[i];
            if (r.a < w.t0)
                continue;
            const double cx = X(r.a), cy = Y(r.v);
            const bool hollow = r.state == QLatin1String("settling") || r.partial || r.state == QLatin1String("unknown");
            const bool square = r.state == QLatin1String("check");
            const QColor c = r.state == QLatin1String("ok") ? accent : r.state == QLatin1String("settling") || r.state == QLatin1String("check")
                             ? QColor(H(vm::WARN)) : r.state == QLatin1String("held") ? QColor(H(vm::BAD)) : mutedC;
            front << rect(cx - 5, cy - 5, 10, 10, hollow ? QColor(QStringLiteral("#202225")) : c, square ? 1 : 5, 2.5, c);
        }
        // the check / unread bar
        if (lane) {
            const double ly = yBot + laneGap;
            labels << label(0, ly - 2, kL - 4, QStringLiteral("chk"), mutedC, 2, 11);
            struct Bar { qint64 a, b; int n; };
            QList<Bar> bars;
            si = 0;
            for (int i = 0; i < obs.size(); ++i) {
                const Obs &o = *obs[i];
                const qint64 fe = freshEnd(o.ts);
                const int n = o.burden();
                if (fe < 0 || n == 0)
                    continue;
                const qint64 end = std::min({i + 1 < obs.size() ? obs[i + 1]->ts : w.t1, o.ts + kHoldMs, fe});
                if (!bars.isEmpty() && bars.last().b == o.ts && bars.last().n == n)
                    bars.last().b = end;
                else
                    bars.append({o.ts, end, n});
            }
            for (int bi = std::max(0, int(bars.size()) - 300); bi < bars.size(); ++bi) {          // the newest 300 at most
                const Bar &b = bars[bi];
                if (b.b < w.t0)
                    continue;
                const double xa = X(std::max(b.a, w.t0)), xb = X(std::min(b.b, w.t1));
                front << rect(xa, ly, xb - xa, laneH, QColor(H(vm::WARN)), 2);
                if (xb - xa >= 16)
                    labels << label(xa, ly - 1, xb - xa, QString::number(b.n), QColor(QStringLiteral("#18191b")), 4, 11);
            }
        }
        // markers (the same on both charts: they belong to the tablet's timeline)
        double lastLabelX = -1e9;
        for (int i = std::max(0, int(marks.size()) - 80); i < marks.size(); ++i) {
            const auto &[ts, color, name, flag] = marks[i];
            const double mx = X(ts);
            if (flag) {
                front << rect(mx - 1.2, 2, 2.4, yBot - 2 + laneGap + laneH, color);
                if (mx - lastLabelX > 52) {
                    labels << label(mx + 3, 0, 70, name, color, 1, 12);
                    lastLabelX = mx;
                }
            } else {
                front << rect(mx - 0.5, yTop, 1, yBot - yTop, withAlpha(color, 0x90));
                front << rect(mx - 4, 8, 8, 8, color, 4);
            }
        }
        for (qint64 b : breaks)
            if (isTray)
                front << rect(X(b) - 0.5, yTop, 1, yBot - yTop + laneGap + laneH, QColor(H(vm::WARN)));
        chart->set(back, front, labels, QVariant::fromValue(lines));
    }
    const bool hasTray = !tray.isEmpty(), hasNeedle = !needle.isEmpty();
    setUi(QStringLiteral("trayVisible"), hasTray || !hasNeedle);
    setUi(QStringLiteral("needleVisible"), hasNeedle);
    setUi(QStringLiteral("historyEmpty"), !hasTray && !hasNeedle);
    setUi(QStringLiteral("trayTitle"), QStringLiteral("Tray estimates%1").arg(feed.isEmpty() ? QString() : dot() + feed));
    QString version;
    for (const Obs *o : needle)
        version = versionLabel(*o);
    setUi(QStringLiteral("needleTitle"), QStringLiteral("Needle observations%1").arg(version.isEmpty() ? QString() : dot() + version));
    setUi(QStringLiteral("legend"), QStringLiteral("One dot per new estimate: filled settled, hollow settling, square check. Shaded: not observing (stale, paused, camera away, "
                                                  "link lost); the line stops there and is never joined across it. Bar: islands to check or unread. "
                                                  "Markers: named flags are count points; yellow note, orange observed change, blue camera, purple model; "
                                                  "an amber line is an island-id renumbering."));
}

QSizeF StatsView::areaSize(const QPointer<QQuickItem> &item) const
{
    return item ? QSizeF(item->width(), item->height()) : QSizeF(320, 200);
}

// (c) observed estimate changes: only between completed votes of one island in one epoch, with the bounds of the time
void StatsView::buildChanges(const Win &w)
{
    QList<QVariantMap> rows;
    int total = 0;
    for (int i = m_a->recs().size() - 1; i >= 0; --i) {
        const Rec &r = m_a->recs().at(i);
        if (r.k != QLatin1String("c") || r.ts < w.s0 || r.ts > w.s1 || (!w.sid.isEmpty() && r.sid != w.sid))
            continue;
        ++total;
        if (rows.size() >= 12)
            continue;
        const qint64 before = qint64(r.d.value(QStringLiteral("bts")).toDouble());
        rows << QVariantMap{{QStringLiteral("time"), hms(r.ts)},
                            {QStringLiteral("what"), QStringLiteral("%1: %2 %3 %4").arg(islandName(r.d.value(QStringLiteral("island")).toString(), r.d.value(QStringLiteral("title")).toString()),
                                                                                       r.d.value(QStringLiteral("before")).toString(), arrow(), r.d.value(QStringLiteral("after")).toString())},
                            {QStringLiteral("span"), QStringLiteral("observed estimate change, between %1 and %2 (%3 apart)").arg(hms(before), hms(r.ts), spanText(r.ts - before))}};
    }
    m_changes->setRows(rows);
    setUi(QStringLiteral("changesListVisible"), !rows.isEmpty());
    setUi(QStringLiteral("changesNote"), total == 0
          ? QStringLiteral("None observed between completed votes of the same island. A change is never taken across a gap, a camera move or an island-id renumbering.")
          : QStringLiteral("%1 observed estimate change%2 (newest %3 shown). An estimate can change because the instrument moved, was hidden, or was misread.").arg(total).arg(total == 1 ? QString() : QStringLiteral("s")).arg(rows.size()));
}

// (d) how much is waiting on a check or unread now, and for how long
void StatsView::buildBurden()
{
    const QString feed = currentFeed();
    const auto latest = m_a->latest();
    if (!latest.contains(feed) || latest[feed].series != QLatin1String("tray")) {
        setUi(QStringLiteral("burdenText"), QStringLiteral("No tray estimate to report on yet."));
        return;
    }
    const Obs &o = latest[feed];
    int check = 0, unread = 0;
    const int n = o.burden(&check, &unread);
    if (n == 0) {
        setUi(QStringLiteral("burdenText"), QStringLiteral("0 islands to check or unread now."));
        return;
    }
    qint64 since = o.ts;
    const auto &all = m_a->obs();
    qint64 prev = o.ts;
    for (int i = all.size() - 1; i >= 0; --i) {
        const Obs &x = all.at(i);
        if (x.feed != feed || x.series != QLatin1String("tray") || x.ts > o.ts)
            continue;
        if (x.burden() == 0 || prev - x.ts > kHoldMs)
            break;
        since = x.ts;
        prev = x.ts;
    }
    setUi(QStringLiteral("burdenText"), QStringLiteral("%1 island%2 to check or unread now: %3 check, %4 unread, for %5 (since %6)%7")
          .arg(n).arg(n == 1 ? QString() : QStringLiteral("s")).arg(check).arg(unread).arg(spanText(nowMs() - since), hms(since),
          m_a->tier() == QLatin1String("fresh") ? QString() : QStringLiteral(" · last estimate, %1").arg(tierWord(m_a->tier()))));
}

// count points: each point's estimate beside the manual total, and the change since the point before
void StatsView::buildPoints(const Win &w)
{
    QList<QVariantMap> rows;
    double prevTotal = -1;
    QString prevLabel;
    for (const Rec &r : m_a->recs()) {
        if (r.k != QLatin1String("p") || r.ts < w.s0 || r.ts > w.s1 || (!w.sid.isEmpty() && r.sid != w.sid))
            continue;
        const QJsonObject &d = r.d;
        const QJsonObject tray = d.value(QStringLiteral("tray")).toObject(), needle = d.value(QStringLiteral("needle")).toObject();
        QString est = QStringLiteral("No tray estimate had arrived");
        double total = 0;
        bool partial = false, haveTotal = false;
        if (!tray.isEmpty()) {
            const QString tv = jstr(tray["tv"]), hv = jstr(tray["hv"]);
            haveTotal = parseCount(tv.isEmpty() ? hv : tv, &total, &partial);
            int check = 0, unread = 0;
            for (const QJsonValue &v : tray["islands"].toArray()) {
                const QJsonArray a = v.toArray();
                double x;
                if (a.size() < 4)
                    continue;
                if (a[3].toString() == QLatin1String("check"))
                    ++check;
                else if (a[3].toString() == QLatin1String("unknown") || !parseCount(a[2].toString(), &x, nullptr))
                    ++unread;
            }
            est = QStringLiteral("Estimate: %1 %2%3 · %4 to check, %5 unread · measured %6 before")
                      .arg(tv.isEmpty() ? jstr(tray["head"]) : QStringLiteral("TOTAL"), tv.isEmpty() ? hv : tv,
                           jstr(tray["tn"]).isEmpty() ? QString() : QStringLiteral(" (%1)").arg(jstr(tray["tn"]))).arg(check).arg(unread)
                      .arg(spanText(qint64(tray["age"].toDouble())));
        }
        const QString tier = jstr(d["tier"]);
        if (!tier.isEmpty() && tier != QLatin1String("fresh"))
            est += QStringLiteral(" · tablet was %1").arg(tierWord(tier));
        QString manual = QStringLiteral("Manual total: not entered");
        if (d.contains(QStringLiteral("manual"))) {
            const int m = d.value(QStringLiteral("manual")).toInt();
            manual = QStringLiteral("Manual total: %1").arg(m);
            if (haveTotal && !partial) {
                const int diff = int(total) - m;
                manual += dot() + (diff == 0 ? QStringLiteral("estimate equals the manual total")
                                             : QStringLiteral("estimate is %1 %2 the manual total").arg(std::abs(diff)).arg(diff > 0 ? QStringLiteral("above") : QStringLiteral("below")));
            } else if (haveTotal) {
                manual += dot() + QStringLiteral("the estimate is a subtotal, not compared");
            }
        }
        if (d.value(QStringLiteral("confirmed")).toBool())
            manual += dot() + QStringLiteral("count confirmed");
        if (!jstr(d["note"]).isEmpty())
            manual += dot() + QStringLiteral("note: %1").arg(jstr(d["note"]));
        QString since = prevLabel.isEmpty() ? QStringLiteral("First point in this view") : QStringLiteral("Since %1: ").arg(prevLabel);
        if (!prevLabel.isEmpty()) {
            if (haveTotal && !partial && prevTotal >= 0) {
                const int dlt = int(total - prevTotal);
                since += dlt == 0 ? QStringLiteral("estimate unchanged")
                                  : QStringLiteral("estimate %1 by %2").arg(dlt > 0 ? QStringLiteral("up") : QStringLiteral("down")).arg(std::abs(dlt));
            } else {
                since += QStringLiteral("not comparable (a subtotal or unread)");
            }
        }
        if (!needle.isEmpty())
            since += dot() + QStringLiteral("needles: %1 %2 (%3)").arg(jstr(needle["head"]), jstr(needle["hv"]),
                                                                          jstr(needle["version"]).isEmpty() ? jstr(needle["model"]) : jstr(needle["version"]));
        rows << QVariantMap{{QStringLiteral("head"), QStringLiteral("%1 \u00b7 %2").arg(jstr(d["label"]), hms(r.ts))}, {QStringLiteral("line1"), est},
                            {QStringLiteral("line2"), manual}, {QStringLiteral("line3"), since}};
        prevTotal = haveTotal && !partial ? total : -1;
        prevLabel = jstr(d["label"]);
    }
    std::reverse(rows.begin(), rows.end());                              // newest first, like the lists below
    m_points->setRows(rows);
    setUi(QStringLiteral("pointsListVisible"), !rows.isEmpty());
    setUi(QStringLiteral("pointsNote"), rows.isEmpty()
          ? (m_a->session().open() ? QStringLiteral("No count point yet. Press Initial count, Cavity closure or Final count: it saves the estimates as they are now.")
                                   : QStringLiteral("Count points need a session: start one above."))
          : QStringLiteral("Model estimates as the tablet had them, beside the manual count the team entered. Not a count record."));
}

// (e) operator notes beside the model's reading: pairs, no accuracy
void StatsView::buildNotes(const Win &w)
{
    QList<QVariantMap> rows;
    int pairs = 0, total = 0;
    for (int i = m_a->recs().size() - 1; i >= 0; --i) {
        const Rec &r = m_a->recs().at(i);
        if (r.k != QLatin1String("n") || r.ts < w.s0 || r.ts > w.s1 || (!w.sid.isEmpty() && r.sid != w.sid))
            continue;
        ++total;
        const QJsonObject &d = r.d;
        const bool hasValue = d["value"].isDouble(), hasModel = d["model"].isDouble();
        if (hasValue && hasModel)
            ++pairs;
        if (rows.size() >= 12)
            continue;
        QString body = islandName(d["island"].toString(), d["title"].toString()) + QStringLiteral(": ");
        if (!hasValue)
            body += QStringLiteral("note cleared");
        else {
            body += QStringLiteral("note %1").arg(d["value"].toInt()) + dot();
            body += hasModel ? QStringLiteral("model %1").arg(d["model"].toInt()) : QStringLiteral("model unread");
            if (hasModel) {
                const int diff = d["value"].toInt() - d["model"].toInt();
                body += dot() + (diff == 0 ? QStringLiteral("same") : QStringLiteral("differs by %1").arg(std::abs(diff)));
            }
        }
        rows << QVariantMap{{QStringLiteral("head"), QStringLiteral("%1 · %2%3").arg(hms(r.ts), d["by"].toString(), d["own"].toBool() ? QStringLiteral(" (this tablet)") : QString())},
                            {QStringLiteral("body"), body}};
    }
    m_notes->setRows(rows);
    setUi(QStringLiteral("notesListVisible"), !rows.isEmpty());
    setUi(QStringLiteral("notesNote"), total == 0 ? QStringLiteral("No operator notes seen in this view. (Only the H100 link carries them; the tablet sees the 10 newest.)")
          : QStringLiteral("%1 note%2, %3 with both a note and a model reading. A note is one person's count: the model's reading is not graded against it.")
                .arg(total).arg(total == 1 ? QString() : QStringLiteral("s")).arg(pairs));
}

// (f) availability: time-weighted, with the denominator and what was excluded
void StatsView::buildAvailability(const Win &w)
{
    const QList<Seg> segs = tierSegs(w.s0, w.s1);
    QHash<QString, qint64> ms;
    for (const Seg &s : segs) {
        qint64 a = std::max(s.a, w.s0), b = std::min(s.b, w.s1);
        if (b > a && !s.tier.isEmpty())
            ms[s.tier] += b - a;
    }
    const qint64 fresh = ms.value(QStringLiteral("fresh")), stale = ms.value(QStringLiteral("stale")), paused = ms.value(QStringLiteral("paused")),
                 ptz = ms.value(QStringLiteral("ptz")), lost = ms.value(QStringLiteral("lost"));
    const qint64 denom = fresh + stale + paused + ptz + lost, excluded = ms.value(QStringLiteral("off")) + ms.value(QStringLiteral("wait"));
    const QString scope = w.sid.isEmpty() ? QStringLiteral("this tablet's observation, last 24 h")
                                          : QStringLiteral("this tablet's observation session%1").arg(w.session.label.isEmpty() ? QString() : QStringLiteral(" \"%1\"").arg(w.session.label));
    if (denom <= 0) {
        setUi(QStringLiteral("availText"), QStringLiteral("No observation time yet (%1).").arg(scope));
        setUi(QStringLiteral("availBreak"), QString());
        return;
    }
    setUi(QStringLiteral("availText"), QStringLiteral("%1 % observed: %2 of %3, %4").arg(std::lround(100.0 * double(fresh) / double(denom))).arg(spanText(fresh), spanText(denom), scope));
    QStringList parts;
    for (const auto &[name, v] : {std::pair{QStringLiteral("stale"), stale}, std::pair{QStringLiteral("paused"), paused},
                                  std::pair{QStringLiteral("camera away"), ptz}, std::pair{QStringLiteral("link lost"), lost}})
        parts << QStringLiteral("%1 %2").arg(name, spanText(v));
    setUi(QStringLiteral("availBreak"), QStringLiteral("Not observing: %1.%2").arg(parts.join(QStringLiteral(", ")),
          excluded > 0 ? QStringLiteral(" Not counted: %1 not connected or waiting for the first estimate.").arg(spanText(excluded)) : QString()));
}

// (g) needle observations, labelled by the version that made them; removal alerts only when the record carries them
void StatsView::buildNeedles(const Win &w)
{
    QList<QVariantMap> rows;
    int total = 0;
    const auto &all = m_a->obs();
    for (int i = all.size() - 1; i >= 0 && rows.size() < 10; --i) {                  // the newest ten that changed
        const Obs &o = all.at(i);
        if (o.ts < w.s0)
            break;
        if (o.series != QLatin1String("needle") || o.repeat || o.ts > w.s1 || (!w.sid.isEmpty() && o.sid != w.sid))
            continue;
        ++total;
        QString body = QStringLiteral("%1 %2%3").arg(o.head, o.headValue, o.headNote.isEmpty() ? QString() : dot() + o.headNote);
        if (!o.headState.isEmpty() && o.headState != QLatin1String("ok"))
            body += dot() + stateWord(o.headState, o.headValue);
        for (const QString &a : o.alerts)
            body += QStringLiteral("\nrecord alert · ") + a;
        rows << QVariantMap{{QStringLiteral("head"), QStringLiteral("%1 · %2").arg(hms(o.ts), versionLabel(o))}, {QStringLiteral("body"), body}};
    }
    m_needles->setRows(rows);
    setUi(QStringLiteral("needlesVisible"), total > 0);
    setUi(QStringLiteral("needlesNote"), QStringLiteral("The newest %1 observation%2 where the value changed. Count of needles the detector sees in the frame; a covered needle is not counted, "
                                                         "and there are no removal alerts unless the record itself carries them.").arg(total).arg(total == 1 ? QString() : QStringLiteral("s")));
}

// the event list: events, notes and observed changes, newest first, filtered, at most 500
void StatsView::buildEvents(const Win &w)
{
    struct Row { qint64 ts; QString time, word, detail, tint; };
    QList<Row> rows;
    int total = 0;
    auto wordOf = [](const QString &type, QString *tint) {
        const QString accent = H(vm::ACCENT), warn = H(vm::WARN), bad = H(vm::BAD), text = H(vm::TEXT);
        *tint = text;
        if (type == QLatin1String("connect")) { *tint = accent; return QStringLiteral("Connected"); }
        if (type == QLatin1String("reconnect")) { *tint = accent; return QStringLiteral("Reconnected"); }
        if (type == QLatin1String("lost")) { *tint = bad; return QStringLiteral("Link lost"); }
        if (type == QLatin1String("disconnect")) { return QStringLiteral("Disconnected"); }
        if (type == QLatin1String("error")) { *tint = bad; return QStringLiteral("Link error"); }
        if (type == QLatin1String("paired")) { *tint = accent; return QStringLiteral("Paired"); }
        if (type == QLatin1String("stale")) { *tint = warn; return QStringLiteral("Stale"); }
        if (type == QLatin1String("ptz")) { return QStringLiteral("Camera"); }
        if (type == QLatin1String("feed")) { return QStringLiteral("Picture"); }
        if (type == QLatin1String("cmd")) { return QStringLiteral("Sent"); }
        if (type == QLatin1String("cmd-unsent")) { *tint = warn; return QStringLiteral("Not sent"); }
        if (type == QLatin1String("reply")) { *tint = accent; return QStringLiteral("Reply"); }
        if (type == QLatin1String("reply-error")) { *tint = bad; return QStringLiteral("Refused"); }
        if (type == QLatin1String("model")) { return QStringLiteral("Model"); }
        if (type == QLatin1String("power")) { *tint = warn; return QStringLiteral("Power"); }
        if (type == QLatin1String("banner")) { *tint = warn; return QStringLiteral("Banner"); }
        if (type == QLatin1String("start") || type == QLatin1String("end") || type == QLatin1String("resume")) { *tint = accent; return QStringLiteral("Session"); }
        if (type == QLatin1String("point") || type == QLatin1String("confirm")) { *tint = accent; return QStringLiteral("Count point"); }
        return type;
    };
    const auto &recs = m_a->recs();
    for (int i = recs.size() - 1; i >= 0; --i) {
        const Rec &r = recs.at(i);
        if (r.ts < w.s0 || r.ts > w.s1)
            continue;
        QString cat, word, detail, tint = H(vm::TEXT);
        if (r.k == QLatin1String("e")) {
            cat = r.d.value(QStringLiteral("cat")).toString();
            word = wordOf(r.d.value(QStringLiteral("type")).toString(), &tint);
            detail = r.d.value(QStringLiteral("text")).toString();
        } else if (r.k == QLatin1String("n")) {
            cat = QStringLiteral("notes");
            word = QStringLiteral("Note");
            tint = H(vm::ACCENT);
            const QJsonObject &d = r.d;
            detail = islandName(d["island"].toString(), d["title"].toString()) + QStringLiteral(": ")
                     + (d["value"].isDouble() ? QStringLiteral("%1 (model %2)").arg(d["value"].toInt()).arg(d["model"].isDouble() ? QString::number(d["model"].toInt()) : dash())
                                              : QStringLiteral("cleared")) + dot() + d["by"].toString();
        } else if (r.k == QLatin1String("c")) {
            cat = QStringLiteral("counts");
            word = QStringLiteral("Change");
            detail = QStringLiteral("%1: %2 %3 %4 (observed estimate change)").arg(islandName(r.d["island"].toString(), r.d["title"].toString()),
                                                                                 r.d["before"].toString(), arrow(), r.d["after"].toString());
        } else {
            continue;
        }
        if (!w.sid.isEmpty() && r.sid != w.sid)
            continue;
        const bool pass = m_filter == 0 || (m_filter == 1 && (cat == QLatin1String("counts") || cat == QLatin1String("session")))
                          || (m_filter == 2 && cat == QLatin1String("camera")) || (m_filter == 3 && cat == QLatin1String("notes"))
                          || (m_filter == 4 && cat == QLatin1String("link"));
        if (!pass)
            continue;
        ++total;
        if (rows.size() < kMaxEvents)
            rows.append({r.ts, hms(r.ts), word, detail, tint});
    }
    QList<QVariantMap> out;
    for (const Row &r : rows.mid(0, m_eventLimit))
        out << QVariantMap{{QStringLiteral("time"), r.time}, {QStringLiteral("word"), r.word}, {QStringLiteral("detail"), r.detail}, {QStringLiteral("tint"), r.tint}};
    m_events->setRows(out);
    setUi(QStringLiteral("eventsListVisible"), !out.isEmpty());
    const int shown = out.size(), have = rows.size();
    setUi(QStringLiteral("moreVisible"), shown < have);
    setUi(QStringLiteral("moreText"), QStringLiteral("Show %1 more (%2 of %3)").arg(std::min(kEventPage, have - shown)).arg(shown).arg(have));
    setUi(QStringLiteral("eventsNote"), total == 0 ? QStringLiteral("No events in this view.")
          : total > kMaxEvents ? QStringLiteral("%1 events; the newest %2 are listed.").arg(total).arg(kMaxEvents) : QStringLiteral("%1 event%2.").arg(total).arg(total == 1 ? QString() : QStringLiteral("s")));
}

void StatsView::buildDiagnostics()
{
    QVariantMap l = m_a->lastLink();
    qint64 sampleAt = m_a->lastLinkMs();
    if (l.isEmpty())                                        // none this run: the newest stored one
        if (!m_a->links().isEmpty()) {
            l = m_a->links().last().d.toVariantMap();
            sampleAt = m_a->links().last().ts;
        }
    if (l.isEmpty()) {
        setUi(QStringLiteral("diagText"), QStringLiteral("No link sample yet (every 5 s while connected)."));
    } else {
        auto n = [&](const char *k) { return l.value(QLatin1String(k)).toLongLong(); };
        const qint64 rtt = n("rtt"), age = n("age"), lag = n("lag");
        setUi(QStringLiteral("diagText"), QStringLiteral("Video %1 fps decoded (%2 received) · %3 kbit/s · %4 dropped in the last 5 s · round trip %5 · estimate record age %6 · overlay behind the picture by %7 · decoder resets %8, errors %9 · sampled %10")
              .arg(l.value(QStringLiteral("fps")).toDouble(), 0, 'f', 1).arg(l.value(QStringLiteral("rx")).toDouble(), 0, 'f', 1).arg(n("kbps")).arg(n("drop"))
              .arg(rtt >= 0 ? QStringLiteral("%1 ms").arg(rtt) : dash(), age >= 0 ? QStringLiteral("%1 s").arg(age / 1000.0, 0, 'f', 1) : dash(),
                   lag >= 0 ? QStringLiteral("%1 ms").arg(lag) : dash()).arg(n("resets")).arg(n("errs")).arg(hms(sampleAt)));
    }
    const qint64 now = nowMs();
    if (now - m_dirSizeAt > 10000) {
        m_dirSizeAt = now;
        m_dirBytes = 0;
        int days = 0;
        for (const QFileInfo &f : QDir(m_a->dir()).entryInfoList({QStringLiteral("*.jsonl")}, QDir::Files)) {
            m_dirBytes += f.size();
            ++days;
        }
        setUi(QStringLiteral("storageText"), QStringLiteral("Kept on this tablet: %1 KB in %2 day file%3 (30 days or 50 MB; the oldest is deleted first).")
              .arg(m_dirBytes / 1024).arg(days).arg(days == 1 ? QString() : QStringLiteral("s")));
    }
}

// ---------------------------------------------------------------------------------------------------- export
void StatsView::doExport()
{
    const Win w = window();
    const bool session = !w.sid.isEmpty();
    const qint64 from = session ? w.s0 : w.t0, to = session ? w.s1 : w.t1;
#if defined(Q_OS_IOS) || defined(Q_OS_ANDROID)
    const QString dir = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation) + QStringLiteral("/exports");   // visible to the share sheet
#else
    const QString dir = QStandardPaths::writableLocation(QStandardPaths::DocumentsLocation) + QStringLiteral("/HoloTablet-stats");
#endif
    const QString tag = session ? (w.session.label.isEmpty() ? QStringLiteral("session") : csvName(w.session.label)) : QStringLiteral("last-%1").arg(m_range == 0 ? "15min" : m_range == 1 ? "1h" : "24h");
    const QString path = QStringLiteral("%1/holotablet-stats-%2-%3.csv").arg(dir, tag, QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd-HHmmss")));
    m_a->exportCsv(from, to, w.sid, path);
    emit toast(QStringLiteral("Exporting…"), false);
}

void StatsView::onExported(const QString &path, bool ok, int rows)
{
    if (!ok) {
        emit toast(QStringLiteral("Could not write %1").arg(path), true);
        return;
    }
    if (!platform::shareFile(path, QStringLiteral("text/csv"), QStringLiteral("HoloTablet stats")))
        emit toast(QStringLiteral("Saved %1 rows to %2").arg(rows).arg(path), false);
    else
        emit toast(QStringLiteral("Exported %1 rows").arg(rows), false);
}

#include "statsview.moc"
