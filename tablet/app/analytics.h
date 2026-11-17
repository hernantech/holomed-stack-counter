// The Stats tab's collector (tablet/README.md "Stats tab"). It is fed from what the tablet already receives and sends: the labels
// records (as per-island estimates, not only the headline), the freshness tier, state transitions, commands and replies,
// notes, banners and link statistics. It needs no UI. Everything lives in memory for the last 24 h and is kept on the device
// as JSON Lines, one file per day, written in batches on a thread of its own (statsstore.h).
//
// The rules (the clinical-metrics review, docs/reports/clinical_metrics_gpt6astra_2026-11-17.md):
//  - an estimate is an observation, not a fact: every one carries the wall clock and the monotonic receipt time, the age of the
//    measurement itself (a repeated heartbeat is not a new measurement) and the island-id epoch;
//  - estimates are discrete: nothing is interpolated, and nothing is compared across a stale / paused / camera-away / lost gap,
//    a feed switch or an island-id epoch change;
//  - an unread value stays unread (never 0), and the TOTAL "≥S" is a subtotal of the readable ones.
// A surgery session is the tablet's own (no server change): "Start session" opens it, "End session" closes it, every record made
// while it is open carries its id. Count points snapshot the estimates at a moment.
#pragma once

#include <QHash>
#include <QJsonObject>
#include <QList>
#include <QMap>
#include <QMetaType>
#include <QObject>
#include <QSet>
#include <QString>
#include <QStringList>
#include <QVariantMap>

class QTimer;
class StatsStore;
class QThread;

namespace stats {

constexpr qint64 kWindowMs = 24 * 3600 * 1000;           // what stays in memory (and what the file load brings back)
constexpr qint64 kRepeatMs = 10 * 1000;                  // an unchanged estimate is kept this often
constexpr qint64 kHoldMs = 15 * 1000;                    // a value is drawn this long past its last record
constexpr qint64 kIdleMs = 12 * 3600 * 1000;             // a session with no activity for this long is ended

struct Island {
    QString id, title, value, state;                     // value: the row's text ("8", "–"); state: ok settling check held unknown alert
    bool numeric = false;                                // the value is a whole number (not "–")
    bool counted = false;                                // a completed, readable estimate: state ok and a whole number
    bool island = false;                                 // a TrayVision-style island row (set live only; the changes are detected live)
};

// One received estimate (a labels record), after the de-duplication (Analytics::observe).
struct Obs {
    qint64 ts = 0;                                       // wall clock at receipt (ms since epoch)
    qint64 mono = 0;                                     // monotonic receipt time (ms since the app started)
    qint64 meas = 0;                                     // wall clock of the last real measurement (not a heartbeat repeat) of these values
    qint64 seq = -1;
    QString uid, sid, feed, series;                      // series: tray | needle | other
    QString model, version, epoch, vote;
    QString head, headValue, headState, headNote;
    QString totalValue, totalState, totalNote;           // the TOTAL over the island rows (islands::total), when there is one
    bool heartbeat = false;                              // the server repeated its last completed result
    bool repeat = false;                                 // stored only as the keep-alive of an unchanged estimate
    QList<Island> islands;
    QStringList alerts;                                  // the record's own alerts, only when it has them

    QString key() const;                                 // everything but the times: equal keys are the same estimate
    bool plotValue(double *v, bool *partial) const;      // the TOTAL when there is one, else the headline; false: unread
    int burden(int *check = nullptr, int *unread = nullptr) const;     // island rows to check or unread
};

// Everything else: one record with a kind. k: t (tier change) e (event) n (note) c (change) l (link) p (count point).
struct Rec {
    qint64 ts = 0, mono = 0;
    QString k, sid;
    QJsonObject d;
};

struct Session {
    QString id, label, host, server, device, endReason;
    qint64 start = 0, end = 0, seen = 0;                 // end 0: open
    bool open() const { return end == 0; }
};

struct BannerIn { QString id, level, text; };

bool parseCount(const QString &text, double *value, bool *partial);       // "8", "≥21" -> 8, 21 (partial)
QString clockText(qint64 ms);                                              // "21:04:12" on this tablet's clock
QString spanText(qint64 ms);                                               // "4 min 12 s", "1 h 12 min"

struct Loaded {
    QList<Obs> obs;
    QList<Rec> recs;
    QList<Session> sessions;
    qint64 latest = 0;                                   // the newest timestamp in the files
};

qint64 monoMs();                                         // milliseconds since the app started (monotonic)
QString dayOf(qint64 ms);                                // "2026-11-17", this tablet's local day: the file a record goes to

// The file format: one JSON object per line, "k" the kind ("o" estimate, "s" session, else a Rec's own).
QByteArray toLine(const Obs &o);
QByteArray toLine(const Rec &r);
QByteArray toLine(const Session &s);
char parseLine(const QByteArray &line, Obs *o, Rec *r, Session *s);    // the kind read, 0 when the line is no record
QByteArray buildCsv(const Loaded &data, int *rows);      // one long-format CSV (kind column) of the given records

} // namespace stats
Q_DECLARE_METATYPE(stats::Loaded)

class Analytics : public QObject {
    Q_OBJECT
public:
    // dir: where the JSON Lines files go ("" = the app's data folder + /stats)
    explicit Analytics(const QString &dir = {}, QObject *parent = nullptr);
    ~Analytics() override;
    static void setDirectory(const QString &dir);                          // before the first Analytics: the app's --stats-dir (tests)

    // ---- feeding (GUI thread)
    void observe(stats::Obs o);                                            // a labels record
    void tick(const QString &tier, const QString &reason);                // once a second: fresh | stale | paused | ptz | lost | off | wait
    void event(const QString &cat, const QString &type, const QString &text, const QString &feed = {});    // cat: counts camera notes link session
    void note(const QString &ts, const QString &island, const QString &title, const QString &by, bool hasValue, int value,
              bool hasModel, int model, bool own);                          // one entry of state.notes.recent (de-duplicated)
    void banners(const QString &scope, const QList<stats::BannerIn> &now);// the banners showing now: a new id is an event
    void link(const QVariantMap &sample);                                  // fps, rx, drop, kbps, rtt, age, lag, resets, errs
    void command(int id, const QString &op, const QString &summary, const QString &cat, bool sent);
    void reply(int id, bool ok, const QString &text);
    void setServer(const QString &host, const QString &name) { m_host = host; m_server = name; }
    void touch();                                                          // the operator used the tablet: the idle clock of a session
    void flush();                                                          // write what is pending now (the app is going to the background)
    void shutdown();                                                       // flush and stop the writer

    // ---- sessions and count points
    bool startSession(const QString &label);
    void endSession(const QString &why = QStringLiteral("ended by the operator"));
    void resumeSession();
    void endResumable();
    bool addCountPoint(const QString &kind, const QString &label);         // kind: initial closure final other
    bool confirmPoint(const QString &pid, int manualTotal, const QString &note);   // manualTotal < 0: none
    stats::Session session() const { return m_session; }
    stats::Session resumable() const { return m_resumable; }
    QString autoEndNote() const { return m_autoEndNote; }
    void clearAutoEndNote() { m_autoEndNote.clear(); }
    QString sessionId() const { return m_session.id; }

    // ---- reading (GUI thread)
    const QList<stats::Obs> &obs() const { return m_obs; }
    const QList<stats::Rec> &recs() const { return m_recs; }               // events, notes, changes, tier changes, count points
    const QList<stats::Rec> &links() const { return m_links; }             // link samples, apart: there are many
    QStringList feedsSeen() const { return m_feedsSeen; }                  // feeds with an estimate in the last 24 h, in the order seen
    int firstObs(qint64 ts) const;                                         // the index of the first estimate at or after ts
    QList<stats::Session> sessions() const;                                // newest first
    const QHash<QString, stats::Obs> &latest() const { return m_latest; }  // by feed
    QString tier() const { return m_tier; }
    qint64 lastLinkMs() const { return m_lastLink; }
    QVariantMap lastLink() const { return m_linkNow; }
    bool loaded() const { return m_loaded; }
    qint64 revision() const { return m_rev; }                              // bumps with every change: the view rebuilds when it moves
    QString dir() const;

    // ---- export and clear
    // The CSV of [from, to] (session: only its records; "" for all). Built and written on the writer thread; exported() follows.
    void exportCsv(qint64 from, qint64 to, const QString &sid, const QString &path);
    void clearAll();

signals:
    void exported(const QString &path, bool ok, int rows);
    void changed();                                                        // something worth a view refresh (rate-limited by the view)
    void sessionChanged();

private slots:
    void onLoaded(const stats::Loaded &l);
    void onTimer();

private:
    void add(const stats::Rec &r);                                         // in time order; queued for the file
    void addRec(const QString &k, const QJsonObject &d, qint64 ts = 0);
    void enqueue(qint64 ts, const QByteArray &line);
    void detectChanges(const stats::Obs &o);
    void writeSession();
    void trim();
    QJsonObject snapshot() const;

    QThread *m_thread = nullptr;
    StatsStore *m_store = nullptr;
    QTimer *m_timer = nullptr;
    QMap<QString, QByteArray> m_pending;                                   // day -> lines, until the writer is handed them
    QList<stats::Obs> m_obs;
    QList<stats::Rec> m_recs, m_links;
    QStringList m_feedsSeen;
    QHash<QString, stats::Session> m_sessions;
    QHash<QString, stats::Obs> m_latest;
    struct FeedState { qint64 seq = -1, meas = 0, storedMono = 0; QString uid, key; };
    QHash<QString, FeedState> m_feeds;
    struct Base { QString value; qint64 ts = 0; };
    QHash<QString, Base> m_base;                                           // feed|epoch|island -> the last completed estimate
    QString m_lastObsFeed;
    QSet<QString> m_noteKeys, m_banners;
    QHash<int, QString> m_pendingCmd;                                      // command id -> "op summary" (for its reply)
    QHash<int, qint64> m_pendingCmdAt;
    QHash<int, QString> m_pendingCmdCat;
    stats::Session m_session, m_resumable;
    QString m_autoEndNote, m_tier = QStringLiteral("off"), m_host, m_server;
    QVariantMap m_linkNow;
    qint64 m_lastLink = 0, m_seenMs = 0, m_lastSessionWrite = 0, m_rev = 0, m_lastTrim = 0;
    bool m_loaded = false, m_stopped = false;
};
