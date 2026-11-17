// The Stats tab's view model: turns what the Analytics collector holds into the lists, the two timelines and the texts the QML page
// binds to (backend.stats.*), and connects the page's controls by objectName like the rest of the app. All geometry of the charts
// is computed here (as Overlay does for the video): the QML draws Rectangles, Text and one Shape path from these models.
//
// What the page shows, in this order (the clinical-metrics review): the latest per-island estimates with the measurement age,
// the estimate history as a discrete timeline (separate tray and needle series, no interpolation, gaps left open), observed
// estimate changes, the check / unread burden, count points of the session, operator notes against the model, this tablet's
// observation availability, needle observations by version, the event list, link diagnostics. Never an accuracy percentage.
#pragma once

#include "analytics.h"
#include "rowsmodel.h"

#include <QHash>
#include <QObject>
#include <QPointer>
#include <QSizeF>
#include <QVariant>

class QQmlPropertyMap;
class QQuickItem;

class StatsChart : public QObject {
    Q_OBJECT
    Q_PROPERTY(QObject *back READ back CONSTANT)           // rectangles under the line: plot, grid, the shaded gaps
    Q_PROPERTY(QObject *front READ front CONSTANT)         // rectangles over it: the dots, the burden bar, the markers
    Q_PROPERTY(QObject *labels READ labels CONSTANT)       // text: axis, gap words, count point names
    Q_PROPERTY(QVariant paths READ paths NOTIFY changed)   // the estimate line: polylines (a gap ends one)
public:
    explicit StatsChart(QObject *parent = nullptr);
    QObject *back() const { return m_back; }
    QObject *front() const { return m_front; }
    QObject *labels() const { return m_labels; }
    QVariant paths() const { return m_paths; }
    void set(const QList<QVariantMap> &back, const QList<QVariantMap> &front, const QList<QVariantMap> &labels, const QVariant &paths);
signals:
    void changed();
private:
    RowsModel *m_back, *m_front, *m_labels;
    QVariant m_paths;
};

class StatsView : public QObject {
    Q_OBJECT
    Q_PROPERTY(QObject *ui READ ui CONSTANT)
    Q_PROPERTY(QObject *estimates READ estimates CONSTANT)
    Q_PROPERTY(QObject *changes READ changes CONSTANT)
    Q_PROPERTY(QObject *notes READ notes CONSTANT)
    Q_PROPERTY(QObject *points READ points CONSTANT)
    Q_PROPERTY(QObject *needles READ needles CONSTANT)
    Q_PROPERTY(QObject *events READ events CONSTANT)
    Q_PROPERTY(QObject *feeds READ feeds CONSTANT)
    Q_PROPERTY(QObject *views READ views CONSTANT)
    Q_PROPERTY(QObject *trayChart READ trayChart CONSTANT)
    Q_PROPERTY(QObject *needleChart READ needleChart CONSTANT)

public:
    StatsView(Analytics *a, QObject *parent = nullptr);

    QObject *ui() const;
    QObject *estimates() const { return m_estimates; }
    QObject *changes() const { return m_changes; }
    QObject *notes() const { return m_notes; }
    QObject *points() const { return m_points; }
    QObject *needles() const { return m_needles; }
    QObject *events() const { return m_events; }
    QObject *feeds() const { return m_feeds; }
    QObject *views() const { return m_views; }
    QObject *trayChart() const { return m_tray; }
    QObject *needleChart() const { return m_needle; }

    void bind(QObject *root);                              // find the page's controls (objectName st*) and connect them
    void setOpen(bool open);                               // the Stats tab is the one shown: rebuild now and every second
    void refresh();                                        // rebuild (Backend::onStats calls it every second while the tab is open)
    void setShownFeed(const QString &feed) { m_shownFeed = feed; }
    bool isOpen() const { return m_open; }

signals:
    void toast(const QString &text, bool bad);

private slots:
    void onExported(const QString &path, bool ok, int rows);

private:
    struct Win;
    struct Seg;
    void on(const char *name, const char *signal, std::function<void()> fn);
    void setUi(const QString &k, const QVariant &v);
    void setActive(const char *name, bool on);
    QString text(const char *name) const;
    void clearField(const char *name);
    Win window() const;
    QList<Seg> tierSegs(qint64 from, qint64 to) const;
    void rebuildSelectors();
    void buildSession();
    void buildEstimates();
    void buildCharts(const Win &w, const QList<Seg> &tiers);
    void buildChanges(const Win &w);
    void buildBurden();
    void buildNotes(const Win &w);
    void buildPoints(const Win &w);
    void buildAvailability(const Win &w);
    void buildNeedles(const Win &w);
    void buildEvents(const Win &w);
    void buildDiagnostics();
    void startSession();
    void doExport();
    void addPoint(const char *kind);
    void confirmPoint();
    QString currentFeed() const;
    QSizeF areaSize(const QPointer<QQuickItem> &item) const;

    Analytics *m_a;
    QQmlPropertyMap *m_ui;
    RowsModel *m_estimates, *m_changes, *m_notes, *m_points, *m_needles, *m_events, *m_feeds, *m_views;
    StatsChart *m_tray, *m_needle;
    QHash<QString, QPointer<QObject>> m_controls;
    QPointer<QQuickItem> m_trayArea, m_needleArea;
    bool m_open = false;
    int m_range = 1;                                       // 0: 15 min, 1: 1 h, 2: 24 h
    int m_filter = 0;                                      // 0: All, 1: Counts, 2: Camera, 3: Notes, 4: Link
    QString m_view;                                        // "" the last 24 h, else a session id
    bool m_viewTouched = false;                            // the operator picked a view: a new session does not take it over
    QString m_feed;                                        // "" the feed shown on the tablet, else the one picked
    QString m_shownFeed;
    QStringList m_viewIds, m_feedIds;
    QString m_confirmPid;
    bool m_clearAsk = false;
    int m_eventLimit = 30;                                 // event rows shown: 30, then 30 more each time, at most 500
    bool m_chartDirty = true;                              // rebuild the timelines now (they otherwise follow the range: 1 s, 3 s, 10 s)
    qint64 m_chartAt = 0;
    qint64 m_dirSizeAt = 0;
    qint64 m_dirBytes = 0;
};
