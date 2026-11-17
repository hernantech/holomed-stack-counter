// The Stats collector's files: JSON Lines, one file per local day (stats/YYYY-MM-DD.jsonl) in the app's data folder, written
// in batches from a thread of its own so that nothing here can stall the picture. Capped at 30 days or 50 MB in all: the
// oldest day goes first, never today's. The last 24 h are read back when the app starts. Lives on the writer thread.
#pragma once

#include "analytics.h"

#include <QObject>
#include <QVariantMap>

class StatsStore : public QObject {
    Q_OBJECT
public:
    static constexpr int kKeepDays = 30;
    static constexpr qint64 kKeepBytes = 50LL * 1024 * 1024;

    explicit StatsStore(const QString &dir, QObject *parent = nullptr);
    QString dir() const { return m_dir; }

public slots:
    void start(qint64 sinceMs);                                  // rotate, then read back the records newer than sinceMs
    void append(const QVariantMap &days);                        // day ("2026-11-17") -> the lines to add (QByteArray)
    void prune();                                                // the 30-day and 50 MB caps
    void clear();                                                // delete every file
    void exportCsv(const stats::Loaded &snapshot, const QString &path);

signals:
    void loaded(const stats::Loaded &data);
    void exported(const QString &path, bool ok, int rows);

private:
    QString m_dir;
};
