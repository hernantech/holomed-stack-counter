#include "statsstore.h"

#include <QDate>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSaveFile>

#include <algorithm>

namespace {

constexpr int kDayLen = 10;                                   // "2026-11-17"

QStringList dayFiles(const QString &dir)                      // oldest first
{
    QStringList names = QDir(dir).entryList({QStringLiteral("????-??-??.jsonl")}, QDir::Files, QDir::Name);
    return names;
}

} // namespace

StatsStore::StatsStore(const QString &dir, QObject *parent) : QObject(parent), m_dir(dir)
{
    QDir().mkpath(m_dir);
}

void StatsStore::start(qint64 sinceMs)
{
    prune();
    stats::Loaded out;
    const QDate first = QDateTime::fromMSecsSinceEpoch(sinceMs).date();
    QHash<QString, QString> titles;                           // feed|island -> its title: the files keep it once per run
    for (const QString &name : dayFiles(m_dir)) {
        const QDate day = QDate::fromString(name.left(kDayLen), Qt::ISODate);
        if (!day.isValid() || day < first)
            continue;
        QFile f(m_dir + QLatin1Char('/') + name);
        if (!f.open(QIODevice::ReadOnly))
            continue;
        while (!f.atEnd()) {
            const QByteArray line = f.readLine();
            stats::Obs o;
            stats::Rec r;
            stats::Session s;
            const char kind = stats::parseLine(line, &o, &r, &s);
            if (!kind)
                continue;
            if (kind == 'o') {
                if (o.ts < sinceMs)
                    continue;
                for (stats::Island &i : o.islands) {
                    const QString key = o.feed + QLatin1Char('|') + i.id;
                    if (i.title.isEmpty())
                        i.title = titles.value(key);
                    else
                        titles.insert(key, i.title);
                }
                out.latest = std::max(out.latest, o.ts);
                out.obs.append(o);
            } else if (kind == 's') {
                if (s.seen < sinceMs && !s.open())
                    continue;
                out.sessions.append(s);                       // later lines of a session replace earlier ones (Analytics::onLoaded)
            } else {
                if (r.ts < sinceMs)
                    continue;
                out.latest = std::max(out.latest, r.ts);
                out.recs.append(r);                           // a count point's confirmation follows it: same pid, the later wins
            }
        }
    }
    std::stable_sort(out.obs.begin(), out.obs.end(), [](const stats::Obs &a, const stats::Obs &b) { return a.ts < b.ts; });
    std::stable_sort(out.recs.begin(), out.recs.end(), [](const stats::Rec &a, const stats::Rec &b) { return a.ts < b.ts; });
    emit loaded(out);
}

void StatsStore::append(const QVariantMap &days)
{
    for (auto it = days.cbegin(); it != days.cend(); ++it) {
        QFile f(m_dir + QLatin1Char('/') + it.key() + QStringLiteral(".jsonl"));
        if (f.open(QIODevice::Append))                        // a full disk or a vanished folder loses the batch, never the app
            f.write(it.value().toByteArray());
    }
}

void StatsStore::prune()
{
    const QDate oldest = QDate::currentDate().addDays(-kKeepDays);
    QStringList names = dayFiles(m_dir);
    for (const QString &name : std::as_const(names)) {
        const QDate day = QDate::fromString(name.left(kDayLen), Qt::ISODate);
        if (day.isValid() && day < oldest)
            QFile::remove(m_dir + QLatin1Char('/') + name);
    }
    names = dayFiles(m_dir);
    qint64 total = 0;
    for (const QString &name : std::as_const(names))
        total += QFileInfo(m_dir + QLatin1Char('/') + name).size();
    const QString today = QDate::currentDate().toString(Qt::ISODate) + QStringLiteral(".jsonl");
    for (const QString &name : std::as_const(names)) {          // the oldest first, never today's
        if (total <= kKeepBytes || name == today)
            break;
        const QString path = m_dir + QLatin1Char('/') + name;
        total -= QFileInfo(path).size();
        QFile::remove(path);
    }
}

void StatsStore::clear()
{
    for (const QString &name : dayFiles(m_dir))
        QFile::remove(m_dir + QLatin1Char('/') + name);
}

void StatsStore::exportCsv(const stats::Loaded &snapshot, const QString &path)
{
    int rows = 0;
    const QByteArray csv = stats::buildCsv(snapshot, &rows);
    QDir().mkpath(QFileInfo(path).absolutePath());
    QSaveFile f(path);
    const bool ok = f.open(QIODevice::WriteOnly) && f.write(csv) == csv.size() && f.commit();
    emit exported(path, ok, rows);
}
