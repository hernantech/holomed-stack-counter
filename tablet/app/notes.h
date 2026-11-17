// Island notes, tablet side (docs/display.md (e)): the operator taps an island and types a number, usually their own count. The
// server owns the record; this holds the optional `notes` block of its state (old servers and every link but the H100's
// viewer link never send one), the list shown in the Count tab, and the shape of the `annotate` command's args.
#pragma once

#include <QJsonObject>
#include <QList>
#include <QString>
#include <QVariant>
#include <QVariantMap>

namespace notes {

constexpr int kMaxValue = 999;                  // a note is a whole number 0..999 (the server's own limit is state.notes.max)
constexpr int kMaxRecent = 10;                  // the server sends at most this many entries; so does the list

struct Entry {
    QString ts, island, title, by;              // ts: UTC ISO 8601 with milliseconds
    bool hasValue = false;                      // false: the note was cleared
    int value = 0;
    bool hasModel = false;                      // false: the model had no reading for that island at that moment
    int model = 0;
};

struct State {
    bool present = false;                       // the state carried a notes record
    bool on = false;                            // notes are available on this link
    int max = kMaxValue;
    QList<Entry> recent;                        // newest first
};

// state.notes, or an empty State (present = false) when the record is absent or malformed.
State parse(const QJsonObject &state);

// The clock time of an entry on this tablet ("21:04:12"), "" when the timestamp does not parse.
QString clockText(const QString &ts);

// The rows of the Count tab's list, newest first: time, title, value ("7", or "cleared"), cleared (bool), detail
// ("model 8 · Surgical Tab 3": the model's own value at that moment, and the device that entered it).
QList<QVariantMap> listRows(const State &s);

// The args of the `annotate` command. `value` is an int 0..999 or an invalid / null QVariant to clear; `seq` < 0 is left out.
QVariantMap annotateArgs(const QString &feed, const QString &island, const QVariant &value, qint64 seq);

// The wording of the pad's title: "<row title> · model <row value>" ("model –" for an unread island).
QString padTitle(const QString &rowTitle, const QString &rowValue);

} // namespace notes
