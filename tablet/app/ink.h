// Freehand ink, tablet side (docs/display.md (f)): strokes drawn over the video, shared by every viewer of the feed. The server
// owns the ink; this holds the optional `ink` block of its state (old servers and every link but the H100's viewer link never
// send one), the hint shown while drawing, and the shape of the `ink` command's args. Points are fractions of the SOURCE frame.
#pragma once

#include <QColor>
#include <QJsonObject>
#include <QList>
#include <QPointF>
#include <QPolygonF>
#include <QString>
#include <QVariantMap>

namespace ink {

constexpr int kMaxLive = 64;                    // strokes a feed holds (state.ink.max)
constexpr int kCmdStrokes = 8;                  // strokes in one `add`
constexpr int kStrokePoints = 512;              // points in one stroke (the server accepts 1024 and simplifies)
constexpr int kMaxPointsAll = 8192;             // points in a feed

struct Stroke {
    QString id, by, ts, color;                  // color: accent, a state name, c0..c7 or #rrggbb
    QList<QPointF> pts;                         // 0..1 of the source frame
};

struct State {
    bool present = false;                       // the state carried an ink record
    bool on = false;                            // ink is available on this link
    QString feed;                               // the feed the strokes belong to
    qint64 rev = 0;
    int max = kMaxLive;
    QList<Stroke> strokes;                      // the whole live ink of the feed, oldest first
};

// state.ink, or an empty State (present = false) when the record is absent or malformed. A stroke that does not fit the
// contract (fewer than 2 points, a point outside 0..1) is left out; the rest are kept.
State parse(const QJsonObject &state);

// "3 marks · by Surgical Tab 3": how many strokes and who drew them ("by 3 tablets" when more than one name). Empty for no strokes.
QString hint(const State &s);

// The colour a stroke is drawn in: accent (the default), a state name, c0..c7 or #rrggbb; anything else is the accent.
QColor color(const QString &name);

// The points of a captured stroke (any number, in 0..1 of the source frame) thinned to at most kStrokePoints and rounded to
// 4 decimals, as the command takes them; a stroke of fewer than 2 distinct points gives an empty list.
QList<QPointF> prepare(const QPolygonF &stroke);

// The args of the `ink` command. add: `strokes` (each as prepare() returns it, 1..kCmdStrokes); undo and clear: none.
// `seq` < 0 is left out.
QVariantMap addArgs(const QString &feed, const QList<QList<QPointF>> &strokes, qint64 seq);
QVariantMap doArgs(const QString &feed, const QString &what);

} // namespace ink
