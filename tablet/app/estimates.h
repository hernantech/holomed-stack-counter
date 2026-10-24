// One estimate per counted stack, shared by the Count panel, the overlay tags, Glance mode and the change pulse, so they
// can never disagree (tablet/UX.md items 1-5). Built from the latest labels record, the stacks' speakable names and the
// freshness tier.
//
// Freshness tiers (missed updates, not seconds, and always with a clock time):
//   fresh    a count came within 2 expected update intervals
//   stale    no new count for longer: grey, struck-through digits, "as of hh:mm:ss"
//   paused   the server is paused / off: grey digits, "Paused, as of ..."
//   lost     the link is down: grey digits, dashed outlines, a banner over the video
// Per stack: settled (teal, solid) / settling (amber) / held = obstructed (coral, dashed outline, "holding 8"); a reading
// within 0.15 of a .5 between two counts shows "7-8" in amber; a count outside the validated 5..13 gets its own flag.
#pragma once

#include <QColor>
#include <QHash>
#include <QJsonArray>
#include <QJsonObject>
#include <QList>
#include <QRectF>
#include <QString>

struct StackEst {
    int track = 0;
    QString name;          // Left / Middle / Right, or A / B / C
    QString digits;        // "8", "7–8", "–"
    QString word;          // one state word: Settled, Settling, Obstructed, Stale, Paused, Connection lost, 7 or 8, ...
    QString note;          // the panel's sentence: "Obstructed, holding 8", "Between 7 and 8: ...", "As of 10:41:52"
    QString rangeNote;     // "Outside the validated range (5–13)" or empty
    QColor color;          // the state colour (outline, pill border, digits)
    bool struck = false;   // stale / paused / lost: a bar through the digits
    bool held = false;     // obstructed: dashed outline
    bool changed = false;  // shown changed while unoccluded (the pulse)
    double pool = 0;       // the raw reading (Details)
    int rings = -1;
    QRectF bbox;           // in frame coordinates
};

namespace est {

// The stacks' speakable names: by thirds of the frame (Left / Middle / Right), letters A, B, C... by x when two share a
// third. Kept until the set of tracks changes, so a name never moves to another stack mid-count.
QHash<int, QString> assignNames(const QJsonArray &stacks, const QHash<int, QString> &previous, double frameWidth);

// tier: fresh | stale | paused | lost; asOf: "10:41:52" (when the count arrived); prevShown: track -> last shown count
QList<StackEst> build(const QJsonObject &labels, const QHash<int, QString> &names, const QString &tier, const QString &asOf,
                      QHash<int, int> *prevShown);

QRectF bboxOf(const QJsonArray &polys);

} // namespace est
