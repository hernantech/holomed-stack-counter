// "Circle mode" for the 20x PTZ camera, tablet side. The server owns the camera; the tablet sends the region and shows the
// state. This holds the optional `ptz` record of the server's state (old servers never send one), the wording of its state,
// and the zoom-time choices. The commands (Backend::sendPtz): cmd op "ptz", args {feed, do: circle | back | stop, ...}.
#pragma once

#include <QJsonObject>
#include <QList>
#include <QPolygonF>
#include <QRectF>
#include <QString>

namespace ptz {

// The only feed with the circle control (the 5x feed never shows it).
inline QString feedId() { return QStringLiteral("ptz20x"); }

struct Camera {
    bool present = false;          // the state carried a ptz record for the feed
    bool enabled = false;
    QString state;                 // idle | moving | settling | zoomed | returning | error
    bool backSaved = false;        // the server holds the pre-zoom pose: Back works
    QList<int> durations;          // the zoom times (s) the server takes; empty: it states no limit
    QString msg;                   // a short sentence from the server, e.g. why it stopped
    int returnInS = -1;            // while zoomed: seconds until the camera goes back to the full tray by itself; -1: not stated
    int homePreset = -1;           // the camera preset Back returns to (1: the full-tray view); -1: not stated
};

// state.ptz[feed], or an empty Camera (present = false) when the record is absent or malformed.
Camera parse(const QJsonObject &state, const QString &feed);

bool canBack(const Camera &c);     // Back chip: back_saved, or zoomed
bool canStop(const Camera &c);     // Stop chip: moving or returning
bool isError(const Camera &c);

// A plain word or two for the state ("Zooming…", "Returning…"), from the state and the server's msg; empty for a quiet idle.
// While zoomed: the server's msg, else "Back to full tray in N s" when it states return_in_s, else "Zoomed in".
QString statusWord(const Camera &c);

// The zoom times the tablet offers: 4, 8 and 15 s, limited to the server's list when it states one (the server's own list
// when none of the three is in it). At most three.
QList<int> durationChoices(const Camera &c);
// The choice to use for a wanted time: itself if offered, else the nearest one (the shorter on a tie).
int pickDuration(int wanted, const QList<int> &choices);
constexpr int kDefaultDuration = 8;

// The stroke's bounding box (empty for no points).
QRectF bounds(const QPolygonF &stroke);
// The region to send. `r` is a box in the source frame, 0..1 on both axes (the stroke's bounding box). The result is the box
// grown about its centre to the frame's own aspect, then kept inside the frame (shrunk if need be). A box has the frame's
// aspect when its width in pixels over its height equals W/H; in 0..1 units that is width == height whatever the frame, so
// on the 16:9 frame this is the 16:9 box the server wants, and the result is a square in 0..1 units.
QRectF fitToFrame(const QRectF &r);

} // namespace ptz
