// The TOTAL line over TrayVision's island rows. The display layer (display.cpp) is model-agnostic by design, so the one
// model-specific rule lives here: island rows are the display rows whose id is t1, t2, ...
#pragma once

#include "display.h"

#include <QString>

namespace islands {

// `value` is the sum of the rows that have a number ("12"); "≥12" when some island has none, "–" when none has one. `note` is
// "N not read" then. `state` picks the tint: ok when every island is ok, else unknown when some island has no number or is
// unknown, else check. Present only with at least two island rows (with none or one, or for other models, it stays hidden).
struct Total {
    bool present = false;
    QString value, note, state;
};

Total total(const disp::Display &d);

} // namespace islands
