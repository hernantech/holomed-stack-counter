// The model-aware part of the Stats collector: a labels record, as the display layer parsed it, becomes an Obs (analytics.h):
// the headline, the TOTAL, every island row with its state and the island-id epoch, the series it belongs to and what the
// record itself says about being a repeat. analytics.* and the views know no model names; this file and islandtotal.* do.
#pragma once

#include "analytics.h"
#include "display.h"

#include <QJsonObject>

namespace stats {

// series: "tray" (island rows, or the older stack estimates), "needle" or "other"; empty when the record has nothing to observe.
Obs observe(const QJsonObject &labels, const disp::Display &d, qint64 wallMs, qint64 monoMs);

} // namespace stats
