#include "islandtotal.h"

#include <QRegularExpression>

namespace islands {

Total total(const disp::Display &d)
{
    static const QRegularExpression island(QStringLiteral("^t\\d+$")), whole(QStringLiteral("^\\d{1,9}$"));
    Total t;
    int islandRows = 0, counted = 0, unread = 0;
    qint64 sum = 0;
    bool allOk = true, anyUnknown = false;
    for (const auto &r : d.rows) {
        if (!island.match(r.id).hasMatch())
            continue;
        ++islandRows;
        if (r.state != QLatin1String("ok"))
            allOk = false;
        if (r.state == QLatin1String("unknown"))
            anyUnknown = true;
        if (whole.match(r.value).hasMatch()) {
            sum += r.value.toLongLong();
            ++counted;
        } else {
            ++unread;
            anyUnknown = true;
        }
    }
    if (!d.present || islandRows < 2)
        return t;
    t.present = true;
    t.value = counted == 0 ? QString(QChar(0x2013)) : unread ? QString(QChar(0x2265)) + QString::number(sum) : QString::number(sum);
    if (unread)
        t.note = QStringLiteral("%1 not read").arg(unread);
    t.state = allOk && !unread ? QStringLiteral("ok") : anyUnknown ? QStringLiteral("unknown") : QStringLiteral("check");
    return t;
}

} // namespace islands
