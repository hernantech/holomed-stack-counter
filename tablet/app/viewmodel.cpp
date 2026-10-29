#include "viewmodel.h"

#include <QJsonArray>
#include <algorithm>
#include <cmath>

namespace vm {

const char *const ACCENT = "#3fb6a8";
const char *const WARN = "#e0a84a";
const char *const BAD = "#e5736a";
const char *const MUTED = "#9a9da3";
const char *const FAINT = "#686b71";
const char *const TEXT = "#ecece9";
const char *const BAD_BG = "#3a2523";
const char *const QUIET_BG = "#26282b";

namespace {

const char *const MINP[] = {"0.05", "0.1", "0.2", "0.3", "0.5"};

QString f(const QJsonValue &v, int d = 0)
{
    return v.isDouble() ? QString::number(v.toDouble(), 'f', d) : QStringLiteral("–");
}

QVariantMap row(const QString &label, const QString &value, const char *tint = TEXT)
{
    return {{QStringLiteral("label"), label}, {QStringLiteral("value"), value}, {QStringLiteral("tint"), QString::fromLatin1(tint)}};
}

QJsonObject obj(const QJsonObject &o, const char *k)
{
    return o.value(QLatin1String(k)).toObject();
}

QJsonObject activeMaskOption(const QJsonObject &st)
{
    const QJsonObject mask = obj(obj(st, "models"), "mask");
    const QString id = mask.value(QStringLiteral("active")).toString(mask.value(QStringLiteral("selected")).toString());
    for (const auto &v : mask.value(QStringLiteral("options")).toArray())
        if (v.toObject().value(QStringLiteral("id")).toString() == id)
            return v.toObject();
    return {};
}

bool counterSupported(const QJsonObject &st)
{
    const QJsonObject models = obj(st, "models"), counter = obj(models, "counter");
    return obj(models, "mask").value(QStringLiteral("counter_supported")) != QJsonValue(false)
        && counter.value(QStringLiteral("supported")) != QJsonValue(false)
        && counter.value(QStringLiteral("enabled")) != QJsonValue(false)
        && activeMaskOption(st).value(QStringLiteral("counter_supported")) != QJsonValue(false);
}

QString counterUnavailableNote(const QJsonObject &st)
{
    const QJsonObject counter = obj(obj(st, "models"), "counter");
    const QString reason = counter.value(QStringLiteral("reason")).toString();
    return reason.isEmpty() ? QStringLiteral("Counting is unavailable for this model. Instance masks are shown without stack counts.")
                            : QStringLiteral("Counting unavailable: %1").arg(reason);
}


QString elapsed(double s)
{
    const int t = int(s);
    return t >= 3600 ? QStringLiteral("%1:%2:%3").arg(t / 3600).arg(t / 60 % 60, 2, 10, QLatin1Char('0')).arg(t % 60, 2, 10, QLatin1Char('0'))
                     : QStringLiteral("%1:%2").arg(t / 60).arg(t % 60, 2, 10, QLatin1Char('0'));
}

QString size(double b)
{
    if (b >= 1 << 30)
        return QStringLiteral("%1 GB").arg(b / double(1 << 30), 0, 'f', 2);
    if (b >= 1 << 20)
        return QStringLiteral("%1 MB").arg(b / double(1 << 20), 0, 'f', 0);
    return QStringLiteral("%1 KB").arg(b / 1024, 0, 'f', 0);
}

} // namespace

QList<QVariantMap> stackRows(const QJsonObject &st)
{
    QList<QVariantMap> out;
    if (!counterSupported(st))
        return out;
    const QJsonObject r = obj(st, "result");
    for (const auto &v : r.value(QStringLiteral("stacks")).toArray()) {
        const QJsonObject x = v.toObject();
        if (x.value(QStringLiteral("skipped")).toBool())
            continue;
        QString note;
        const char *tint = MUTED, *bg = QUIET_BG;
        const bool occ = x.value(QStringLiteral("occluded")).toBool();
        if (occ)
            note = QStringLiteral("Obstructed, holding the last count"), tint = BAD, bg = BAD_BG;
        else if (x.value(QStringLiteral("rebaseline")).toBool())
            note = QStringLiteral("Scene changed, counting afresh"), tint = WARN;
        else if (x.value(QStringLiteral("warmup")).toBool())
            note = QStringLiteral("First reading, still settling");
        const QJsonValue shown = x.value(QStringLiteral("shown")), rings = x.value(QStringLiteral("rings"));
        QString detail = QStringLiteral("Raw reading ") + f(x.value(QStringLiteral("pool")), 2);
        if (rings.isDouble())
            detail += QStringLiteral(", %1 rings found").arg(rings.toInt());
        out.append({{QStringLiteral("number"), shown.isDouble() ? QString::number(shown.toInt()) : QStringLiteral("–")},
                    {QStringLiteral("numberTint"), QString::fromLatin1(occ ? MUTED : TEXT)},
                    {QStringLiteral("title"), QStringLiteral("Stack %1").arg(x.value(QStringLiteral("track")).toInt())},
                    {QStringLiteral("detail"), detail},
                    {QStringLiteral("note"), note},
                    {QStringLiteral("noteTint"), QString::fromLatin1(tint)},
                    {QStringLiteral("noteBg"), QString::fromLatin1(bg)},
                    {QStringLiteral("noteVisible"), !note.isEmpty()}});
    }
    return out;
}

QString emptyNote(const QJsonObject &st)
{
    if (st.value(QStringLiteral("inference_enabled")) == QJsonValue(false))
        return QStringLiteral("Cloud inference is disabled for this feed. Choose inference feeds in Layers.");
    const QJsonObject tg = obj(st, "toggles"), r = obj(st, "result");
    const QString power = obj(st, "power").value(QStringLiteral("state")).toString(QStringLiteral("running"));
    if (tg.value(QStringLiteral("masks")) == QJsonValue(false))
        return QStringLiteral("Segmentation is off. Turn it on in Layers.");
    if (!counterSupported(st))
        return counterUnavailableNote(st);
    if (!tg.value(QStringLiteral("counter")).toBool())
        return QStringLiteral("The counter is off.");
    if (r.isEmpty()) {
        if (power == QLatin1String("paused"))
            return QStringLiteral("Paused. Press Run to count.");
        if (power == QLatin1String("off"))
            return QStringLiteral("The models are off. Press Run to load them.");
        return QStringLiteral("Waiting for the first count.");
    }
    for (const auto &v : r.value(QStringLiteral("stacks")).toArray())
        if (!v.toObject().value(QStringLiteral("skipped")).toBool())
            return {};
    return QStringLiteral("No stack in view.");
}

QVariantMap chrome(const QJsonObject &st)
{
    QVariantMap m;
    const QJsonObject src = obj(st, "source"), tg = obj(st, "toggles"), r = obj(st, "result"), P = obj(st, "power"), R = obj(st, "recording");
    const QString status = src.value(QStringLiteral("status")).toString(QStringLiteral("none"));
    const QString kind = src.value(QStringLiteral("kind")).toString();
    if (status == QLatin1String("live")) {
        m[QStringLiteral("statusText")] = QStringLiteral("Live, %1 frames a second").arg(std::lround(src.value(QStringLiteral("fps")).toDouble()));
        m[QStringLiteral("statusTint")] = ACCENT;
    } else if (status == QLatin1String("connecting") || status == QLatin1String("reconnecting") || status == QLatin1String("starting")
               || status == QLatin1String("tunnel down")) {
        m[QStringLiteral("statusText")] = status == QLatin1String("tunnel down") ? QStringLiteral("Reconnecting to the site network")
                                                                                : status.left(1).toUpper() + status.mid(1) + QStringLiteral("…");
        m[QStringLiteral("statusTint")] = WARN;
    } else if (status == QLatin1String("none")) {
        m[QStringLiteral("statusText")] = QStringLiteral("No source");
        m[QStringLiteral("statusTint")] = FAINT;
    } else {
        m[QStringLiteral("statusText")] = status.left(1).toUpper() + status.mid(1);
        m[QStringLiteral("statusTint")] = BAD;
    }
    if ((kind == QLatin1String("cam102") || kind == QLatin1String("ptz5x")))
        m[QStringLiteral("sourceName")] = QStringLiteral("Wide view"), m[QStringLiteral("sourceDetail")] = QStringLiteral("192.168.1.102");
    else if ((kind == QLatin1String("cam129") || kind == QLatin1String("ptz20x")))
        m[QStringLiteral("sourceName")] = QStringLiteral("Zoom"), m[QStringLiteral("sourceDetail")] = QStringLiteral("192.168.1.129");
    else
        m[QStringLiteral("sourceName")] = src.value(QStringLiteral("label")).toString(QStringLiteral("No source")).section(QLatin1Char(':'), -1),
        m[QStringLiteral("sourceDetail")] = QString();

    const QString power = P.value(QStringLiteral("state")).toString(QStringLiteral("running"));
    const bool canCount = counterSupported(st);
    QString ut;
    const char *utint = FAINT;
    if (!r.isEmpty()) {
        const double age = r.value(QStringLiteral("age_s")).toDouble();
        const double took = obj(r, "t_ms").value(QStringLiteral("total")).toDouble() / 1000.0;
        ut = QStringLiteral("%1 updated %2 s ago, %3 s per update")
                 .arg(canCount && r.value(QStringLiteral("counter")).toBool() ? QStringLiteral("Count") : QStringLiteral("Masks"))
                 .arg(std::lround(age)).arg(took, 0, 'f', 1);
        utint = age < 12 ? ACCENT : age < 30 ? WARN : BAD;
        if (power != QLatin1String("running"))
            ut = (canCount ? QStringLiteral("%1, last count %2 s ago") : QStringLiteral("%1, last update %2 s ago")).arg(power == QLatin1String("paused") ? QStringLiteral("Paused") : QStringLiteral("Off")).arg(std::lround(age)),
            utint = MUTED;
    } else {
        ut = !canCount ? QStringLiteral("Waiting for instance masks · counting unavailable")
                      : !tg.value(QStringLiteral("counter")).toBool() ? QStringLiteral("Counter off") : QStringLiteral("Waiting for the first count");
        if (power != QLatin1String("running"))
            ut = power == QLatin1String("paused") ? QStringLiteral("Paused") : QStringLiteral("Models off");
    }
    if (st.value(QStringLiteral("inference_enabled")) == QJsonValue(false)) {
        ut = QStringLiteral("Inference disabled for this feed");
        utint = MUTED;
    }
    m[QStringLiteral("updateText")] = ut;
    m[QStringLiteral("updateTint")] = utint;

    // power_chrome
    QString pt;
    const char *ptint = FAINT;
    const double since = P.value(QStringLiteral("since_s")).toDouble();
    if (power == QLatin1String("paused"))
        pt = canCount ? QStringLiteral("Paused: models in memory, no counting") : QStringLiteral("Paused: models in memory, no inference"), ptint = WARN;
    else if (power == QLatin1String("off")) {
        const double freed = P.value(QStringLiteral("rss_before_gb")).toDouble() - P.value(QStringLiteral("rss_after_gb")).toDouble();
        pt = QStringLiteral("Models off") + (P.value(QStringLiteral("rss_after_gb")).isDouble() && freed > 0.05
                                                 ? QStringLiteral(", %1 GB freed").arg(freed, 0, 'f', 1) : QString());
        ptint = MUTED;
    } else if (P.value(QStringLiteral("loading")).toBool())
        pt = QStringLiteral("Loading models… %1 s").arg(std::lround(since)), ptint = WARN;
    else if (P.value(QStringLiteral("pending")).toString() == QLatin1String("resume"))
        pt = QStringLiteral("Resuming…"), ptint = ACCENT;
    else if (P.value(QStringLiteral("first_update_s")).isDouble() && since < 20)
        pt = (canCount ? QStringLiteral("Counting again %1 s after %2") : QStringLiteral("Inference resumed %1 s after %2")).arg(P.value(QStringLiteral("first_update_s")).toDouble(), 0, 'f', 1)
                 .arg(P.value(QStringLiteral("load_s")).isDouble() ? QStringLiteral("reloaded") : QStringLiteral("resumed")),
        ptint = ACCENT;
    m[QStringLiteral("powerText")] = pt;
    m[QStringLiteral("powerTint")] = ptint;
    m[QStringLiteral("powerVisible")] = !pt.isEmpty();

    // rec_chrome
    const bool on = R.value(QStringLiteral("on")).toBool();
    QString rs;
    if (on) {
        QStringList bits;
        const QJsonObject sz = obj(R, "sizes");
        for (const char *k : {"raw", "video", "labels"})
            if (sz.contains(QLatin1String(k)))
                bits << QStringLiteral("%1 %2").arg(QLatin1String(k), size(sz.value(QLatin1String(k)).toDouble()));
        rs = elapsed(R.value(QStringLiteral("elapsed_s")).toDouble()) + (bits.isEmpty() ? QString() : QStringLiteral(" · ") + bits.join(QStringLiteral(" · ")));
    }
    m[QStringLiteral("recText")] = on ? QStringLiteral("Stop") : QStringLiteral("Record");
    m[QStringLiteral("recOn")] = on;
    m[QStringLiteral("recStatus")] = rs;
    m[QStringLiteral("recTint")] = on ? BAD : FAINT;
    return m;
}

QVariantMap widgetState(const QJsonObject &st)
{
    const QJsonObject tg = obj(st, "toggles"), src = obj(st, "source");
    const QString kind = src.value(QStringLiteral("kind")).toString();
    const QString power = obj(st, "power").value(QStringLiteral("state")).toString(QStringLiteral("running"));
    QVariantMap w{
        {QStringLiteral("tgCounter"), counterSupported(st) && tg.value(QStringLiteral("counter")).toBool()},
        {QStringLiteral("tgMasks"), tg.value(QStringLiteral("masks")).toBool()},
        {QStringLiteral("tgInstances"), tg.value(QStringLiteral("instances")).toBool()},
        {QStringLiteral("tgOverlay"), tg.value(QStringLiteral("overlay")).toBool()},
        {QStringLiteral("tgBoxes"), tg.value(QStringLiteral("boxes")).toBool()},
        {QStringLiteral("tgPoints"), tg.value(QStringLiteral("points")).toBool()},
        {QStringLiteral("tgHeat"), tg.value(QStringLiteral("heat")).toBool()},
        {QStringLiteral("segCam102"), (kind == QLatin1String("cam102") || kind == QLatin1String("ptz5x"))},
        {QStringLiteral("segCam129"), (kind == QLatin1String("cam129") || kind == QLatin1String("ptz20x"))},
        {QStringLiteral("pwRun"), power == QLatin1String("running")},
        {QStringLiteral("pwPause"), power == QLatin1String("paused")},
        {QStringLiteral("pwOff"), power == QLatin1String("off")},
    };
    const double minp = tg.value(QStringLiteral("minp")).toDouble(0.2);
    for (int i = 0; i < 5; ++i)
        w[QStringLiteral("pChip%1").arg(i)] = std::abs(QString::fromLatin1(MINP[i]).toDouble() - minp) < 1e-6;
    return w;
}

QList<QVariantMap> serverRows(const QJsonObject &st)
{
    QList<QVariantMap> out;
    const QJsonObject rt = obj(st, "runtime"), models = obj(st, "models"), r = obj(st, "result");
    const QJsonObject counter = obj(models, "counter");
    out << row(QStringLiteral("Counter"), counterSupported(st) ? counter.value(QStringLiteral("label")).toString(QStringLiteral("–"))
                                                             : counterUnavailableNote(st));
    out << row(QStringLiteral("Mask model"), r.value(QStringLiteral("mask_model")).toString(QStringLiteral("–")));
    out << row(QStringLiteral("Device"), rt.value(QStringLiteral("device")).toString(QStringLiteral("–")));
    out << row(QStringLiteral("Threads"), rt.value(QStringLiteral("threads")).toString(QStringLiteral("–")));
    out << row(QStringLiteral("Updates"), f(st.value(QStringLiteral("updates"))));
    if (!r.isEmpty())
        out << row(QStringLiteral("Last update took"), QStringLiteral("%1 s").arg(obj(r, "t_ms").value(QStringLiteral("total")).toDouble() / 1000.0, 0, 'f', 1));
    const QString err = rt.value(QStringLiteral("error")).toString();
    if (!err.isEmpty())
        out << row(QStringLiteral("Error"), err.left(160), BAD);
    return out;
}

namespace {

QJsonArray opts(const QJsonObject &st, const QString &kind)
{
    return st.value(QStringLiteral("models")).toObject().value(kind).toObject().value(QStringLiteral("options")).toArray();
}

QString cap(QString s)
{
    if (!s.isEmpty())
        s[0] = s[0].toUpper();
    return s;
}

QString campaignOptionNote(const QJsonObject &o)
{
    const QJsonObject input = obj(o, "input"), output = obj(o, "output");
    const int iw = input.value(QStringLiteral("width")).toInt(o.value(QStringLiteral("input_width")).toInt());
    const int ih = input.value(QStringLiteral("height")).toInt(o.value(QStringLiteral("input_height")).toInt());
    const int ow = output.value(QStringLiteral("width")).toInt(o.value(QStringLiteral("output_width")).toInt());
    const int oh = output.value(QStringLiteral("height")).toInt(o.value(QStringLiteral("output_height")).toInt());
    QStringList bits;
    if (iw > 0 && ih > 0)
        bits << (iw == 3840 && ih == 2160 ? QStringLiteral("Native 4K input (%1×%2)") : QStringLiteral("Native input %1×%2")).arg(iw).arg(ih);
    if (ow > 0 && oh > 0)
        bits << QStringLiteral("%1×%2 output").arg(ow).arg(oh);
    const QJsonValue qualification = o.value(QStringLiteral("qualification"));
    const QJsonObject q = qualification.toObject();
    const QString status = qualification.isString() ? qualification.toString()
        : q.value(QStringLiteral("status")).toString(q.value(QStringLiteral("state")).toString(q.value(QStringLiteral("label")).toString(QStringLiteral("pending"))));
    bits << QStringLiteral("Qualification: %1").arg(status.isEmpty() ? QStringLiteral("pending") : status);
    const QString task = o.value(QStringLiteral("task")).toString();
    if (!task.isEmpty())
        bits << task;
    const int nc = o.value(QStringLiteral("classes")).toArray().size();
    if (nc > 0)
        bits << (nc == 1 ? QStringLiteral("one class") : QStringLiteral("%1 classes").arg(nc));
    if (o.value(QStringLiteral("counter_supported")) == QJsonValue(false))
        bits << QStringLiteral("counting unavailable");
    const QString reason = o.value(QStringLiteral("reason")).toString(q.value(QStringLiteral("reason")).toString());
    if (!reason.isEmpty())
        bits << cap(reason);
    const QString state = o.value(QStringLiteral("state")).toString();
    if (state == QLatin1String("loading"))
        bits << QStringLiteral("loading…");
    else if (state == QLatin1String("failed"))
        bits << QStringLiteral("last load failed");
    return bits.join(QStringLiteral(" · "));
}


QString maskOptionNote(const QJsonObject &o, bool active)
{
    if (o.value(QStringLiteral("kind")).toString() == QLatin1String("campaign"))
        return campaignOptionNote(o);
    if (!o.value(QStringLiteral("enabled")).toBool()) {
        QString r = o.value(QStringLiteral("reason")).toString();
        if (r.startsWith(QStringLiteral("file missing: "))) {
            const QStringList parts = r.mid(14).split(QLatin1Char('/'));
            r = QStringLiteral("Not exported yet: …/") + parts.mid(std::max(0, int(parts.size()) - 2)).join(QLatin1Char('/'));
        }
        return cap(r);
    }
    const int nc = int(o.value(QStringLiteral("classes")).toArray().size());
    QStringList bits{QStringLiteral("%1 px").arg(o.value(QStringLiteral("res")).toInt()),
                     nc == 1 ? QStringLiteral("one class") : QStringLiteral("%1 classes").arg(nc),
                     QStringLiteral("threshold %1").arg(o.value(QStringLiteral("tau")).toDouble())};
    if (o.value(QStringLiteral("deployable")).isBool() && !o.value(QStringLiteral("deployable")).toBool())
        bits << QStringLiteral("research checkpoint");
    const QString state = o.value(QStringLiteral("state")).toString();
    if (state == QLatin1String("loading"))
        bits << QStringLiteral("loading…");
    else if (state == QLatin1String("failed"))
        bits << QStringLiteral("last load failed");
    else if (o.value(QStringLiteral("cached")).toBool() && !active)
        bits << QStringLiteral("loaded, switches at once");
    QString out = bits.mid(0, 3).join(QStringLiteral(", "));
    for (const QString &b : bits.mid(3))
        out += QStringLiteral(" · ") + b;
    return out;
}

QVariantMap opt(const QString &label, bool ok, const QString &note, bool active)
{
    return {{QStringLiteral("optLabel"), label}, {QStringLiteral("optOk"), ok},
            {QStringLiteral("optTint"), QString::fromLatin1(ok ? TEXT : FAINT)}, {QStringLiteral("optNote"), note},
            {QStringLiteral("optNoteVisible"), !note.isEmpty()}, {QStringLiteral("optActive"), active}};
}

} // namespace

QList<QVariantMap> modelOptions(const QJsonObject &st, const QString &kind)
{
    const QJsonObject m = st.value(QStringLiteral("models")).toObject().value(kind).toObject();
    QList<QVariantMap> out;
    for (const auto &v : opts(st, kind)) {
        const QJsonObject o = v.toObject();
        const QString id = o.value(QStringLiteral("id")).toString(), label = o.value(QStringLiteral("label")).toString(id);
        if (kind == QLatin1String("mask")) {
            const bool act = id == m.value(QStringLiteral("active")).toString();
            out << opt(label, o.value(QStringLiteral("enabled")).toBool(), maskOptionNote(o, act), act);
        } else if (kind == QLatin1String("counter")) {
            const QJsonArray h = o.value(QStringLiteral("heads")).toArray();
            QStringList hs;
            for (const auto &x : h)
                hs << x.toString();
            const bool ok = counterSupported(st) && o.value(QStringLiteral("enabled")) != QJsonValue(false);
            const QString note = !ok ? o.value(QStringLiteral("reason")).toString(counterUnavailableNote(st))
                                     : h.size() < 6 ? hs.join(QStringLiteral(", ")) : QStringLiteral("all six heads");
            out << opt(label, ok, note, ok && id == m.value(QStringLiteral("selected")).toString());
        } else {
            const bool ok = !(o.value(QStringLiteral("available")).isBool() && !o.value(QStringLiteral("available")).toBool());
            const QString note = ok ? o.value(QStringLiteral("note")).toString()
                                    : QStringLiteral("Not available here: %1").arg(o.value(QStringLiteral("reason")).toString(QStringLiteral("no GPU")));
            out << opt(label, ok, note, id == m.value(QStringLiteral("running")).toString());
        }
    }
    return out;
}

QStringList modelIds(const QJsonObject &st, const QString &kind)
{
    QStringList ids;
    for (const auto &v : opts(st, kind))
        ids << v.toObject().value(QStringLiteral("id")).toString();
    return ids;
}

int modelSelected(const QJsonObject &st, const QString &kind)
{
    return int(modelIds(st, kind).indexOf(st.value(QStringLiteral("models")).toObject().value(kind).toObject().value(QStringLiteral("selected")).toString()));
}

QVariantMap modelNotes(const QJsonObject &st)
{
    const QJsonObject M = obj(st, "models"), mk = obj(M, "mask"), ct = obj(M, "counter"), dv = obj(M, "device");
    QHash<QString, QJsonObject> mo;
    for (const auto &v : mk.value(QStringLiteral("options")).toArray())
        mo.insert(v.toObject().value(QStringLiteral("id")).toString(), v.toObject());
    const QJsonObject act = mo.value(mk.value(QStringLiteral("active")).toString());
    QJsonObject ld;
    for (const auto &o : std::as_const(mo))
        if (o.value(QStringLiteral("state")).toString() == QLatin1String("loading"))
            ld = o;
    QString note;
    const char *tint = FAINT;
    if (!mk.value(QStringLiteral("error")).toString().isEmpty())
        note = QStringLiteral("Could not load: %1").arg(mk.value(QStringLiteral("error")).toString().left(160)), tint = BAD;
    else if (!ld.isEmpty())
        note = QStringLiteral("Loading %1… %2 s.%3").arg(ld.value(QStringLiteral("id")).toString(), f(ld.value(QStringLiteral("loading_s"))),
                                                       act.isEmpty() ? QString() : QStringLiteral(" %1 keeps running.").arg(act.value(QStringLiteral("id")).toString())),
        tint = WARN;
    else if (!act.isEmpty())
        note = QStringLiteral("Running %1: %2. Loaded in %3 s.").arg(act.value(QStringLiteral("id")).toString(), maskOptionNote(act, true),
                                                                   f(act.value(QStringLiteral("load_s")), 1));
    else
        note = QStringLiteral("Loading the first mask model…"), tint = WARN;
    QStringList heads;
    for (const auto &x : ct.value(QStringLiteral("heads")).toArray())
        heads << x.toString();
    // the device line (qt_view.device_note)
    QHash<QString, QString> dl;
    for (const auto &v : dv.value(QStringLiteral("options")).toArray())
        dl.insert(v.toObject().value(QStringLiteral("id")).toString(), v.toObject().value(QStringLiteral("label")).toString());
    const QString sel = dv.value(QStringLiteral("selected")).toString(), run = dv.value(QStringLiteral("running")).toString();
    QString dnote;
    const char *dtint = FAINT;
    if (!dv.value(QStringLiteral("note")).toString().isEmpty())
        dnote = cap(dv.value(QStringLiteral("note")).toString()), dtint = WARN;
    else if (run.isEmpty())
        dnote = QStringLiteral("The counter loads on the %1 with the first count.").arg(dl.value(sel, sel));
    else if (run != sel)
        dnote = QStringLiteral("Moving the counter to the %1… the video keeps playing.").arg(dl.value(sel, sel)), dtint = WARN;
    else
        dnote = QStringLiteral("Running on the %1%2.").arg(dl.value(run, run), dv.value(QStringLiteral("warm_up_s")).isDouble()
                                                                                     ? QStringLiteral(", GPU warm-up %1 s").arg(f(dv.value(QStringLiteral("warm_up_s")), 1))
                                                                                     : QString());
    const bool canCount = counterSupported(st);
    if (!canCount)
        dnote = counterUnavailableNote(st), dtint = MUTED;
    return {{QStringLiteral("counterSupported"), canCount}, {QStringLiteral("maskNote"), note}, {QStringLiteral("maskNoteTint"), QString::fromLatin1(tint)},
            {QStringLiteral("counterNote"), !canCount ? counterUnavailableNote(st) : heads.isEmpty() ? QString() : QStringLiteral("Averaging ") + heads.join(QStringLiteral(", "))},
            {QStringLiteral("deviceNote"), dnote}, {QStringLiteral("deviceNoteTint"), QString::fromLatin1(dtint)}};
}

} // namespace vm
