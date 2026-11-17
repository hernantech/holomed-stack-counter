#include "overlay.h"

#include "inferno.h"

#include <QColor>
#include <QFont>
#include <QFontMetricsF>
#include <QGuiApplication>
#include <QJsonArray>
#include <QPolygonF>
#include <QTimer>
#include <algorithm>
#include <cmath>

namespace {

// mac/gui/overlay_draw.py constants, BGR there, RGB here
const QColor kPalette[8] = {QColor(0x28, 0x96, 0xFF), QColor(0x6E, 0xD2, 0xC8), QColor(0xAA, 0x6E, 0xE6), QColor(0x96, 0xDC, 0x96),
                            QColor(0x96, 0xC8, 0xFF), QColor(0xAA, 0xAA, 0xAA), QColor(0x50, 0x78, 0xC8), QColor(0xC8, 0xE6, 0xB4)};
// Campaign sentinels are presentation-only IDs, not legacy classes7/0.
const QColor kCampaignGeneric(0xDC, 0xDC, 0xDC), kCampaignUnknown(0x78, 0x78, 0x78);

QColor instanceColor(const QJsonObject &instance, bool campaign)
{
    const int cid = instance.value(QStringLiteral("class_id")).toInt();
    if (campaign && cid == 7)
        return kCampaignGeneric;
    if (campaign && cid == 8)
        return kCampaignUnknown;
    return kPalette[((cid % 8) + 8) % 8];
}

const QColor kQuinn(0xFF, 0x8C, 0x00), kQuentin(0xFF, 0x00, 0xFF);
const QColor kBoxHi(0x00, 0xFF, 0xFF), kBoxLo(0x6E, 0x6E, 0x6E);
const QColor kStackOk(0x3F, 0xB6, 0xA8), kStackOcc(0xE5, 0x73, 0x6A), kStackSkip(0x6A, 0x70, 0x76);
const QColor kTagOk(0x3F, 0xB6, 0xA8), kTagOcc(0xE5, 0x73, 0x6A), kTagInst(0xCF, 0xD2, 0xD6);
const QColor kTagBg(0x18, 0x19, 0x1B), kTagText(0xEC, 0xEC, 0xE9);
constexpr double kRingT = 0.40;            // a CoLSR box above this is a ring (cyan)
constexpr double kHeatAlpha = 0.45, kHeatLo = 0.06;
constexpr int kHeatUp = 4;                 // density grid upsampling before the colour map (the GPU scales the rest)

struct Group {
    QColor color;
    double width;
    int style;                                           // Qt::PenStyle: 1 solid, 2 dashed (obstructed / link lost)
    QList<QPolygonF> polys;
};

class Groups {
public:
    QList<QPolygonF> &at(const QColor &c, double w, int style = 1)
    {
        for (Group &g : m_g)
            if (g.color == c && g.width == w && g.style == style)
                return g.polys;
        m_g.append(Group{c, w, style, {}});
        return m_g.last().polys;
    }
    QList<QVariantMap> rows() const
    {
        QList<QVariantMap> out;
        for (const Group &g : m_g)
            if (!g.polys.isEmpty())
                out.append({{QStringLiteral("paths"), QVariant::fromValue(g.polys)}, {QStringLiteral("color"), g.color},
                            {QStringLiteral("width"), g.width}, {QStringLiteral("style"), g.style}});
        return out;
    }

private:
    QList<Group> m_g;
};

QRectF bboxOf(const QJsonArray &polys)
{
    double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (const auto &p : polys)
        for (const auto &pt : p.toArray()) {
            const QJsonArray a = pt.toArray();
            const double x = a.at(0).toDouble(), y = a.at(1).toDouble();
            x0 = std::min(x0, x), y0 = std::min(y0, y), x1 = std::max(x1, x), y1 = std::max(y1, y);
        }
    return x1 < x0 ? QRectF() : QRectF(x0, y0, x1 - x0, y1 - y0);
}

// cv2.resize INTER_LINEAR (half-pixel centres) of an n x n grid to N x N
QList<float> upsample(const QList<float> &g, int n, int N)
{
    QList<float> out(N * N);
    const double k = double(n) / N;
    for (int j = 0; j < N; ++j) {
        double sy = std::clamp((j + 0.5) * k - 0.5, 0.0, double(n - 1));
        const int y0 = int(sy), y1 = std::min(y0 + 1, n - 1);
        const double fy = sy - y0;
        for (int i = 0; i < N; ++i) {
            double sx = std::clamp((i + 0.5) * k - 0.5, 0.0, double(n - 1));
            const int x0 = int(sx), x1 = std::min(x0 + 1, n - 1);
            const double fx = sx - x0;
            const double a = g[y0 * n + x0] * (1 - fx) + g[y0 * n + x1] * fx;
            const double b = g[y1 * n + x0] * (1 - fx) + g[y1 * n + x1] * fx;
            out[j * N + i] = float(a * (1 - fy) + b * fy);
        }
    }
    return out;
}

// overlay_draw.heat_patch: normalise by the max, inferno, alpha fading in above the floor
QImage heatImage(const QJsonArray &density, int n)
{
    if (n < 2 || density.size() != n)
        return {};
    QList<float> g(n * n);
    for (int j = 0; j < n; ++j) {
        const QJsonArray row = density.at(j).toArray();
        for (int i = 0; i < n; ++i)
            g[j * n + i] = std::max(0.f, float(row.at(i).toDouble()));
    }
    const int N = n * kHeatUp;
    const QList<float> big = upsample(g, n, N);
    const float mx = std::max(*std::max_element(big.begin(), big.end()), 1e-6f);
    QImage img(N, N, QImage::Format_ARGB32_Premultiplied);
    for (int j = 0; j < N; ++j) {
        auto *line = reinterpret_cast<QRgb *>(img.scanLine(j));
        for (int i = 0; i < N; ++i) {
            const float v = std::clamp(big[j * N + i] / mx, 0.f, 1.f);
            const unsigned int c = kInferno[int(v * 255.f)];
            const double a = kHeatAlpha * std::clamp((v - kHeatLo) / 0.12, 0.0, 1.0);
            const int A = int(std::lround(a * 255));
            line[i] = qRgba(int(((c >> 16) & 0xFF) * a), int(((c >> 8) & 0xFF) * a), int((c & 0xFF) * a), A);
        }
    }
    return img;
}

} // namespace

QImage HeatProvider::requestImage(const QString &id, QSize *size, const QSize &)
{
    QMutexLocker l(&m_lock);
    const QImage img = m_images.value(id);
    if (size)
        *size = img.size();
    return img;
}

void HeatProvider::replace(const QHash<QString, QImage> &images)
{
    QMutexLocker l(&m_lock);
    m_images = images;
}

Overlay::Overlay(QObject *parent)
    : QObject(parent),
      m_shapes(new RowsModel({"paths", "color", "width", "style", "drawOrder"}, this)),
      m_dots(new RowsModel({"x", "y", "d", "r", "fill", "border", "borderWidth", "drawOrder"}, this)),
      m_heat(new RowsModel({"x", "y", "w", "h", "src"}, this)),
      m_tags(new RowsModel({"x", "y", "w", "h", "text", "big", "color", "textColor", "bg", "fontSize", "padX", "radius", "bw", "weight", "struck"}, this)),
      m_glance(new RowsModel({"x", "y", "w", "h", "digits", "line", "color", "textColor", "struck", "digitPx", "linePx"}, this)),
      m_pulses(new RowsModel({"color", "x", "y", "w", "h", "radius"}, this)),
      m_ink(new RowsModel({"paths", "color", "width"}, this)),
      m_provider(new HeatProvider)
{
}

void Overlay::setLabels(const QJsonObject &rec)
{
    m_rec = rec;
    m_seq = quint32(rec.value(QStringLiteral("seq")).toDouble());
    rebuild();
}

void Overlay::setOptions(const OverlayOptions &o)
{
    if (o == m_opt)
        return;
    m_opt = o;
    rebuild();
}

void Overlay::setView(const QRectF &videoRect, QSize frame)
{
    if (videoRect == m_view && frame == m_frame)
        return;
    m_view = videoRect;
    if (!frame.isEmpty())
        m_frame = frame;
    rebuildInk();
    rebuild();
}

void Overlay::setZoom(double z)
{
    z = std::clamp(z, 1.0, 16.0);
    if (std::abs(z - m_zoom) < 1e-3)
        return;
    m_zoom = z;
    rebuildInk();
    rebuild();
}

void Overlay::setEstimates(const QList<StackEst> &e, const QString &tier)
{
    m_est = e;
    m_tier = tier;
    rebuild();
}

void Overlay::setGlance(bool on)
{
    if (on == m_glanceOn)
        return;
    m_glanceOn = on;
    rebuild();
}

void Overlay::pulse(const QList<int> &tracks)
{
    // One fade per changed count tag. Keep the class contours visible during repeated count updates.
    if (tracks.isEmpty() || m_view.isEmpty())
        return;
    QList<QVariantMap> rows;
    for (const auto &v : m_rec.value(QStringLiteral("stacks")).toArray()) {
        const QJsonObject x = v.toObject();
        const int t = x.value(QStringLiteral("track")).toInt();
        if (!tracks.contains(t))
            continue;
        const QRectF tag = m_tagRect.value(t);
        if (tag.isEmpty())
            continue;
        rows.append({{QStringLiteral("color"), QColor(0xEC, 0xEC, 0xE9)}, {QStringLiteral("x"), tag.x()},
                     {QStringLiteral("y"), tag.y()}, {QStringLiteral("w"), tag.width()},
                     {QStringLiteral("h"), tag.height()}, {QStringLiteral("radius"), tag.height() / 2}});
    }
    m_pulses->setRows({});                               // new delegates: the fade starts again
    m_pulses->setRows(rows);
    QTimer::singleShot(1200, m_pulses, [p = m_pulses] { p->setRows({}); });
}

void Overlay::clear()
{
    m_display = {};
    m_rec = {};
    rebuild();
}

void Overlay::setHiddenLayers(const QSet<QString> &ids)
{
    if (m_hiddenLayers == ids) return;
    m_hiddenLayers = ids;
    rebuild();
}

void Overlay::setDisplay(const disp::Display &d)
{
    if (!d.present && !m_display.present) return;
    m_display = d;
    m_pulses->setRows({});
    rebuild();
}

void Overlay::rebuild()
{
    ++m_gen;
    if (!m_opt.overlay || m_rec.isEmpty() || m_view.isEmpty()) {
        m_shapes->setRows({});
        m_dots->setRows({});
        m_heat->setRows({});
        m_tags->setRows({});
        m_glance->setRows({});
        m_provider->replace({});
        return;
    }
    if (m_display.present) {
        rebuildDisplay();
        return;
    }
    const double W = m_frame.width(), H = m_frame.height();
    const double s = m_view.width() / W, sy = m_view.height() / H;
    const double iz = 1.0 / m_zoom;                      // on-screen sizes stay constant when zoomed
    auto toView = [&](double x, double y) { return QPointF(x * s, y * sy); };    // overlay-local (the item sits on videoRect)
    auto polys = [&](const QJsonArray &arr) {
        QList<QPolygonF> out;
        for (const auto &p : arr) {
            QPolygonF poly;
            for (const auto &pt : p.toArray()) {
                const QJsonArray a = pt.toArray();
                poly << toView(a.at(0).toDouble(), a.at(1).toDouble());
            }
            if (poly.size() >= 2) {
                poly << poly.first();
                out.append(poly);
            }
        }
        return out;
    };

    const bool campaign = m_rec.value(QStringLiteral("taxonomy")).toString() == QLatin1String("instrument_families_v1");
    const QJsonArray stacks = campaign ? QJsonArray() : m_rec.value(QStringLiteral("stacks")).toArray();
    const QJsonArray inst = m_rec.value(QStringLiteral("instances")).toArray();
    const bool counter = !campaign && m_rec.value(QStringLiteral("counter")).toBool();
    if (campaign)
        m_pulses->setRows({});
    Groups shapes;

    if (m_opt.boxes)
        for (const auto &v : stacks) {
            const QJsonArray boxes = v.toObject().value(QStringLiteral("viz")).toObject().value(QStringLiteral("boxes")).toArray();
            for (const auto &b : boxes) {
                const QJsonArray a = b.toArray();
                const bool hi = a.at(4).toDouble() > kRingT;
                const QRectF r(toView(a.at(0).toDouble(), a.at(1).toDouble()), toView(a.at(2).toDouble(), a.at(3).toDouble()));
                QPolygonF poly{r.topLeft(), r.topRight(), r.bottomRight(), r.bottomLeft(), r.topLeft()};
                shapes.at(hi ? kBoxHi : kBoxLo, (hi ? std::max(1.0, 2 * s) : std::max(0.75, s)) * iz).append(poly);
            }
        }
    QHash<int, const StackEst *> estOf;
    for (const StackEst &e : m_est)
        estOf.insert(e.track, &e);
    const bool lost = m_tier == QLatin1String("lost");
    for (const auto &v : stacks) {                         // status contours beneath the class-colored instruments
        const QJsonObject x = v.toObject();
        const bool skipped = x.value(QStringLiteral("skipped")).toBool();
        const StackEst *e = estOf.value(x.value(QStringLiteral("track")).toInt());
        const bool occ = x.value(QStringLiteral("occluded")).toBool();
        QColor c = skipped ? kStackSkip : e ? e->color : occ ? kStackOcc : kStackOk;
        if (!skipped && e && e->color == QColor(0xE0, 0xA8, 0x4A) && !occ)
            c = kStackOk;                                  // settling / near-tie: the outline stays teal, the tag says it
        const int style = (!skipped && (occ || lost)) ? 2 : 1;
        shapes.at(c, (skipped ? std::max(1.0, s) : std::max(1.5, 3 * s)) * iz, style) += polys(x.value(QStringLiteral("polys")).toArray());
    }
    // Stack components can exactly match instance polygons. Drawing their
    // thicker status contours last erases class colors (including counter-off
    // skipped stacks). Keep class outlines on top; status remains in the wider
    // contour/dashes and in the count pills, panel and Glance mode.
    if (m_opt.instances)
        for (const auto &v : inst) {
            const QJsonObject d = v.toObject();
            shapes.at(instanceColor(d, campaign), std::max(1.0, 2 * s) * iz) += polys(d.value(QStringLiteral("polys")).toArray());
        }
    m_shapes->setRows(shapes.rows());

    QList<QVariantMap> dots;
    if (m_opt.points) {
        struct P { double p, x, y; int slot; bool quinn; };
        QList<P> pts;
        for (const auto &v : stacks)
            for (const auto &h : v.toObject().value(QStringLiteral("viz")).toObject().value(QStringLiteral("points")).toArray()) {
                const QJsonObject ho = h.toObject();
                const bool quinn = ho.value(QStringLiteral("head")).toString().startsWith(QLatin1String("quinn"));
                for (const auto &q : ho.value(QStringLiteral("pts")).toArray()) {
                    const QJsonArray a = q.toArray();
                    const double p = a.at(2).toDouble();
                    if (p >= m_opt.minp)
                        pts.append(P{p, a.at(0).toDouble(), a.at(1).toDouble(), a.at(3).toInt(), quinn});
                }
            }
        std::sort(pts.begin(), pts.end(), [](const P &a, const P &b) { return a.p < b.p; });
        for (const P &p : pts) {
            const QPointF c = toView(p.x, p.y);
            const double r = std::max(2.0, (3 + 8 * p.p) * s) * iz;
            const QColor col = p.quinn ? kQuinn : kQuentin;
            const bool filled = p.slot == 0;                // a CoLSR query: filled; a recovery slot: hollow
            dots.append({{QStringLiteral("x"), c.x() - r}, {QStringLiteral("y"), c.y() - r}, {QStringLiteral("d"), 2 * r}, {QStringLiteral("r"), r},
                         {QStringLiteral("fill"), filled ? col : QColor(Qt::transparent)},
                         {QStringLiteral("border"), filled ? QColor(Qt::black) : col},
                         {QStringLiteral("borderWidth"), (filled ? 1.0 : 2.0) * iz}});
        }
    }
    m_dots->setRows(dots);

    QList<QVariantMap> heat;
    QHash<QString, QImage> images;
    if (m_opt.heat)
        for (const auto &v : stacks) {
            const QJsonObject x = v.toObject();
            const QJsonObject viz = x.value(QStringLiteral("viz")).toObject();
            const QJsonArray roi = viz.value(QStringLiteral("roi")).toArray();
            if (roi.size() < 4)
                continue;
            const QImage img = heatImage(viz.value(QStringLiteral("density")).toArray(), viz.value(QStringLiteral("density_n")).toInt());
            if (img.isNull())
                continue;
            const QString id = QStringLiteral("h%1_%2").arg(m_gen).arg(x.value(QStringLiteral("track")).toInt());
            images.insert(id, img);
            const QPointF a = toView(roi.at(0).toDouble(), roi.at(1).toDouble()), b = toView(roi.at(2).toDouble(), roi.at(3).toDouble());
            heat.append({{QStringLiteral("x"), a.x()}, {QStringLiteral("y"), a.y()}, {QStringLiteral("w"), b.x() - a.x()},
                         {QStringLiteral("h"), b.y() - a.y()}, {QStringLiteral("src"), QStringLiteral("image://heat/") + id}});
        }
    m_provider->replace(images);
    m_heat->setRows(heat);

    // tags: a count pill above each counted stack, small instrument names where no pill sits (overlay_draw.draw_tags)
    QList<QVariantMap> tags;
    QList<QPointF> countAt;                                  // normalised top-lefts of the count tags
    const double vw = m_view.width(), vh = m_view.height();
    const double m4 = 4 * iz;
    auto place = [&](double nx, double ny, double w, double h, double gap) {
        const double x = std::clamp(nx * vw, m4, std::max(m4, vw - w - m4));
        const double y = std::clamp(ny * vh - h - gap * iz, m4, std::max(m4, vh - h - m4));
        return QPointF(x, y);
    };
    QFont big = QGuiApplication::font(), small = QGuiApplication::font();
    big.setPixelSize(17);
    big.setWeight(QFont::DemiBold);
    small.setPixelSize(11);
    const double bigPx = 17 * iz, smallPx = 11 * iz;
    const QFontMetricsF fmBig(big), fmSmall(small);
    QList<QVariantMap> glance;
    m_tagRect.clear();
    if (counter)
        for (const StackEst &e : m_est) {                  // "Left 8": the name staff can say, and the estimate
            const QRectF bb = e.bbox;
            if (bb.isNull())
                continue;
            const QString text = e.name + QLatin1Char(' ') + e.digits;
            const double padX = 11 * iz, h = (fmBig.height() + 8) * iz, w = fmBig.horizontalAdvance(text) * iz + 2 * padX;
            const QPointF at = place(bb.x() / W, bb.y() / H, w, h, 6);
            countAt.append(QPointF(bb.x() / W, bb.y() / H));
            m_tagRect.insert(e.track, QRectF(at, QSizeF(w, h)));
            tags.append({{QStringLiteral("x"), at.x()}, {QStringLiteral("y"), at.y()}, {QStringLiteral("w"), w}, {QStringLiteral("h"), h},
                         {QStringLiteral("text"), text}, {QStringLiteral("big"), true}, {QStringLiteral("color"), e.color},
                         {QStringLiteral("textColor"), e.struck ? QColor(0x9A, 0x9D, 0xA3) : kTagText}, {QStringLiteral("bg"), kTagBg},
                         {QStringLiteral("fontSize"), bigPx}, {QStringLiteral("padX"), padX}, {QStringLiteral("radius"), h / 2},
                         {QStringLiteral("bw"), 2.0 * iz}, {QStringLiteral("weight"), int(QFont::DemiBold)},
                         {QStringLiteral("struck"), e.struck}, {QStringLiteral("track"), e.track}});
            if (m_glanceOn) {                              // Glance: a 120 pt digit over the stack, its name and state below
                QFont gd = QGuiApplication::font(), gl = QGuiApplication::font();
                gd.setPixelSize(120);
                gd.setWeight(QFont::Medium);
                gl.setPixelSize(28);
                gl.setWeight(QFont::DemiBold);
                const QString line = e.name + QStringLiteral(" · ") + e.word;
                const double gw = std::max(QFontMetricsF(gd).horizontalAdvance(e.digits), QFontMetricsF(gl).horizontalAdvance(line)) + 48;
                const double gh = QFontMetricsF(gd).height() + QFontMetricsF(gl).height() + 28;
                const double cx = (bb.center().x() / W) * vw, ty = (bb.y() / H) * vh;
                const double gx = std::clamp(cx - gw / 2, 8.0, std::max(8.0, vw - gw - 8)), gy = std::clamp(ty - gh - 8, 8.0, std::max(8.0, vh - gh - 8));
                glance.append({{QStringLiteral("x"), gx}, {QStringLiteral("y"), gy}, {QStringLiteral("w"), gw}, {QStringLiteral("h"), gh},
                               {QStringLiteral("digits"), e.digits}, {QStringLiteral("line"), line}, {QStringLiteral("color"), e.color},
                               {QStringLiteral("textColor"), e.struck ? QColor(0x9A, 0x9D, 0xA3) : kTagText},
                               {QStringLiteral("struck"), e.struck}, {QStringLiteral("digitPx"), 120}, {QStringLiteral("linePx"), 28}});
            }
        }
    m_glance->setRows(glance);
    if (m_opt.instances) {
        QList<QVariantMap> names;
        for (const auto &v : inst) {
            const QJsonObject d = v.toObject();
            const QJsonArray xy = d.value(QStringLiteral("xyxy")).toArray();
            if (xy.size() < 4)
                continue;
            const double nx = xy.at(0).toDouble() / W, ny = xy.at(1).toDouble() / H;
            const bool under = std::any_of(countAt.begin(), countAt.end(), [&](const QPointF &t) {
                return t.x() - 0.02 <= nx && nx <= t.x() + 0.08 && t.y() - 0.09 <= ny && ny <= t.y() + 0.02;
            });
            if (under)
                continue;
            const QString text = d.value(QStringLiteral("name")).toString().replace(QLatin1Char('_'), QLatin1Char(' '));
            const double padX = 6 * iz, h = (fmSmall.height() + 4) * iz, w = fmSmall.horizontalAdvance(text) * iz + 2 * padX;
            const QPointF at = place(nx, ny, w, h, 3);
            QColor bg = kTagBg;
            bg.setAlphaF(0.58);
            names.append({{QStringLiteral("x"), at.x()}, {QStringLiteral("y"), at.y()}, {QStringLiteral("w"), w}, {QStringLiteral("h"), h},
                          {QStringLiteral("text"), text}, {QStringLiteral("big"), false}, {QStringLiteral("color"), QColor(Qt::transparent)},
                          {QStringLiteral("textColor"), kTagInst}, {QStringLiteral("bg"), bg}, {QStringLiteral("fontSize"), smallPx},
                          {QStringLiteral("padX"), padX}, {QStringLiteral("radius"), 3.0 * iz}, {QStringLiteral("bw"), 0.0},
                          {QStringLiteral("weight"), int(QFont::Normal)}, {QStringLiteral("struck"), false}, {QStringLiteral("track"), -1}});
        }
        tags = names + tags;                                 // names under the count pills
    }
    m_tags->setRows(tags);
}
