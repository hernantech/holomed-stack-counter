// A labels record (recorder.label_record, the same record labels.jsonl holds) -> what Overlay.qml draws over the video,
// in view coordinates. A port of mac/gui/overlay_draw.render_record: instance outlines in the class palette, CoLSR boxes,
// the heads' points, the stack outlines (teal counted, coral obstructed, grey not a stack), the density heatmap and the
// count / instrument tags. Drawn by Qt Quick on the GPU (Shapes, Rectangles, Text, Images).
#pragma once

#include "estimates.h"
#include "display.h"
#include "ink.h"
#include "rowsmodel.h"

#include <QHash>
#include <QImage>
#include <QJsonObject>
#include <QMutex>
#include <QQuickImageProvider>
#include <QRectF>
#include <QSize>
#include <QSet>

class HeatProvider : public QQuickImageProvider {
public:
    HeatProvider() : QQuickImageProvider(QQuickImageProvider::Image) {}
    QImage requestImage(const QString &id, QSize *size, const QSize &requested) override;
    void replace(const QHash<QString, QImage> &images);

private:
    QMutex m_lock;
    QHash<QString, QImage> m_images;
};

struct OverlayOptions {
    bool overlay = true;      // toggles.overlay && toggles.masks
    bool instances = true;
    bool boxes = true;
    bool points = true;
    bool heat = false;
    double minp = 0.2;
    bool operator==(const OverlayOptions &o) const
    {
        return overlay == o.overlay && instances == o.instances && boxes == o.boxes && points == o.points && heat == o.heat
               && minp == o.minp;
    }
};

class Overlay : public QObject {
    Q_OBJECT

public:
    explicit Overlay(QObject *parent = nullptr);

    RowsModel *shapes() const { return m_shapes; }   // paths (list of QPolygonF), color, width
    RowsModel *dots() const { return m_dots; }       // x, y (top-left), d, r, fill, border, borderWidth
    RowsModel *heat() const { return m_heat; }       // x, y, w, h, src
    RowsModel *tags() const { return m_tags; }       // x, y, w, h, text, big, color, textColor, bg, fontSize, padX, radius, bw, weight, struck
    RowsModel *glance() const { return m_glance; }   // x, y, w, h, digits, line, color, struck, digitPx, linePx (Glance mode)
    RowsModel *pulses() const { return m_pulses; }   // color, x, y, w, h, radius (one count-tag fade when a count changes)
    RowsModel *inkLayer() const { return m_ink; }         // paths (list of QPolygonF), color, width: the operators' freehand ink
    HeatProvider *provider() const { return m_provider; }   // owned by the QML engine once added

    void setHiddenLayers(const QSet<QString> &ids);
    void setDisplay(const disp::Display &d);
    void setLabels(const QJsonObject &rec);
    void setOptions(const OverlayOptions &o);
    void setView(const QRectF &videoRect, QSize frame);
    void setZoom(double z);                              // labels keep their on-screen size when the view is zoomed
    // the per-stack estimates (names, states, freshness) the tags, the outlines and Glance mode show
    void setEstimates(const QList<StackEst> &e, const QString &tier);
    void setGlance(bool on);
    void pulse(const QList<int> &tracks);
    // The ink drawn over the picture, in every mode (strokes are fractions of the source frame, so they follow the picture's
    // zoom and pan like the labels). Independent of the labels: it shows with the overlay off and with no labels.
    void setInk(const QList<ink::Stroke> &strokes);
    void clear();
    quint32 labelsSeq() const { return m_seq; }

    // Which row a point on the video means (a tap in Note mode): the smallest row-linked polygon or box that contains `local`,
    // else the nearest row-linked shape or pill within `tolPx` screen pixels, else "". `local` is in this overlay's own
    // coordinates (the unzoomed picture, as the pills and outlines are placed); `zoom` is the screen scale of the picture, so
    // the tolerance is the same on the glass at any zoom.
    QString rowAt(const QPointF &local, double zoom, double tolPx = 24) const;
    bool hasRowTargets() const;                          // a display is drawn that has at least one shape linked to a row
    QRectF rowBounds(const QString &row) const;          // where that row's outlines and pills are (overlay coordinates); empty if none

private:
    void rebuild();
    void rebuildDisplay();
    void rebuildInk();
    struct RowTarget {                                   // one row-linked shape as drawn, for rowAt()
        QString row;
        QPolygonF poly;                                  // a polygon or a box (closed); a single point for a point shape
        bool area = false;                               // polygon or box: it can contain a point
        QList<QRectF> pills;                             // the shape's label pill and note pill, as drawn
    };
    QList<RowTarget> m_targets;
    disp::Display m_display;
    QSet<QString> m_hiddenLayers;

    RowsModel *m_shapes, *m_dots, *m_heat, *m_tags, *m_glance, *m_pulses, *m_ink;
    QList<ink::Stroke> m_strokes;
    QList<StackEst> m_est;
    QString m_tier = QStringLiteral("fresh");
    bool m_glanceOn = false;
    QHash<int, QRectF> m_tagRect;                        // track -> its count tag (for the pulse)
    HeatProvider *m_provider;
    QJsonObject m_rec;
    OverlayOptions m_opt;
    QRectF m_view;
    QSize m_frame{1920, 1080};
    quint32 m_seq = 0;
    double m_zoom = 1.0;
    quint64 m_gen = 0;
};
