// A labels record (recorder.label_record, the same record labels.jsonl holds) -> what Overlay.qml draws over the video,
// in view coordinates. A port of mac/gui/overlay_draw.render_record: instance outlines in the class palette, CoLSR boxes,
// the heads' points, the stack outlines (teal counted, coral obstructed, grey not a stack), the density heatmap and the
// count / instrument tags. Drawn by Qt Quick on the GPU (Shapes, Rectangles, Text, Images).
#pragma once

#include "rowsmodel.h"

#include <QHash>
#include <QImage>
#include <QJsonObject>
#include <QMutex>
#include <QQuickImageProvider>
#include <QRectF>
#include <QSize>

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
    RowsModel *tags() const { return m_tags; }       // x, y, w, h, text, big, color, textColor, bg, fontSize, padX, radius, bw, weight
    HeatProvider *provider() const { return m_provider; }   // owned by the QML engine once added

    void setLabels(const QJsonObject &rec);
    void setOptions(const OverlayOptions &o);
    void setView(const QRectF &videoRect, QSize frame);
    void setZoom(double z);                              // labels keep their on-screen size when the view is zoomed
    void clear();
    quint32 labelsSeq() const { return m_seq; }

private:
    void rebuild();

    RowsModel *m_shapes, *m_dots, *m_heat, *m_tags;
    HeatProvider *m_provider;
    QJsonObject m_rec;
    OverlayOptions m_opt;
    QRectF m_view;
    QSize m_frame{1920, 1080};
    quint32 m_seq = 0;
    double m_zoom = 1.0;
    quint64 m_gen = 0;
};
