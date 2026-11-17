#pragma once
#include "displaycore.h"
#include <QColor>
#include <QJsonValue>
#include <QList>
#include <QPointF>
#include <QStringList>
#include <QVariantMap>

namespace disp {
struct Headline { bool present = false; QString label, value, state, note; };
struct Shape { QString kind, color, label, labelState, layer, row, note; bool dash = false; QList<QPointF> pts; };   // row: the row this outline stands for; note: an operator note drawn beside the label
struct Row { QString id, title, value, state, note; QStringList details; };
struct Banner { QString id, level, text; bool notify = false; };
struct Layer { QString id, title, note; bool on = true; };
struct Input { QString kind, label; dispcore::NumberSpec number; bool hasValue = false; double value = 0; int maxLen = 120;
               QStringList choiceValues, choiceLabels; };
struct Action { QString id, label, confirm; bool enabled = true; Input input; };
struct Display { bool present = false; Headline headline; QList<Shape> shapes; QList<Row> rows; QList<Banner> banners;
                 QList<Layer> layers; QList<Action> actions; };
struct Worker { QString id, label, state, note; };
QList<Worker> workers(const QJsonObject &portal);
QList<QVariantMap> workerRows(const QList<Worker> &w);
Display parse(const QJsonValue &display, bool stateScope);
bool sameAction(const Action &a, const Action &b);
QVariantMap actionArgs(const Action &a, const QJsonValue &feed, const QVariant &value);
QColor color(const QString &name);
QList<QVariantMap> panelRows(const Display &d, const QString &tier);
QList<QVariantMap> bannerRows(const Display &global, const Display &feed);
} // namespace disp
