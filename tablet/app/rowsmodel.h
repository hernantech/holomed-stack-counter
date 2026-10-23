// A list model for QML Repeaters: fixed role names, rows given as QVariantMaps, updated in place when the row count stays
// the same (so delegates are not rebuilt every update). The same idea as mac/gui/qt_app.py's RowsModel.
#pragma once

#include <QAbstractListModel>
#include <QByteArrayList>
#include <QVariantMap>

class RowsModel : public QAbstractListModel {
    Q_OBJECT
    Q_PROPERTY(int count READ count NOTIFY countChanged)

public:
    explicit RowsModel(const QByteArrayList &roles, QObject *parent = nullptr);

    int rowCount(const QModelIndex &parent = {}) const override;
    QVariant data(const QModelIndex &index, int role) const override;
    QHash<int, QByteArray> roleNames() const override;
    int count() const { return int(m_rows.size()); }

    void setRows(const QList<QVariantMap> &rows);

signals:
    void countChanged();

private:
    QByteArrayList m_roles;
    QList<QVariantMap> m_rows;
};
