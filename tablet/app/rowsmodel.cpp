#include "rowsmodel.h"

RowsModel::RowsModel(const QByteArrayList &roles, QObject *parent)
    : QAbstractListModel(parent), m_roles(roles)
{
}

int RowsModel::rowCount(const QModelIndex &parent) const
{
    return parent.isValid() ? 0 : int(m_rows.size());
}

QVariant RowsModel::data(const QModelIndex &index, int role) const
{
    const int r = index.row(), k = role - Qt::UserRole - 1;
    if (r < 0 || r >= m_rows.size() || k < 0 || k >= m_roles.size())
        return {};
    return m_rows[r].value(QString::fromLatin1(m_roles[k]));
}

QHash<int, QByteArray> RowsModel::roleNames() const
{
    QHash<int, QByteArray> h;
    for (int i = 0; i < m_roles.size(); ++i)
        h.insert(Qt::UserRole + 1 + i, m_roles[i]);
    return h;
}

void RowsModel::setRows(const QList<QVariantMap> &rows)
{
    if (rows.size() != m_rows.size()) {
        beginResetModel();
        m_rows = rows;
        endResetModel();
        emit countChanged();
        return;
    }
    for (int i = 0; i < rows.size(); ++i) {
        if (rows[i] == m_rows[i])
            continue;
        QList<int> changed;
        for (int k = 0; k < m_roles.size(); ++k) {
            const QString key = QString::fromLatin1(m_roles[k]);
            if (rows[i].value(key) != m_rows[i].value(key))
                changed.append(Qt::UserRole + 1 + k);
        }
        m_rows[i] = rows[i];
        emit dataChanged(index(i), index(i), changed);
    }
}
