// Pipeline.state() (as sent by the server) -> the words, numbers and colours the tablet shows. A C++ port of the parts of
// mac/gui/qt_view.py the tablet uses, kept in the same wording so the Mac app and the tablet read the same.
#pragma once

#include <QJsonObject>
#include <QList>
#include <QStringList>
#include <QVariantMap>

namespace vm {

extern const char *const ACCENT, *const WARN, *const BAD, *const MUTED, *const FAINT, *const TEXT, *const BAD_BG, *const QUIET_BG;

QList<QVariantMap> stackRows(const QJsonObject &st);   // number, numberTint, title, detail, note, noteTint, noteBg, noteVisible
QString emptyNote(const QJsonObject &st);
QVariantMap chrome(const QJsonObject &st);             // statusText/Tint, sourceName/Detail, updateText/Tint, power*, rec*
QVariantMap widgetState(const QJsonObject &st);        // objectName -> checked / active
QList<QVariantMap> serverRows(const QJsonObject &st);  // label, value, tint: what the server is running

// The model pickers (mac/gui/qt_view.py mask_options / counter_options / device_options): rows with the Select roles
// optLabel, optOk, optTint, optNote, optNoteVisible, optActive. kind: "mask" | "counter" | "device".
QList<QVariantMap> modelOptions(const QJsonObject &st, const QString &kind);
QStringList modelIds(const QJsonObject &st, const QString &kind);     // row index -> id, for the command
int modelSelected(const QJsonObject &st, const QString &kind);        // the row the picker shows (the selection), -1 if none
QVariantMap modelNotes(const QJsonObject &st);         // maskNote/Tint, counterNote, deviceNote/Tint

} // namespace vm
