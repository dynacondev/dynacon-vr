/*
 * WiVRn VR streaming
 * Copyright (C) 2025  Patrick Nicolas <patricknicolas@laposte.net>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#pragma once

#include <QProcess>
#include <QString>
#include <QStringList>
#include <memory>
#include <string>
#include <utility>

QString find_executable(const QString& name);

inline QString to_qstring(const QString& s) {
  return s;
}

inline QString to_qstring(QString&& s) {
  return std::move(s);
}

inline QString to_qstring(const char* s) {
  return QString::fromUtf8(s);
}

template <size_t N>
QString to_qstring(const char (&s)[N]) {
  return QString::fromUtf8(s);
}

inline QString to_qstring(const std::string& s) {
  return QString::fromStdString(s);
}

template <typename U, typename... Args>
std::unique_ptr<QProcess> make_process(U&& executable, Args&&... args) {
  auto process = std::make_unique<QProcess>();
  process->setProgram(to_qstring(std::forward<U>(executable)));
  QStringList arguments;
  (arguments.push_back(to_qstring(std::forward<Args>(args))), ...);
  process->setArguments(arguments);
  return process;
}
