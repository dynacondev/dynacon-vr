#include "dashboard_utils.h"

#include <QStandardPaths>

QString find_executable(const QString& name) {
  return QStandardPaths::findExecutable(name);
}
