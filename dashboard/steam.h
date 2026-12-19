#pragma once

#include <QtQml/qqmlregistration.h>

#include <QObject>

class steam : public QObject {
 public:
  Q_OBJECT
  QML_NAMED_ELEMENT(Steam)
  QML_SINGLETON

  Q_PROPERTY(bool snap READ snap CONSTANT)

 public:
  bool snap() const;
};
