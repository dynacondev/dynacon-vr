#pragma once

#include <QtQml/qqmlregistration.h>

#include <QObject>

class avahi : public QObject {
 public:
  Q_OBJECT
  QML_NAMED_ELEMENT(Avahi)
  QML_SINGLETON

  Q_PROPERTY(bool installed READ installed NOTIFY installChanged)
  Q_PROPERTY(bool running READ running NOTIFY runningChanged)
  Q_PROPERTY(bool canStart READ canStart CONSTANT)
 public:
  bool installed();
  bool running();

  bool canStart();
  Q_INVOKABLE void start();

 Q_SIGNALS:
  void installChanged(bool);
  void runningChanged(bool);
};
