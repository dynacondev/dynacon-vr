#pragma once

#include <QtQml/qqmlregistration.h>

#include <QObject>

class firewall : public QObject {
 public:
  class Impl;
  Q_OBJECT
  QML_NAMED_ELEMENT(Firewall)
  QML_SINGLETON

  Q_PROPERTY(bool needSetup READ needSetup NOTIFY needSetupChanged)

 private:
  std::unique_ptr<Impl> impl;

 public:
  firewall();
  ~firewall();
  bool needSetup();
  Q_INVOKABLE void doSetup();

 Q_SIGNALS:
  void needSetupChanged(bool);
};
