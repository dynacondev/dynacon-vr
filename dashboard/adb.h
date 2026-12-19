#pragma once

#include <QtQml/qqmlregistration.h>

#include <QAbstractListModel>
#include <QCoroCore>
#include <QCoroQml>
#include <QObject>
#include <QTimer>

class adb : public QAbstractListModel {
  Q_OBJECT
  QML_NAMED_ELEMENT(Adb)
  QML_SINGLETON

  struct device {
    QString serial;
    QString app;
    std::map<QString, QString> properties;
    bool is_dcvr_installed = false;
  };

  Q_PROPERTY(bool adbInstalled READ adbInstalled NOTIFY adbInstalledChanged)

  bool m_adb_installed = false;
  QString m_path;
  std::vector<device> m_android_devices;

  QCoro::Task<> on_poll_devices_timeout();

 public:
  enum Roles {
    RoleSerial = Qt::UserRole + 1,
    RoleIsDCVRInstalled,
    RoleManufacturer,
    RoleModel,
    RoleProduct,
    RoleDevice,
  };
  adb();

  bool adbInstalled() const {
    return m_adb_installed;
  }

  Q_INVOKABLE QCoro::QmlTask startUsbConnection(QString serial, QString pin);
  Q_INVOKABLE QCoro::QmlTask checkIfDCVRIsInstalled(QString serial);

  int rowCount(const QModelIndex& parent) const override {
    return m_android_devices.size();
  }

  QVariant data(const QModelIndex& index, int role) const override;

  Q_INVOKABLE void setPath(QString path);

 protected:
  QHash<int, QByteArray> roleNames() const override;

 Q_SIGNALS:
  void adbInstalledChanged(bool);

 private:
  QCoro::Task<> checkIfAdbIsInstalled();
  QCoro::Task<> add_device(QString serial);
  QCoro::Task<> doStartUsbConnection(QString serial, QString pin);
};
