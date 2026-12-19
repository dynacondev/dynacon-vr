#include "avahi.h"

#include <QDBusInterface>
#include <memory>

#include "dashboard_utils.h"

bool avahi::installed() {
  return not find_executable("avahi-daemon").isEmpty();
}

bool avahi::running() {
  QDBusInterface dbus = QDBusInterface("org.freedesktop.Avahi", "/", "org.freedesktop.Avahi.Server", QDBusConnection::systemBus());
  return dbus.isValid();
}

bool avahi::canStart() {
  return not(find_executable("systemctl").isEmpty() or find_executable("pkexec").isEmpty());
}

void avahi::start() {
  auto pkexec = std::make_unique<QProcess>();
  pkexec->setProgram("pkexec");
  pkexec->setArguments(QStringList{
      "systemctl",
      "enable",
      "--now",
      "avahi-daemon.service"});
  pkexec->setProcessChannelMode(QProcess::MergedChannels);
  pkexec->start();
  auto ptr = pkexec.get();

  QObject::connect(ptr, &QProcess::finished, this, [this, pkexec = std::move(pkexec)](int exit_code, QProcess::ExitStatus exit_status) mutable {
    if (exit_status != QProcess::NormalExit or exit_code)
      qWarning() << "avahi daemon start failed with status " << exit_status << "and code" << exit_code;
    runningChanged(running());
    pkexec.release()->deleteLater();
  });
}
