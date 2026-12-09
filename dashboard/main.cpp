#include <KAboutData>
#include <KIconTheme>
#include <QApplication>
#include <QCoroQml>
#include <QCoroQmlTask>
#include <QQmlApplicationEngine>
#include <QQuickStyle>
#include <QQuickWindow>
#include <QStringLiteral>
#include <QUrl>
#include <QtQml>

#include "version.h"

int main(int argc, char* argv[]) {
  KIconTheme::initTheme();
  QApplication app(argc, argv);
  app.setOrganizationName(QStringLiteral("wivrn"));

  KAboutData aboutData(
      QStringLiteral("wivrn-dashboard"),
      QStringLiteral("DynaconVR"),
      wivrn::display_version(),
      QStringLiteral("DynaconVR Server"),
      KAboutLicense::GPL_V3,
      QStringLiteral("(c) 2022-2026 WiVRn development team"));

  aboutData.setDesktopFileName(QStringLiteral("tech.dynacon.vr"));
  aboutData.setOrganizationDomain("wivrn.github.io");

  aboutData.setHomepage("https://github.com/WiVRn/WiVRn");
  aboutData.setBugAddress("https://github.com/WiVRn/WiVRn/issues");
  aboutData.setProgramLogo(QIcon(":/qml/dynacon-vr.svg"));

  aboutData.addComponent(
      QStringLiteral("Monado"),
      QStringLiteral("OpenXR runtime"),
      "",
      "https://monado.dev/",
      KAboutLicense::BSL_V1);

  // Set aboutData as information about the app
  KAboutData::setApplicationData(aboutData);

  QCoro::Qml::registerTypes();

  // Work around QTBUG-45105, QTBUG-46074, QTBUG-51112: flicker when resizing
  QQuickWindow::setSceneGraphBackend(QString::fromLatin1("software"));

  QApplication::setStyle(QStringLiteral("breeze"));
  if (qEnvironmentVariableIsEmpty("QT_QUICK_CONTROLS_STYLE")) {
    QQuickStyle::setStyle(QStringLiteral("org.kde.desktop"));
  }

  QQmlApplicationEngine engine;

  engine.loadFromModule("io.github.wivrn.wivrn", "Main");

  if (engine.rootObjects().isEmpty()) {
    return -1;
  }

  return app.exec();
}
