#include "apps.h"

#include <ranges>

#include "application.h"

Apps::Apps(QObject* parent) {
  auto apps = dcvr::list_applications();

  for (const auto& [id, app] : apps) {
    m_apps.push_back(
        vrApp(
            QString::fromStdString(app.name),
            QString::fromStdString(app.exec)));
  }

  std::ranges::sort(m_apps, [](const vrApp& a, const vrApp& b) {
    return a.name() < b.name();
  });
}

#include "moc_apps.cpp"
