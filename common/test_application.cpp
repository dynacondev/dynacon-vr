#include <iostream>

#include "application.h"

int main() {
  auto apps = dcvr::list_applications();

  std::cout << "Parsed " << apps.size() << " applications" << std::endl;
  for (const auto& [k, app] : apps) {
    std::cout << "======================" << std::endl;
    std::cout << k << std::endl;
    std::cout << "Name=" << app.name << std::endl;
    std::cout << "Exec=" << app.exec << std::endl;
    if (app.path)
      std::cout << "Path=" << *app.path << std::endl;
  }
}
