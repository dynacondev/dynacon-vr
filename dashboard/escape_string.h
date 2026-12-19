#pragma once

#include <QString>
#include <string>
#include <vector>

QString escape_string(const std::vector<std::string>& app);
std::vector<std::string> unescape_string(const QString& app_string);
