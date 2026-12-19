#pragma once

#include <functional>

// accepts nullptr (returns true)
bool check_permission(const char* permission);

void request_permission(const char* permission, std::function<void(bool)> callback);
