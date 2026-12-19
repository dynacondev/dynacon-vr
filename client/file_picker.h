#pragma once

#include <future>

#include "utils/mapped_file.h"

struct file_picker_result {
  bool accepted = false;
  std::filesystem::path path;
  utils::mapped_file file;

  operator bool() const {
    return accepted;
  }
};

class file_picker {
 public:
  [[nodiscard]] std::future<file_picker_result> open();
  void display();
};
