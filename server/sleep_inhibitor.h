#pragma once

class sleep_inhibitor {
  int fd = -1;

 public:
  sleep_inhibitor();
  ~sleep_inhibitor();
};
