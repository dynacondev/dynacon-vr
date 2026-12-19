#pragma once

#include <openxr/openxr.h>

#include <glm/gtc/quaternion.hpp>

inline glm::quat glm_cast(const XrQuaternionf& q) {
  return glm::quat::wxyz(q.w, q.x, q.y, q.z);
}

inline XrQuaternionf glm_cast(const glm::quat& q) {
  return XrQuaternionf(q.w, q.x, q.y, q.z);
}

inline glm::vec3 glm_cast(const XrVector3f& v) {
  return glm::vec3(v.x, v.y, v.z);
}

inline XrVector3f glm_cast(const glm::vec3& v) {
  return XrVector3f(v.x, v.y, v.z);
}
