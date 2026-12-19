#pragma once
template <typename T>
struct class_from_member {
};

template <typename T, typename U>
struct class_from_member<T U::*> {
  using type = U;
};

template <typename pointer>
using class_from_member_t = class_from_member<pointer>::type;
