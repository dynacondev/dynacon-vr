#pragma once

#include <cstddef>
#include <iterator>
#include <type_traits>
#include <utility>

namespace utils {

template <typename T>
concept has_const_iterator = requires {
  std::declval<typename T::const_iterator>();
};

template <typename T, bool>
struct get_const_iterator_aux;

template <typename T>
struct get_const_iterator_aux<T, true> {
  using const_iterator = T::const_iterator;
};

template <typename T>
struct get_const_iterator_aux<T, false> {
  using const_iterator = T::iterator;
};

template <typename T>
using get_const_iterator = get_const_iterator_aux<T, has_const_iterator<T>>::const_iterator;

template <typename T>
struct enumerate_range {
  struct iterator {
    using underlying_iterator = std::conditional_t<std::is_const_v<T>, get_const_iterator<T>, typename T::iterator>;
    using underlying_value_type = std::conditional_t<std::is_const_v<T>, const typename T::value_type, typename T::value_type>;

    size_t index;
    underlying_iterator it;

    std::pair<size_t, underlying_value_type&> operator*() const {
      underlying_value_type& x = *it;
      return {index, x};
    }

    iterator& operator++() {
      ++it;
      ++index;
      return *this;
    }

    bool operator==(const iterator& other) const {
      return it == other.it;
    }

    bool operator!=(const iterator& other) const {
      return it != other.it;
    }
  };

  T& range;

  iterator begin() const {
    if constexpr (std::is_const_v<T>)
      return iterator{0, std::cbegin(range)};
    else
      return iterator{0, std::begin(range)};
  }

  iterator end() const {
    if constexpr (std::is_const_v<T>)
      return iterator{0, std::cend(range)};
    else
      return iterator{0, std::end(range)};
  }
};

template <typename T>
enumerate_range<const T> enumerate(const T& t) {
  return {t};
}

template <typename T>
enumerate_range<T> enumerate(T& t) {
  return {t};
}

}  // namespace utils
