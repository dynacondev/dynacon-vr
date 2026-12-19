#include <functional>

namespace details {
template <auto Method, typename = decltype(Method)>
struct method_trait {};

template <auto Method, typename Result, typename Class, typename... Args>
struct method_trait<Method, Result (Class::*)(Args...)> {
  static Result magic(Class::base_t* arg, Args... args) {
    return std::invoke(Method, static_cast<Class*>(arg), args...);
  }
  static Result magic2(Args... args, Class::base_t* arg) {
    return std::invoke(Method, static_cast<Class*>(arg), args...);
  }
};
}  // namespace details

namespace dcvr {

// Convert a pointer to member function to a free function that takes the object as first argument.
// The class needs to have a "base" type which will be used for the first argument.
//
// Example:
// class derived: public base_class
// {
// 	using base_t = base_class;
// 	void foo(int x);
// };
//
// method_pointer<&derived::foo> is equivalent to
// void free_foo(base_class * base, int x) {
// 	return static_cast<derived*>(base)->foo(x);
// }
template <auto Method>
auto method_pointer = ::details::method_trait<Method>::magic;

// same, but "this" argument is last
template <auto Method>
auto method_pointer2 = ::details::method_trait<Method>::magic2;
}  // namespace dcvr
