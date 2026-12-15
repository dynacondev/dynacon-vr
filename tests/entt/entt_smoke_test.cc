#include <cassert>

#include "entt/entt.hpp"

namespace {

struct position {
  float x;
  float y;
};

void check_registry() {
  entt::registry registry;
  const entt::entity e = registry.create();
  assert(e != entt::null);
  registry.emplace<position>(e, 1.0f, 2.0f);
  assert(registry.all_of<position>(e));
  const auto& pos = registry.get<position>(e);
  assert(pos.x == 1.0f && pos.y == 2.0f);
  std::size_t count = 0;
  for (auto [entity, p] : registry.view<position>().each()) {
    (void)entity;
    assert(p.y == 2.0f);
    ++count;
  }
  assert(count == 1);
  registry.destroy(e);
  assert(!registry.valid(e));
}

}  // namespace

int main() {
  check_registry();
  return 0;
}
