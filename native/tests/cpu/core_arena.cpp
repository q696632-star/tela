#include <algorithm>
#include <random>
#include <string>

#include "check.h"
#include "core/arena.h"
#include "core/bump.h"

namespace {

using check::require;
using tela::Slot;

std::size_t most_alive(const std::vector<Slot>& slots) {
  std::size_t most = 0;
  for (int phase = 0; phase <= 20; ++phase) {
    std::size_t alive = 0;
    for (const Slot& slot : slots)
      if (slot.first <= phase && phase <= slot.last) alive += slot.bytes;
    most = std::max(most, alive);
  }
  return most;
}

void check_placement(const std::vector<Slot>& slots, const tela::Placement& placement, int set) {
  const std::string where = " in set " + std::to_string(set);
  require(placement.offsets.size() == slots.size(), "one offset per slot" + where);
  std::size_t end = 0;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    require(placement.offsets[i] % 256 == 0, "offset not aligned" + where);
    end = std::max(end, placement.offsets[i] + slots[i].bytes);
    for (std::size_t j = i + 1; j < slots.size(); ++j) {
      const bool is_alive_together = slots[i].first <= slots[j].last && slots[j].first <= slots[i].last;
      const bool is_disjoint = placement.offsets[i] + slots[i].bytes <= placement.offsets[j] ||
                               placement.offsets[j] + slots[j].bytes <= placement.offsets[i];
      require(!is_alive_together || is_disjoint, "two live slots share a byte" + where);
    }
  }
  require(placement.peak == end, "peak is not the end of the highest slot" + where);
  require(placement.peak >= most_alive(slots), "peak below the bytes alive at one phase" + where);
}

}  // namespace

int main() {
  return check::run("core_arena", [] {
    std::mt19937 random(20261127);
    auto draw = [&](int low, int high) { return std::uniform_int_distribution<int>(low, high)(random); };
    for (int set = 0; set < 1000; ++set) {
      std::vector<Slot> slots(draw(1, 60));
      for (Slot& slot : slots) {
        slot.bytes = draw(0, 100000);
        slot.first = draw(0, 20);
        slot.last = draw(slot.first, 20);
      }
      check_placement(slots, tela::arena::pack_slots(slots), set);
    }
    for (int set = 0; set < 1000; ++set) {
      const std::size_t bytes = 256 * draw(1, 40);
      std::vector<Slot> slots(draw(1, 60));
      for (Slot& slot : slots) {
        slot.bytes = bytes;
        slot.first = draw(0, 20);
        slot.last = draw(slot.first, 20);
      }
      const tela::Placement placement = tela::arena::pack_slots(slots);
      check_placement(slots, placement, set);
      require(placement.peak == most_alive(slots), "equal sizes: peak is not the most bytes alive, set " + std::to_string(set));
    }

    tela::Bump m = tela::Bump::measure();
    require(m.alloc<float>(3) == nullptr && m.offset == 12, "measure returns null and advances offset");
    tela::Bump ma = m.fork(), mb = m.fork();
    ma.alloc<double>(10);
    mb.alloc<float>(40);
    m.take_max(ma);
    m.take_max(mb);
    require(m.offset == 256 + 160, "take_max keeps larger forked branch");
    alignas(256) std::byte backing[512];
    tela::Bump b = tela::Bump::over(backing, m.offset);
    float* p0 = b.alloc<float>(3);
    tela::Bump ba = b.fork(), bb = b.fork();
    double* pa = ba.alloc<double>(10);
    float* pb = bb.alloc<float>(40);
    b.take_max(ba);
    b.take_max(bb);
    require(p0 == reinterpret_cast<float*>(backing), "first alloc at base");
    require(reinterpret_cast<std::byte*>(pa) == backing + 256 && reinterpret_cast<std::byte*>(pb) == backing + 256,
            "forked branches alias at aligned offset");
    require(b.offset == m.offset, "over matches measure size");
    require(!check::error_of([&] { tela::Bump::over(backing, m.offset - 1).alloc<std::byte>(m.offset); }).empty(),
            "overflow throws");
    require(!check::error_of([&] { (void)tela::Bump::over(nullptr, 16); }).empty(), "null base throws");

    const tela::Placement empty_p = tela::arena::pack_slots({});
    require(empty_p.offsets.empty() && empty_p.peak == 0, "empty slots pack to empty placement with peak=0");
    const std::vector<Slot> one_slot = {{64, 0, 1}};
    require(!check::error_of([&] { (void)tela::arena::pack_slots(one_slot, 0); }).empty(),
            "align_bytes=0 must throw");
    require(!check::error_of([&] { (void)tela::arena::pack_slots(one_slot, 3); }).empty(),
            "non-power-of-two align_bytes must throw");
    const std::vector<Slot> bad_range = {{64, 2, 1}};
    require(!check::error_of([&] { (void)tela::arena::pack_slots(bad_range); }).empty(),
            "inverted slot lifetime must throw");
    const std::vector<Slot> huge = {{std::numeric_limits<std::size_t>::max(), 0, 0}, {256, 0, 0}};
    require(!check::error_of([&] { (void)tela::arena::pack_slots(huge); }).empty(),
            "SIZE_MAX slot overflow must throw");
  });
}
