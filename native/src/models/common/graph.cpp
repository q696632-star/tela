#include "models/common/graph.h"

#include <cstring>

namespace tela::model::detail {

bool is_capture_exception(const std::exception& e) noexcept {
  const char* msg = e.what();
  return msg && (std::strstr(msg, "Capture") != nullptr || std::strstr(msg, "capture") != nullptr);
}

}
