#include "mlx/c/archon_ext.h"

#include <exception>

#include "mlx/c/error.h"
#include "mlx/config.h"

extern "C" int archon_mlx_config_update(const char* name, int val) {
  try {
    mlx::core::config::update(name, val);
  } catch (std::exception& e) {
    mlx_error("%s", e.what());
    return 1;
  }
  return 0;
}

extern "C" int archon_mlx_config_get(int* res, const char* name, int default_val) {
  try {
    *res = mlx::core::config::get(name, default_val);
  } catch (std::exception& e) {
    mlx_error("%s", e.what());
    return 1;
  }
  return 0;
}
