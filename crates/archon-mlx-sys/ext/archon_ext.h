
#ifndef ARCHON_MLX_EXT_H
#define ARCHON_MLX_EXT_H

#ifdef __cplusplus
extern "C" {
#endif

int archon_mlx_config_update(const char* name, int val);

int archon_mlx_config_get(int* res, const char* name, int default_val);

#ifdef __cplusplus
}
#endif

#endif
