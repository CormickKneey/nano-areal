/* archon extensions to mlx-c, compiled into libmlxc by archon-mlx-sys.
 * Same conventions as mlx-c: return 0 on success, report errors through the
 * mlx-c error handler. */

#ifndef ARCHON_MLX_EXT_H
#define ARCHON_MLX_EXT_H

#ifdef __cplusplus
extern "C" {
#endif

/* Process-wide MLX config override (`mlx::core::config::update`), e.g.
 * "MLX_ENABLE_TF32". Visible to all threads; takes precedence over env vars. */
int archon_mlx_config_update(const char* name, int val);

/* Effective MLX config value (`mlx::core::config::get`). */
int archon_mlx_config_get(int* res, const char* name, int default_val);

#ifdef __cplusplus
}
#endif

#endif
