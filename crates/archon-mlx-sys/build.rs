//! Builds mlx-c against the pinned MLX submodule and generates bindings.
//!
//! Pins: `third_party/mlx` (MLX core) and `third_party/mlx-c` (C API). mlx-c
//! normally FetchContent-downloads its own MLX tag; we redirect that to the
//! submodule so the MLX version is controlled by this repository.
//!
//! NAX (M5 GPU Neural Accelerator) kernels are compiled only when the macOS
//! SDK and the deployment target are both >= 26.2. The deployment target is
//! therefore pinned to 26.2; on M4 MLX selects the non-NAX kernels at runtime.

use std::env;
use std::path::{Path, PathBuf};

const DEPLOYMENT_TARGET: &str = "26.2";

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let third_party = manifest
        .join("../../third_party")
        .canonicalize()
        .expect("third_party/ missing: run `git submodule update --init --depth 1` at the repo root");
    let mlx = third_party.join("mlx");
    let mlx_c = third_party.join("mlx-c");
    for dir in [&mlx, &mlx_c] {
        assert!(
            dir.join("CMakeLists.txt").exists(),
            "{} is empty: run `git submodule update --init --depth 1`",
            dir.display()
        );
    }

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos")
        || env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("aarch64")
    {
        panic!("archon only supports aarch64-apple-darwin (Apple Silicon)");
    }

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", mlx_c.join("mlx").display());
    println!("cargo:rerun-if-changed={}", manifest.join("ext").display());
    println!("cargo:rerun-if-changed={}", mlx.join("mlx/version.h").display());
    println!("cargo:rerun-if-env-changed=ARCHON_MLX_METAL_JIT");

    // SAFETY: build scripts are single-threaded.
    unsafe { env::set_var("MACOSX_DEPLOYMENT_TARGET", DEPLOYMENT_TARGET) };

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mlx_c_src = out_dir.join("mlx-c-src");
    prepare_mlx_c(&mlx_c, &manifest.join("ext"), &mlx_c_src);

    let metal_jit = env::var("ARCHON_MLX_METAL_JIT").is_ok_and(|v| v == "1");
    let dst = cmake::Config::new(&mlx_c_src)
        .profile("Release")
        .define("FETCHCONTENT_SOURCE_DIR_MLX", &mlx)
        .define("FETCHCONTENT_FULLY_DISCONNECTED", "OFF")
        .define("CMAKE_OSX_DEPLOYMENT_TARGET", DEPLOYMENT_TARGET)
        .define("CMAKE_OSX_ARCHITECTURES", "arm64")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("MLX_C_BUILD_EXAMPLES", "OFF")
        .define("MLX_BUILD_GGUF", "OFF")
        .define("MLX_BUILD_SAFETENSORS", "ON")
        .define("MLX_BUILD_METAL", "ON")
        .define("MLX_BUILD_CPU", "ON")
        .define("MLX_METAL_JIT", if metal_jit { "ON" } else { "OFF" })
        .build();

    let lib = dst.join("lib");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=mlxc");
    println!("cargo:rustc-link-lib=static=mlx");
    // IOKit: `metal::gpu_core_count` (used by the quantized kernels).
    for fw in ["Metal", "Foundation", "QuartzCore", "Accelerate", "IOKit"] {
        println!("cargo:rustc-link-lib=framework={fw}");
    }
    println!("cargo:rustc-link-lib=c++");

    // Location of mlx.metallib; MLX also bakes this path in as its fallback.
    let metallib = find_file(&dst, "mlx.metallib");
    if let Some(p) = &metallib {
        println!("cargo:metallib={}", p.display());
        println!("cargo:rustc-env=ARCHON_MLX_METALLIB={}", p.display());
    } else if !metal_jit {
        println!("cargo:warning=mlx.metallib not found under {}", dst.display());
    }

    let bindings = bindgen::Builder::default()
        .header(mlx_c_src.join("mlx/c/mlx.h").to_str().unwrap())
        .header(mlx_c_src.join("mlx/c/archon_ext.h").to_str().unwrap())
        .clang_arg(format!("-I{}", mlx_c_src.display()))
        .clang_arg(format!("-mmacosx-version-min={DEPLOYMENT_TARGET}"))
        .allowlist_function("mlx_.*")
        .allowlist_function("archon_mlx_.*")
        .allowlist_type("mlx_.*")
        .allowlist_var("MLX_.*")
        // Half-precision scalar helpers rely on compiler-specific types.
        .blocklist_function(".*_float16.*")
        .blocklist_function(".*_bfloat16.*")
        .blocklist_type("float16_t|bfloat16_t")
        .rustified_enum("mlx_dtype_")
        .rustified_enum("mlx_device_type_")
        .rustified_enum("mlx_compile_mode_")
        .derive_default(true)
        .layout_tests(false)
        .generate()
        .expect("bindgen failed");
    bindings.write_to_file(out_dir.join("bindings.rs")).expect("write bindings");
}

/// Source patches that adapt the pinned mlx-c to the pinned (newer) MLX and
/// add our extensions to the build.
/// Each is `(file, before, after)`; a patch whose `before` no longer occurs
/// is reported so stale patches get removed when the pins move.
const MLX_C_PATCHES: &[(&str, &str, &str)] = &[
    (
        // Compile our extensions (copied in by `prepare_mlx_c`) into libmlxc.
        "CMakeLists.txt",
        "    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/array.cpp\n",
        "    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/archon_ext.cpp\n    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/array.cpp\n",
    ),
    (
        // MLX 0.33 added `state_at` / `intermediate_states` before the stream arg.
        "mlx/c/fast.cpp",
        "            (mask.ctx ? std::make_optional(mlx_array_get_(mask))
                      : std::nullopt),
            mlx_stream_get_(s)));",
        "            (mask.ctx ? std::make_optional(mlx_array_get_(mask))
                      : std::nullopt),
            std::nullopt,
            false,
            mlx_stream_get_(s)));",
    ),
    (
        // MLX 0.33 added `global_scale` (nvfp4) after `mode`.
        "mlx/c/ops.cpp",
        "        mlx::core::quantized_matmul(
            mlx_array_get_(x),
            mlx_array_get_(w),
            mlx_array_get_(scales),
            (biases.ctx ? std::make_optional(mlx_array_get_(biases))
                        : std::nullopt),
            transpose,
            (group_size.has_value ? std::make_optional<int>(group_size.value)
                                  : std::nullopt),
            (bits.has_value ? std::make_optional<int>(bits.value)
                            : std::nullopt),
            std::string(mode),
            mlx_stream_get_(s)));",
        "        mlx::core::quantized_matmul(
            mlx_array_get_(x),
            mlx_array_get_(w),
            mlx_array_get_(scales),
            (biases.ctx ? std::make_optional(mlx_array_get_(biases))
                        : std::nullopt),
            transpose,
            (group_size.has_value ? std::make_optional<int>(group_size.value)
                                  : std::nullopt),
            (bits.has_value ? std::make_optional<int>(bits.value)
                            : std::nullopt),
            std::string(mode),
            std::nullopt,
            mlx_stream_get_(s)));",
    ),
];

/// Copy mlx-c into `dst`, apply [`MLX_C_PATCHES`] and add our extensions
/// (`ext/archon_ext.{h,cpp}`) to the mlxc library.
fn prepare_mlx_c(src: &Path, ext: &Path, dst: &Path) {
    copy_tree(src, dst);
    for f in ["archon_ext.h", "archon_ext.cpp"] {
        std::fs::copy(ext.join(f), dst.join("mlx/c").join(f)).unwrap();
    }
    for (file, before, after) in MLX_C_PATCHES {
        let path = dst.join(file);
        let text = std::fs::read_to_string(&path).unwrap();
        match text.matches(before).count() {
            1 => std::fs::write(&path, text.replacen(before, after, 1)).unwrap(),
            0 if text.contains(after) => {}
            n => println!("cargo:warning=mlx-c patch for {file} matched {n} times; skipped"),
        }
    }
}

fn copy_tree(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for e in std::fs::read_dir(src).unwrap().flatten() {
        let name = e.file_name();
        if name == ".git" || name == "examples" {
            continue;
        }
        let (from, to) = (e.path(), dst.join(&name));
        if from.is_dir() {
            copy_tree(&from, &to);
        } else {
            let same = std::fs::read(&to).is_ok_and(|b| b == std::fs::read(&from).unwrap());
            if !same {
                std::fs::copy(&from, &to).unwrap();
            }
        }
    }
}

fn find_file(root: &std::path::Path, name: &str) -> Option<PathBuf> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.file_name().is_some_and(|n| n == name) {
                return Some(p);
            }
        }
    }
    None
}
