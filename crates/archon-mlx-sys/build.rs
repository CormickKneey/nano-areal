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
    for (file, _, _) in MLX_PATCHES {
        println!("cargo:rerun-if-changed={}", mlx.join(file).display());
    }
    println!("cargo:rerun-if-env-changed=ARCHON_MLX_METAL_JIT");

    unsafe { env::set_var("MACOSX_DEPLOYMENT_TARGET", DEPLOYMENT_TARGET) };

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mlx_src = out_dir.join("mlx-src");
    stage(&mlx, &mlx_src, &["examples", "python", "docs", "tests", "benchmarks"], MLX_PATCHES);
    let mlx_c_src = out_dir.join("mlx-c-src");
    stage(&mlx_c, &mlx_c_src, &["examples"], MLX_C_PATCHES);
    for f in ["archon_ext.h", "archon_ext.cpp"] {
        write_if_changed(&mlx_c_src.join("mlx/c").join(f), &std::fs::read(manifest.join("ext").join(f)).unwrap());
    }

    let metal_jit = env::var("ARCHON_MLX_METAL_JIT").is_ok_and(|v| v == "1");
    let dst = cmake::Config::new(&mlx_c_src)
        .profile("Release")
        .define("FETCHCONTENT_SOURCE_DIR_MLX", &mlx_src)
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
    for fw in ["Metal", "Foundation", "QuartzCore", "Accelerate", "IOKit"] {
        println!("cargo:rustc-link-lib=framework={fw}");
    }
    println!("cargo:rustc-link-lib=c++");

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

type Patch = (&'static str, &'static str, &'static str);

const MLX_PATCHES: &[Patch] = &[
    (
        "mlx/backend/metal/scaled_dot_product_attention.cpp",
        "  } else {
    const bool supported_head_dim =",
        "  } else {
    if (output_logsumexp) {
      return {
          false,
          \"the vector attention kernels do not produce the logsumexp needed by \"
          \"the backward pass.\"};
    }
    const bool supported_head_dim =",
    ),
    (
        "mlx/backend/metal/scaled_dot_product_attention.cpp",
        "  size_t base = static_cast<size_t>(x.offset()) / x.itemsize();
  v.copy_shared_buffer(
      x,
      st,
      f,
      x.data_size(),
      base + static_cast<size_t>(t0) * static_cast<size_t>(Dx));",
        "  v.copy_shared_buffer(x, st, f, x.data_size(), static_cast<int64_t>(t0) * Dx);",
    ),
];

const MLX_C_PATCHES: &[Patch] = &[
    (
        "CMakeLists.txt",
        "    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/array.cpp\n",
        "    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/archon_ext.cpp\n    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/array.cpp\n",
    ),
    (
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

fn stage(src: &Path, dst: &Path, skip: &[&str], patches: &[Patch]) {
    let patched: Vec<PathBuf> = patches.iter().map(|(file, _, _)| src.join(file)).collect();
    copy_tree(src, dst, &|p: &Path| {
        patched.iter().any(|f| f == p)
            || p.file_name().is_some_and(|n| n == ".git")
            || p.parent() == Some(src) && skip.iter().any(|s| p.file_name().is_some_and(|n| n == *s))
    });
    let mut files: Vec<&str> = patches.iter().map(|(file, _, _)| *file).collect();
    files.sort();
    files.dedup();
    for file in files {
        let mut text = std::fs::read_to_string(src.join(file)).unwrap();
        for (_, before, after) in patches.iter().filter(|(f, _, _)| *f == file) {
            let n = text.matches(before).count();
            assert!(
                n == 1,
                "patch for {} matched {n} times; drop it if upstream already has it",
                src.join(file).display()
            );
            text = text.replacen(before, after, 1);
        }
        write_if_changed(&dst.join(file), text.as_bytes());
    }
}

fn copy_tree(src: &Path, dst: &Path, skip: &dyn Fn(&Path) -> bool) {
    std::fs::create_dir_all(dst).unwrap();
    for e in std::fs::read_dir(src).unwrap().flatten() {
        let (from, to) = (e.path(), dst.join(e.file_name()));
        if skip(&from) {
            continue;
        }
        if from.is_dir() {
            copy_tree(&from, &to, skip);
        } else {
            write_if_changed(&to, &std::fs::read(&from).unwrap());
        }
    }
}

fn write_if_changed(path: &Path, bytes: &[u8]) {
    if std::fs::read(path).is_ok_and(|b| b == bytes) {
        return;
    }
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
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
