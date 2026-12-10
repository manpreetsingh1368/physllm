//! Compile PhysLLM kernels and bindings with the selected Linux HIP SDK.
//! Set ROCM_PATH if the SDK is installed outside /opt/rocm.

#[cfg(any(feature = "rocm", feature = "cuda"))]
use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

fn main() {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    build_hip();
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
fn build_hip() {
    for var in [
        "ROCM_PATH",
        "ROCM_LIB_DIR",
        "PHYSLLM_GPU_ARCHS",
        "HIP_PLATFORM",
        "HIP_PATH",
        "HIP_CLANG_PATH",
        "HIP_DEVICE_LIB_PATH",
        "CUDA_PATH",
        "AR",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=../../kernels");

    let amd = cfg!(feature = "rocm");
    assert!(
        !(amd && cfg!(feature = "cuda")),
        "Select either ROCm or CUDA"
    );
    assert_eq!(
        env::var("CARGO_CFG_TARGET_OS").as_deref(),
        Ok("linux"),
        "PhysLLM HIP builds require Linux. On macOS use ./build_macos.sh."
    );

    let root = PathBuf::from(env::var_os("ROCM_PATH").unwrap_or_else(|| "/opt/rocm".into()))
        .canonicalize()
        .expect("ROCM_PATH must point to an installed HIP SDK");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let hipcc = root.join("bin/hipcc");
    assert!(hipcc.is_file(), "HIP compiler missing: {}", hipcc.display());
    println!("cargo:rerun-if-changed={}", hipcc.display());
    if amd {
        for file in [".info/version", "version.txt"] {
            let path = root.join(file);
            if let Ok(version) = std::fs::read_to_string(&path) {
                println!("cargo:rerun-if-changed={}", path.display());
                println!("cargo:rustc-env=PHYSLLM_ROCM_VERSION={}", version.trim());
                break;
            }
        }
    }

    compile_hip_kernels(&root, &hipcc, &out, amd);
    generate_hip_bindings(&root, &out, amd);

    if amd {
        let lib_dir = env::var_os("ROCM_LIB_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                [root.join("lib"), root.join("lib64")]
                    .into_iter()
                    .find(|dir| dir.join("libamdhip64.so").is_file())
            })
            .expect("HIP runtime development library missing; set ROCM_LIB_DIR to its directory");
        for lib in ["amdhip64", "hipblas"] {
            let file = lib_dir.join(format!("lib{lib}.so"));
            assert!(
                file.is_file(),
                "Missing ROCm development library: {}",
                file.display()
            );
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
    } else {
        let cuda = env::var("CUDA_PATH").unwrap_or_else(|_| "/usr/local/cuda".into());
        println!("cargo:rustc-link-search=native={cuda}/lib64");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cublas");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
fn compile_hip_kernels(root: &Path, hipcc: &Path, out: &Path, amd: bool) {
    let kernel_dir = Path::new("../../kernels");

    // ALL kernels (old + new GPU ops)
    let kernels = [
        "gemm_f16",
        "flash_attention",
        "flash_attention_v2",
        "softmax",
        "rope_embedding",
        "rope_gpu",
        "layer_norm",
        "rms_norm_gpu",
        "kv_cache",
        "kv_cache_update",
        "silu",
        "residual_add",
        "embedding",
        "lm_head",
        "softmax_sample",
        "adam_optimizer",
        "mxfp4_dequant",
        "moe_combine",
        "moe_expert_forward",
        "moe_router",
    ];

    let targets = env::var("PHYSLLM_GPU_ARCHS").unwrap_or_else(|_| {
        if amd {
            "gfx90a,gfx942,gfx950,gfx1100,gfx1200,gfx1201".into()
        } else {
            "sm_70,sm_80,sm_86,sm_89,sm_90".into()
        }
    });
    let mut objects = Vec::new();
    for kernel in kernels {
        let src = kernel_dir.join(format!("{kernel}.hip"));
        let obj = out.join(format!("{kernel}.o"));
        let mut cmd = Command::new(hipcc);
        cmd.env("HIP_PLATFORM", if amd { "amd" } else { "nvidia" });
        if amd {
            cmd.arg(format!("--rocm-path={}", root.display()));
        }
        for target in targets.split(',').map(str::trim) {
            let prefix = if amd { "gfx" } else { "sm_" };
            assert!(
                target.strip_prefix(prefix).is_some_and(|code| {
                    !code.is_empty() && code.bytes().all(|c| c.is_ascii_hexdigit())
                }),
                "Invalid PHYSLLM_GPU_ARCHS target: {target:?}"
            );
            cmd.arg(format!("--offload-arch={target}"));
        }
        cmd.args(["-O3", "-fPIC", "-I"])
            .arg(root.join("include"))
            .arg("-c")
            .arg(&src)
            .arg("-o")
            .arg(&obj);
        run(&mut cmd, kernel);
        objects.push(obj);
    }

    // Publish a fresh archive so stale objects cannot survive a rebuild.
    let archive = out.join("libphysllm_kernels.a");
    let pending = out.join("libphysllm_kernels.pending.a");
    if pending.exists() {
        std::fs::remove_file(&pending).expect("remove incomplete kernel archive");
    }
    run(
        Command::new(env::var_os("AR").unwrap_or_else(|| "ar".into()))
            .arg("rcs")
            .arg(&pending)
            .args(objects),
        "archive HIP kernels",
    );
    std::fs::rename(pending, archive).expect("publish kernel archive");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=physllm_kernels");
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
fn run(command: &mut Command, step: &str) {
    let status = command
        .status()
        .unwrap_or_else(|err| panic!("{step}: {command:?}: {err}"));
    assert!(status.success(), "{step}: {command:?} exited with {status}");
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
fn generate_hip_bindings(root: &Path, out: &Path, amd: bool) {
    let include = root.join("include");
    let header = include.join("hip/hip_runtime_api.h");
    let mut builder = bindgen::Builder::default()
        .header(header.to_str().expect("UTF-8 HIP header path"))
        .clang_arg(format!("-I{}", include.display()))
        .clang_arg(if amd {
            "-D__HIP_PLATFORM_AMD__"
        } else {
            "-D__HIP_PLATFORM_NVIDIA__"
        })
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()));
    if amd {
        // Bindgen loads libclang in-process, so it does not inherit amdclang's
        // resource directory. A standalone Core SDK has its own built-in headers.
        let llvm = root.join("llvm");
        let sdk_libclang = llvm.join("lib");
        let use_sdk_clang = match env::var_os("LIBCLANG_PATH") {
            Some(path) => Path::new(&path)
                .canonicalize()
                .ok()
                .zip(sdk_libclang.canonicalize().ok())
                .is_some_and(|(selected, sdk)| selected == sdk),
            None if sdk_libclang.join("libclang.so").is_file() => {
                env::set_var("LIBCLANG_PATH", &sdk_libclang);
                true
            }
            None => false,
        };
        println!("cargo:rerun-if-env-changed=LIBCLANG_PATH");
        if use_sdk_clang {
            let clang = llvm.join("bin/clang");
            let resource = Command::new(&clang)
                .arg("-print-resource-dir")
                .output()
                .expect("query ROCm clang resource directory");
            assert!(
                resource.status.success(),
                "cannot query {}",
                clang.display()
            );
            let resource = String::from_utf8(resource.stdout).expect("UTF-8 clang resource path");
            builder = builder.clang_args(["-resource-dir", resource.trim()]);
        }
        builder = builder
            .allowlist_function("hip(GetDevicePropertiesR[0-9]+|SetDevice|Stream(Create|Destroy|Synchronize)|GetLastError|RuntimeGetVersion|Malloc|Free|Memcpy|MemGetInfo)");
    } else {
        builder = builder
            .allowlist_function("hip.*")
            .allowlist_type("hip.*")
            .allowlist_var("hip.*");
    }
    builder
        .generate()
        .expect("generate HIP bindings (check HIP headers and libclang)")
        .write_to_file(out.join("hip_bindings.rs"))
        .expect("write HIP bindings");
}
