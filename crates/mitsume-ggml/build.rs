use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let cpp_dir = manifest_dir.join("cpp");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let build_dir = out_dir.join("cmake_build");

    println!("cargo:rerun-if-changed={}", cpp_dir.join("CMakeLists.txt").display());
    println!("cargo:rerun-if-changed={}", cpp_dir.join("mitsume_ggml.h").display());
    println!("cargo:rerun-if-changed={}", cpp_dir.join("ggml_common.hpp").display());
    println!("cargo:rerun-if-changed={}", cpp_dir.join("cpu_kernels.hpp").display());
    println!("cargo:rerun-if-changed={}", cpp_dir.join("ggml_pruner.cpp").display());
    println!("cargo:rerun-if-changed={}", cpp_dir.join("ggml_charlm.cpp").display());
    println!("cargo:rerun-if-changed={}", cpp_dir.join("direct_charlm_sme2.hpp").display());
    println!("cargo:rerun-if-env-changed=MITSUME_GGML_METAL");
    println!("cargo:rerun-if-env-changed=MITSUME_GGML_CUDA");
    println!("cargo:rerun-if-env-changed=MITSUME_GGML_VULKAN");
    println!("cargo:rerun-if-env-changed=IPHONEOS_DEPLOYMENT_TARGET");
    println!("cargo:rerun-if-env-changed=ANDROID_NDK_HOME");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let enable_metal = env::var("CARGO_FEATURE_METAL").is_ok()
        || env::var("MITSUME_GGML_METAL").as_deref() == Ok("1")
        || (target_os == "macos" && env::var("MITSUME_GGML_METAL").as_deref() != Ok("0"));
    let enable_cuda = env::var("CARGO_FEATURE_CUDA").is_ok()
        || env::var("MITSUME_GGML_CUDA").as_deref() == Ok("1");
    let enable_vulkan = env::var("CARGO_FEATURE_VULKAN").is_ok()
        || env::var("MITSUME_GGML_VULKAN").as_deref() == Ok("1");

    let mut cfg = Command::new("cmake");
    cfg.arg("-S")
        .arg(&cpp_dir)
        .arg("-B")
        .arg(&build_dir)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .arg(format!("-DMITSUME_GGML_METAL={}", if enable_metal { "ON" } else { "OFF" }))
        .arg(format!("-DMITSUME_GGML_CUDA={}", if enable_cuda { "ON" } else { "OFF" }))
        .arg(format!("-DMITSUME_GGML_VULKAN={}", if enable_vulkan { "ON" } else { "OFF" }));
    if target_os == "ios" {
        // Swift packages and Xcode set the deployment target; 26.0 without one (see CMakeLists.txt).
        let simulator = env::var("CARGO_CFG_TARGET_ABI").as_deref() == Ok("sim");
        let version = env::var("IPHONEOS_DEPLOYMENT_TARGET").unwrap_or_else(|_| "26.0".into());
        cfg.arg("-DCMAKE_SYSTEM_NAME=iOS")
            .arg("-DCMAKE_SYSTEM_PROCESSOR=arm64")
            .arg("-DCMAKE_OSX_ARCHITECTURES=arm64")
            .arg(format!("-DCMAKE_OSX_SYSROOT={}", if simulator { "iphonesimulator" } else { "iphoneos" }))
            .arg(format!("-DCMAKE_OSX_DEPLOYMENT_TARGET={version}"));
    }
    if target_os == "android" {
        let ndk = env::var("ANDROID_NDK_HOME").expect("set ANDROID_NDK_HOME to the directory of the Android NDK");
        let toolchain = PathBuf::from(ndk).join("build/cmake/android.toolchain.cmake");
        assert!(toolchain.is_file(), "no Android NDK in ANDROID_NDK_HOME: {} is missing", toolchain.display());
        cfg.arg(format!("-DCMAKE_TOOLCHAIN_FILE={}", toolchain.display()))
            .arg("-DANDROID_ABI=arm64-v8a")
            .arg("-DANDROID_PLATFORM=android-35");
    }
    if target_os == "windows" && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        // The C runtime Rust links: a mix of the static and the DLL one does not link.
        let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
        let is_static = features.split(',').any(|f| f == "crt-static");
        let runtime = if is_static { "MultiThreaded" } else { "MultiThreadedDLL" };
        cfg.arg(format!("-DCMAKE_MSVC_RUNTIME_LIBRARY={runtime}"));
    }
    if Command::new("ninja").arg("--version").output().is_ok() {
        cfg.arg("-G").arg("Ninja");
    }
    let st = cfg.status().expect("failed to invoke cmake");
    assert!(st.success(), "cmake configure failed");

    let jobs = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let st = Command::new("cmake")
        .arg("--build")
        .arg(&build_dir)
        .arg("--config")
        .arg("Release")
        .arg("--target")
        .arg("mitsume_ggml_bridge")
        .arg("--parallel")
        .arg(jobs.to_string())
        .status()
        .expect("failed to invoke cmake --build");
    assert!(st.success(), "cmake build failed");

    // Search paths for static libs (Ninja puts them directly in build_dir / ggml/src; MSVC/Xcode in Release/)
    let search_dirs = [
        build_dir.clone(),
        build_dir.join("Release"),
        build_dir.join("ggml/src"),
        build_dir.join("ggml/src/Release"),
        build_dir.join("ggml/src/ggml-metal"),
        build_dir.join("ggml/src/ggml-metal/Release"),
        build_dir.join("ggml/src/ggml-cuda"),
        build_dir.join("ggml/src/ggml-cuda/Release"),
        build_dir.join("ggml/src/ggml-vulkan"),
        build_dir.join("ggml/src/ggml-vulkan/Release"),
        build_dir.join("ggml/src/ggml-blas"),
        build_dir.join("ggml/src/ggml-blas/Release"),
        build_dir.join("ggml/src/kleidiai-wrapper"),
        build_dir.join("ggml/src/kleidiai-wrapper/Release"),
        build_dir.join("ggml/src/kleidiai-wrapper/kleidiai"),
        build_dir.join("ggml/src/kleidiai-wrapper/kleidiai/Release"),
        build_dir.join("_deps/kleidiai-build"),
        build_dir.join("_deps/kleidiai-build/Release"),
    ];
    for dir in &search_dirs {
        if dir.exists() {
            println!("cargo:rustc-link-search=native={}", dir.display());
        }
    }

    println!("cargo:rustc-link-lib=static=mitsume_ggml_bridge");
    println!("cargo:rustc-link-lib=static=ggml");
    println!("cargo:rustc-link-lib=static=ggml-base");
    println!("cargo:rustc-link-lib=static=ggml-cpu");
    if search_dirs.iter().any(|d| d.join("libkleidiai.a").exists() || d.join("kleidiai.lib").exists()) {
        println!("cargo:rustc-link-lib=static=kleidiai");
    }

    if enable_metal {
        println!("cargo:rustc-link-lib=static=ggml-metal");
    }
    // ggml-blas is auto-enabled on macOS Accelerate
    if build_dir.join("ggml/src/ggml-blas/libggml-blas.a").exists()
        || build_dir.join("ggml/src/ggml-blas/Release/ggml-blas.lib").exists()
    {
        println!("cargo:rustc-link-lib=static=ggml-blas");
    }
    if enable_cuda {
        println!("cargo:rustc-link-lib=static=ggml-cuda");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cublas");
        println!("cargo:rustc-link-lib=cublasLt");
        println!("cargo:rustc-link-lib=cuda");
    }
    if enable_vulkan {
        println!("cargo:rustc-link-lib=static=ggml-vulkan");
        if target_os == "windows" {
            println!("cargo:rustc-link-lib=vulkan-1");
        } else {
            println!("cargo:rustc-link-lib=vulkan");
        }
    }

    if target_os == "macos" || target_os == "ios" {
        println!("cargo:rustc-link-lib=c++");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=framework=Foundation");
        if enable_metal {
            println!("cargo:rustc-link-lib=framework=Metal");
            println!("cargo:rustc-link-lib=framework=MetalKit");
        }
    } else if target_os == "linux" {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=pthread");
    } else if target_os == "android" {
        // The static one, so that an app needs no libc++_shared.so. The NDK's linker knows where it is; as `static=` rustc
        // would want its directory, which has a static libc too.
        println!("cargo:rustc-link-lib=c++_static");
        println!("cargo:rustc-link-lib=c++abi");
    } else if target_os == "windows" {
        // ggml-cpu reads the CPU's name from the registry.
        println!("cargo:rustc-link-lib=advapi32");
    }
}
