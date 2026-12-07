use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const OPENBLAS_DIR: &str = "../../../OpenBLAS-0.3.34-x64";

fn main() {
    tauri_build::build();

    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let openblas = manifest.join(OPENBLAS_DIR);
    let lib_dir = openblas.join("lib");
    let bin_dir = openblas.join("bin");
    let import_lib = lib_dir.join("libopenblas.lib");
    let dll = bin_dir.join("libopenblas.dll");

    println!("cargo:rerun-if-changed={}", import_lib.display());
    println!("cargo:rerun-if-changed={}", dll.display());

    assert!(
        import_lib.exists(),
        "OpenBLAS import library not found: {}",
        import_lib.display()
    );

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=openblas");

    // Windows loads DLLs from the executable directory; keep the dev/test
    // binaries and the Tauri app self-contained.
    if let Ok(out_dir) = env::var("OUT_DIR") {
        if let Some(profile_dir) = Path::new(&out_dir).ancestors().nth(3) {
            for target in [
                profile_dir.to_path_buf(),
                profile_dir.join("deps"),
                profile_dir.join("examples"),
            ] {
                if target.exists() {
                    let _ = fs::copy(&dll, target.join("libopenblas.dll"));
                }
            }
        }
    }
}
