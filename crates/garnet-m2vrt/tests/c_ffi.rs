//! Integration test that builds and runs `tests/ffi_roundtrip.c` with Clang C11 + ASan + UBSan
//! linked against `libgarnet_m2vrt.a` (or `libgarnet_m2vrt.so`).

use std::path::{Path, PathBuf};
use std::process::Command;

fn locate_staticlib(crate_dir: &Path) -> PathBuf {
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate_dir.join("../..").join("target"));
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    let candidate = target_dir.join(profile).join("libgarnet_m2vrt.a");
    if candidate.is_file() {
        return candidate;
    }
    // Ensure the staticlib is built in the current profile.
    let status = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()))
        .args(["build", "-p", "garnet-m2vrt", "--lib"])
        .current_dir(crate_dir.join("../.."))
        .status()
        .expect("invoke cargo build -p garnet-m2vrt --lib");
    assert!(status.success(), "building libgarnet_m2vrt.a failed");
    assert!(
        candidate.is_file(),
        "expected staticlib at {}",
        candidate.display()
    );
    candidate
}

#[test]
fn c11_asan_ubsan_ffi_roundtrip() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let staticlib = locate_staticlib(&crate_dir);
    let c_src = crate_dir.join("tests/ffi_roundtrip.c");
    let out_bin = std::env::temp_dir().join(format!(
        "garnet_m2vrt_ffi_roundtrip_{}",
        std::process::id()
    ));

    let cc = std::env::var("CC").unwrap_or_else(|_| "clang".into());
    let compile = Command::new(&cc)
        .arg("-std=c11")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg("-O1")
        .arg("-g")
        .arg("-fsanitize=address,undefined")
        .arg("-fno-sanitize-recover=all")
        .arg("-I")
        .arg(&crate_dir)
        .arg(&c_src)
        .arg(&staticlib)
        .arg("-lpthread")
        .arg("-ldl")
        .arg("-lm")
        .arg("-o")
        .arg(&out_bin)
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn {cc}: {e}"));
    assert!(
        compile.status.success(),
        "C11 ASan+UBSan compile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&compile.stdout),
        String::from_utf8_lossy(&compile.stderr),
    );

    let run = Command::new(&out_bin)
        .env("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        .env("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", out_bin.display()));
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        run.status.success(),
        "C11 ASan+UBSan roundtrip failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr),
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        stdout.contains("ALL PASS"),
        "unexpected C test stdout: {stdout}"
    );
}
