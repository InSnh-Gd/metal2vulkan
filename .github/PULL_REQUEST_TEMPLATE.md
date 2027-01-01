## Summary

State what changed and the structural or ABI reason behind it.

## Verification

List the exact commands and target suites executed (for example `cargo test -p metal2vulkan --lib`, `cargo test -p garnet-m2vrt`, `spirv-val`, `cargo doc`). Separate offline checks from unverified hardware or host platforms.

## Checklist

- [ ] Targets `garnet-v030-runtime` with a linear commit history (rebased, no merge commits)
- [ ] Bumps `SEMANTICS_VERSION` when translation or compilation outcomes change
- [ ] Passes `rustfmt`, `clippy`, `refusal_surface.py --check`, and `cargo doc` (`-D warnings`)
- [ ] Contains no private local paths, internal planning tags, or AI attribution trailers (`Co-Authored-By`, `Assisted-by`, etc.)
