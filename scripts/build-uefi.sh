#!/usr/bin/env bash
set -euo pipefail

# Build Silica.efi -> target/esp/EFI/BOOT/BOOTX64.EFI.
# Pass `--demo` to (re)generate the synthetic test kernelcache and demo config.toml;
# otherwise, existing real IPSW kernelcache/config.toml on target/esp are preserved!

RUST_TOOLCHAIN="${RUST_TOOLCHAIN:-/nix/store/r2mglw76g6d2q3jni9j6m6dhqa7zvjkg-rust-default-1.102.0-nightly-2026-12-08}"
CC_DIR=$(ls -d /nix/store/*-gcc-wrapper-*/bin 2>/dev/null | head -n 1 || true)
export PATH="$RUST_TOOLCHAIN/bin:${CC_DIR:+$CC_DIR:}$PATH"

RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=/BASE:0x10000000" cargo build \
  -p boot-uefi \
  --release \
  --target x86_64-unknown-uefi \
  -Z build-std=core \
  -Z build-std-features=compiler-builtins-mem

mkdir -p target/esp/EFI/BOOT target/esp/EFI/Silica
cp target/x86_64-unknown-uefi/release/Silica.efi target/esp/EFI/BOOT/BOOTX64.EFI

if [ "${1:-}" = "--demo" ] || { [ ! -f target/esp/EFI/Silica/kernelcache ] && [ ! -f target/esp/EFI/HackedSilicon/kernelcache ]; }; then
  python3 scripts/mk-test-kernelcache.py target/esp/EFI/Silica/kernelcache
  cat > target/esp/EFI/Silica/config.toml << 'EOF'
# Silica — Demo configuration (auto-generated)
boot_args = "-v serial=3 debug=0x8 keepsyms=1"

# Live binary kernel patch demo: patches "OK!" (4f4b21) -> "OC!" (4f4321) in demo kernelcache
[[patch]]
find = "4f4b21"
replace = "4f4321"
enabled = true

[[kext]]
path = "\EFI\Silica\Kexts\DirectPCIeBridge.kext"
enabled = true
EOF
  echo "Built target/esp/EFI/BOOT/BOOTX64.EFI + demo kernelcache + config.toml"
else
  echo "Built target/esp/EFI/BOOT/BOOTX64.EFI (preserved existing kernelcache/config.toml)"
fi
