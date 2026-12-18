# Silica

**Silica** is a clean-room, bare-metal UEFI bootloader and Ring 0 dynamic binary translation (DBT) runtime written in `#![no_std]` Rust (`Silica.efi`).

It runs foreign-ISA operating systems directly on x86_64 PCs **with no host OS and no hypervisor** — translating guest instructions in Ring 0, enforcing guest page tables directly on the host x86_64 hardware MMU, and bridging bare-metal hardware devices (GPU, NVMe, NIC, input, power) into the guest.

> **Vision**: Starting with Apple Silicon (`arm64e`) macOS, Silica is designed as a modular bare-metal multi-ISA & multi-OS silicon layer — extending toward **ARM64 Linux**, **Windows on ARM (WoA)**, and **RISC-V** guests on commodity x86_64 hardware.

---

## Highlights

- **Bare-Metal Ring 0 DBT (`crates/dbt-arm64e`)**
  - Dynamic Arm64e → x86_64 basic-block JIT with direct block chaining, 1024-entry L1 indirect branch cache, and runtime CPUID + `XGETBV(0)` host ISA acceleration:
    - **x86-64-v3**: `BMI1` (`ANDN`), `BMI2` (`SHLX`/`SHRX`/`SARX`/`RORX`/`BZHI`), `FMA3` (single-rounding scalar & vector FMA), `F16C` (HW FP16↔FP32), `LZCNT`, `SSSE3` (`PSHUFB` popcount).
    - **Optional host extensions** (auto-detected with clean software fallback): `AES-NI`, `PCLMULQDQ`, `SHA-NI` (inline SHA-256 & SHA-1), `AVX-VNNI` (`VPDPBUSD` for `SDOT`/`UDOT`), `GFNI` (1-instruction `RBIT`), `CLFLUSHOPT`.
- **Hardware Shadow MMU (`crates/mmu-shadow` & `crates/monitor/src/mmu.rs`)**
  - Translates 16 KiB ARM64 page tables lazily into 4×4 KiB x86_64 shadow PTEs directly on hardware `CR3` with `CR4.PCIDE` / `INVPCID` ASID tagging and SMP bringup.
- **Bare-Metal Intel Arc Xe2 GPU Driver & Clean-Room Shader Compiler (`crates/monitor/src/{intel_xe.rs,xe2_3d.rs}` & `crates/xe2-airc`)**
  - Verified live on real **Intel Arc 130V (`8086:64A0`, Xe2-LPG Lunar Lake)** silicon:
    - Phase 1: Forcewake, PAT/MOCS, GuC firmware boot & HWCONFIG.
    - Phase 2: 5-level PPGTT, `BCS0` hardware blitter (`XY_FAST_COPY_BLT` / `XY_FAST_COLOR_BLT`).
    - Phase 3: `RCS0` 3D pipeline (`BGRA8`, 10-bit `BGR10A2`, textured quads, alpha blending, `A8` glyphs).
    - Phase 4: Clean-room `#![no_std]` Apple AIR (`MTLB` / LLVM bitcode) → Intel Xe2 EU 128-bit ISA shader compiler (`crates/xe2-airc`), verified via Intel IGA round-trips and real Xe2 silicon execution.
- **Standalone UEFI Bootloader & USB Live Mode (`crates/boot-uefi`, `scripts/mk-usb-img.sh`)**
  - Zero-SSD-touch USB Live RAM-disk boot mode, OpenCore-inspired `config.toml` kernel patching, and a 3-second GPU & TrackPoint Fast-Test mode (`[SPACE]` / `[G]` at boot).

---

## Workspace Crates

| Crate | Purpose |
|---|---|
| `crates/boot-uefi` | Standalone `x86_64-unknown-uefi` bootloader (`Silica.efi` → `BOOTX64.EFI`) |
| `crates/monitor` | Ring 0 bare-metal monitor, shadow MMU, SMP, NVMe, VirtIO/PVG, PS/2 TrackPoint, Intel Xe2 GPU driver |
| `crates/dbt-arm64e` | `#![no_std]` Arm64e → x86_64 dynamic binary translator, runtime `HostIsa` detector, inline SIMD/Crypto/FP emitters |
| `crates/mmu-shadow` | ARM64 16 KiB ↔ x86_64 4 KiB hardware shadow page-table walker |
| `crates/macho-adt` | Mach-O (`MH_FILESET`) loader, Apple DeviceTree (ADT) builder/parser, OpenCore-style `config.toml` patcher |
| `crates/xe2-airc` | Clean-room `#![no_std]` Apple AIR (`MTLB` + LLVM bitcode) → Intel Xe2 EU ISA shader compiler |

---

## Documentation

- [Architecture Design](docs/architecture.md)
- [Pluggable HAL & Dynamic Kext Injection Roadmap](docs/hal-architecture.md)
- [Near-Native JIT & Performance Roadmap](docs/performance-roadmap.md)
- [Intel Arc 130V (Xe2) Bare-Metal Validation Report](docs/xe2-validation.md)

---

## Building & Testing

### Host Unit Tests
```bash
cargo test -p dbt-arm64e -p mmu-shadow -p macho-adt -p xe2-airc -p monitor
```

### UEFI Binary (`BOOTX64.EFI`)
Requires nightly Rust with `rust-src` for `-Z build-std=core`:
```bash
bash scripts/build-uefi.sh
```

### QEMU/OVMF Smoke Test
```bash
SMP=1 TIMEOUT_SECS=20 bash scripts/run-ovmf.sh
```

---

## Legal & Clean-Room Notice

- All source code in this repository is **100% clean-room** and licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**.
- **No proprietary OS images, kernelcaches, firmware blobs, or copyrighted vendor binaries are included** in this repository. Users must supply their own lawfully obtained OS images and hardware firmware files on their local ESP.

## License

Copyright (C) 2026 Silica Contributors.

Licensed under the [GNU Affero General Public License v3.0 or later](LICENSE) (`AGPL-3.0-or-later`).
