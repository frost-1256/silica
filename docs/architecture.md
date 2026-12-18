# Silica — Architecture Design Document

## 1. Vision & Design Principles

**Silica** is a bare-metal UEFI bootloader and Ring 0 dynamic/ahead-of-time binary translation runtime (`Silica.efi`) designed to boot and run non-native ISA operating systems (starting with Apple Silicon `arm64e` macOS, and expanding toward ARM64 Linux, Windows on ARM, and RISC-V) directly on x86_64 PCs with **minimal overhead** and **no hypervisor / host OS / virtualization layer** (similar in spirit to OpenCore + Transmeta Code Morphing Software).

### Core Design Decisions

| Area | Decision | Rationale |
| :--- | :--- | :--- |
| **Execution Model** | Bare-metal Ring 0 Resident Monitor (no host OS, no VMX/SVM) | Eliminates VM-exit overhead, host OS scheduler jitter, and double memory management. |
| **Binary Translation** | Hybrid DBT (tiered JIT) + Persistent AOT Cache (`kernelcache` / `dyld_shared_cache`) | Immediate boot & dynamic code support via DBT, near-native steady-state speed via AOT cache. |
| **Target OS / Bringup** | Final target: retail IPSW `arm64e` macOS. Phase 1 bringup: open-source XNU / unencrypted kernelcache + `vma2`-style ADT. | Enables rapid serial/framebuffer bringup before tackling retail IMG4/APFS/opaque kexts. |
| **Hardware Abstraction** | Pure Direct Hardware (OpenCore-style): Monitor handles only CPU ISA, MMU, and minimal interrupt/timer bridging. PC hardware (PCIe, NVMe, USB, ACPI, GPU) is accessed directly by macOS via custom kexts & ADT patches. | Zero device emulation overhead; leverages real PC hardware at native bus speed. |
| **Arm64e Extensions** | Fast-stub PAC (lightweight upper-bit tagging/canonicalization, skipping QARMA) + minimal compatibility stubs for SPRR/GXF/PPL. | Avoids 30–100 cycle software cryptographic overhead per function call/indirect branch. |
| **MMU & Page Size** | Hardware Shadow Paging (`CR3` + `PCID`): 16KB guest pages (`ARM64_16K`) mapped as 4×4KB x86_64 PTEs; `#PF` lazy sync. | Guest `LDR`/`STR` compiles directly to native x86_64 `mov` instructions with zero SoftMMU lookup overhead. |
| **Host CPU Baseline** | `x86-64-v3` (AVX2, BMI1/2, FMA, PCID, FSGSBASE) + runtime AVX-512 fast-path (32 ZMM registers for 1-to-1 NEON mapping). | Covers Haswell/Zen+ PCs while unlocking zero-spill NEON on AVX-512 CPUs. |
| **Bootloader Architecture** | Standalone `no_std` Rust UEFI binary (`Silica.efi`), loosely coupled so it can boot directly or be chainloaded from OpenCore. | Clean separation from EDK2 while staying compatible with existing OpenCore setups. |
| **Implementation Stack** | Rust (`no_std` + inline x86_64 `asm!`), Cargo workspace. | Host-testable DBT/MMU/Mach-O crates + zero-cost bare-metal UEFI output. |

---

## 2. System Architecture Overview

```
+-------------------------------------------------------------------------+
|                    Guest macOS (arm64e Mach-O / XNU)                    |
|  +-------------------------------+   +-------------------------------+  |
|  | EL0 Userspace (Ring 3 x86_64) |   | EL1 XNU Kernel + Custom Kexts |  |
|  |  - dyld_shared_cache (AOT/JIT)|   |  - Direct PCIe/NVMe/xHCI/GPU  |  |
|  |  - Native-speed TSO memory    |   |  - Patched Apple DeviceTree   |  |
|  +---------------+---------------+   +---------------+---------------+  |
+------------------|-----------------------------------|------------------+
                   | (SVC / #PF / IRQ)                 | (MSR/MRS / #PF / IRQ)
+------------------v-----------------------------------v------------------+
|               Silica Bare-Metal Ring 0 Monitor (x86_64)                 |
|  +------------------+  +-------------------+  +----------------------+  |
|  | Arm64e -> x86_64 |  | Hardware Shadow   |  | Minimal Platform     |  |
|  | Hybrid DBT + AOT |  | MMU (CR3 + PCID)  |  | Glue                 |  |
|  |  - Tier 0/1 JIT  |  |  - 16KB -> 4x4KB  |  |  - APIC <-> GIC/AIC  |  |
|  |  - Block Chaining|  |  - Lazy #PF Sync  |  |  - TSC <-> CNTVCT    |  |
|  |  - Fast-stub PAC |  |  - ASID -> PCID   |  |  - Serial / GOP FB   |  |
|  +------------------+  +-------------------+  +----------------------+  |
+-------------------------------------------------------------------------+
|                  Bare-Metal x86_64 PC Hardware (UEFI)                   |
|        x86-64-v3/v4 CPU | APIC | TSC | PCIe | NVMe | xHCI | GPU         |
+-------------------------------------------------------------------------+
```

---

## 3. Core Subsystems

### 3.1 UEFI Loader (`crates/boot-uefi`)
1. Initializes UEFI console, serial (COM1 `0x3F8`), and GOP linear framebuffer.
2. Reads configuration (`config.toml` / future `config.plist`), loads kernelcache (IMG4/IM4P or raw Mach-O), patches/injects kexts, and constructs/patches the Apple DeviceTree (ADT).
3. Acquires the UEFI memory map and calls `ExitBootServices`.
4. Switches to the Monitor's own GDT, IDT, 4-level/5-level x86_64 page tables, and per-CPU `GS` state (`WRGSBASE`).
5. Hands control to `monitor::boot_guest(...)`.

### 3.2 Arm64e → x86_64 Hybrid DBT Engine (`crates/dbt-arm64e`)
- **vCPU Context (`CpuState`)**:
  - Anchored via `RBP` (or `GS`-relative) in translated code for single-instruction memory access to spilled registers.
  - **Hot Register Mapping (x86-64-v3)**:
    - `RBP`: pointer to `CpuState`
    - `RSP`: host/monitor stack (guest `SP_EL0`/`SP_EL1` stored in `CpuState` or cached in a dedicated GPR within a basic block)
    - `RAX, RCX, RDX, RBX, RSI, RDI, R8..R15`: dynamically allocated per basic block / trace to hot ARM64 registers (`X0`–`X30`, `SP`).
    - On AVX-512 CPUs: `ZMM0`–`ZMM31` map 1-to-1 to ARM64 `V0`–`V31`.
- **Memory Ordering (TSO Advantage)**:
  - Apple Silicon macOS runs in TSO or ARM64 weak memory ordering; x86_64 is natively TSO (strictly stronger than ARM64 weak ordering).
  - Therefore `DMB ISH`, `LDAR`, `STLR` largely compile to plain `mov` (with `MFENCE` only where store-load ordering is strictly required, e.g., `DMB SY` / `DSB`).
- **Fast-Stub PAC (`arm64e`)**:
  - `PACIA`/`PACIB`/`PACDA`/`PACDB`: write a lightweight deterministic tag into top bits (or canonicalize), skipping QARMA.
  - `AUTIA`/`AUTIB`/`AUTDA`/`AUTDB`/`XPACI`/`XPACD`: strip/sign-extend bits 48..63 back to canonical 64-bit address in 1–2 x86_64 instructions (`SAR`/`SHL` or `AND`/`OR`).
  - `BLRAA`/`BLRAB`/`RETAA`/`RETAB`: strip + indirect jump/return.
- **Tiered Execution**:
  - **Tier 0 (Baseline Block JIT)**: Decodes one ARM64 basic block, emits tight x86_64 machine code directly into the Ring 0 executable code cache, patches direct branches (block chaining) to avoid monitor round-trips.
  - **Tier 1 (Trace / Optimizing JIT & AOT Cache)**: Hot blocks/functions are promoted to register-allocated traces with dead-flag elimination (`NZCV` computed only when live), and persisted to disk as AOT segments for `kernelcache` and `dyld_shared_cache`.

### 3.3 Hardware Shadow MMU (`crates/mmu-shadow`)
- Guest ARM64 uses 16KB granules (`47`-bit VA per TTBR0/TTBR1, 3-level or 4-level translation).
- Host x86_64 uses 4KB granules (4-level PML4).
- **16KB → 4×4KB Mapping**: Each valid guest 16KB leaf PTE (`PA`, `AP`, `UXN/PXN`, `AttrIndx`) is materialized into 4 contiguous x86_64 4KB PTEs (`PA + 0x0000`, `PA + 0x1000`, `PA + 0x2000`, `PA + 0x3000`).
- **Lazy Synchronization**:
  - Guest writes to `TTBR0_EL1` / `TTBR1_EL1` select/allocate a shadow `CR3` + `PCID` (12-bit PCID mapped from ARM64 ASID).
  - `TLBI` instructions invalidate corresponding shadow PTEs + `INVPCID`.
  - `#PF` handler checks whether the faulting VA is valid in guest ARM64 tables: if yes, populates the 4×4KB shadow PTEs and resumes; if no, injects an ARM64 Data/Instruction Abort into guest `VBAR_EL1`.
- **Direct MMIO Passthrough**: Device-memory PTEs (`AttrIndx` = Device-nGnRnE) map directly to x86_64 UC/WC physical MMIO addresses so macOS kexts hit real PCIe BARs at native speed.

### 3.4 Mach-O / IMG4 / Apple DeviceTree Loader (`crates/macho-adt`)
- Parses 64-bit Mach-O (`MH_MAGIC_64`, `CPU_TYPE_ARM64`, `MH_FILESET` kernelcaches) and IMG4/IM4P containers.
- Builds and patches Apple DeviceTree (`ADT`) nodes (`cpus`, `arm-io`, `chosen`, `memory-map`, PCIe/ACPI bridges) and constructs XNU `arm64` `boot_args` (including UEFI GOP framebuffer info).

### 3.5 Minimal Platform Glue (`crates/monitor`)
- **Timers**: Maps ARM64 Generic Timer (`CNTVCT_EL0`, `CNTFRQ_EL0`, `CNTV_TVAL_EL0`, `CNTV_CTL_EL0`) directly to x86_64 `RDTSCP` (calibrated against LAPIC/HPET) and LAPIC TSC-Deadline timer.
- **Interrupts**: Translates x86_64 LAPIC/IOAPIC/MSI vectors into ARM64 IRQ delivery (`VBAR_EL1 + 0x280` / `0x480`) with minimal GIC/AIC register emulation.
- **Console**: Maps early serial/debug output (PL011 UART / Apple UART MMIO) directly to PC COM1 (`0x3F8`) and UEFI GOP framebuffer.

---

## 4. Phased Roadmap

- **Phase 0 (Vertical Slice — Current Milestone)**:
  - Cargo workspace, `Silica.efi` UEFI boot, COM1 serial + GOP init, `ExitBootServices`, Ring 0 GDT/IDT/Shadow Paging bootstrap, baseline Arm64e→x86_64 DBT executing an embedded Arm64e payload on bare-metal x86_64 (verified in QEMU/OVMF + host `cargo test`).
- **Phase 1 (XNU Early Boot)**:
  - Full `boot_args` + synthetic `vma2`-style ADT + Mach-O `arm64e` kernelcache loader.
  - Expand Arm64e decoder/JIT to cover XNU early boot (`start.s`, `arm_init`, `kernel_bootstrap`, `kprintf` serial output).
  - Shadow MMU live `TTBR0`/`TTBR1` switching & `#PF` lazy sync.
- **Phase 2 (SMP, Userspace EL0 & Direct Hardware)**:
  - Multi-core bringup (INIT-SIPI-SIPI, per-CPU `GS`, IPIs).
  - Ring 3 EL0 execution, `SVC` fast-path, `dyld_shared_cache` execution.
  - Direct PCIe passthrough (NVMe, xHCI) + OpenCore-style kext injection & ADT patches.
- **Phase 3 (Performance & Retail macOS)**:
  - Tier 1 optimizing trace JIT + persistent AOT cache.
  - AVX-512 32-register NEON fast-path.
  - Retail IPSW IMG4/APFS boot & GPU/Metal driver strategy.
