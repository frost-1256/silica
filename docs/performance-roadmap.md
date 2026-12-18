# Silica — Near-Native Performance & JIT Optimization Roadmap

Goal: Drive bare-metal Arm64e macOS 15.5 on x86_64 (no hypervisor, Ring 0 DBT + Hardware Shadow MMU) toward **40–60% of native speed** and **15–45s boot-to-desktop GUI**.

---

## Tier 1 — Highest Speedup / Immediate ROI (Target: 3–5x overall speedup)

1. **Conditional Branch & Indirect Branch Chaining (`crates/dbt-arm64e/src/jit.rs`, `cache.rs`)**
   - Currently only unconditional `B` / `BL` have a single `ChainSite`; `B.cond`, `CBZ`, `CBNZ`, `TBZ`, `TBNZ`, `RET`, `BR`, `BLR` always exit back to the Rust dispatcher.
   - Add dual-target `ChainSite`s for conditional branches (patch both taken & fallthrough edges) and an inline host-code indirect-branch hash/return-address cache (`RET`/`BR`) so hot loops and call/return chains never leave translated x86_64 code.
   - Add a lightweight periodic preemption/IRQ countdown inside chained loops (e.g., decrement a register/counter on backward branches) so timer FIQ and VSync/device IRQs never starve.

2. **Eliminate Per-Memory-Op PC Stores (`crates/dbt-arm64e/src/jit.rs`, `crates/monitor/src/idt.rs`)**
   - Currently every load/store emits `mov r11, cur_pc; mov [rbx + OFF_PC], r11` (~14–18 bytes + 2 uops per memory op).
   - Replace with a compact per-block `(host_rip_off -> guest_pc_off)` side table consulted only on `#PF` / `#GP` exceptions.

3. **Block-Local GPR & Lazy NZCV Register Allocation (`crates/dbt-arm64e/src/jit.rs`)**
   - Currently every ARM64 ALU/memory instruction reloads operands from `CpuState` memory (`[rbx + off]`) and writes results back immediately; `capture_nzcv` emits ~16 instructions per flag-setting op.
   - Cache hot guest GPRs (e.g. `X0–X7`, `SP`, `FP`, `LR`) in host callee-saved/free GPRs (`R8–R15`, `R12–R15`, `RBP`) across each basic block/trace with dirty-bit writeback on block exit.
   - Keep `NZCV` lazily in host `RFLAGS` / a single host register, materializing only when read by `MRS NZCV` or complex conditions.

4. **Inline Scalar FP, Remaining NEON, and Hardware Crypto (`jit.rs`, `fp.rs`, `crypto.rs`, `x64_asm.rs`)**
   - Currently scalar FP (`FADD`/`FMUL`/`FDIV`/`FSQRT`/`FCMP`/`FCVT`/`FMADD`), remaining NEON integer/FP ops, and all `AES`/`PMULL`/`SHA1`/`SHA256` call out to Rust helpers (clobbering all caller-saved regs).
   - Already done: NEON `VecFpThreeSame`, `VecFpTwoReg` (`FSQRT`), `VecMul`, `VecMinMax`, `Xar`, and `ISB`/`DMB LD`/`DMB ST` NOP.
   - Next:
     - Inline scalar FP via SSE2/SSE4.1/FMA (`addss/sd`, `mulss/sd`, `divss/sd`, `sqrtss/sd`, `ucomiss/sd`, `roundss/sd`, `vfmadd*`).
     - Inline `AES` (`AESE`/`AESD`/`AESMC`/`AESIMC`) via `AES-NI` + `PMULL` via `PCLMULQDQ` + `SHA1`/`SHA256` via `SHA-NI` (with CPUID gating).
     - Add SSE4.1 / AVX2 / BMI1 / BMI2 encoders in `x64_asm.rs` (`lea`, `add/sub/cmp r, imm32`, `movsxd`, `pmin*/pmax*`, `pmovsx*`, `shlx/shrx/rorx/bzhi/andn`).
     - Make PAC strip (`BRAA`/`BLRAA`/`RETAA`/`XPAC*`) branchless.

5. **Dynamic ASID Shadow Slots (64–128 Slots) & Shrink `BOOTX64.EFI` (`crates/monitor/src/mmu.rs`, `crates/boot-uefi/src/main.rs`)**
   - Currently `USER_SLOTS = 16` sits in static `.data` (~113 MB `BOOTX64.EFI`!), causing LRU thrashing and 1.6M+ `#PF` refaults across 50+ macOS daemons.
   - Allocate `UserAsidSlot` tables dynamically via UEFI `AllocatePages` below 4 GiB: shrinks `BOOTX64.EFI` from **113 MB → < 1 MB** (instant UEFI load) and expands active ASIDs to **64–128 slots** (eliminating context-switch `#PF` storms).

---

## Tier 2 — Dispatch, Cache, MMIO & Storage Optimizations

6. **O(1) `BlockCache` Invalidation & Assembly Fast-Path Dispatcher (`cache.rs`, `lib.rs`)**
   - Replace 65,536-slot linear scans on `TLBI` / `invalidate_asid` / `invalidate_user_page` with per-ASID generation epochs and a compact 2-way set-associative lookup table (fitting in L2 cache).
   - Add a tiny assembly direct-dispatch stub so non-chained indirect jumps resolve without re-entering Rust.

7. **Fast `#PF` / MMIO Path & Precise `TLBI` (`idt.rs`, `mmu.rs`)**
   - Avoid unnecessary 4× `invlpg` on fresh (previously not-present) 16KB shadow mappings.
   - Pre-cache `device_attr_mask` when `MAIR_EL1` changes instead of recomputing on every page walk.
   - Fast-path known MMIO pages (GIC, UART, VirtIO, PV-GPU) without full 4-level guest walks on every access.

8. **NVMe Multi-Block PRP DMA & Queue Depth (`crates/monitor/src/nvme.rs`, `virtio_blk.rs`)**
   - Replace synchronous single-command 4 KiB bounce-buffer polling (`mfence` spin) with multi-sector PRP List DMA and deeper submission/completion queues (4–16x throughput for APFS / LaunchServices / dyld loading).

9. **Multi-Core SMP Scaling (4–8 vCPUs + Shared CodeCache) (`smp.rs`, `mmu.rs`, `lib.rs`)**
   - Resolve the rare `vm_page_reactivate_local` SMP race (verify per-VA TLB shootdown, `excl_addr` reservation clearing, and atomic ordering).
   - Scale `MAX_CPUS` from 2 → 4–8 with a shared translated code cache and per-CPU shootdown mailboxes for 3–5x parallel daemon startup & multi-core workloads.

---

## Tier 3 — Display, Graphics & OS-Level Boot Speed

10. **Display / GPU & Idle Efficiency (`pv_gpu.rs`, `fb.rs`, `lib.rs`)**
    - AVX2/SSE2 vectorized framebuffer blits & dirty-rect tracking for `SWAP`.
    - Replace `WFI` busy-spin with host `pause` / timer-deadline sleep when idle.
    - Future: Host GPU / Vulkan backend for `AppleParavirtGPU` `VCh 12` Metal command streams (`APVKernelCommandExecIndirect`).

11. **Persistent Data Volume (Full macOS vs Ephemeral BaseSystem)**
    - Ephemeral `tmpfs` `/var` forces `lsd` (LaunchServices) to re-index every `.app` bundle on every boot (~45s guest CPU). A persistent APFS Data volume caches the LaunchServices DB and dyld/preboot metadata across boots.
