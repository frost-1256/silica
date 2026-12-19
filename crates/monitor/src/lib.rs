#![no_std]

pub mod acpi_arm64;
pub mod cpuid;
pub mod e1000;
pub mod fb;
pub mod fdt;
pub mod idt;
pub mod intel_xe;
pub mod metal_sw;
pub mod mmu;
pub mod nvme;
pub mod pci;
pub mod pe_arm64;
pub mod pv_gpu;
pub mod serial;
pub mod smp;
pub mod uefi_arm64;
pub mod virtio_blk;
pub mod virtio_input;
pub mod virtio_net;

use core::fmt::Write;
use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use cpuid::HostCpuFeatures;
use dbt_arm64e::{BlockCache, CpuState, ExitReason, sysreg};
use macho_adt::{
    AdtBuilder, Arm64BootArgs, MachOImage, inspect_adt, prepare_adt_for_boot_with_maps_smp,
};
use serial::SerialPort;

static mut SYNTHETIC_ADT: [u8; 4096] = [0; 4096];
static mut BLOCK_CACHE: BlockCache<'static, 262144> = BlockCache::empty();
static mut AP_BLOCK_CACHE: BlockCache<'static, 32768> = BlockCache::empty();
static mut GUEST_STACK: [u8; 16 * 1024] = [0; 16 * 1024];
/// Hardware-verified reference `(page_va, page_pa)` of the primary macOS `dyld_shared_cache`
/// (`0x1_8000_0000..0x2_8000_0000`) plus per-ASID state (`0=unknown, 1=primary shared, 2=private/DriverKit`).
static DYLD_REF_VA: AtomicU64 = AtomicU64::new(0);
static DYLD_REF_PA: AtomicU64 = AtomicU64::new(0);
static ASID_DYLD_SHARED: [AtomicU8; 4096] = [const { AtomicU8::new(0) }; 4096];

/// Dynamic physical range of the allocated guest RAM arena (supports real x86_64 PCs
/// where 2 GiB free RAM may live at any address above 4 GiB, not only `0x2_0000_0000`).
static GUEST_RAM_BASE: AtomicU64 = AtomicU64::new(0x2_0000_0000);
static GUEST_RAM_END: AtomicU64 = AtomicU64::new(0x2_8000_0000);
/// Per-SPI active mask for GICv3 INTIDs 64..128 so one un-EOI'd SPI never starves
/// unrelated VirtIO-Input (67/68), VirtIO-Blk, VirtIO-Net, or AppleParavirtGPU (81) IRQs.
static ICC_ACTIVE_SPI_HI: AtomicU64 = AtomicU64::new(0);

/// Selected guest CPU identity profile (configured from UEFI Setup Utility).
/// 0 = Apple M1, 1 = Apple M4, 2 = Cortex-A76, 3 = Neoverse N2, 4 = Snapdragon X
static GUEST_CPU_PROFILE: AtomicU8 = AtomicU8::new(0);
static mut EL0_SVC_RING: [(u64, u64, u64, u64, u64, u64, u64, [u8; 64], u8); 32] =
    [(0, 0, 0, 0, 0, 0, 0, [0; 64], 0); 32];
static mut EL0_SVC_RING_IDX: usize = 0;
static mut EL0_SVC_TOTAL: u64 = 0;

fn read_guest_u16_safe(cpu: &CpuState, va: u64) -> Option<u16> {
    if va == 0 || va >= 0x0000_8000_0000_0000 || (va & 0xFFF) > 0xFFE {
        return None;
    }
    let par = mmu::translate_at(
        va,
        cpu.ttbr0_el1,
        cpu.ttbr1_el1,
        cpu.mair_el1,
        cpu.tcr_el1,
        (cpu.sctlr_el1 & 1) != 0,
    );
    if (par & 1) != 0 {
        return None;
    }
    let pa = (par & 0x0000_FFFF_FFFF_F000) | (va & 0xFFF);
    Some(unsafe { (pa as *const u16).read_unaligned() })
}

fn read_guest_u64_safe(cpu: &CpuState, va: u64) -> Option<u64> {
    if va == 0 || va >= 0x0000_8000_0000_0000 || (va & 0xFFF) > 0xFF8 {
        return None;
    }
    let par = mmu::translate_at(
        va,
        cpu.ttbr0_el1,
        cpu.ttbr1_el1,
        cpu.mair_el1,
        cpu.tcr_el1,
        (cpu.sctlr_el1 & 1) != 0,
    );
    if (par & 1) != 0 {
        return None;
    }
    let pa = (par & 0x0000_FFFF_FFFF_F000) | (va & 0xFFF);
    Some(unsafe { (pa as *const u64).read_unaligned() })
}

fn read_guest_obj_attr_name(cpu: &CpuState, obj_attr_ptr: u64, out: &mut [u8; 64]) -> u8 {
    let Some(ustr_ptr) = read_guest_u64_safe(cpu, obj_attr_ptr.wrapping_add(16)) else {
        return 0;
    };
    let Some(ulen_bytes) = read_guest_u16_safe(cpu, ustr_ptr) else {
        return 0;
    };
    let Some(buf_ptr) = read_guest_u64_safe(cpu, ustr_ptr.wrapping_add(8)) else {
        return 0;
    };
    let ulen = (ulen_bytes as usize) / 2;
    if ulen == 0 {
        return 0;
    }
    let n = ulen.min(64);
    for i in 0..n {
        let Some(ch) = read_guest_u16_safe(cpu, buf_ptr.wrapping_add((i * 2) as u64)) else {
            return i as u8;
        };
        out[i] = if (0x20..=0x7E).contains(&ch) { ch as u8 } else { b'?' };
    }
    n as u8
}

/// Dump the last 32 EL0 syscalls (`SVC`) for diagnosing WoA `0xc000021a` (`smss.exe` exit).
pub fn dump_el0_svc_ring(com: &mut SerialPort) {
    let total = unsafe { EL0_SVC_TOTAL };
    let idx = unsafe { EL0_SVC_RING_IDX };
    let _ = writeln!(com, "[el0-ring] Total EL0 SVCs = {} (last 32):", total);
    let count = (total as usize).min(32);
    for i in 0..count {
        let slot = (idx + 32 - count + i) & 31;
        let (seq, imm, x0, x1, x2, pc, lr, name, nlen) = unsafe { EL0_SVC_RING[slot] };
        let name_str = if nlen > 0 {
            core::str::from_utf8(&name[..nlen as usize]).unwrap_or("")
        } else {
            ""
        };
        if !name_str.is_empty() {
            let _ = writeln!(
                com,
                "[el0-ring]   #{} SVC {:#x} X0={:#x} X1={:#x} X2={:#x} PC={:#x} LR={:#x} \"{}\"",
                seq, imm, x0, x1, x2, pc, lr, name_str
            );
        } else {
            let _ = writeln!(
                com,
                "[el0-ring]   #{} SVC {:#x} X0={:#x} X1={:#x} X2={:#x} PC={:#x} LR={:#x}",
                seq, imm, x0, x1, x2, pc, lr
            );
        }
    }
}
static mut GUEST_HOST_NAME_BUF: [u8; 32] = [0; 32];
static GUEST_HOST_NAME_LEN: AtomicU8 = AtomicU8::new(0);
static mut GUEST_CPU_NAME_BUF: [u8; 32] = [0; 32];
static GUEST_CPU_NAME_LEN: AtomicU8 = AtomicU8::new(0);

/// Configure the guest CPU / platform identity exposed via MIDR_EL1 & Linux DeviceTree.
pub fn set_guest_cpu_profile(profile: u8) {
    GUEST_CPU_PROFILE.store(profile, Ordering::Relaxed);
}

/// Override the guest DeviceTree `/model` string (displayed as `Host:` in fastfetch).
pub fn set_guest_host_name(name: &str) {
    let bytes = name.as_bytes();
    let len = bytes.len().min(31);
    unsafe {
        let buf = &mut *core::ptr::addr_of_mut!(GUEST_HOST_NAME_BUF);
        buf[..len].copy_from_slice(&bytes[..len]);
        buf[len] = 0;
    }
    GUEST_HOST_NAME_LEN.store(len as u8, Ordering::Release);
}

/// Override the guest CPU display string (`silica,cpu-name` in DTB -> `CPU:` in fastfetch).
pub fn set_guest_cpu_name(name: &str) {
    let bytes = name.as_bytes();
    let len = bytes.len().min(31);
    unsafe {
        let buf = &mut *core::ptr::addr_of_mut!(GUEST_CPU_NAME_BUF);
        buf[..len].copy_from_slice(&bytes[..len]);
        buf[len] = 0;
    }
    GUEST_CPU_NAME_LEN.store(len as u8, Ordering::Release);
}

#[inline]
pub fn guest_cpu_midr() -> u64 {
    match GUEST_CPU_PROFILE.load(Ordering::Relaxed) {
        1 => 0x610F_0480, // Apple M4
        2 => 0x413F_D0B1, // ARM Cortex-A76
        3 => 0x410F_D490, // ARM Neoverse N2
        4 => 0x510F_0010, // Qualcomm Oryon (Snapdragon X)
        _ => 0x610F_0220, // Apple M1 Firestorm (default)
    }
}

#[inline]
pub fn guest_model_name() -> &'static str {
    let len = GUEST_HOST_NAME_LEN.load(Ordering::Acquire) as usize;
    if len > 0 && len <= 31 {
        let bytes = unsafe {
            let buf = &*core::ptr::addr_of!(GUEST_HOST_NAME_BUF);
            &buf[..len]
        };
        if let Ok(s) = core::str::from_utf8(bytes) {
            return s;
        }
    }
    match GUEST_CPU_PROFILE.load(Ordering::Relaxed) {
        1 => "Silica VirtualMac (Apple M4)",
        2 => "Silica ARM64 Workstation (Cortex-A76)",
        3 => "Silica ARM64 Server (Neoverse N2)",
        4 => "Silica WoA PC (Snapdragon X)",
        _ => "Silica VirtualMac (Apple M1)",
    }
}

#[inline]
pub fn guest_cpu_name() -> &'static str {
    let len = GUEST_CPU_NAME_LEN.load(Ordering::Acquire) as usize;
    if len > 0 && len <= 31 {
        let bytes = unsafe {
            let buf = &*core::ptr::addr_of!(GUEST_CPU_NAME_BUF);
            &buf[..len]
        };
        if let Ok(s) = core::str::from_utf8(bytes) {
            return s;
        }
    }
    match GUEST_CPU_PROFILE.load(Ordering::Relaxed) {
        1 => "Apple M4",
        2 => "ARM Cortex-A76",
        3 => "ARM Neoverse N2",
        4 => "Snapdragon X",
        _ => "Apple M1",
    }
}

#[inline]
pub fn guest_cpu_compatible() -> &'static str {
    match GUEST_CPU_PROFILE.load(Ordering::Relaxed) {
        1 => "apple,m4",
        2 => "arm,cortex-a76",
        3 => "arm,neoverse-n2",
        4 => "qcom,oryon",
        _ => "apple,firestorm",
    }
}

pub fn set_guest_ram(base: u64, size: u64) {
    GUEST_RAM_BASE.store(base, Ordering::Release);
    GUEST_RAM_END.store(base.saturating_add(size), Ordering::Release);
}

#[inline]
pub fn guest_ram_range() -> (u64, u64) {
    (GUEST_RAM_BASE.load(Ordering::Relaxed), GUEST_RAM_END.load(Ordering::Relaxed))
}

#[inline]
pub fn valid_guest_phys(phys: u64) -> bool {
    let (base, end) = guest_ram_range();
    (phys >= base && phys < end) || (0x4100_0000..0x7800_0000).contains(&phys)
}

#[inline]
pub fn valid_guest_range(phys: u64, len: u64) -> bool {
    if len == 0 {
        return valid_guest_phys(phys);
    }
    let Some(end_pa) = phys.checked_add(len) else {
        return false;
    };
    let (base, end) = guest_ram_range();
    (phys >= base && end_pa <= end) || (phys >= 0x4100_0000 && end_pa <= 0x7800_0000)
}

/// Standalone 3-second Bare-Metal Intel Arc 130V GPU & TrackPoint Fast-Test Mode.
/// Invoked when the user presses SPACE or G during the 2-second UEFI boot menu,
/// completely skipping the 1.5 GB `disk.img` load and macOS boot for rapid GPU iteration.
pub fn run_gpu_fast_test(boot_args: &Arm64BootArgs) -> ! {
    let mut com = SerialPort;
    com.init();
    if boot_args.video.v_base_addr != 0 && boot_args.video.v_width > 0 && boot_args.video.v_height > 0 {
        fb::init(
            boot_args.video.v_base_addr,
            boot_args.video.v_width,
            boot_args.video.v_height,
            boot_args.video.v_row_bytes,
        );
    }
    idt::init();
    mmu::snapshot_uefi_tables();
    cpuid::enable_host_simd();
    let isa = dbt_arm64e::host_isa::detect_and_init();
    smp::init_bsp();
    let _ = writeln!(com, "================================================================");
    let _ = writeln!(com, "  Silica — 3-Second Arc 130V GPU & TrackPoint Fast-Test");
    let _ = writeln!(com, "================================================================");
    let _ = writeln!(
        com,
        "[isa] v3={} bmi1={} bmi2={} fma={} f16c={} aes={} pclmul={} sha={} vnni={} gfni={} clflushopt={}\n",
        isa.has_v3(),
        isa.bmi1,
        isa.bmi2,
        isa.fma,
        isa.f16c,
        isa.aesni,
        isa.pclmulqdq,
        isa.sha_ni,
        isa.avx_vnni,
        isa.gfni,
        isa.clflushopt
    );

    virtio_input::init();
    virtio_input::log_summary();
    let _ = writeln!(com, "");
    let _ = intel_xe::init_ex(true);
    let _ = writeln!(com, "");
    intel_xe::log_summary();
    let _ = writeln!(com, "\n----------------------------------------------------------------");
    let _ = writeln!(com, "  Interactive Hardware Test:");
    let _ = writeln!(com, "  - Move ThinkPad TrackPoint / click buttons -> moves cyan crosshair");
    let _ = writeln!(com, "  - Press [R] or [ESC] -> Instant hardware reboot");
    let _ = writeln!(com, "----------------------------------------------------------------");

    let (fw, fh) = fb::dims();
    let mut cx: i32 = (fw as i32) / 2;
    let mut cy: i32 = ((fh as i32) * 3) / 4;
    let mut prev_x: usize = cx.max(16) as usize;
    let mut prev_y: usize = cy.max(16) as usize;
    let mut drawn = false;
    let mut mouse_events: u32 = 0;

    let draw_crosshair = |x: usize, y: usize, color: u32| {
        if fw > 40 && fh > 40 {
            fb::fill_rect(x.saturating_sub(12), y.saturating_sub(1), 25, 3, color);
            fb::fill_rect(x.saturating_sub(1), y.saturating_sub(12), 3, 25, color);
        }
    };

    if fw > 40 && fh > 40 {
        draw_crosshair(prev_x, prev_y, 0x0000_E5FF);
        drawn = true;
    }

    loop {
        if let Some(ev) = virtio_input::poll_raw_ps2() {
            match ev {
                virtio_input::RawPs2Event::Key { scancode, released } => {
                    if !released {
                        // Scancode 0x13 = 'R', 0x01 = ESC
                        if scancode == 0x13 || scancode == 0x01 {
                            let _ = writeln!(com, "\n[fast-test] Rebooting now...");
                            virtio_input::hardware_reboot();
                        }
                        let _ = writeln!(com, "[kbd] scancode={:#04x}", scancode);
                    }
                }
                virtio_input::RawPs2Event::Mouse { dx, dy, buttons } => {
                    mouse_events += 1;
                    if drawn {
                        draw_crosshair(prev_x, prev_y, 0x000D_1117);
                    }
                    cx = (cx + dx * 2).clamp(20, (fw as i32).saturating_sub(20).max(20));
                    cy = (cy + dy * 2).clamp(20, (fh as i32).saturating_sub(20).max(20));
                    prev_x = cx as usize;
                    prev_y = cy as usize;
                    let col = if (buttons & 1) != 0 {
                        0x00FF_4081 // Left click = pink
                    } else if (buttons & 2) != 0 {
                        0x0076_FF03 // Right click = lime
                    } else if (buttons & 4) != 0 {
                        0x00FF_D600 // Middle click = yellow
                    } else {
                        0x0000_E5FF // Idle = cyan
                    };
                    draw_crosshair(prev_x, prev_y, col);
                    drawn = true;
                    if mouse_events <= 5 || (mouse_events % 40) == 0 || buttons != 0 {
                        let _ = writeln!(
                            com,
                            "[trackpoint] #{} pos=({},{}) d=({},{}) btn={:#x}",
                            mouse_events, prev_x, prev_y, dx, dy, buttons
                        );
                    }
                }
            }
        }
        core::hint::spin_loop();
    }
}

/// Boot a 64-bit Arm64e Mach-O kernel image (both single-segment and `MH_FILESET`
/// retail macOS `vma2` kernelcaches) in Ring 0 bare-metal.
pub fn boot_macho_kernel(
    code_cache: &mut [u8],
    macho_bytes: &[u8],
    kernel_load_arena: &mut [u8],
    external_adt: Option<&[u8]>,
    ramdisk: Option<&[u8]>,
    trustcache: Option<&[u8]>,
    boot_args: &mut Arm64BootArgs,
) -> ! {
    let mut com = SerialPort;
    com.init();
    set_guest_ram(kernel_load_arena.as_ptr() as u64, kernel_load_arena.len() as u64);
    if boot_args.video.v_base_addr != 0 && boot_args.video.v_width > 0 && boot_args.video.v_height > 0 {
        fb::init(
            boot_args.video.v_base_addr,
            boot_args.video.v_width,
            boot_args.video.v_height,
            boot_args.video.v_row_bytes,
        );
    }

    // Install Ring 0 bare-metal IDT (#UD, #DF, #GP, #PF), snapshot UEFI tables into < 2 GiB .bss,
    // and enable host SIMD/XSAVE (XCR0 AVX) before waking AP cores!
    idt::init();
    idt::set_code_cache_range(code_cache.as_ptr() as u64, code_cache.len() as u64);
    mmu::snapshot_uefi_tables();
    cpuid::enable_host_simd();
    let host_isa = dbt_arm64e::host_isa::detect_and_init();
    smp::init_bsp();
    // Initialize bare-metal x86_64 NVMe controller ONLY when not in USB Live RAM-disk mode
    // (guarantees USB Live Boot never resets or writes to the host PC's internal SSD!).
    if virtio_blk::has_ram_disk() {
        let (rd_base, rd_len) = virtio_blk::ram_disk_range();
        let _ = writeln!(
            com,
            "[virtio-blk] USB Live RAM-disk active: {} MiB @ {:#x} (host NVMe untouched)",
            rd_len / (1024 * 1024),
            rd_base
        );
    } else {
        let _ = nvme::init();
    }
    let _ = e1000::init();
    virtio_input::init();
    let _ = intel_xe::init();

    let cur_rsp: u64;
    unsafe { core::arch::asm!("mov {}, rsp", out(reg) cur_rsp, options(nomem, nostack, preserves_flags)); }
    let _ = writeln!(
        com,
        "[mem] monitor_fn={:#x} rsp={:#x} code_cache={:#x}",
        boot_macho_kernel as *const () as u64,
        cur_rsp,
        code_cache.as_ptr() as u64
    );
    let _ = writeln!(com, "\n========================================");
    let _ = writeln!(com, "  Silica — Bare-Metal Ring 0 Monitor");
    let _ = writeln!(com, "  Multi-ISA -> x86_64 (No Hypervisor)");
    let _ = writeln!(com, "========================================");

    let features = HostCpuFeatures::detect();
    let pcid_on = mmu::init_pcid(&features);
    let _ = writeln!(
        com,
        "[cpu] x86-64-v3={} (AVX2={} BMI1={} BMI2={} FMA={} F16C={}) PCID={}(CR4.PCIDE={}) INVPCID={} FSGSBASE={} AVX-512={}",
        host_isa.has_v3(),
        host_isa.avx2,
        host_isa.bmi1,
        host_isa.bmi2,
        host_isa.fma,
        host_isa.f16c,
        features.pcid,
        pcid_on,
        features.invpcid,
        features.fsgsbase,
        features.avx512f
    );
    let _ = writeln!(
        com,
        "[isa] opt: AES-NI={} PCLMUL={} SHA-NI={} AVX-VNNI={} GFNI={} CLFLUSHOPT={} CLWB={}",
        host_isa.aesni,
        host_isa.pclmulqdq,
        host_isa.sha_ni,
        host_isa.avx_vnni,
        host_isa.gfni,
        host_isa.clflushopt,
        host_isa.clwb
    );
    let _ = writeln!(com, "[idt] Ring 0 IDT installed (#UD/#DF/#GP/#PF active)");

    // Use real Apple DeviceTree (`devicetree.adt`) if provided, otherwise synthetic `vma2` ADT
    if let Some(adt) = external_adt {
        boot_args.device_tree_p = adt.as_ptr() as u64;
        boot_args.device_tree_length = adt.len() as u32;
        if let Some(summary) = inspect_adt(adt) {
            if let Some(uart_pa) = summary.uart_phys_base {
                mmu::set_uart_phys_base(uart_pa);
            }
            let _ = writeln!(
                com,
                "[adt] Using real ESP DeviceTree ({} bytes, {} nodes, uart={:?}) GOP={}x{}@{:#x}",
                adt.len(),
                summary.node_count,
                summary.uart_phys_base,
                boot_args.video.v_width,
                boot_args.video.v_height,
                boot_args.video.v_base_addr
            );
        } else {
            let _ = writeln!(
                com,
                "[adt] Using real ESP DeviceTree ({} bytes @ {:#x})",
                adt.len(),
                boot_args.device_tree_p
            );
        }
    } else {
        let adt_buf = unsafe { &mut *core::ptr::addr_of_mut!(SYNTHETIC_ADT) };
        let adt_len = AdtBuilder::build_minimal_vma2(adt_buf, 512 * 1024 * 1024).unwrap_or(0);
        boot_args.device_tree_p = adt_buf.as_ptr() as u64;
        boot_args.device_tree_length = adt_len as u32;
        let _ = writeln!(
            com,
            "[adt] Synthetic vma2 ADT built ({} bytes @ {:#x}), GOP={}x{}@{:#x}",
            adt_len,
            boot_args.device_tree_p,
            boot_args.video.v_width,
            boot_args.video.v_height,
            boot_args.video.v_base_addr
        );
    }
    if boot_args.command_line[0] == 0 {
        boot_args.set_command_line("-v serial=3 debug=0x8");
    }

    // Parse Mach-O kernelcache and lay out all LC_SEGMENT_64 segments into `kernel_load_arena`
    let img = match MachOImage::parse(macho_bytes) {
        Ok(img) => img,
        Err(e) => {
            let _ = writeln!(com, "[macho] Parse error: {:?}", e);
            halt_forever();
        }
    };

    let span = match img.compute_span() {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(com, "[macho] Span error: {:?}", e);
            halt_forever();
        }
    };

    // Match `phys_base % 32MB == span.min_vmaddr % 32MB` so XNU's 32MB L2 block bootstrap
    // mappings land on the exact physical address of every loaded segment!
    let virt_mod_32m = (span.min_vmaddr & 0x01FF_FFFF) as usize;
    let (pre_kernel_arena, load_arena) = if virt_mod_32m + (span.size() as usize) <= kernel_load_arena.len() {
        kernel_load_arena.split_at_mut(virt_mod_32m)
    } else {
        (&mut [][..], kernel_load_arena)
    };

    if let Err(e) = img.load_segments_into(span, load_arena) {
        let _ = writeln!(
            com,
            "[macho] Failed to load segments (need {} bytes, arena {} bytes): {:?}",
            span.size(),
            load_arena.len(),
            e
        );
        halt_forever();
    }

    let entry_vmaddr = match img.entry_pc() {
        Ok(Some(pc)) => pc,
        Ok(None) => {
            let _ = writeln!(com, "[macho] Missing LC_UNIXTHREAD entry point");
            halt_forever();
        }
        Err(e) => {
            let _ = writeln!(com, "[macho] Entry parse error: {:?}", e);
            halt_forever();
        }
    };

    let phys_base = load_arena.as_ptr() as u64;
    let arena_size = load_arena.len() as u64;
    let entry_phys = phys_base + entry_vmaddr.saturating_sub(span.min_vmaddr);

    // Relocate ADT, Arm64BootArgs, optional TrustCache, and optional RAMDisk into 16KB-aligned
    // guest RAM inside `load_arena` right after the loaded Mach-O segments (Apple iBoot layout).
    let adt_off = ((span.size() as usize) + 0x3FFF) & !0x3FFF;
    let adt_slot = 0x20000usize; // 128 KiB reserved for prepared ADT
    let boot_args_off = adt_off + adt_slot;
    let boot_args_size = core::mem::size_of::<Arm64BootArgs>();
    let mut data_cursor = boot_args_off + ((boot_args_size + 0x3FFF) & !0x3FFF);

    let mut tc_map: Option<(u64, u64)> = None;
    if let Some(tc) = trustcache {
        // XNU `arm_vm_init.c` asserts `trustcache_va <= virt_base` (placed BEFORE `phys_base`),
        // and `kern_trustcache.c` expects an 8-byte `[num_caches=1: u32, offset0=8: u32]` header
        // immediately followed by the `trust_cache_module1` payload.
        let total_tc = tc.len() + 8;
        let tc_aligned = (total_tc + 0x3FFF) & !0x3FFF;
        if !tc.is_empty() && pre_kernel_arena.len() >= tc_aligned {
            let tc_start = pre_kernel_arena.len() - tc_aligned;
            pre_kernel_arena[tc_start..tc_start + 4].copy_from_slice(&1u32.to_le_bytes());
            pre_kernel_arena[tc_start + 4..tc_start + 8].copy_from_slice(&8u32.to_le_bytes());
            pre_kernel_arena[tc_start + 8..tc_start + 8 + tc.len()].copy_from_slice(tc);
            let tc_pa = phys_base - (tc_aligned as u64);
            tc_map = Some((tc_pa, total_tc as u64));
            let _ = writeln!(com, "[boot] Relocated TrustCache ({} bytes @ {:#x} < phys_base)", total_tc, tc_pa);
        }
    }

    let mut rd_map: Option<(u64, u64)> = None;
    if let Some(rd) = ramdisk {
        if !rd.is_empty() && data_cursor + rd.len() + 0x4000 <= load_arena.len() {
            load_arena[data_cursor..data_cursor + rd.len()].copy_from_slice(rd);
            let rd_pa = phys_base + (data_cursor as u64);
            rd_map = Some((rd_pa, rd.len() as u64));
            let _ = writeln!(com, "[boot] Relocated RAMDisk ({} bytes @ {:#x})", rd.len(), rd_pa);
            data_cursor = (data_cursor + rd.len() + 0x3FFF) & !0x3FFF;
        }
    }

    let adt_src: &[u8] = if let Some(adt) = external_adt {
        adt
    } else {
        let adt_buf = unsafe { &mut *core::ptr::addr_of_mut!(SYNTHETIC_ADT) };
        let len = AdtBuilder::build_minimal_vma2(adt_buf, arena_size).unwrap_or(0);
        &adt_buf[..len]
    };

    let (dram_base, dram_size) = if let Some((tc_pa, _)) = tc_map {
        (tc_pa, arena_size + (phys_base - tc_pa))
    } else {
        (phys_base, arena_size)
    };

    if boot_args_off <= load_arena.len() {
        let adt_len = prepare_adt_for_boot_with_maps_smp(
            adt_src,
            &mut load_arena[adt_off..boot_args_off],
            dram_base,
            dram_size,
            rd_map,
            tc_map,
            smp::guest_cpu_count(),
        )
        .unwrap_or_else(|| {
            let n = adt_src.len().min(adt_slot);
            load_arena[adt_off..adt_off + n].copy_from_slice(&adt_src[..n]);
            n
        });
        let _ = writeln!(
            com,
            "[adt] Prepared DeviceTree ({} bytes) with chosen/dram-base={:#x} dram-size={:#x}",
            adt_len, dram_base, dram_size
        );
        boot_args.device_tree_p = span.min_vmaddr + (adt_off as u64);
        boot_args.device_tree_length = adt_len as u32;
    }

    let tc_lead = phys_base - dram_base;
    boot_args.virt_base = span.min_vmaddr - tc_lead;
    boot_args.phys_base = dram_base;
    boot_args.mem_size = dram_size;
    boot_args.mem_size_actual = dram_size;
    if boot_args.video.v_width == 0 || boot_args.video.v_height == 0 {
        boot_args.video.v_width = 1024;
        boot_args.video.v_height = 768;
        boot_args.video.v_depth = 32;
        boot_args.video.v_row_bytes = 1024 * 4;
        boot_args.video.v_display = 0; // Text/serial console mode
    }

    let boot_args_phys = if boot_args_off + boot_args_size <= load_arena.len() {
        let dst_ptr = unsafe { load_arena.as_mut_ptr().add(boot_args_off) };
        boot_args.top_of_kernel_data = phys_base + (data_cursor as u64);
        // Disable XNU's legacy boot-framebuffer console/progress meter (`vc_progress_meter`)
        // in the guest copy of `boot_args` so it cannot keep painting a 12x18 `#0D1117`
        // progress pill directly over the AppleParavirtGPU GOP scanout. Silica still mirrors
        // verbose boot logs via `fb::write_byte` until `gui_active`.
        let mut guest_boot_args = *boot_args;
        guest_boot_args.video.v_display = 0;
        guest_boot_args.video.v_base_addr = 0;
        unsafe {
            core::ptr::write_unaligned(dst_ptr as *mut Arm64BootArgs, guest_boot_args);
        }
        dst_ptr as u64
    } else {
        boot_args.top_of_kernel_data = (phys_base + span.size() + 0x3FFF) & !0x3FFF;
        (boot_args as *const Arm64BootArgs) as u64
    };

    let _ = writeln!(
        com,
        "[macho] Loaded arm64e={} fileset={} segments={} span={:#x}..{:#x} ({} KB)",
        img.is_arm64e(),
        img.is_fileset(),
        span.segment_count,
        span.min_vmaddr,
        span.max_vmaddr,
        span.size() / 1024
    );
    let _ = writeln!(
        com,
        "[macho] virt_base={:#x} phys_base={:#x} mem={}MB entry_va={:#x} -> entry_phys={:#x}",
        boot_args.virt_base,
        boot_args.phys_base,
        arena_size / (1024 * 1024),
        entry_vmaddr,
        entry_phys
    );

    let stack_top = unsafe {
        let s = &mut *core::ptr::addr_of_mut!(GUEST_STACK);
        s.as_mut_ptr().add(s.len()) as u64
    };

    let mut cpu = CpuState::new();
    cpu.midr_el1 = guest_cpu_midr();
    cpu.pc = entry_phys;
    cpu.sp = stack_top;
    cpu.sp_el1 = stack_top;
    // XNU ARM64 calling convention: X0 = pointer to relocated Arm64BootArgs in guest RAM
    cpu.x[0] = boot_args_phys;
    idt::set_active_cpu_ptr(&mut cpu as *mut CpuState);

    let static_code_cache: &'static mut [u8] =
        unsafe { core::slice::from_raw_parts_mut(code_cache.as_mut_ptr(), code_cache.len()) };
    let cache = unsafe { &mut *core::ptr::addr_of_mut!(BLOCK_CACHE) };
    cache.init_buffer(static_code_cache);
    cpu.indirect_cache = cache.indirect_table_ptr();

    let _ = writeln!(
        com,
        "[dbt] Entering Arm64e Mach-O kernel at PC={:#x} (X0=boot_args@{:#x})",
        cpu.pc, cpu.x[0]
    );
    run_bsp_vcpu_loop(cpu, cache, &mut com, false)
}

/// Boot an uncompressed ARM64 Linux `Image` (+ optional `initramfs`) directly on bare-metal x86_64
/// via Silica's Ring 0 DBT, 4KB Shadow MMU, GICv3, PL011 UART, and UEFI GOP `simple-framebuffer`.
pub fn boot_arm64_linux(
    image_bytes: &[u8],
    initrd_bytes: Option<&[u8]>,
    cmdline: &str,
    boot_args: &Arm64BootArgs,
    kernel_load_arena: &mut [u8],
    code_cache: &mut [u8],
) -> ! {
    let mut com = SerialPort;
    com.init();
    set_guest_ram(kernel_load_arena.as_ptr() as u64, kernel_load_arena.len() as u64);
    if boot_args.video.v_base_addr != 0 && boot_args.video.v_width > 0 && boot_args.video.v_height > 0 {
        fb::init(
            boot_args.video.v_base_addr,
            boot_args.video.v_width,
            boot_args.video.v_height,
            boot_args.video.v_row_bytes,
        );
        // Let Linux simpledrm/fbcon own the GOP framebuffer cleanly without serial console overlap
        fb::set_gui_active();
    }

    idt::init();
    idt::set_code_cache_range(code_cache.as_ptr() as u64, code_cache.len() as u64);
    mmu::snapshot_uefi_tables();
    cpuid::enable_host_simd();
    let host_isa = dbt_arm64e::host_isa::detect_and_init();
    smp::init_bsp();
    let _ = e1000::init();
    virtio_input::init();

    let _ = writeln!(com, "\n========================================");
    let _ = writeln!(com, "  Silica — ARM64 Linux Bare-Metal Boot");
    let _ = writeln!(com, "  ARM64 -> x86_64 Ring 0 DBT (4KB MMU)");
    let _ = writeln!(com, "========================================");

    let features = HostCpuFeatures::detect();
    let pcid_on = mmu::init_pcid(&features);
    let _ = writeln!(
        com,
        "[cpu] x86-64-v3={} PCID={}(CR4.PCIDE={}) INVPCID={}",
        host_isa.has_v3(),
        features.pcid,
        pcid_on,
        features.invpcid
    );

    if fdt::Arm64ImageHeader::is_gzip(image_bytes) {
        let _ = writeln!(
            com,
            "[linux] ERROR: kernel Image is gzip-compressed (vmlinuz); please decompress with `gunzip` / `zcat` to raw ARM64 Image!"
        );
        halt_forever();
    }
    let Some(hdr) = fdt::Arm64ImageHeader::parse(image_bytes) else {
        let _ = writeln!(
            com,
            "[linux] ERROR: invalid ARM64 Linux Image header (expected magic ARM\\x64 at +0x38, len={})",
            image_bytes.len()
        );
        halt_forever();
    };

    let arena_base = kernel_load_arena.as_ptr() as u64;
    let arena_len = kernel_load_arena.len() as u64;
    // Align guest RAM base up to 2 MiB as required by ARM64 Linux booting.rst
    let ram_base = (arena_base + 0x1F_FFFF) & !0x1F_FFFF;
    let ram_skip = (ram_base - arena_base) as usize;
    let ram_size = arena_len.saturating_sub(ram_skip as u64) & !0x1F_FFFF;

    let text_off = hdr.text_offset as usize;
    let kernel_entry_pa = ram_base + text_off as u64;
    let copy_end = ram_skip + text_off + image_bytes.len();
    if copy_end > kernel_load_arena.len() {
        let _ = writeln!(com, "[linux] ERROR: kernel Image ({} bytes) exceeds guest RAM arena!", image_bytes.len());
        halt_forever();
    }
    kernel_load_arena[ram_skip + text_off..copy_end].copy_from_slice(image_bytes);
    // Zero BSS tail up to image_size
    let img_end = (ram_skip + text_off + hdr.image_size as usize).min(kernel_load_arena.len());
    if img_end > copy_end {
        kernel_load_arena[copy_end..img_end].fill(0);
    }

    // Place DTB at a 2 MiB-aligned address after the kernel image
    let dtb_rel = (text_off + (hdr.image_size as usize).max(image_bytes.len()) + 0x3F_FFFF) & !0x1F_FFFF;
    let dtb_off = ram_skip + dtb_rel;
    let dtb_pa = ram_base + dtb_rel as u64;

    // Place optional initramfs 2 MiB after the DTB
    let (initrd_start, initrd_end) = if let Some(rd) = initrd_bytes {
        let rd_rel = dtb_rel + 0x20_0000;
        let rd_off = ram_skip + rd_rel;
        if rd_off + rd.len() <= kernel_load_arena.len() {
            kernel_load_arena[rd_off..rd_off + rd.len()].copy_from_slice(rd);
            let start = ram_base + rd_rel as u64;
            (start, start + rd.len() as u64)
        } else {
            let _ = writeln!(com, "[linux] WARN: initramfs ({} bytes) too large for RAM arena; skipping", rd.len());
            (0, 0)
        }
    } else {
        (0, 0)
    };

    let dtb_cfg = fdt::LinuxDtbConfig {
        ram_base,
        ram_size,
        initrd_start,
        initrd_end,
        bootargs: cmdline,
        model: guest_model_name(),
        cpu_name: guest_cpu_name(),
        cpu_compatible: guest_cpu_compatible(),
        fb_base: boot_args.video.v_base_addr,
        fb_width: boot_args.video.v_width as u32,
        fb_height: boot_args.video.v_height as u32,
        fb_stride: boot_args.video.v_row_bytes as u32,
    };
    let dtb_len = fdt::build_arm64_linux_dtb(&mut kernel_load_arena[dtb_off..dtb_off + 0x10000], &dtb_cfg)
        .unwrap_or(0);
    if dtb_len == 0 {
        let _ = writeln!(com, "[linux] ERROR: failed to build Flattened Device Tree (DTB)!");
        halt_forever();
    }

    let _ = writeln!(
        com,
        "[linux] Image={}KB (image_size={}KB, text_off={:#x}) entry={:#x}",
        image_bytes.len() / 1024,
        hdr.image_size / 1024,
        hdr.text_offset,
        kernel_entry_pa
    );
    let _ = writeln!(
        com,
        "[linux] RAM={:#x}..{:#x} ({}MB) DTB={}B@{:#x} initrd={:#x}..{:#x}",
        ram_base,
        ram_base + ram_size,
        ram_size / (1024 * 1024),
        dtb_len,
        dtb_pa,
        initrd_start,
        initrd_end
    );

    let stack_top = unsafe {
        let s = &mut *core::ptr::addr_of_mut!(GUEST_STACK);
        s.as_mut_ptr().add(s.len()) as u64
    };
    let mut cpu = CpuState::new();
    cpu.midr_el1 = guest_cpu_midr();
    cpu.pc = kernel_entry_pa;
    cpu.sp = stack_top;
    cpu.sp_el1 = stack_top;
    cpu.daif = 0x3C0; // IRQs/FIQs masked on entry per ARM64 Linux booting.rst
    cpu.sctlr_el1 = 0; // MMU OFF on entry; Linux head.S builds 4KB tables and enables MMU
    cpu.x[0] = dtb_pa;
    cpu.x[1] = 0;
    cpu.x[2] = 0;
    cpu.x[3] = 0;
    idt::set_active_cpu_ptr(&mut cpu as *mut CpuState);

    let static_code_cache: &'static mut [u8] =
        unsafe { core::slice::from_raw_parts_mut(code_cache.as_mut_ptr(), code_cache.len()) };
    let cache = unsafe { &mut *core::ptr::addr_of_mut!(BLOCK_CACHE) };
    cache.init_buffer(static_code_cache);
    cpu.indirect_cache = cache.indirect_table_ptr();

    let _ = writeln!(
        com,
        "[dbt] Entering ARM64 Linux kernel at PC={:#x} (X0=DTB@{:#x}, MMU=OFF)",
        cpu.pc, cpu.x[0]
    );
    run_bsp_vcpu_loop(cpu, cache, &mut com, true)
}

/// Boot an ARM64 Windows / WinPE UEFI bootloader (`bootaa64.efi` / `bootmgfw.efi`) on bare-metal
/// x86_64 via Silica's Ring 0 DBT, ARM64 UEFI HVC Shim, and ACPI 6.3 tables.
pub fn boot_arm64_woa(
    efi_bytes: &[u8],
    extra_files: &[(&'static str, &[u8])],
    disk_image: Option<&[u8]>,
    boot_args: &Arm64BootArgs,
    kernel_load_arena: &mut [u8],
    code_cache: &mut [u8],
) -> ! {
    let mut com = SerialPort;
    com.init();
    set_guest_ram(kernel_load_arena.as_ptr() as u64, kernel_load_arena.len() as u64);
    if boot_args.video.v_base_addr != 0 && boot_args.video.v_width > 0 && boot_args.video.v_height > 0 {
        fb::init(
            boot_args.video.v_base_addr,
            boot_args.video.v_width,
            boot_args.video.v_height,
            boot_args.video.v_row_bytes,
        );
        fb::set_gui_active();
    }

    idt::init();
    idt::set_code_cache_range(code_cache.as_ptr() as u64, code_cache.len() as u64);
    mmu::snapshot_uefi_tables();
    cpuid::enable_host_simd();
    let host_isa = dbt_arm64e::host_isa::detect_and_init();
    smp::init_bsp();
    let _ = e1000::init();
    virtio_input::init();

    let _ = writeln!(com, "\n========================================");
    let _ = writeln!(com, "  Silica — Windows on ARM (WoA) Boot");
    let _ = writeln!(com, "  ARM64 UEFI + ACPI 6.3 -> Ring 0 DBT");
    let _ = writeln!(com, "========================================");

    let features = HostCpuFeatures::detect();
    let pcid_on = mmu::init_pcid(&features);
    let _ = writeln!(
        com,
        "[cpu] x86-64-v3={} PCID={}(CR4.PCIDE={}) INVPCID={}",
        host_isa.has_v3(),
        features.pcid,
        pcid_on,
        features.invpcid
    );

    let arena_base = kernel_load_arena.as_ptr() as u64;
    let arena_len = kernel_load_arena.len() as u64;
    let ram_base = (arena_base + 0x1F_FFFF) & !0x1F_FFFF;
    let ram_skip = (ram_base - arena_base) as usize;
    let ram_size = arena_len.saturating_sub(ram_skip as u64) & !0x1F_FFFF;
    let ram_end = ram_base + ram_size;

    let acpi_off = ram_skip + 0x0020_0000;
    let img_off = ram_skip + 0x0040_0000;
    let fw_phys = ram_base + 0x0010_0000;
    let acpi_phys = ram_base + 0x0020_0000;
    let stack_top = ram_base + 0x003F_F000;
    let img_phys = ram_base + 0x0040_0000;

    let pe_info = match pe_arm64::load_pe_image(
        efi_bytes,
        &mut kernel_load_arena[img_off..img_off + 0x0100_0000],
        img_phys,
    ) {
        Ok(info) => info,
        Err(e) => {
            let _ = writeln!(com, "[woa] ERROR: failed to load ARM64 PE32+ image: {:?}", e);
            halt_forever();
        }
    };

    let acpi_cfg = acpi_arm64::AcpiConfig::silica_default(acpi_phys);
    let Some(acpi_res) = acpi_arm64::build_arm64_acpi(
        &acpi_cfg,
        &mut kernel_load_arena[acpi_off..acpi_off + 0x10000],
    ) else {
        let _ = writeln!(com, "[woa] ERROR: failed to build ARM64 ACPI tables");
        halt_forever();
    };

    uefi_arm64::reset_files();
    let mut file_cursor = ram_skip + 0x0140_0000;
    for &(path, bytes) in extra_files {
        file_cursor = (file_cursor + 0xFFF) & !0xFFF;
        if file_cursor + bytes.len() <= kernel_load_arena.len() {
            kernel_load_arena[file_cursor..file_cursor + bytes.len()].copy_from_slice(bytes);
            let phys = arena_base + file_cursor as u64;
            uefi_arm64::register_file(path, phys, bytes.len());
            file_cursor += bytes.len();
        }
    }
    if let Some(dimg) = disk_image {
        // Zero-copy: large USB WoA images (e.g. 662 MiB boot.wim) stay in their own UEFI
        // allocation so they don't consume Windows' guest RAM arena.
        if dimg.len() > 32 * 1024 * 1024 {
            uefi_arm64::set_disk_image(dimg.as_ptr() as u64, dimg.len());
        } else {
            file_cursor = (file_cursor + 0xFFF) & !0xFFF;
            if file_cursor + dimg.len() <= kernel_load_arena.len() {
                kernel_load_arena[file_cursor..file_cursor + dimg.len()].copy_from_slice(dimg);
                let phys = arena_base + file_cursor as u64;
                uefi_arm64::set_disk_image(phys, dimg.len());
                file_cursor += dimg.len();
            }
        }
    } else if nvme::init() {
        uefi_arm64::set_nvme_disk();
        let _ = writeln!(com, "[woa] NVMe disk attached ({} MiB)", nvme::capacity_sectors_512() / 2048);
    }
    let alloc_start = (arena_base + file_cursor as u64 + 0xFFFFF) & !0xFFFFF;

    let (img_handle, sys_table) = unsafe {
        uefi_arm64::init(
            fw_phys,
            ram_base,
            ram_end,
            alloc_start,
            pe_info.image_base,
            pe_info.size_of_image as u64,
            acpi_res.rsdp_phys,
            boot_args.video.v_base_addr,
            boot_args.video.v_width as u32,
            boot_args.video.v_height as u32,
            boot_args.video.v_row_bytes as u32,
        )
    };

    let _ = writeln!(
        com,
        "[woa] PE32+ loaded @ {:#x} (size={}KB, entry={:#x}, relocs={}, subsys={})",
        pe_info.image_base,
        pe_info.size_of_image / 1024,
        pe_info.entry_point,
        pe_info.relocs_applied,
        pe_info.subsystem
    );
    let _ = writeln!(
        com,
        "[woa] ACPI RSDP @ {:#x} ({}B) | UEFI SystemTable @ {:#x} | RAM={:#x}..{:#x}",
        acpi_res.rsdp_phys, acpi_res.total_bytes, sys_table, ram_base, ram_end
    );

    let mut cpu = CpuState::new();
    cpu.midr_el1 = guest_cpu_midr();
    cpu.pc = pe_info.entry_point;
    cpu.sp = stack_top;
    cpu.sp_el1 = stack_top;
    cpu.daif = 0x3C0;
    // Start with SCTLR_EL1.M=0 so bootaa64.efi builds its own 4KB page tables cleanly,
    // and preset TCR_EL1 to ARM64 Windows' 4KB / 47-bit VA layout (TG0=4K, TG1=4K, T0SZ=17, T1SZ=17, IPS=48b).
    cpu.sctlr_el1 = 0;
    cpu.tcr_el1 = (5u64 << 32) | (2u64 << 30) | (17u64 << 16) | 17u64;
    cpu.mair_el1 = 0x0000_0000_FFBB_4400; // EDK2 ARM64 UEFI standard: Attr0=Device, Attr1=NC, Attr2=WT, Attr3=WB
    cpu.x[0] = img_handle;
    cpu.x[1] = sys_table;
    cpu.x[30] = fw_phys + 29 * 8;
    idt::set_active_cpu_ptr(&mut cpu as *mut CpuState);

    let static_code_cache: &'static mut [u8] =
        unsafe { core::slice::from_raw_parts_mut(code_cache.as_mut_ptr(), code_cache.len()) };
    let cache = unsafe { &mut *core::ptr::addr_of_mut!(BLOCK_CACHE) };
    cache.init_buffer(static_code_cache);
    cpu.indirect_cache = cache.indirect_table_ptr();

    let _ = writeln!(
        com,
        "[dbt] Entering ARM64 bootaa64.efi at PC={:#x} (X0=ImgHandle, X1=SysTable@{:#x})",
        cpu.pc, cpu.x[1]
    );
    run_bsp_vcpu_loop(cpu, cache, &mut com, true)
}

fn run_bsp_vcpu_loop(
    mut cpu: CpuState,
    cache: &mut BlockCache<'static, 262144>,
    com: &mut SerialPort,
    timer_via_gic_irq: bool,
) -> ! {
    idt::set_active_cpu_ptr(&mut cpu as *mut CpuState);
    let mut data_abort_count: u64 = 0;

fn draw_live_hud(el0_eret: u64, pc: u64) {
    static HUD_TICKS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
    let tick = HUD_TICKS.fetch_add(1, Ordering::Relaxed) + 1;
    let io = virtio_blk::io_count();
    let (swaps, fmt) = pv_gpu::swap_stats();
    let [bf, bc, rs, rt, ra, sw] = metal_sw::gpu_stats();
    let fmt_tag = match fmt {
        0x6233_6138 => "b3a8",
        0x4247_5241 => "BGRA",
        0 => "-",
        _ => "oth",
    };
    let bcs_ok = u8::from(intel_xe::bcs_copy_ready() || intel_xe::bcs_fill_ready());
    let rcs_ok = u8::from(intel_xe::xe2_3d::ready());
    let b10 = u8::from(intel_xe::xe2_3d::bgr10_ready());
    let rej = metal_sw::last_reject_code();
    let (m_sent, m_avail) = virtio_input::mouse_stats();
    let cpus = smp::online_cpu_count();
    let mut hud = HudBuf::new();
    let _ = write!(
        hud,
        "[Silica] t={} c={} io={} swp={}({}) gpu=({},{},{},{},{},{}) hw={}{}{} r={:x} m={}/{} el0={}k pc={:08x}",
        tick,
        cpus,
        io,
        swaps,
        fmt_tag,
        bf,
        bc,
        rs,
        rt,
        ra,
        sw,
        bcs_ok,
        rcs_ok,
        b10,
        rej,
        m_sent,
        m_avail,
        el0_eret / 1000,
        pc as u32
    );
    if let Some((fv, sq, hd, tl, el, csb)) = intel_xe::bcs_timeout_diag() {
        let _ = write!(hud, " B({}/{} H={:x}/{:x} E={:x} C={:x})", fv, sq, hd, tl, el, csb);
    }
    if let Some((fv, sq, hd, tl, el, ip)) = intel_xe::xe2_3d::rcs_timeout_diag() {
        let _ = write!(hud, " R({}/{} H={:x}/{:x} E={:x} I={:x})", fv, sq, hd, tl, el, ip);
    }
    fb::draw_hud_line(hud.as_str(), false);
}

    let mut loop_iters: u64 = 0;
    let mut timer_fiq_count: u64 = 0;
    let mut sgi_irq_count: u64 = 0;
    let mut el0_eret_count: u64 = 0;
    let mut el0_svc_count: u64 = 0;
    let mut last_ps2_tsc: u64 = 0;
    let mut last_hud_tsc: u64 = 0;
    loop {
        loop_iters += 1;
        cpu.pending_sgi |= smp::take_pending_sgi(0);
        if smp::online_cpu_count() > 1 {
            match mmu::check_tlb_shootdown_cpu(0) {
                2 => cache.invalidate_all(),
                1 => cache.invalidate_user_blocks(),
                _ => {}
            }
        }
        if let Some(intid) = idt::poll_delayed_irq() {
            if intid < 64 {
                cpu.pending_sgi |= 1u64 << intid;
            } else if intid < 128 {
                cpu.pending_spi_hi |= 1u64 << (intid - 64);
            }
        }
        if (loop_iters & 0x3F) == 0 {
            if virtio_blk::is_irq_asserted() {
                let id = virtio_blk::gic_intid();
                if id >= 64 && id < 128 {
                    cpu.pending_spi_hi |= 1u64 << (id - 64);
                }
            }
            if pv_gpu::is_irq_asserted() {
                let id = pv_gpu::gic_intid();
                if id < 64 {
                    cpu.pending_sgi |= 1u64 << id;
                } else if id < 128 {
                    cpu.pending_spi_hi |= 1u64 << (id - 64);
                }
            }
            if virtio_input::is_irq_asserted() {
                let id = virtio_input::gic_intid();
                if id >= 64 && id < 128 {
                    cpu.pending_spi_hi |= 1u64 << (id - 64);
                }
            }
            if virtio_input::is_mouse_irq_asserted() {
                let id = virtio_input::mouse_gic_intid();
                if id >= 64 && id < 128 {
                    cpu.pending_spi_hi |= 1u64 << (id - 64);
                }
            }
            if mmu::aes_is_irq_asserted() {
                cpu.pending_sgi |= 1u64 << 50;
            }
            if virtio_net::is_irq_asserted() {
                let id = virtio_net::gic_intid();
                if (64..128).contains(&id) {
                    cpu.pending_spi_hi |= 1u64 << (id - 64);
                }
            }
            if e1000::is_ready() {
                if let Some(intid) = virtio_net::poll_rx() {
                    if intid >= 64 && intid < 128 {
                        cpu.pending_spi_hi |= 1u64 << (intid - 64);
                    }
                }
            }
            let tsc_lo: u32;
            let tsc_hi: u32;
            unsafe {
                core::arch::asm!(
                    "rdtsc",
                    out("eax") tsc_lo,
                    out("edx") tsc_hi,
                    options(nomem, nostack, preserves_flags)
                );
            }
            let now_tsc = ((tsc_hi as u64) << 32) | (tsc_lo as u64);
            let hz = cpuid::tsc_hz();
            if now_tsc.wrapping_sub(last_hud_tsc) >= (hz / 4).max(100_000_000) {
                last_hud_tsc = now_tsc;
                draw_live_hud(el0_eret_count, cpu.pc);
                if uefi_arm64::is_active() {
                    if uefi_arm64::boot_services_exited() {
                        static NTOS_TICKS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
                        let nt = NTOS_TICKS.fetch_add(1, Ordering::Relaxed) + 1;
                        if (nt & 3) == 1 && nt <= 24 {
                            let _ = writeln!(
                                com,
                                "[ntos-hb] t={}s pc={:#x} lr={:#x} sp={:#x} elr={:#x} esr={:#x} far={:#x} daif={:#x} x0={:#x} vbar={:#x}",
                                nt / 4, cpu.pc, cpu.x[30], cpu.sp, cpu.elr_el1, cpu.esr_el1, cpu.far_el1, cpu.daif, cpu.x[0], cpu.vbar_el1
                            );
                        }
                    } else {
                        static WOA_TICKS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
                        let wt = WOA_TICKS.fetch_add(1, Ordering::Relaxed) + 1;
                        if (wt & 3) == 0 && wt <= 40 {
                            let _ = writeln!(
                                com,
                                "[woa-hb] t={}s pc={:#x} sp={:#x} elr={:#x} esr={:#x} far={:#x} vbar={:#x}",
                                wt / 4, cpu.pc, cpu.sp, cpu.elr_el1, cpu.esr_el1, cpu.far_el1, cpu.vbar_el1
                            );
                        }
                    }
                }
            }
            // Poll i8042 PS/2 at ~500 Hz once desktop windows appear (~200 Hz during boot)
            let ps2_interval = if pv_gpu::gui_windows_seen() {
                (hz / 500).max(2_000_000)
            } else {
                (hz / 200).max(5_000_000)
            };
            if now_tsc.wrapping_sub(last_ps2_tsc) >= ps2_interval {
                last_ps2_tsc = now_tsc;
                let (kbd_irq, mouse_irq) = virtio_input::poll_ps2();
                if let Some(intid) = kbd_irq {
                    if intid >= 64 && intid < 128 {
                        cpu.pending_spi_hi |= 1u64 << (intid - 64);
                    }
                }
                if let Some(intid) = mouse_irq {
                    if intid >= 64 && intid < 128 {
                        cpu.pending_spi_hi |= 1u64 << (intid - 64);
                    }
                }
            }
        }
        // For ARM64 Linux (`timer_via_gic_irq`), evaluate Virtual Timer PPI 27 BEFORE
        // checking `pending_sgi`/`pending_spi_hi` so continuous PCIe/UART IRQs can never starve the timer!
        if timer_via_gic_irq
            && (cpu.exit_arg == 0xD503_207F || (loop_iters & 0xF) == 0)
            && ((cpu.cntv_ctl_el0 & 3) == 1 || (cpu.cntp_ctl_el0 & 3) == 1)
            && cpu.vbar_el1 != 0
        {
            if cpu.exit_arg == 0xD503_207F {
                cpu.exit_arg = 0;
            }
            let now: u64 = unsafe {
                let lo: u32;
                let hi: u32;
                core::arch::asm!(
                    "rdtsc",
                    out("eax") lo,
                    out("edx") hi,
                    options(nomem, nostack, preserves_flags)
                );
                (((hi as u64) << 32) | (lo as u64)) >> 7
            };
            if (cpu.cntv_ctl_el0 & 3) == 1
                && (cpu.icc_active_mask & (1u64 << 27)) == 0
                && now >= cpu.cntv_cval_el0
            {
                cpu.pending_sgi |= 1u64 << 27;
            }
            if (cpu.cntp_ctl_el0 & 3) == 1
                && (cpu.icc_active_mask & (1u64 << 30)) == 0
                && now >= cpu.cntp_cval_el0
            {
                cpu.pending_sgi |= 1u64 << 30;
            }
        }
        let active_spi_hi = ICC_ACTIVE_SPI_HI.load(Ordering::Acquire);
        let avail_sgi = cpu.pending_sgi & !cpu.icc_active_mask;
        let avail_spi_hi = cpu.pending_spi_hi & !active_spi_hi;
        let gic_unmasked = (!timer_via_gic_irq || cpu.icc_active_mask == 0)
            && (cpu.icc_igrpen1_el1 & 1) != 0
            && (cpu.icc_pmr_el1 & 0xFF) > 0x00;
        if (avail_sgi != 0 || avail_spi_hi != 0)
            && gic_unmasked
            && (cpu.daif & 0x80) == 0
            && cpu.vbar_el1 != 0
        {
            sgi_irq_count += 1;
            let from_el0 = cpu.current_el == 0;
            let old_sel = cpu.sp_sel & 1;
            cpu.elr_el1 = cpu.pc;
            cpu.spsr_el1 = (cpu.nzcv & 0xF000_0000)
                | (cpu.daif & 0x3C0)
                | (cpu.pan & (1 << 22))
                | if from_el0 { 0x0 } else if old_sel == 1 { 0x5 } else { 0x4 };
            if (cpu.sctlr_el1 & (1 << 23)) == 0 {
                cpu.pan = 1 << 22;
            }
            cpu.current_el = 1 << 2;
            if old_sel == 0 {
                cpu.sp_el0 = cpu.sp;
                cpu.sp = cpu.sp_el1;
                cpu.sp_sel = 1;
            }
            cpu.daif |= 0x3C0;
            cpu.excl_addr = 0;
            cache.clear_last_slot();
            let vec_off = if from_el0 { 0x480 } else if old_sel == 1 { 0x280 } else { 0x080 };
            cpu.pc = cpu.vbar_el1.wrapping_add(vec_off);
            if sgi_irq_count <= 5 || (sgi_irq_count % 500) == 0 {
                let _ = writeln!(
                    com,
                    "[irq] GICv3 SGI IRQ #{} (pending={:#x}) -> VBAR+{:#x}={:#x} (ELR={:#x})",
                    sgi_irq_count, cpu.pending_sgi, vec_off, cpu.pc, cpu.elr_el1
                );
            }
        } else if (cpu.exit_arg == 0xD503_207F || (loop_iters & 0xF) == 0)
            && ((timer_via_gic_irq && (cpu.daif & 0x80) == 0)
                || (!timer_via_gic_irq && (cpu.daif & 0x40) == 0))
            && (cpu.cntv_ctl_el0 & 3) == 1
            && cpu.vbar_el1 != 0
        {
            if cpu.exit_arg == 0xD503_207F {
                cpu.exit_arg = 0;
            }
            let now: u64 = unsafe {
                let lo: u32;
                let hi: u32;
                core::arch::asm!(
                    "rdtsc",
                    out("eax") lo,
                    out("edx") hi,
                    options(nomem, nostack, preserves_flags)
                );
                (((hi as u64) << 32) | (lo as u64)) >> 7
            };
            if now >= cpu.cntv_cval_el0 {
                if timer_via_gic_irq {
                    // ARM64 Linux/Windows expects Virtual Timer as GICv3 PPI 27 (Group 1 NS IRQ)
                    if (cpu.icc_active_mask & (1u64 << 27)) == 0 {
                        cpu.pending_sgi |= 1u64 << 27;
                    }
                } else {
                    timer_fiq_count += 1;
                    let from_el0 = cpu.current_el == 0;
                    let old_sel = cpu.sp_sel & 1;
                    cpu.elr_el1 = cpu.pc;
                    cpu.spsr_el1 = (cpu.nzcv & 0xF000_0000)
                        | (cpu.daif & 0x3C0)
                        | (cpu.pan & (1 << 22))
                        | if from_el0 { 0x0 } else if old_sel == 1 { 0x5 } else { 0x4 };
                    if (cpu.sctlr_el1 & (1 << 23)) == 0 {
                        cpu.pan = 1 << 22;
                    }
                    cpu.current_el = 1 << 2;
                    if old_sel == 0 {
                        cpu.sp_el0 = cpu.sp;
                        cpu.sp = cpu.sp_el1;
                        cpu.sp_sel = 1;
                    }
                    cpu.daif |= 0x3C0;
                    cpu.excl_addr = 0;
                    cache.clear_last_slot();
                    let vec_off = if from_el0 { 0x500 } else if old_sel == 1 { 0x300 } else { 0x100 };
                    cpu.pc = cpu.vbar_el1.wrapping_add(vec_off);
                    if timer_fiq_count <= 3 || (timer_fiq_count % 50000) == 0 {
                        let _ = writeln!(
                            com,
                            "[irq] ARM Virtual Timer FIQ #{} -> VBAR+{:#x}={:#x} (ELR={:#x})",
                            timer_fiq_count, vec_off, cpu.pc, cpu.elr_el1
                        );
                    }
                }
            }
        }
        if (loop_iters & 0xFFFF_FFFF) == 0 {
            let _ = writeln!(
                com,
                "[dbt] heartbeat iter={} PC={:#x} LR={:#x} X0={:#x} X1={:#x} DAIF={:#x}",
                loop_iters, cpu.pc, cpu.x[30], cpu.x[0], cpu.x[1], cpu.daif
            );
        }
        let smp_active = smp::online_cpu_count() > 1;
        if smp_active {
            let mode = mmu::enter_guest_check_shootdown(0);
            if mode != 0 {
                match mode {
                    2 => cache.invalidate_all(),
                    1 => cache.invalidate_user_blocks(),
                    _ => {}
                }
                continue;
            }
        }
        let cur_asid = {
            let t0_asid = (cpu.ttbr0_el1 >> 48) as u16;
            if t0_asid != 0 {
                t0_asid
            } else if (cpu.tcr_el1 & (1 << 22)) != 0 {
                (cpu.ttbr1_el1 >> 48) as u16
            } else {
                0
            }
        };
        let func = if let Some(f) = cache.lookup_fast(cur_asid, cpu.pc) {
            f
        } else {
            // Demand-paged EL0 instruction fetch check ONLY on BlockCache miss:
            // deliver Instruction Abort (EC=0x20) cleanly if user PC page is not mapped.
            if cpu.current_el == 0 && (cpu.sctlr_el1 & 1) != 0 && cpu.vbar_el1 != 0 {
                let par = mmu::translate_at(
                    cpu.pc,
                    cpu.ttbr0_el1,
                    cpu.ttbr1_el1,
                    cpu.mair_el1,
                    cpu.tcr_el1,
                    true,
                );
                if (par & 1) != 0 {
                    cpu.far_el1 = cpu.pc;
                    cpu.elr_el1 = cpu.pc;
                    cpu.spsr_el1 = (cpu.nzcv & 0xF000_0000)
                        | (cpu.daif & 0x3C0)
                        | (cpu.pan & (1 << 22));
                    cpu.esr_el1 = (0x20u64 << 26) | (1u64 << 25) | 0x07;
                    if (cpu.sctlr_el1 & (1 << 23)) == 0 {
                        cpu.pan = 1 << 22;
                    }
                    cpu.current_el = 1 << 2;
                    if (cpu.sp_sel & 1) == 0 {
                        cpu.sp_el0 = cpu.sp;
                        cpu.sp = cpu.sp_el1;
                        cpu.sp_sel = 1;
                    }
                    cpu.daif |= 0x3C0;
                    cpu.excl_addr = 0;
                    cache.clear_last_slot();
                    if el0_eret_count >= 8000 && (cpu.pc < 0x1_0000_0000 || cpu.pc >= 0x2_0000_0000) {
                        let _ = writeln!(com, "[exc] EL0 Insn Abort: PC={:#x} LR={:#x} SP={:#x}", cpu.pc, cpu.x[30], cpu.sp);
                    }
                    cpu.pc = cpu.vbar_el1.wrapping_add(0x400);
                    if smp_active {
                        mmu::exit_guest(0);
                    }
                    continue;
                }
                // Hardware-exact per-ASID verification for primary immutable dyld_shared_cache
                // (keeps DriverKit's separate shared region at 0x1_8000_0000..0x2_8000_0000 isolated!)
                if cur_asid != 0 && (0x1_8000_0000..0x2_8000_0000).contains(&cpu.pc) {
                    let slot = (cur_asid & 0x0FFF) as usize;
                    let st = ASID_DYLD_SHARED[slot].load(Ordering::Acquire);
                    if st == 0 {
                        let pc_page = cpu.pc & !0x3FFF;
                        let phys_page = par & 0x0000_FFFF_FFFF_C000;
                        let ref_va = DYLD_REF_VA.load(Ordering::Acquire);
                        if ref_va == 0 {
                            DYLD_REF_PA.store(phys_page, Ordering::Release);
                            if DYLD_REF_VA
                                .compare_exchange(0, pc_page, Ordering::AcqRel, Ordering::Acquire)
                                .is_ok()
                            {
                                ASID_DYLD_SHARED[slot].store(1, Ordering::Release);
                                cache.set_asid_shared_dyld(cur_asid, true);
                            }
                        } else {
                            let ref_pa = DYLD_REF_PA.load(Ordering::Acquire);
                            let ref_par = mmu::translate_at(
                                ref_va,
                                cpu.ttbr0_el1,
                                cpu.ttbr1_el1,
                                cpu.mair_el1,
                                cpu.tcr_el1,
                                true,
                            );
                            if (ref_par & 1) == 0 {
                                if (ref_par & 0x0000_FFFF_FFFF_C000) == ref_pa {
                                    ASID_DYLD_SHARED[slot].store(1, Ordering::Release);
                                    cache.set_asid_shared_dyld(cur_asid, true);
                                } else {
                                    ASID_DYLD_SHARED[slot].store(2, Ordering::Release);
                                    cache.set_asid_shared_dyld(cur_asid, false);
                                }
                            }
                        }
                    } else if st == 1 && !cache.is_asid_shared_dyld(cur_asid) {
                        cache.set_asid_shared_dyld(cur_asid, true);
                    } else if st == 2 && cache.is_asid_shared_dyld(cur_asid) {
                        cache.set_asid_shared_dyld(cur_asid, false);
                    }
                }
            } else if uefi_arm64::boot_services_exited() && (cpu.sctlr_el1 & 1) != 0 && cpu.vbar_el1 != 0 {
                // Demand-paged EL1 kernel code (Windows ntoskrnl PAGE section / paged drivers):
                // deliver architectural EL1 Instruction Abort (EC=0x21) so MmAccessFault pages it in!
                let par = mmu::translate_at(
                    cpu.pc,
                    cpu.ttbr0_el1,
                    cpu.ttbr1_el1,
                    cpu.mair_el1,
                    cpu.tcr_el1,
                    true,
                );
                if (par & 1) != 0 {
                    let dfsc = ((par >> 1) & 0x3F).max(0x07);
                    let old_sel = cpu.sp_sel & 1;
                    cpu.far_el1 = cpu.pc;
                    cpu.elr_el1 = cpu.pc;
                    cpu.spsr_el1 = (cpu.nzcv & 0xF000_0000)
                        | (cpu.daif & 0x3C0)
                        | (cpu.pan & (1 << 22))
                        | if old_sel == 1 { 0x5 } else { 0x4 };
                    cpu.esr_el1 = (0x21u64 << 26) | (1u64 << 25) | dfsc;
                    if (cpu.sctlr_el1 & (1 << 23)) == 0 {
                        cpu.pan = 1 << 22;
                    }
                    cpu.current_el = 1 << 2;
                    if old_sel == 0 {
                        cpu.sp_el0 = cpu.sp;
                        cpu.sp = cpu.sp_el1;
                        cpu.sp_sel = 1;
                    }
                    cpu.daif |= 0x3C0;
                    cpu.excl_addr = 0;
                    cache.clear_last_slot();
                    let vec_off = if old_sel == 1 { 0x200 } else { 0x000 };
                    cpu.pc = cpu.vbar_el1.wrapping_add(vec_off);
                    static EL1_IABT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
                    let cnt = EL1_IABT.fetch_add(1, Ordering::Relaxed) + 1;
                    if cnt <= 5 || (cnt % 500) == 0 {
                        let _ = writeln!(com, "[exc] EL1 Insn Abort #{}: FAR={:#x} ESR={:#x}", cnt, cpu.far_el1, cpu.esr_el1);
                    }
                    continue;
                }
            }
#[inline]
fn shadow_fetch_va(addr: u64) -> u64 {
    if (0xFFFF_0000_0000_0000..0xFFFF_2000_0000_0000).contains(&addr) {
        addr | 0x0000_C000_0000_0000
    } else if (0x0000_8000_0000_0000..0x0001_0000_0000_0000).contains(&addr) {
        addr ^ (1u64 << 47)
    } else {
        addr
    }
}

            match cache.get_or_translate_asid(cur_asid, cpu.pc, |addr| unsafe {
                core::ptr::read_unaligned(shadow_fetch_va(addr) as *const u32)
            }) {
                Ok(f) => f,
                Err(dbt_arm64e::jit::TranslateError::CodeCacheFull) => {
                    let _ = writeln!(
                        com,
                        "[dbt] CodeCache full ({}B, hits={} misses={} chains={}) -> flushing",
                        cache.used_bytes(),
                        cache.hits,
                        cache.misses,
                        cache.chains_patched
                    );
                    cache.invalidate_all();
                    match cache.get_or_translate_asid(cur_asid, cpu.pc, |addr| unsafe {
                        core::ptr::read_unaligned(shadow_fetch_va(addr) as *const u32)
                    }) {
                        Ok(f) => f,
                        Err(e) => {
                            let _ = writeln!(com, "[dbt] Translation error after flush: {:?}", e);
                            draw_fatal_hud("TRANSLATE", cpu.pc, 0);
                            halt_forever();
                        }
                    }
                }
            }
        };

        cpu.chain_budget = if smp_active { 64 } else { 512 };
        let raw_reason = unsafe { func(&mut cpu) };
        if smp_active {
            mmu::exit_guest(0);
        }
        let reason = ExitReason::from_u64(raw_reason);
        match reason {
            ExitReason::NextBlock => continue,
            ExitReason::Svc => {
                if cpu.current_el == 0 && cpu.vbar_el1 != 0 {
                    // User-space (EL0) syscall (`SVC #0x80`) -> VBAR_EL1 + 0x400
                    el0_svc_count += 1;
                    // Inspect NtRaiseHardError(0xC000021A) params from smss.exe if triggered
                    // If smss.exe raises 0xC000021A via NtRaiseHardError(status, nparams, mask, params, ...),
                    // print the exact failing subsystem/DLL name (UNICODE_STRING) and NTSTATUS!
                    if cpu.exit_arg == 0x167 && (cpu.x[0] as u32) == 0xC000_021A {
                        let _ = writeln!(
                            com,
                            "[woa-21a] NtRaiseHardError(status={:#x}, nparams={}, mask={:#x}, params={:#x}, opt={}, resp={:#x})",
                            cpu.x[0], cpu.x[1], cpu.x[2], cpu.x[3], cpu.x[4], cpu.x[5]
                        );
                        if cpu.x[3] != 0 && cpu.x[3] < 0x0000_8000_0000_0000 {
                            let p = cpu.x[3] as *const u64;
                            let p0 = unsafe { p.read_unaligned() };
                            let p1 = unsafe { p.add(1).read_unaligned() };
                            let p2 = unsafe { p.add(2).read_unaligned() };
                            let p3 = unsafe { p.add(3).read_unaligned() };
                            let _ = writeln!(
                                com,
                                "[woa-21a] params=[{:#x}, {:#x}, {:#x}, {:#x}]",
                                p0, p1, p2, p3
                            );
                            if (cpu.x[2] & 1) != 0 && p0 != 0 && p0 < 0x0000_8000_0000_0000 {
                                let ustr = p0 as *const u16;
                                let ulen = unsafe { ustr.read_unaligned() } as usize / 2;
                                let buf_ptr = unsafe { (p0 as *const u64).add(1).read_unaligned() };
                                if buf_ptr != 0 && buf_ptr < 0x0000_8000_0000_0000 && ulen > 0 {
                                    let mut s = [0u8; 128];
                                    let n = ulen.min(127);
                                    for i in 0..n {
                                        let ch = unsafe { (buf_ptr as *const u16).add(i).read_unaligned() };
                                        s[i] = if (0x20..=0x7E).contains(&ch) { ch as u8 } else { b'?' };
                                    }
                                    if let Ok(txt) = core::str::from_utf8(&s[..n]) {
                                        let _ = writeln!(com, "[woa-21a] param0=\"{}\"", txt);
                                    }
                                }
                            }
                        }
                    }
                    unsafe {
                        let slot = EL0_SVC_RING_IDX & 31;
                        let mut name = [0u8; 64];
                        let nlen = match cpu.exit_arg {
                            0x12 | 0x33 | 0x37 | 0x55 | 0x1d | 0x48 => {
                                read_guest_obj_attr_name(&cpu, cpu.x[2], &mut name)
                            }
                            _ => 0,
                        };
                        EL0_SVC_RING[slot] = (
                            el0_svc_count,
                            cpu.exit_arg,
                            cpu.x[0],
                            cpu.x[1],
                            cpu.x[2],
                            cpu.pc,
                            cpu.x[30],
                            name,
                            nlen,
                        );
                        EL0_SVC_RING_IDX = (slot + 1) & 31;
                        EL0_SVC_TOTAL = el0_svc_count;
                    }
                    if el0_svc_count <= 60 || (el0_svc_count % 50000) == 0 {
                        let _ = writeln!(
                            com,
                            "[el0] SVC #{:#x} #{} X16={} X0={:#x} X1={:#x} X2={:#x} PC={:#x} LR={:#x}",
                            cpu.exit_arg,
                            el0_svc_count,
                            cpu.x[16] as i64,
                            cpu.x[0],
                            cpu.x[1],
                            cpu.x[2],
                            cpu.pc,
                            cpu.x[30]
                        );
                    }
                    cpu.elr_el1 = cpu.pc;
                    cpu.spsr_el1 = (cpu.nzcv & 0xF000_0000)
                        | (cpu.daif & 0x3C0)
                        | (cpu.pan & (1 << 22));
                    cpu.esr_el1 = (0x15u64 << 26) | (1u64 << 25) | (cpu.exit_arg & 0xFFFF);
                    if (cpu.sctlr_el1 & (1 << 23)) == 0 {
                        cpu.pan = 1 << 22;
                    }
                    cpu.current_el = 1 << 2;
                    if (cpu.sp_sel & 1) == 0 {
                        cpu.sp_el0 = cpu.sp;
                        cpu.sp = cpu.sp_el1;
                        cpu.sp_sel = 1;
                    }
                    cpu.daif |= 0x3C0;
                    cpu.excl_addr = 0;
                    cache.clear_last_slot();
                    cpu.pc = cpu.vbar_el1.wrapping_add(0x400);
                } else if cpu.exit_arg == 1 {
                    let ch = (cpu.x[0] & 0xFF) as u8;
                    if ch == b'\n' {
                        com.write_byte(b'\r');
                    }
                    com.write_byte(ch);
                } else {
                    let _ = writeln!(com, "[dbt] Unhandled SVC #{:#x}", cpu.exit_arg);
                    draw_fatal_hud("SVC", cpu.pc, cpu.exit_arg);
                    halt_forever();
                }
            }
            ExitReason::SysReg => {
                let sr = (cpu.exit_arg & 0xFFFF) as u16;
                let rt = ((cpu.exit_arg >> 16) & 0x1F) as usize;
                let is_write = ((cpu.exit_arg >> 21) & 1) != 0;
                match sr {
                    sysreg::ICC_SGI1R_EL1 if is_write => {
                        let val = if rt < 31 { cpu.x[rt] } else { 0 };
                        let intid = ((val >> 24) & 0xF) as u32;
                        let irm = (val >> 40) & 1;
                        let target_list = val & 0xFFFF;
                        if irm == 1 {
                            for c in 1..smp::MAX_CPUS {
                                smp::send_sgi(c, intid);
                            }
                        } else {
                            if (target_list & 1) != 0 {
                                cpu.pending_sgi |= 1u64 << intid;
                            }
                            for c in 1..smp::MAX_CPUS {
                                if (target_list & (1u64 << c)) != 0 {
                                    smp::send_sgi(c, intid);
                                }
                            }
                        }
                    }
                    sysreg::ICC_IAR1_EL1 if !is_write => {
                        let active_spi_hi = ICC_ACTIVE_SPI_HI.load(Ordering::Acquire);
                        let avail_sgi = cpu.pending_sgi & !cpu.icc_active_mask;
                        let avail_spi_hi = cpu.pending_spi_hi & !active_spi_hi;
                        let intid = if avail_sgi != 0 {
                            let id = avail_sgi.trailing_zeros() as u64;
                            cpu.pending_sgi &= !(1u64 << id);
                            if id < 64 {
                                cpu.icc_active_mask |= 1u64 << id;
                            }
                            id
                        } else if avail_spi_hi != 0 {
                            let bit = avail_spi_hi.trailing_zeros() as u64;
                            cpu.pending_spi_hi &= !(1u64 << bit);
                            ICC_ACTIVE_SPI_HI.fetch_or(1u64 << bit, Ordering::Release);
                            64 + bit
                        } else {
                            1023
                        };
                        if rt < 31 {
                            cpu.x[rt] = intid;
                        }
                    }
                    sysreg::ICC_EOIR1_EL1 if is_write => {
                        let val = if rt < 31 { cpu.x[rt] } else { 0 };
                        let id = val & 0x3FF;
                        if id < 64 {
                            cpu.icc_active_mask &= !(1u64 << id);
                        } else if id < 128 {
                            ICC_ACTIVE_SPI_HI.fetch_and(!(1u64 << (id - 64)), Ordering::Release);
                        }
                    }
                    sysreg::TTBR0_EL1 => {
                        static mut TTBR0_LOG_COUNT: u32 = 0;
                        unsafe {
                            if TTBR0_LOG_COUNT < 10 {
                                TTBR0_LOG_COUNT += 1;
                                let _ = writeln!(com, "[mmu] Guest MSR TTBR0_EL1 = {:#x}", cpu.ttbr0_el1);
                            }
                        }
                        mmu::sync_guest_mmu(
                            cpu.ttbr0_el1,
                            cpu.ttbr1_el1,
                            cpu.mair_el1,
                            cpu.tcr_el1,
                            (cpu.sctlr_el1 & 1) != 0 && (cpu.ttbr0_el1 != 0 || cpu.ttbr1_el1 != 0),
                        );
                        // BlockCache is ASID-tagged: normal context switches keep all processes hot!
                        // Only invalidate a single ASID if XNU rebinds that ASID to a new TTBR0 page table.
                        cache.clear_last_slot();
                        cache.clear_indirect_user();
                        let asid = (cpu.ttbr0_el1 >> 48) as u16;
                        if asid != 0 {
                            static mut ASID_TTBR0: [u64; 4096] = [0; 4096];
                            let slot = (asid & 0x0FFF) as usize;
                            let prev = unsafe { ASID_TTBR0[slot] };
                            if prev != 0 && prev != cpu.ttbr0_el1 {
                                cache.invalidate_asid(asid);
                                ASID_DYLD_SHARED[slot].store(0, Ordering::Release);
                                cache.set_asid_shared_dyld(asid, false);
                            }
                            unsafe { ASID_TTBR0[slot] = cpu.ttbr0_el1 };
                        } else if uefi_arm64::boot_services_exited() {
                            cache.invalidate_user_blocks();
                        }
                    }
                    sysreg::TTBR1_EL1 => {
                        static mut LAST_TTBR1_BASE: u64 = 0;
                        static mut LAST_NONZERO_TTBR1: u64 = 0;
                        static mut TTBR1_LOG_COUNT: u32 = 0;
                        let new_base = cpu.ttbr1_el1 & 0x0000_FFFF_FFFF_FFC0;
                        let (base_changed, nonzero_changed) = unsafe {
                            let changed = LAST_TTBR1_BASE != new_base;
                            LAST_TTBR1_BASE = new_base;
                            let nz_changed = new_base != 0 && LAST_NONZERO_TTBR1 != new_base;
                            if new_base != 0 {
                                LAST_NONZERO_TTBR1 = new_base;
                            }
                            (changed, nz_changed)
                        };
                        if base_changed {
                            let n = unsafe { TTBR1_LOG_COUNT += 1; TTBR1_LOG_COUNT };
                            if n <= 6 {
                                let _ = writeln!(com, "[mmu] Guest MSR TTBR1_EL1 = {:#x} (TCR={:#x} SCTLR={:#x})", cpu.ttbr1_el1, cpu.tcr_el1, cpu.sctlr_el1);
                            }
                        }
                        if uefi_arm64::is_active() && cpu.ttbr1_el1 != 0 {
                            cpu.sctlr_el1 |= 1;
                        }
                        let mmu_on = (cpu.sctlr_el1 & 1) != 0 && (cpu.ttbr0_el1 != 0 || cpu.ttbr1_el1 != 0);
                        mmu::sync_guest_mmu(
                            cpu.ttbr0_el1,
                            cpu.ttbr1_el1,
                            cpu.mair_el1,
                            cpu.tcr_el1,
                            mmu_on,
                        );
                        if nonzero_changed {
                            cache.invalidate_all();
                        }
                    }
                    sysreg::SCTLR_EL1 => {
                        static mut SCTLR_LOG_COUNT: u32 = 0;
                        if uefi_arm64::is_active() && cpu.ttbr1_el1 != 0 {
                            cpu.sctlr_el1 |= 1;
                        }
                        let mmu_on = (cpu.sctlr_el1 & 1) != 0 && (cpu.ttbr0_el1 != 0 || cpu.ttbr1_el1 != 0);
                        let active = mmu::sync_guest_mmu(
                            cpu.ttbr0_el1,
                            cpu.ttbr1_el1,
                            cpu.mair_el1,
                            cpu.tcr_el1,
                            mmu_on,
                        );
                        if mmu_on || active {
                            cache.clear_indirect_all();
                        }
                        let n = unsafe { SCTLR_LOG_COUNT += 1; SCTLR_LOG_COUNT };
                        if n <= 6 {
                            let _ = writeln!(
                                com,
                                "[mmu] Guest MSR SCTLR_EL1 = {:#x} (MMU={}, ShadowCR3={}, TCR={:#x} T0SZ={} T1SZ={})",
                                cpu.sctlr_el1,
                                mmu_on,
                                active,
                                cpu.tcr_el1,
                                cpu.tcr_el1 & 0x3F,
                                (cpu.tcr_el1 >> 16) & 0x3F
                            );
                        }
                    }
                    _ => {}
                }
            }
            ExitReason::Tlbi => {
                let raw = cpu.exit_arg as u32;
                let rt = (raw & 0x1F) as usize;
                let rt_val = if rt == 31 { 0 } else { cpu.x[rt] };
                if ((raw >> 12) & 0xF) == 7 {
                    let crm = (raw >> 8) & 0xF;
                    let op2 = (raw >> 5) & 0x7;
                    if crm == 5 && op2 == 1 {
                        // Strip EL0 TBI0 top byte if canonical user address
                        let clean_va = if (rt_val & 0x00FF_8000_0000_0000) == 0 {
                            rt_val & 0x00FF_FFFF_FFFF_FFFF
                        } else {
                            rt_val
                        };
                        let va = clean_va & !0x3FFF;
                        // Only flush the kernel cache for kernel text VAs (not phystokv page-in aliases!)
                        if (0xFFFF_FE00_0700_0000..0xFFFF_FE00_0C00_0000).contains(&va) {
                            cache.invalidate_all();
                            mmu::signal_icache_shootdown(true);
                        } else if (va >> 63) == 0 {
                            let cur_asid = {
            let t0_asid = (cpu.ttbr0_el1 >> 48) as u16;
            if t0_asid != 0 {
                t0_asid
            } else if (cpu.tcr_el1 & (1 << 22)) != 0 {
                (cpu.ttbr1_el1 >> 48) as u16
            } else {
                0
            }
        };
                            cache.invalidate_user_page(cur_asid, va);
                            mmu::signal_icache_shootdown(false);
                        }
                    } else if cpu.current_el == 0 {
                        cache.invalidate_user_blocks();
                        mmu::signal_icache_shootdown(false);
                    }
                    continue;
                }
                // When MMU is OFF (e.g. UEFI bootaa64.efi context switches), TLBI is a no-op;
                // flushing the JIT BlockCache here would re-compile all code thousands of times!
                if (cpu.sctlr_el1 & 1) == 0 || (cpu.ttbr0_el1 == 0 && cpu.ttbr1_el1 == 0) {
                    continue;
                }
                let tlbi_asid = (rt_val >> 48) as u16;
                match mmu::handle_tlbi(raw, rt_val) {
                    2 => cache.invalidate_all(),
                    1 => {
                        cache.invalidate_asid(tlbi_asid);
                        if tlbi_asid != 0 {
                            ASID_DYLD_SHARED[(tlbi_asid & 0x0FFF) as usize].store(0, Ordering::Release);
                            cache.set_asid_shared_dyld(tlbi_asid, false);
                        }
                    }
                    3 => {
                        let page_va = ((rt_val & 0x0000_0FFF_FFFF_FFFF) << 12) & !0x3FFF;
                        cache.invalidate_user_page(tlbi_asid, page_va);
                    }
                    4 => {
                        let tg = (rt_val >> 46) & 3;
                        let scale = (rt_val >> 44) & 3;
                        let num = (rt_val >> 39) & 0x1F;
                        let shift = match tg {
                            1 => 12u32,
                            2 => 14u32,
                            3 => 16u32,
                            _ => 14u32,
                        };
                        let bytes = ((num + 1) << (5 * scale + 1)) << shift;
                        let num_16k = (bytes + 16383) >> 14;
                        let base_va = ((rt_val & 0x1F_FFFF_FFFF) << shift) & !0x3FFF;
                        let op2 = (raw >> 5) & 0x7;
                        let asid_filter = if matches!(op2, 3 | 7) { 0 } else { tlbi_asid };
                        cache.invalidate_user_range(asid_filter, base_va, num_16k);
                    }
                    _ => {}
                }
            }
            ExitReason::AtTranslate => {
                cpu.par_el1 = mmu::translate_at(
                    cpu.exit_arg,
                    cpu.ttbr0_el1,
                    cpu.ttbr1_el1,
                    cpu.mair_el1,
                    cpu.tcr_el1,
                    (cpu.sctlr_el1 & 1) != 0,
                );
            }
            ExitReason::DataAbort => {
                data_abort_count += 1;
                let from_el0 = cpu.current_el == 0;
                cpu.spsr_el1 |= cpu.pan & (1 << 22);
                if (cpu.sctlr_el1 & (1 << 23)) == 0 {
                    cpu.pan = 1 << 22; // SCTLR_EL1.SPAN == 0 sets PSTATE.PAN on exception entry
                }
                cpu.current_el = 1 << 2;
                let old_sel = cpu.sp_sel & 1;
                if old_sel == 0 {
                    cpu.sp_el0 = cpu.sp;
                    cpu.sp = cpu.sp_el1;
                    cpu.sp_sel = 1;
                }
                cpu.daif |= 0x3C0;
                cpu.excl_addr = 0;
                cache.clear_last_slot();
                let vec_off = if from_el0 { 0x400 } else if old_sel == 1 { 0x200 } else { 0x000 };
                cpu.pc = cpu.vbar_el1.wrapping_add(vec_off);
                if data_abort_count <= 5 || from_el0 || (data_abort_count % 50000) == 0 {
                    static EL0_DA_LOGS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
                    let log_el0 = from_el0 && EL0_DA_LOGS.fetch_add(1, Ordering::Relaxed) < 30;
                    if data_abort_count <= 5 || log_el0 || (data_abort_count % 50000) == 0 {
                        let _ = writeln!(
                            com,
                            "[exc] Guest Data Abort #{} (el0={}): FAR={:#x} ELR={:#x} ESR={:#x} -> VBAR+{:#x}={:#x}",
                            data_abort_count, from_el0, cpu.far_el1, cpu.elr_el1, cpu.esr_el1, vec_off, cpu.pc
                        );
                    }
                }
            }
            ExitReason::Eret => {
                let auth = cpu.exit_arg != 0;
                let mut target = cpu.elr_el1;
                if auth {
                    if ((target >> 55) & 1) != 0 {
                        target |= 0xFFFF_0000_0000_0000;
                    } else {
                        target &= 0x0000_FFFF_FFFF_FFFF;
                    }
                }
                cpu.nzcv = cpu.spsr_el1 & 0xF000_0000;
                cpu.daif = cpu.spsr_el1 & 0x3C0;
                cpu.pan = cpu.spsr_el1 & (1 << 22);
                let target_mode = cpu.spsr_el1 & 0xF;
                let to_el0 = target_mode == 0;
                cpu.current_el = if to_el0 { 0 } else { 1 << 2 };
                let new_sel = if to_el0 { 0 } else { cpu.spsr_el1 & 1 };
                if new_sel != (cpu.sp_sel & 1) {
                    if new_sel == 0 {
                        cpu.sp_el1 = cpu.sp;
                        cpu.sp = cpu.sp_el0;
                    } else {
                        cpu.sp_el0 = cpu.sp;
                        cpu.sp = cpu.sp_el1;
                    }
                    cpu.sp_sel = new_sel;
                }
                cpu.excl_addr = 0;
                cache.clear_last_slot();
                cpu.pc = target;
                if to_el0 {
                    el0_eret_count += 1;
                    if el0_eret_count <= 3 || (el0_eret_count % 50000) == 0 {
                        let _ = writeln!(
                            com,
                            "[el0] ERET to user space #{} PC={:#x} SP={:#x} TTBR0={:#x} X0={:#x}",
                            el0_eret_count, cpu.pc, cpu.sp, cpu.ttbr0_el1, cpu.x[0]
                        );
                    }
                }
            }
            ExitReason::Hvc => {
                if uefi_arm64::handle_hvc(cpu.exit_arg as u16, &mut cpu) {
                    continue;
                }
                let fn_id = cpu.x[0];
                let ret = if (fn_id & 0xFFFF_0000) == 0xC100_0000 {
                    // Apple vma2 PV/hypercall (e.g. 0xc1000000) expects 0 (success)
                    0u64
                } else if fn_id == 0x8000_0000 {
                    // SMCCC_VERSION: SMCCC 1.2
                    0x0001_0002u64
                } else if fn_id == 0x8400_0000 {
                    // PSCI_VERSION: PSCI 1.0
                    0x0001_0000u64
                } else if fn_id == 0x8400_0008 {
                    // PSCI_SYSTEM_OFF
                    let _ = writeln!(com, "[psci] SYSTEM_OFF requested by guest");
                    halt_forever();
                } else if fn_id == 0x8400_0009 {
                    // PSCI_SYSTEM_RESET -> x86 PCI 0xCF9 hard reset
                    let _ = writeln!(com, "[psci] SYSTEM_RESET requested by guest");
                    unsafe {
                        core::arch::asm!(
                            "out dx, al",
                            in("dx") 0xCF9u16,
                            in("al") 0x06u8,
                            options(nomem, nostack, preserves_flags)
                        );
                    }
                    halt_forever();
                } else if fn_id == 0x8400_000A {
                    // PSCI_FEATURES: report supported (0)
                    0u64
                } else if fn_id == 0xC400_0003 {
                    // PSCI_CPU_ON_64: wake host x86_64 AP core via Local APIC INIT-SIPI-SIPI
                    smp::psci_cpu_on(cpu.x[1], cpu.x[2], cpu.x[3]) as u64
                } else if fn_id == 0xC400_0004 {
                    // PSCI_AFFINITY_INFO_64: 0=ON, 1=OFF
                    if smp::is_cpu_online((cpu.x[1] & 0xFF) as usize) { 0u64 } else { 1u64 }
                } else {
                    u64::MAX
                };
                static mut HVC_LOG_COUNT: u32 = 0;
                unsafe {
                    if HVC_LOG_COUNT < 15 {
                        HVC_LOG_COUNT += 1;
                        let _ = writeln!(
                            com,
                            "[hvc] Guest HVC/SMC #{:#x} X0={:#x} X1={:#x} X2={:#x} X3={:#x} -> ret={:#x}",
                            cpu.exit_arg, cpu.x[0], cpu.x[1], cpu.x[2], cpu.x[3], ret
                        );
                    }
                }
                cpu.x[0] = ret;
            }
            ExitReason::Hlt => {
                let _ = writeln!(
                    com,
                    "[dbt] Kernel halted cleanly (HLT #{:#x}) | BlockCache: hits={} misses={} chains={} used={}B | #PF={} TLBI={} PL011-MMIO={}",
                    cpu.exit_arg,
                    cache.hits,
                    cache.misses,
                    cache.chains_patched,
                    cache.used_bytes(),
                    mmu::pf_resolved_count(),
                    mmu::tlbi_count(),
                    mmu::mmio_uart_ops()
                );
                let _ = writeln!(
                    com,
                    "[dbt] Guest X0(boot_args.rev/ver)={:#x} X1(high-VA magic)={:#x} X2(CNTVCT/TSC)={:#x}",
                    cpu.x[0], cpu.x[1], cpu.x[2]
                );
                let _ = writeln!(com, "[ok] Phase 1.5 Live Shadow MMU (#PF) + Direct Block Chaining PASSED!");
                halt_forever();
            }
            ExitReason::Brk => {
                if uefi_arm64::boot_services_exited() {
                    static NTOS_BRK: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
                    if NTOS_BRK.fetch_add(1, Ordering::Relaxed) < 24 {
                        let _ = writeln!(
                            com,
                            "[ntos-brk] el={} imm={:#x} pc={:#x} lr={:#x} x0={:#x} x1={:#x} x2={:#x} x3={:#x} x4={:#x}",
                            cpu.current_el >> 2, cpu.exit_arg, cpu.pc, cpu.x[30], cpu.x[0], cpu.x[1], cpu.x[2], cpu.x[3], cpu.x[4]
                        );
                        if cpu.x[4] >= 0xFFFF_8000_0000_0000 {
                            let p = cpu.x[4] as *const u64;
                            let (e0, e1, e2, e3, e4, e5) = unsafe {
                                (
                                    p.read_unaligned(),
                                    p.add(1).read_unaligned(),
                                    p.add(2).read_unaligned(),
                                    p.add(3).read_unaligned(),
                                    p.add(4).read_unaligned(),
                                    p.add(5).read_unaligned(),
                                )
                            };
                            let _ = writeln!(
                                com,
                                "[ntos-brk] *x4(ExRec)=[{:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}]",
                                e0, e1, e2, e3, e4, e5
                            );
                        }
                    }
                }
                if deliver_el0_brk(&mut cpu, cache) {
                    static mut EL0_BRK_COUNT: u64 = 0;
                    let cnt = unsafe {
                        EL0_BRK_COUNT += 1;
                        EL0_BRK_COUNT
                    };
                    if cnt <= 10 || (cnt % 500) == 0 {
                        let _ = writeln!(
                            com,
                            "[el0] Guest BRK #{:#x} (#{}) at PC={:#x} LR={:#x} SP={:#x} X0={:#x} X1={:#x} -> VBAR+0x400",
                            cpu.exit_arg, cnt, cpu.elr_el1, cpu.x[30], cpu.sp_el0, cpu.x[0], cpu.x[1]
                        );
                    }
                } else if timer_via_gic_irq && cpu.vbar_el1 != 0 {
                    // ARM64 Linux uses EL1 `BRK #imm` (e.g. #0x800) for WARN()/BUG() traps; deliver as EL1 sync exception!
                    let old_sel = cpu.sp_sel & 1;
                    cpu.elr_el1 = cpu.pc;
                    cpu.spsr_el1 = (cpu.nzcv & 0xF000_0000)
                        | (cpu.daif & 0x3C0)
                        | (cpu.pan & (1 << 22))
                        | if old_sel == 1 { 0x5 } else { 0x4 };
                    cpu.esr_el1 = (0x3Cu64 << 26) | (1u64 << 25) | (cpu.exit_arg & 0xFFFF);
                    cpu.current_el = 1 << 2;
                    if old_sel == 0 {
                        cpu.sp_el0 = cpu.sp;
                        cpu.sp = cpu.sp_el1;
                        cpu.sp_sel = 1;
                    }
                    cpu.daif |= 0x3C0;
                    cpu.excl_addr = 0;
                    cache.clear_last_slot();
                    let vec_off = if old_sel == 1 { 0x200 } else { 0x000 };
                    cpu.pc = cpu.vbar_el1.wrapping_add(vec_off);
                } else {
                    let _ = writeln!(
                        com,
                        "[dbt] Guest BRK #{:#x} at PC={:#x} (XNU panic/assert)",
                        cpu.exit_arg, cpu.pc
                    );
                    let _ = writeln!(
                        com,
                        "[dbt]   X0={:#x} X1={:#x} X2={:#x} X3={:#x} SP={:#x} LR={:#x}",
                        cpu.x[0], cpu.x[1], cpu.x[2], cpu.x[3], cpu.sp, cpu.x[30]
                    );
                    draw_fatal_hud("EL1 BRK", cpu.pc, cpu.exit_arg);
                    halt_forever();
                }
            }
            other => {
                draw_fatal_hud("UNEXPECTED", cpu.pc, cpu.exit_arg);
                let par_at_pc = mmu::translate_at(cpu.pc, cpu.ttbr0_el1, cpu.ttbr1_el1, cpu.mair_el1, cpu.tcr_el1, (cpu.sctlr_el1 & 1) != 0);
                let insn_at_pc = if (par_at_pc & 1) == 0 {
                    unsafe { core::ptr::read_unaligned(cpu.pc as *const u32) }
                } else {
                    0
                };
                let _ = writeln!(
                    com,
                    "[dbt] Unexpected exit {:?} (raw={:#x}) at PC={:#x} arg={:#x} mem32={:#x} PAR={:#x}",
                    other, raw_reason, cpu.pc, cpu.exit_arg, insn_at_pc, par_at_pc
                );
                let _ = writeln!(
                    com,
                    "[dbt]   X0={:#x} X1={:#x} X2={:#x} X3={:#x} SP={:#x} LR={:#x}",
                    cpu.x[0], cpu.x[1], cpu.x[2], cpu.x[3], cpu.sp, cpu.x[30]
                );
                if cpu.exit_arg == 0xe7ffdeff && cpu.x[3] >= 0xffff_fe00_0000_0000 {
                    let va = cpu.x[3] as *const u64;
                    let a3 = unsafe { core::ptr::read_unaligned(va.add(3)) };
                    let a4 = unsafe { core::ptr::read_unaligned(va.add(4)) };
                    let a5 = unsafe { core::ptr::read_unaligned(va.add(5)) };
                    let a6 = unsafe { core::ptr::read_unaligned(va.add(6)) };
                    let a7 = unsafe { core::ptr::read_unaligned(va.add(7)) };
                    let a8 = unsafe { core::ptr::read_unaligned(va.add(8)) };
                    let _ = writeln!(
                        com,
                        "[panic] args: a3={:#x} a4={:#x} a5={:#x} a6={:#x} a7={:#x} a8={:#x}",
                        a3, a4, a5, a6, a7, a8
                    );
                    if a4 >= 0x4100_0000 && a4 < 0x7200_0000 && (a4 & 0x3FFF) == 0 {
                        for (label, ttbr, va_hi) in [
                            ("TTBR0", cpu.ttbr0_el1, 0u64),
                            ("TTBR1", cpu.ttbr1_el1, 0xFFFF_8000_0000_0000u64),
                        ] {
                            let l1_pa = ttbr & 0x0000_FFFF_FFFF_C000;
                            if l1_pa < 0x4100_0000 || l1_pa >= 0x7200_0000 { continue; }
                            for i1 in 0..2048u64 {
                                let e1 = unsafe { core::ptr::read_unaligned((l1_pa + i1 * 8) as *const u64) };
                                if (e1 & 3) != 3 { continue; }
                                let l2_pa = e1 & 0x0000_FFFF_FFFF_C000;
                                if l2_pa < 0x4100_0000 || l2_pa >= 0x7200_0000 { continue; }
                                for i2 in 0..2048u64 {
                                    let e2 = unsafe { core::ptr::read_unaligned((l2_pa + i2 * 8) as *const u64) };
                                    if (e2 & 3) != 3 { continue; }
                                    let l3_pa = e2 & 0x0000_FFFF_FFFF_C000;
                                    if l3_pa < 0x4100_0000 || l3_pa >= 0x7200_0000 { continue; }
                                    for i3 in 0..2048u64 {
                                        let e3 = unsafe { core::ptr::read_unaligned((l3_pa + i3 * 8) as *const u64) };
                                        if (e3 & 3) != 3 { continue; }
                                        if (e3 & 0x0000_FFFF_FFFF_C000) == a4 {
                                            let mapped_va = va_hi | (i1 << 36) | (i2 << 25) | (i3 << 14);
                                            let _ = writeln!(com, "[panic] {} maps {:#x}: va={:#x} pte={:#x} ptep_pa={:#x}", label, a4, mapped_va, e3, l3_pa + i3 * 8);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let _ = writeln!(
                        com,
                        "[panic] X19={:#x} X20={:#x} X21={:#x} X22={:#x} X27={:#x} X28={:#x}",
                        cpu.x[19], cpu.x[20], cpu.x[21], cpu.x[22], cpu.x[27], cpu.x[28]
                    );
                    let cpu_tte_val = unsafe { core::ptr::read_unaligned(0xffff_fe00_0771_2af0u64 as *const u64) };
                    let _ = writeln!(com, "[panic] cpu_tte={:#x} TTBR1={:#x}", cpu_tte_val, cpu.ttbr1_el1);
                    if cpu_tte_val >= 0xffff_fe00_0000_0000 {
                        let e0 = unsafe { core::ptr::read_unaligned(cpu_tte_val as *const u64) };
                        let e7e0 = unsafe { core::ptr::read_unaligned((cpu_tte_val + 0x7E0 * 8) as *const u64) };
                        let _ = writeln!(com, "[panic] cpu_tte[0]={:#x} cpu_tte[0x7E0]={:#x}", e0, e7e0);
                    }
                    let mut fp = cpu.x[29];
                    for depth in 0..16 {
                        if fp < 0xffff_fe00_0000_0000 || (fp & 7) != 0 {
                            break;
                        }
                        let next_fp = unsafe { core::ptr::read_unaligned(fp as *const u64) };
                        let lr = unsafe { core::ptr::read_unaligned((fp + 8) as *const u64) };
                        let lr_stripped = lr | 0xffff_fe00_0000_0000;
                        let _ = writeln!(com, "[panic] bt[{}]: FP={:#x} LR={:#x}", depth, fp, lr_stripped);
                        if next_fp <= fp {
                            break;
                        }
                        fp = next_fp;
                    }
                }
                halt_forever();
            }
        }
    }
}

/// Full Ring 0 Arm64e DBT execution loop for bare-metal SMP Application Processors (APs).
pub fn run_ap_vcpu(
    cpu_id: usize,
    entry_phys: u64,
    context_id: u64,
    mpidr: u64,
    code_cache: &'static mut [u8],
) -> ! {
    let mut com = SerialPort;
    let host_features = HostCpuFeatures::detect();
    let _ = mmu::init_pcid(&host_features);

    let mut cpu = CpuState::new();
    cpu.midr_el1 = guest_cpu_midr();
    cpu.pc = entry_phys;
    cpu.x[0] = context_id;
    cpu.mpidr_el1 = 0x8000_0000 | (mpidr & 0xFF);
    cpu.cntfrq_el0 = 24_000_000;
    cpu.daif = 0x3C0;
    cpu.pan = 1 << 22;
    cpu.current_el = 1 << 2;
    cpu.sp_sel = 1;
    idt::set_active_cpu_ptr(&mut cpu as *mut CpuState);

    let cache = unsafe { &mut *core::ptr::addr_of_mut!(AP_BLOCK_CACHE) };
    cache.init_buffer(code_cache);
    cpu.indirect_cache = cache.indirect_table_ptr();
    static mut AP_ASID_TTBR0: [u64; 4096] = [0; 4096];
    let mut loop_iters: u64 = 0;

    let _ = writeln!(com, "[smp] AP cpu{} entering Arm64e DBT at PC={:#x}", cpu_id, entry_phys);

    loop {
        loop_iters += 1;
        cpu.pending_sgi |= smp::take_pending_sgi(cpu_id);
        match mmu::check_tlb_shootdown_cpu(cpu_id) {
            2 => cache.invalidate_all(),
            1 => cache.invalidate_user_blocks(),
            _ => {}
        }

        if cpu.pending_sgi != 0 && (cpu.daif & 0x80) == 0 && cpu.vbar_el1 != 0 {
            let from_el0 = cpu.current_el == 0;
            let old_sel = cpu.sp_sel & 1;
            cpu.elr_el1 = cpu.pc;
            cpu.spsr_el1 = (cpu.nzcv & 0xF000_0000)
                | (cpu.daif & 0x3C0)
                | (cpu.pan & (1 << 22))
                | if from_el0 { 0x0 } else if old_sel == 1 { 0x5 } else { 0x4 };
            if (cpu.sctlr_el1 & (1 << 23)) == 0 {
                cpu.pan = 1 << 22;
            }
            cpu.current_el = 1 << 2;
            if old_sel == 0 {
                cpu.sp_el0 = cpu.sp;
                cpu.sp = cpu.sp_el1;
                cpu.sp_sel = 1;
            }
            cpu.daif |= 0x3C0;
            cpu.excl_addr = 0;
            cache.clear_last_slot();
            let vec_off = if from_el0 { 0x480 } else if old_sel == 1 { 0x280 } else { 0x080 };
            cpu.pc = cpu.vbar_el1.wrapping_add(vec_off);
        } else if (cpu.exit_arg == 0xD503_207F || (loop_iters & 0xF) == 0)
            && (cpu.daif & 0x40) == 0
            && (cpu.cntv_ctl_el0 & 3) == 1
            && cpu.vbar_el1 != 0
        {
            if cpu.exit_arg == 0xD503_207F {
                cpu.exit_arg = 0;
            }
            let now: u64 = unsafe {
                let lo: u32;
                let hi: u32;
                core::arch::asm!("rdtsc", out("eax") lo, out("edx") hi, options(nomem, nostack, preserves_flags));
                (((hi as u64) << 32) | (lo as u64)) >> 7
            };
            if now >= cpu.cntv_cval_el0 {
                let from_el0 = cpu.current_el == 0;
                let old_sel = cpu.sp_sel & 1;
                cpu.elr_el1 = cpu.pc;
                cpu.spsr_el1 = (cpu.nzcv & 0xF000_0000)
                    | (cpu.daif & 0x3C0)
                    | (cpu.pan & (1 << 22))
                    | if from_el0 { 0x0 } else if old_sel == 1 { 0x5 } else { 0x4 };
                if (cpu.sctlr_el1 & (1 << 23)) == 0 {
                    cpu.pan = 1 << 22;
                }
                cpu.current_el = 1 << 2;
                if old_sel == 0 {
                    cpu.sp_el0 = cpu.sp;
                    cpu.sp = cpu.sp_el1;
                    cpu.sp_sel = 1;
                }
                cpu.daif |= 0x3C0;
                cpu.excl_addr = 0;
                cache.clear_last_slot();
                let vec_off = if from_el0 { 0x500 } else if old_sel == 1 { 0x300 } else { 0x100 };
                cpu.pc = cpu.vbar_el1.wrapping_add(vec_off);
            }
        }

        let mode = mmu::enter_guest_check_shootdown(cpu_id);
        if mode != 0 {
            match mode {
                2 => cache.invalidate_all(),
                1 => cache.invalidate_user_blocks(),
                _ => {}
            }
            continue;
        }
        let cur_asid = {
            let t0_asid = (cpu.ttbr0_el1 >> 48) as u16;
            if t0_asid != 0 {
                t0_asid
            } else if (cpu.tcr_el1 & (1 << 22)) != 0 {
                (cpu.ttbr1_el1 >> 48) as u16
            } else {
                0
            }
        };
        let func = if let Some(f) = cache.lookup_fast(cur_asid, cpu.pc) {
            f
        } else {
            if cpu.current_el == 0 && (cpu.sctlr_el1 & 1) != 0 && cpu.vbar_el1 != 0 {
                let par = mmu::translate_at(
                    cpu.pc,
                    cpu.ttbr0_el1,
                    cpu.ttbr1_el1,
                    cpu.mair_el1,
                    cpu.tcr_el1,
                    true,
                );
                if (par & 1) != 0 {
                    cpu.far_el1 = cpu.pc;
                    cpu.elr_el1 = cpu.pc;
                    cpu.spsr_el1 = (cpu.nzcv & 0xF000_0000)
                        | (cpu.daif & 0x3C0)
                        | (cpu.pan & (1 << 22));
                    cpu.esr_el1 = (0x20u64 << 26) | (1u64 << 25) | 0x07;
                    if (cpu.sctlr_el1 & (1 << 23)) == 0 {
                        cpu.pan = 1 << 22;
                    }
                    cpu.current_el = 1 << 2;
                    if (cpu.sp_sel & 1) == 0 {
                        cpu.sp_el0 = cpu.sp;
                        cpu.sp = cpu.sp_el1;
                        cpu.sp_sel = 1;
                    }
                    cpu.daif |= 0x3C0;
                    cpu.excl_addr = 0;
                    cache.clear_last_slot();
                    cpu.pc = cpu.vbar_el1.wrapping_add(0x400);
                    mmu::exit_guest(cpu_id);
                    continue;
                }
            }
            match cache.get_or_translate_asid(cur_asid, cpu.pc, |addr| unsafe {
                core::ptr::read_unaligned(addr as *const u32)
            }) {
                Ok(f) => f,
                Err(dbt_arm64e::jit::TranslateError::CodeCacheFull) => {
                    cache.invalidate_all();
                    match cache.get_or_translate_asid(cur_asid, cpu.pc, |addr| unsafe {
                        core::ptr::read_unaligned(addr as *const u32)
                    }) {
                        Ok(f) => f,
                        Err(_) => {
                            mmu::exit_guest(cpu_id);
                            draw_fatal_hud("AP_XLT", cpu.pc, cpu_id as u64);
                            halt_forever();
                        }
                    }
                }
            }
        };

        cpu.chain_budget = 64;
        let ap_reason = ExitReason::from_u64(unsafe { func(&mut cpu) });
        mmu::exit_guest(cpu_id);
        match ap_reason {
            ExitReason::NextBlock => continue,
            ExitReason::Svc => {
                if cpu.current_el == 0 && cpu.vbar_el1 != 0 {
                    cpu.elr_el1 = cpu.pc;
                    cpu.spsr_el1 = (cpu.nzcv & 0xF000_0000)
                        | (cpu.daif & 0x3C0)
                        | (cpu.pan & (1 << 22));
                    cpu.esr_el1 = (0x15u64 << 26) | (1u64 << 25) | (cpu.exit_arg & 0xFFFF);
                    if (cpu.sctlr_el1 & (1 << 23)) == 0 {
                        cpu.pan = 1 << 22;
                    }
                    cpu.current_el = 1 << 2;
                    if (cpu.sp_sel & 1) == 0 {
                        cpu.sp_el0 = cpu.sp;
                        cpu.sp = cpu.sp_el1;
                        cpu.sp_sel = 1;
                    }
                    cpu.daif |= 0x3C0;
                    cpu.excl_addr = 0;
                    cache.clear_last_slot();
                    cpu.pc = cpu.vbar_el1.wrapping_add(0x400);
                }
            }
            ExitReason::SysReg => {
                let sr = (cpu.exit_arg & 0xFFFF) as u16;
                let rt = ((cpu.exit_arg >> 16) & 0x1F) as usize;
                let is_write = ((cpu.exit_arg >> 21) & 1) != 0;
                match sr {
                    sysreg::ICC_SGI1R_EL1 if is_write => {
                        let val = if rt < 31 { cpu.x[rt] } else { 0 };
                        let intid = ((val >> 24) & 0xF) as u32;
                        let irm = (val >> 40) & 1;
                        let target_list = val & 0xFFFF;
                        if irm == 1 {
                            for c in 0..smp::MAX_CPUS {
                                if c != cpu_id {
                                    smp::send_sgi(c, intid);
                                }
                            }
                        } else {
                            for c in 0..smp::MAX_CPUS {
                                if (target_list & (1u64 << c)) != 0 {
                                    if c == cpu_id {
                                        cpu.pending_sgi |= 1u64 << intid;
                                    } else {
                                        smp::send_sgi(c, intid);
                                    }
                                }
                            }
                        }
                    }
                    sysreg::ICC_IAR1_EL1 if !is_write => {
                        let intid = if cpu.pending_sgi != 0 {
                            let id = cpu.pending_sgi.trailing_zeros() as u64;
                            cpu.pending_sgi &= !(1u64 << id);
                            id
                        } else {
                            1023
                        };
                        if rt < 31 {
                            cpu.x[rt] = intid;
                        }
                    }
                    sysreg::TTBR0_EL1 => {
                        mmu::sync_guest_mmu(
                            cpu.ttbr0_el1,
                            cpu.ttbr1_el1,
                            cpu.mair_el1,
                            cpu.tcr_el1,
                            (cpu.sctlr_el1 & 1) != 0 && (cpu.ttbr0_el1 != 0 || cpu.ttbr1_el1 != 0),
                        );
                        cache.clear_last_slot();
                        cache.clear_indirect_user();
                        let asid = (cpu.ttbr0_el1 >> 48) as u16;
                        if asid != 0 {
                            let slot = (asid & 0x0FFF) as usize;
                            let prev = unsafe { AP_ASID_TTBR0[slot] };
                            if prev != 0 && prev != cpu.ttbr0_el1 {
                                cache.invalidate_asid(asid);
                                ASID_DYLD_SHARED[slot].store(0, Ordering::Release);
                                cache.set_asid_shared_dyld(asid, false);
                            }
                            unsafe { AP_ASID_TTBR0[slot] = cpu.ttbr0_el1 };
                        }
                    }
                    sysreg::TTBR1_EL1 => {
                        mmu::sync_guest_mmu(
                            cpu.ttbr0_el1,
                            cpu.ttbr1_el1,
                            cpu.mair_el1,
                            cpu.tcr_el1,
                            (cpu.sctlr_el1 & 1) != 0 && (cpu.ttbr0_el1 != 0 || cpu.ttbr1_el1 != 0),
                        );
                        cache.invalidate_all();
                    }
                    sysreg::SCTLR_EL1 => {
                        let _ = mmu::sync_guest_mmu(
                            cpu.ttbr0_el1,
                            cpu.ttbr1_el1,
                            cpu.mair_el1,
                            cpu.tcr_el1,
                            (cpu.sctlr_el1 & 1) != 0,
                        );
                        cache.clear_indirect_all();
                    }
                    _ => {}
                }
            }
            ExitReason::Tlbi => {
                let raw = cpu.exit_arg as u32;
                let rt = (raw & 0x1F) as usize;
                let rt_val = if rt == 31 { 0 } else { cpu.x[rt] };
                if ((raw >> 12) & 0xF) == 7 {
                    let crm = (raw >> 8) & 0xF;
                    let op2 = (raw >> 5) & 0x7;
                    if crm == 5 && op2 == 1 {
                        // Strip EL0 TBI0 top byte if canonical user address
                        let clean_va = if (rt_val & 0x00FF_8000_0000_0000) == 0 {
                            rt_val & 0x00FF_FFFF_FFFF_FFFF
                        } else {
                            rt_val
                        };
                        let va = clean_va & !0x3FFF;
                        // Only flush the kernel cache for kernel text VAs (not phystokv page-in aliases!)
                        if (0xFFFF_FE00_0700_0000..0xFFFF_FE00_0C00_0000).contains(&va) {
                            cache.invalidate_all();
                            mmu::signal_icache_shootdown(true);
                        } else if (va >> 63) == 0 {
                            let cur_asid = {
            let t0_asid = (cpu.ttbr0_el1 >> 48) as u16;
            if t0_asid != 0 {
                t0_asid
            } else if (cpu.tcr_el1 & (1 << 22)) != 0 {
                (cpu.ttbr1_el1 >> 48) as u16
            } else {
                0
            }
        };
                            cache.invalidate_user_page(cur_asid, va);
                            mmu::signal_icache_shootdown(false);
                        }
                    } else if cpu.current_el == 0 {
                        cache.invalidate_user_blocks();
                        mmu::signal_icache_shootdown(false);
                    }
                    continue;
                }
                // When MMU is OFF (e.g. UEFI bootaa64.efi context switches), TLBI is a no-op;
                // flushing the JIT BlockCache here would re-compile all code thousands of times!
                if (cpu.sctlr_el1 & 1) == 0 || (cpu.ttbr0_el1 == 0 && cpu.ttbr1_el1 == 0) {
                    continue;
                }
                let tlbi_asid = (rt_val >> 48) as u16;
                match mmu::handle_tlbi(raw, rt_val) {
                    2 => cache.invalidate_all(),
                    1 => {
                        cache.invalidate_asid(tlbi_asid);
                        if tlbi_asid != 0 {
                            ASID_DYLD_SHARED[(tlbi_asid & 0x0FFF) as usize].store(0, Ordering::Release);
                            cache.set_asid_shared_dyld(tlbi_asid, false);
                        }
                    }
                    3 => {
                        let page_va = ((rt_val & 0x0000_0FFF_FFFF_FFFF) << 12) & !0x3FFF;
                        cache.invalidate_user_page(tlbi_asid, page_va);
                    }
                    4 => {
                        let tg = (rt_val >> 46) & 3;
                        let scale = (rt_val >> 44) & 3;
                        let num = (rt_val >> 39) & 0x1F;
                        let shift = match tg {
                            1 => 12u32,
                            2 => 14u32,
                            3 => 16u32,
                            _ => 14u32,
                        };
                        let bytes = ((num + 1) << (5 * scale + 1)) << shift;
                        let num_16k = (bytes + 16383) >> 14;
                        let base_va = ((rt_val & 0x1F_FFFF_FFFF) << shift) & !0x3FFF;
                        let op2 = (raw >> 5) & 0x7;
                        let asid_filter = if matches!(op2, 3 | 7) { 0 } else { tlbi_asid };
                        cache.invalidate_user_range(asid_filter, base_va, num_16k);
                    }
                    _ => {}
                }
            }
            ExitReason::AtTranslate => {
                cpu.par_el1 = mmu::translate_at(
                    cpu.exit_arg,
                    cpu.ttbr0_el1,
                    cpu.ttbr1_el1,
                    cpu.mair_el1,
                    cpu.tcr_el1,
                    (cpu.sctlr_el1 & 1) != 0,
                );
            }
            ExitReason::DataAbort => {
                let from_el0 = cpu.current_el == 0;
                let old_sel = cpu.sp_sel & 1;
                cpu.spsr_el1 |= cpu.pan & (1 << 22);
                if (cpu.sctlr_el1 & (1 << 23)) == 0 {
                    cpu.pan = 1 << 22;
                }
                cpu.current_el = 1 << 2;
                if old_sel == 0 {
                    cpu.sp_el0 = cpu.sp;
                    cpu.sp = cpu.sp_el1;
                    cpu.sp_sel = 1;
                }
                cpu.daif |= 0x3C0;
                cpu.excl_addr = 0;
                cache.clear_last_slot();
                let vec_off = if from_el0 { 0x400 } else if old_sel == 1 { 0x200 } else { 0x000 };
                cpu.pc = cpu.vbar_el1.wrapping_add(vec_off);
            }
            ExitReason::Eret => {
                let auth = cpu.exit_arg != 0;
                let mut target = cpu.elr_el1;
                if auth {
                    if ((target >> 55) & 1) != 0 {
                        target |= 0xFFFF_0000_0000_0000;
                    } else {
                        target &= 0x0000_FFFF_FFFF_FFFF;
                    }
                }
                cpu.nzcv = cpu.spsr_el1 & 0xF000_0000;
                cpu.daif = cpu.spsr_el1 & 0x3C0;
                cpu.pan = cpu.spsr_el1 & (1 << 22);
                let to_el0 = (cpu.spsr_el1 & 0xF) == 0;
                cpu.current_el = if to_el0 { 0 } else { 1 << 2 };
                let new_sel = if to_el0 { 0 } else { cpu.spsr_el1 & 1 };
                if new_sel != (cpu.sp_sel & 1) {
                    if new_sel == 0 {
                        cpu.sp_el1 = cpu.sp;
                        cpu.sp = cpu.sp_el0;
                    } else {
                        cpu.sp_el0 = cpu.sp;
                        cpu.sp = cpu.sp_el1;
                    }
                    cpu.sp_sel = new_sel;
                }
                cache.clear_last_slot();
                cpu.excl_addr = 0;
                cpu.pc = target;
            }
            ExitReason::Hlt => {
                if cpu.exit_arg == 0xD503_207F {
                    core::hint::spin_loop();
                    continue;
                }
                draw_fatal_hud("AP_HLT", cpu.pc, cpu.exit_arg);
                halt_forever();
            }
            ExitReason::Hvc => {
                if uefi_arm64::handle_hvc(cpu.exit_arg as u16, &mut cpu) {
                    continue;
                }
                let fn_id = cpu.x[0];
                cpu.x[0] = if (fn_id & 0xFFFF_0000) == 0xC100_0000 || fn_id == 0x8400_000A {
                    0
                } else if fn_id == 0x8400_0000 {
                    0x0001_0000
                } else {
                    u64::MAX
                };
            }
            ExitReason::Brk => {
                if !deliver_el0_brk(&mut cpu, cache) {
                    let _ = writeln!(com, "[smp] AP cpu{} BRK at PC={:#x}", cpu_id, cpu.pc);
                    draw_fatal_hud("AP_BRK", cpu.pc, cpu.exit_arg);
                    halt_forever();
                }
            }
            _ => {
                let _ = writeln!(
                    com,
                    "[smp] AP cpu{} unexpected exit at PC={:#x} arg={:#x} X0={:#x} X1={:#x} X2={:#x} X3={:#x} LR={:#x}",
                    cpu_id, cpu.pc, cpu.exit_arg, cpu.x[0], cpu.x[1], cpu.x[2], cpu.x[3], cpu.x[30]
                );
                draw_fatal_hud("AP_EXIT", cpu.pc, cpu.exit_arg);
                halt_forever();
            }
        }
    }
}

#[inline]
fn deliver_el0_brk<const N: usize>(cpu: &mut CpuState, cache: &mut BlockCache<'_, N>) -> bool {
    if cpu.current_el != 0 || cpu.vbar_el1 == 0 {
        return false;
    }
    cpu.elr_el1 = cpu.pc;
    cpu.spsr_el1 = (cpu.nzcv & 0xF000_0000) | (cpu.daif & 0x3C0) | (cpu.pan & (1 << 22));
    cpu.esr_el1 = (0x3Cu64 << 26) | (1u64 << 25) | (cpu.exit_arg & 0xFFFF);
    if (cpu.sctlr_el1 & (1 << 23)) == 0 {
        cpu.pan = 1 << 22;
    }
    cpu.current_el = 1 << 2;
    if (cpu.sp_sel & 1) == 0 {
        cpu.sp_el0 = cpu.sp;
        cpu.sp = cpu.sp_el1;
        cpu.sp_sel = 1;
    }
    cpu.daif |= 0x3C0;
    cpu.excl_addr = 0;
    cache.clear_last_slot();
    cpu.pc = cpu.vbar_el1.wrapping_add(0x400);
    true
}

struct HudBuf {
    buf: [u8; 240],
    len: usize,
}
impl HudBuf {
    fn new() -> Self {
        Self {
            buf: [0; 240],
            len: 0,
        }
    }
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}
impl core::fmt::Write for HudBuf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let avail = self.buf.len().saturating_sub(self.len);
        let n = s.len().min(avail);
        self.buf[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
        Ok(())
    }
}

fn draw_fatal_hud(tag: &str, pc: u64, arg: u64) {
    let mut hud = HudBuf::new();
    let _ = write!(hud, "[Silica FATAL] {} PC={:#x} ARG={:#x}", tag, pc, arg);
    fb::draw_hud_line(hud.as_str(), true);
}

#[inline]
fn halt_forever() -> ! {
    loop {
        unsafe {
            core::arch::asm!("cli; hlt", options(nomem, nostack));
        }
    }
}
