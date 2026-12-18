//! Clean-room bare-metal Ring 0 driver for Intel Xe2-LPG / Arc 130V (`8086:64A0`, Lunar Lake).
//!
//! Phase 1 (current):
//! - PCIe Bus 0 probe for Intel Display Controller (`vendor=0x8086`, `class=0x03`),
//!   extracting 64-bit BAR0 (GTTMMADR: 8 MiB MMIO + 8 MiB GGTT) and BAR2 (GMADR).
//! - Pre-MMIO x86_64 CR3 page-table check so BAR0 is never touched unless mapped.
//! - `GMD_ID` (`0x0D8C`) IP version readout + GT/Render Forcewake acquisition.
//! - Non-destructive GGTT scan (preserves UEFI GOP scanout mappings in lower GGTT).
//! - Clean-room CSS v1.0 parser for Intel `lnl_guc.bin` (CSS header + uCode + RSA-3072).
//! - Safe high-GGTT (`0x1000_0000`) mapping + WOPCM / RSA-in-GGTT / GuC DMA upload
//!   and `GUC_STATUS` (`0xC000`) BootROM & uKernel telemetry.
//!
//! Zero external driver code (written cleanly from public Intel Xe2 hardware specifications).
//! Never resets display pipes or disturbs UEFI GOP scanout.

use core::arch::asm;
use core::fmt::Write;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};

use crate::pci;
use crate::serial::SerialPort;

// ---- Intel Xe2 / Gen12+ MMIO Register Offsets (relative to BAR0) ----

const REG_GMD_ID: u32 = 0x0D8C;

const REG_FORCEWAKE_RENDER: u32 = 0xA278;
const REG_FORCEWAKE_ACK_RENDER: u32 = 0x0D84;
const REG_FORCEWAKE_GT: u32 = 0xA188;
const REG_FORCEWAKE_ACK_GT_MTL: u32 = 0x0DFC; // Meteor Lake / Lunar Lake (Xe2) GT ACK
const REG_FORCEWAKE_ACK_GT: u32 = 0x130044;   // Legacy Gen12 GT ACK

const REG_GFX_FLSH_CNTL: u32 = 0x101008;

// GuC Status & Control
const REG_GUC_STATUS: u32 = 0xC000;
const REG_GUC_WOPCM_SIZE: u32 = 0xC050;
const REG_GUC_SHIM_CONTROL: u32 = 0xC064;
const REG_GUC_SHIM_CONTROL2: u32 = 0xC068;
const REG_SOFT_SCRATCH_BASE: u32 = 0xC180; // 16 dwords: 0xC180..0xC1BC (boot params)
const REG_UOS_RSA_SCRATCH_0: u32 = 0xC200; // GGTT offset of RSA-3072 sig on Gen12.5+/Xe2

// Gen11+ / Xe2 GuC Runtime HXG MMIO Mailbox & Doorbell
const REG_GUC_HOST_INTERRUPT: u32 = 0x1901F0; // Write BIT(0) to interrupt GuC
const REG_GUC_MMIO_MSG_BASE: u32 = 0x190240;  // 16 dwords: 0x190240..0x19027C

// HXG Message Header Bitfields
const HXG_ORIGIN_GUC: u32 = 1 << 31;
const HXG_TYPE_SHIFT: u32 = 28;
const HXG_TYPE_MASK: u32 = 0x7;
const HXG_TYPE_REQUEST: u32 = 0;
const HXG_TYPE_BUSY: u32 = 4;
const HXG_TYPE_RESPONSE_SUCCESS: u32 = 7;

// GuC v70 HXG Action Opcodes
const GUC_ACTION_GET_HWCONFIG: u32 = 0x4100;
#[allow(dead_code)]
const GUC_ACTION_REGISTER_CTB: u32 = 0x4505;
#[allow(dead_code)]
const GUC_ACTION_CONTROL_CTB: u32 = 0x4509;
#[allow(dead_code)]
const GUC_CTB_TYPE_HOST2GUC: u32 = 0;
#[allow(dead_code)]
const GUC_CTB_TYPE_GUC2HOST: u32 = 1;
#[allow(dead_code)]
const GUC_CTB_CONTROL_ENABLE: u32 = 1;
#[allow(dead_code)]
const CTB_RING_SIZE: u32 = 4096;

// GuC DMA Engine
const REG_DMA_ADDR_0_LOW: u32 = 0xC300;
const REG_DMA_ADDR_0_HIGH: u32 = 0xC304;
const REG_DMA_ADDR_1_LOW: u32 = 0xC308;
const REG_DMA_ADDR_1_HIGH: u32 = 0xC30C;
const REG_DMA_COPY_SIZE: u32 = 0xC310;
const REG_DMA_CTRL: u32 = 0xC314;
const REG_DMA_GUC_WOPCM_OFFSET: u32 = 0xC340;

// Engine diagnostic bases (RCS0 & BCS0)
const REG_RCS0_BASE: u32 = 0x02000;
const REG_BCS0_BASE: u32 = 0x22000;
const RING_TAIL_OFF: u32 = 0x30;
const RING_HEAD_OFF: u32 = 0x34;
const RING_START_OFF: u32 = 0x38;
const RING_CTL_OFF: u32 = 0x3C;
const RING_HWS_PGA_OFF: u32 = 0x80;
const RING_EXECLIST_STATUS_LO: u32 = 0x234;
const RING_CTX_CTRL_OFF: u32 = 0x244;
const RING_MODE_OFF: u32 = 0x29C;
const RING_CONTEXT_STATUS_PTR_OFF: u32 = 0x3A0;
const RING_EL_SQ_LO_OFF: u32 = 0x510;
const RING_EL_SQ_HI_OFF: u32 = 0x514;
const RING_EL_CTRL_OFF: u32 = 0x550;

// GuC bitfields
const GUC_WOPCM_SIZE_LOCKED: u32 = 1 << 0;
const GUC_WOPCM_OFFSET_VALID: u32 = 1 << 0;
const DMA_ADDRESS_SPACE_WOPCM: u32 = 7 << 16;
const DMA_CTRL_START_DMA: u32 = 1 << 0;
const DMA_CTRL_UOS_MOVE: u32 = 1 << 4;

// Standard GuC Shim Control flags (enable read cache logic, SRAM/WOPCM cache, MIA clock gating)
const GUC_SHIM_DEFAULT: u32 = (1 << 0) // DISABLE_SRAM_INIT_TO_ZEROES
    | (1 << 1)  // ENABLE_READ_CACHE_LOGIC
    | (1 << 3)  // ENABLE_READ_CACHE_FOR_SRAM_DATA
    | (1 << 4)  // ENABLE_READ_CACHE_FOR_WOPCM_DATA
    | (1 << 11) // ENABLE_MIA_CACHING
    | (1 << 12) // ENABLE_READ_CACHE_FOR_WOPCM_DATA_2
    | (1 << 15); // ENABLE_MIA_CLOCK_GATING

// GuC status fields (`GUC_STATUS` 0xC000)
const GS_BOOTROM_SHIFT: u32 = 1;
const GS_BOOTROM_MASK: u32 = 0x7F;
const GS_UKERNEL_SHIFT: u32 = 8;
const GS_UKERNEL_MASK: u32 = 0xFF;

const GS_BOOTROM_JUMP_PASSED: u32 = 0x76;
const GS_BOOTROM_RSA_FAILED: u32 = 0x50;
const GS_UKERNEL_READY: u32 = 0xF0;

// GGTT layout inside 16 MiB BAR0:
// - 0x000000..0x7FFFFF: MMIO registers (8 MiB)
// - 0x800000..0xFFFFFF: GGTT PTEs (8 MiB = 1,048,576 x 8-byte PTEs -> 4 GiB GGTT space)
const BAR0_SIZE: u64 = 16 * 1024 * 1024;
const BAR2_DEFAULT_SIZE: u64 = 256 * 1024 * 1024;
const GGTT_OFFSET_IN_BAR0: u64 = 8 * 1024 * 1024;

// Safe high GGTT window (256 MiB): completely above WOPCM (0..4 MiB) and UEFI GOP scanout,
// and well below GUC_GGTT_TOP (0xFEE0_0000).
const GGTT_FW_BASE: u32 = 0x1000_0000;
const GGTT_RSA_BASE: u32 = 0x1010_0000;
const GGTT_LOG_BASE: u32 = 0x1011_0000;
const GGTT_ADS_BASE: u32 = 0x1012_0000;
#[allow(dead_code)]
const GGTT_H2G_DESC: u32 = 0x1014_0000;
#[allow(dead_code)]
const GGTT_H2G_BUFF: u32 = 0x1014_1000;
#[allow(dead_code)]
const GGTT_G2H_DESC: u32 = 0x1014_2000;
#[allow(dead_code)]
const GGTT_G2H_BUFF: u32 = 0x1014_3000;
const GGTT_HWCFG_BUF: u32 = 0x1015_0000;
const GGTT_BCS_LRC: u32 = 0x1020_0000;  // 0x1020_0000=PPHWSP, 0x1020_1000=LRC reg state (16 KiB)
const GGTT_BCS_RING: u32 = 0x1021_0000; // 4 KiB BCS0 command ring
const GGTT_TEST_OUT: u32 = 0x1022_0000; // 4 KiB output page for MI_STORE_DATA_IMM test
const GGTT_BCS_HWS: u32 = 0x1022_1000;  // Dedicated 4 KiB BCS0 Engine Hardware Status Page (never wiped on LRC reuse)
const GGTT_RCS_HWS: u32 = 0x1022_2000;  // Dedicated 4 KiB RCS0 Engine Hardware Status Page (never wiped on LRC reuse)

// ---- Global State ----

static XE_READY: AtomicBool = AtomicBool::new(false);
static XE_GUC_READY: AtomicBool = AtomicBool::new(false);
static XE_BAR0: AtomicU64 = AtomicU64::new(0);
static XE_BAR0_SIZE: AtomicU64 = AtomicU64::new(0);
static XE_BAR2: AtomicU64 = AtomicU64::new(0);
static XE_BAR2_SIZE: AtomicU64 = AtomicU64::new(0);
static XE_DEV_ID: AtomicU64 = AtomicU64::new(0);
static XE_GMD_ID: AtomicU64 = AtomicU64::new(0);
static XE_GUC_ST_INIT: AtomicU64 = AtomicU64::new(0);
static XE_GUC_ST_FINAL: AtomicU64 = AtomicU64::new(0);
static XE_WOPCM_FINAL: AtomicU64 = AtomicU64::new(0);
static XE_SHIM2: AtomicU64 = AtomicU64::new(0);
static XE_PTE0: AtomicU64 = AtomicU64::new(0);
static XE_HXG_HWCFG: AtomicU64 = AtomicU64::new(0);
static XE_HXG_HWCFG_DATA: AtomicU64 = AtomicU64::new(0); // (fill_resp << 32) | first_non_zero_kv
static XE_HXG_CTB: AtomicU64 = AtomicU64::new(0); // (g2h_resp << 32) | h2g_resp
static XE_HXG_CTB_CTRL: AtomicU64 = AtomicU64::new(0); // (ctrl_resp << 32) | mode_used
static XE_FLAGS: AtomicU64 = AtomicU64::new(0); // bit0=fw_gt bit1=fw_render bit2=dma_done bit3=mapped bit4=ctb_ok

static GUC_FW_PHYS: AtomicU64 = AtomicU64::new(0);
static GUC_FW_LEN: AtomicU64 = AtomicU64::new(0);
static DMA_ARENA_PHYS: AtomicU64 = AtomicU64::new(0);
static DMA_ARENA_SIZE: AtomicU64 = AtomicU64::new(0);

/// Called by `boot-uefi` before `ExitBootServices` after loading `\EFI\Silica\fw\lnl_guc.bin`.
pub fn set_guc_firmware(phys_addr: u64, len: usize) {
    GUC_FW_PHYS.store(phys_addr, Ordering::Release);
    GUC_FW_LEN.store(len as u64, Ordering::Release);
}

/// Called by `boot-uefi` before `ExitBootServices` to register a physically contiguous DMA arena.
pub fn set_dma_arena(phys_addr: u64, size: u64) {
    DMA_ARENA_PHYS.store(phys_addr, Ordering::Release);
    DMA_ARENA_SIZE.store(size, Ordering::Release);
}

#[inline]
pub fn is_ready() -> bool {
    XE_READY.load(Ordering::Acquire)
}

#[inline]
pub fn guc_ready() -> bool {
    XE_GUC_READY.load(Ordering::Acquire)
}

#[inline]
pub fn bar0_range() -> (u64, u64) {
    (XE_BAR0.load(Ordering::Acquire), XE_BAR0_SIZE.load(Ordering::Acquire))
}

#[inline]
pub fn bar2_range() -> (u64, u64) {
    (XE_BAR2.load(Ordering::Acquire), XE_BAR2_SIZE.load(Ordering::Acquire))
}

#[inline]
pub fn dma_arena_range() -> (u64, u64) {
    (DMA_ARENA_PHYS.load(Ordering::Acquire), DMA_ARENA_SIZE.load(Ordering::Acquire))
}

#[inline]
pub fn guc_fw_range() -> (u64, u64) {
    (GUC_FW_PHYS.load(Ordering::Acquire), GUC_FW_LEN.load(Ordering::Acquire))
}

// ---- Low-Level Helpers ----

#[inline]
fn mmio_r32(bar0: u64, off: u32) -> u32 {
    unsafe { core::ptr::read_volatile((bar0 + off as u64) as *const u32) }
}

#[inline]
fn mmio_w32(bar0: u64, off: u32, val: u32) {
    unsafe { core::ptr::write_volatile((bar0 + off as u64) as *mut u32, val) }
}

#[inline]
fn ggtt_r64(bar0: u64, page_idx: u32) -> u64 {
    let addr = bar0 + GGTT_OFFSET_IN_BAR0 + (page_idx as u64) * 8;
    unsafe { core::ptr::read_volatile(addr as *const u64) }
}

#[inline]
fn ggtt_w64(bar0: u64, page_idx: u32, pte: u64) {
    if !(0x10000..0x100000).contains(&page_idx) { return; }
    let addr = bar0 + GGTT_OFFSET_IN_BAR0 + (page_idx as u64) * 8;
    unsafe { core::ptr::write_volatile(addr as *mut u64, pte) }
}

#[inline]
fn clflush_range(phys: u64, len: usize) {
    if len == 0 {
        return;
    }
    let mut p = phys & !63u64;
    let end = phys.saturating_add(len as u64);
    if dbt_arm64e::host_isa().clflushopt {
        while p < end {
            unsafe {
                asm!("clflushopt [{}]", in(reg) p as *const u8, options(nostack, preserves_flags));
            }
            p = p.saturating_add(64);
        }
        unsafe {
            asm!("mfence", options(nostack, preserves_flags));
        }
    } else {
        while p < end {
            unsafe {
                asm!("clflush [{}]", in(reg) p as *const u8, options(nostack, preserves_flags));
            }
            p = p.saturating_add(64);
        }
        fence(Ordering::SeqCst);
    }
}

/// Walk the currently active x86_64 CR3 page tables to verify that `va` is mapped present.
/// Prevents any surprise `#PF` if UEFI did not identity-map a high 64-bit PCI BAR.
fn is_x64_va_mapped(va: u64) -> bool {
    let cr3: u64;
    unsafe {
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack, preserves_flags));
    }
    let pml4_pa = cr3 & 0x000F_FFFF_FFFF_F000;
    let i4 = ((va >> 39) & 0x1FF) as usize;
    let i3 = ((va >> 30) & 0x1FF) as usize;
    let i2 = ((va >> 21) & 0x1FF) as usize;
    let i1 = ((va >> 12) & 0x1FF) as usize;

    unsafe {
        let pml4e = core::ptr::read_volatile((pml4_pa as *const u64).add(i4));
        if (pml4e & 1) == 0 {
            return false;
        }
        let pdpt_pa = pml4e & 0x000F_FFFF_FFFF_F000;
        let pdpte = core::ptr::read_volatile((pdpt_pa as *const u64).add(i3));
        if (pdpte & 1) == 0 {
            return false;
        }
        if (pdpte & (1 << 7)) != 0 {
            return true; // 1 GiB huge page
        }
        let pd_pa = pdpte & 0x000F_FFFF_FFFF_F000;
        let pde = core::ptr::read_volatile((pd_pa as *const u64).add(i2));
        if (pde & 1) == 0 {
            return false;
        }
        if (pde & (1 << 7)) != 0 {
            return true; // 2 MiB huge page
        }
        let pt_pa = pde & 0x000F_FFFF_FFFF_F000;
        let pte = core::ptr::read_volatile((pt_pa as *const u64).add(i1));
        (pte & 1) != 0
    }
}

fn forcewake_acquire_any(bar0: u64, req_reg: u32, ack_reg_a: u32, ack_reg_b: u32) -> bool {
    // Bit 0 = kernel forcewake domain bit; upper 16 bits = write-enable mask.
    mmio_w32(bar0, req_reg, 0x0001_0001);
    let _ = mmio_r32(bar0, req_reg); // posting read
    for _ in 0..200_000 {
        if (mmio_r32(bar0, ack_reg_a) & 1) != 0 || (mmio_r32(bar0, ack_reg_b) & 1) != 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

/// Send a synchronous HXG Request to the running GuC over Gen11+/Xe2 MMIO mailbox
/// (`0x190240..0x19027C` + doorbell `0x1901F0`). Returns raw HXG response dword 0.
fn guc_mmio_send(bar0: u64, msg: &[u32]) -> u32 {
    for (i, &w) in msg.iter().enumerate().take(16) {
        mmio_w32(bar0, REG_GUC_MMIO_MSG_BASE + (i as u32) * 4, w);
    }
    let _ = mmio_r32(bar0, REG_GUC_MMIO_MSG_BASE); // posting read
    fence(Ordering::SeqCst);
    mmio_w32(bar0, REG_GUC_HOST_INTERRUPT, 1);
    let _ = mmio_r32(bar0, REG_GUC_HOST_INTERRUPT);

    let mut hdr = 0u32;
    for _ in 0..2_000_000 {
        hdr = mmio_r32(bar0, REG_GUC_MMIO_MSG_BASE);
        if (hdr & HXG_ORIGIN_GUC) != 0 {
            let ty = (hdr >> HXG_TYPE_SHIFT) & HXG_TYPE_MASK;
            if ty != HXG_TYPE_BUSY {
                return hdr;
            }
        }
        core::hint::spin_loop();
    }
    hdr
}

#[inline]
const fn hxg_req_hdr(action: u32, data0: u32) -> u32 {
    (HXG_TYPE_REQUEST << HXG_TYPE_SHIFT) | ((data0 & 0x0FFF) << 16) | (action & 0xFFFF)
}

#[inline]
const fn hxg_is_success(hdr: u32) -> bool {
    (hdr & HXG_ORIGIN_GUC) != 0 && ((hdr >> HXG_TYPE_SHIFT) & HXG_TYPE_MASK) == HXG_TYPE_RESPONSE_SUCCESS
}

/// Clean-room Intel GuC CSS v1.0 header layout (`lnl_guc.bin`).
#[derive(Clone, Copy, Debug)]
struct GucCssInfo {
    css_header_size: usize,
    ucode_size: usize,
    rsa_offset: usize,
    rsa_size: usize,
    ver_major: u8,
    ver_minor: u8,
    ver_patch: u8,
    date: u32,
}

fn parse_guc_css(fw: &[u8]) -> Option<GucCssInfo> {
    if fw.len() < 128 {
        return None;
    }
    let rd = |dw_idx: usize| -> u32 {
        let off = dw_idx * 4;
        u32::from_le_bytes([fw[off], fw[off + 1], fw[off + 2], fw[off + 3]])
    };
    let module_type = rd(0);
    let header_len_dw = rd(1) as usize;
    let vendor = rd(4);
    let date = rd(5);
    let size_dw = rd(6) as usize;
    let key_size_dw = rd(7) as usize;
    let modulus_size_dw = rd(8) as usize;
    let exponent_size_dw = rd(9) as usize;
    let ver_dw = rd(16);

    if module_type != 6 || vendor != 0x8086 {
        return None;
    }
    let rsa_meta_dw = key_size_dw
        .checked_add(modulus_size_dw)?
        .checked_add(exponent_size_dw)?;
    if header_len_dw <= rsa_meta_dw || size_dw <= header_len_dw {
        return None;
    }
    let css_header_size = (header_len_dw - rsa_meta_dw) * 4;
    let ucode_size = (size_dw - header_len_dw) * 4;
    let rsa_size = modulus_size_dw * 4;
    let rsa_offset = css_header_size.checked_add(ucode_size)?;
    if rsa_offset.checked_add(rsa_size)? > fw.len() || rsa_size == 0 || rsa_size > 4096 {
        return None;
    }
    Some(GucCssInfo {
        css_header_size,
        ucode_size,
        rsa_offset,
        rsa_size,
        ver_major: ((ver_dw >> 16) & 0xFF) as u8,
        ver_minor: ((ver_dw >> 8) & 0xFF) as u8,
        ver_patch: (ver_dw & 0xFF) as u8,
        date,
    })
}

/// Map a contiguous host physical buffer into GGTT at `ggtt_offset` (must be 4 KiB aligned).
/// Uses Xe2 GGTT PTE encoding: `phys_page | PRESENT(1)` (PAT0 coherent WB on Lunar Lake).
fn ggtt_map_range(bar0: u64, ggtt_offset: u32, phys_base: u64, len: usize) {
    if ggtt_offset < GGTT_FW_BASE || ggtt_offset & 4095 != 0
        || len as u64 > (1u64 << 32) - ggtt_offset as u64 {
        return;
    }
    let pages = len.div_ceil(4096);
    let base_idx = ggtt_offset >> 12;
    for i in 0..pages {
        let pa = (phys_base + (i as u64) * 4096) & 0x000F_FFFF_FFFF_F000;
        let pte = pa | 1u64; // Present, PAT0 (coherent WB)
        ggtt_w64(bar0, base_idx + (i as u32), pte);
    }
    if pages > 0 {
        let _ = ggtt_r64(bar0, base_idx + (pages - 1) as u32); // posting read before flush
    }
    // Flush GGTT writes to GPU
    fence(Ordering::SeqCst);
    mmio_w32(bar0, REG_GFX_FLSH_CNTL, 1);
    let _ = mmio_r32(bar0, REG_GFX_FLSH_CNTL);
}

fn device_name(dev_id: u16) -> &'static str {
    match dev_id {
        0x64A0 => "Intel Arc 130V/140V (Xe2-LPG Lunar Lake)",
        0x6420 | 0x64B0 | 0x64B1 => "Intel Lunar Lake (Xe2-LPG)",
        0xE20B | 0xE20C | 0xE20D | 0xE212 => "Intel Battlemage (Xe2-HPG)",
        0x7D40 | 0x7D45 | 0x7D55 | 0x7DD5 => "Intel Meteor Lake (Xe-LPG)",
        _ => "Intel Graphics Controller",
    }
}

// Each 1 GiB-spaced window (0..3 GiB, all within 32-bit VA) has its own PD and 32 contiguous PTs (64 MiB).
const GOP: u64 = 1 << 30;
const SRC: u64 = 2 << 30;
const DST: u64 = 3 << 30;
const ROOT: u64 = 0x200000;
const SCRATCH: u64 = 0x140000;
const BCS_HWS_DMA: u64 = 0x121000;
const RCS_HWS_DMA: u64 = 0x122000;
const DUMMY_ZERO: u64 = 0x3e0000; // Read-only zeroed 4 KiB PPGTT scratch page (prevents sampler/BLT overfetch faults)
const DUMMY_SINK: u64 = 0x3e1000; // Write-sink 4 KiB PPGTT scratch page (prevents RT/BLT overfetch faults)
#[allow(dead_code)]
const RCS_LRC: u32 = 0x10240000;
#[allow(dead_code)]
const RCS_RING: u32 = 0x10280000;
#[path = "xe2_3d.rs"]
pub(crate) mod xe2_3d;

static BCS_COPY_READY: AtomicBool = AtomicBool::new(false);
static BCS_FILL_READY: AtomicBool = AtomicBool::new(false);
static STARTED: AtomicBool = AtomicBool::new(false);
static BUSY: AtomicBool = AtomicBool::new(false);
static RESULTS: AtomicU64 = AtomicU64::new(0);
static RCS_OUT: AtomicU64 = AtomicU64::new(0);

pub fn bcs_ready() -> bool {
    bcs_copy_ready() || bcs_fill_ready()
}
static GOP_READY: AtomicBool = AtomicBool::new(false);
pub fn gop_ready() -> bool {
    GOP_READY.load(Ordering::Acquire) && bcs_copy_ready()
}
pub fn bcs_copy_ready() -> bool {
    BCS_COPY_READY.load(Ordering::Acquire)
}
pub fn bcs_fill_ready() -> bool {
    BCS_FILL_READY.load(Ordering::Acquire)
}

struct BcsEngine {
    bar: u64,
    dma: u64,
    tail: u32,
    fence_seq: u64,
    timed_out: bool,
    initialized: bool,
    gop: u64,
    stride: usize,
    height: usize,
    src_pt_used: usize,
    dst_pt_used: usize,
}
static mut ENGINE: BcsEngine = BcsEngine {
    bar: 0,
    dma: 0,
    tail: 0,
    fence_seq: 0,
    timed_out: false,
    initialized: false,
    gop: 0,
    stride: 0,
    height: 0,
    src_pt_used: 0,
    dst_pt_used: 0,
};

// Never spin on another CPU or reenter from an interrupt.
fn with_engine(f: impl FnOnce(&mut BcsEngine) -> bool) -> bool {
    if !bcs_ready() || BUSY.swap(true, Ordering::Acquire) {
        return false;
    }
    let ok = bcs_ready() && f(unsafe { &mut *core::ptr::addr_of_mut!(ENGINE) });
    BUSY.store(false, Ordering::Release);
    ok
}

fn write_context(lrc_phys: u64, ppgtt_phys: u64, b: u32, ring: u32, head: u32, tail_bytes: u32) {
    let reg_state = (lrc_phys + 0x1000) as *mut u32;

    unsafe {
        let mut i = 0usize;
        let mut w = |val: u32| {
            core::ptr::write_volatile(reg_state.add(i), val);
            i += 1;
        };
        w(0x0000_0000); // MI_NOOP
        // MI_LOAD_REGISTER_IMM: 14 register pairs (length = 2*14 - 1 = 0x1B), FORCE_POSTED (bit 12)
        w(0x1100_101B);
        w(b + RING_CTX_CTRL_OFF);
        w(0x0009_0009); // INHIBIT_SYN_CTX_SWITCH | ENGINE_CTX_RESTORE_INHIBIT
        w(b + RING_HEAD_OFF);
        w(head);
        w(b + RING_TAIL_OFF);
        w(tail_bytes);
        w(b + RING_START_OFF);
        w(ring);
        w(b + RING_CTL_OFF);
        w(0x0000_0001); // 4 KiB ring enabled
        w(b + 0x168);
        w(0); // BB_HEAD_U
        w(b + 0x140);
        w(0); // BB_HEAD_L
        w(b + 0x110);
        w(0); // BB_STATE
        w(b + 0x11C);
        w(0); // SBB_HEAD_U
        w(b + 0x114);
        w(0); // SBB_HEAD_L
        w(b + 0x1C0);
        w(0); // BB_PER_CTX_PTR
        w(b + 0x1C4);
        w(0); // INDIRECT_CTX
        w(b + 0x1C8);
        w(0); // INDIRECT_CTX_OFFSET
        w(b + 0x3A8);
        w(0); // CTX_TIMESTAMP
        w(0x0000_0000); // MI_NOOP
        // MI_LOAD_REGISTER_IMM: PDP0..PDP3 (8 register pairs -> len = 2*8 - 1 = 0x0F)
        w(0x1100_100F);
        w(b + 0x28C);
        w(0); // PDP3_UDW
        w(b + 0x288);
        w(0); // PDP3_LDW
        w(b + 0x284);
        w(0); // PDP2_UDW
        w(b + 0x280);
        w(0); // PDP2_LDW
        w(b + 0x27C);
        w(0); // PDP1_UDW
        w(b + 0x278);
        w(0); // PDP1_LDW
        w(b + 0x274);
        w((ppgtt_phys >> 32) as u32); // PDP0_UDW (PML4 hi)
        w(b + 0x270);
        w((ppgtt_phys as u32) | 3); // PDP0_LDW (PML4 lo | PRESENT | RW)
        w(0x0000_0000); // MI_NOOP
        // MI_BATCH_BUFFER_END (terminates Register State Context)
        w(0x0500_0000);
    }

    clflush_range(lrc_phys + 4096, 4096);
}

static BCS_TO_FENCE: AtomicU64 = AtomicU64::new(0); // (fval << 32) | seq
static BCS_TO_RING: AtomicU64 = AtomicU64::new(0);  // (head << 32) | tail
static BCS_TO_STAT: AtomicU64 = AtomicU64::new(0);  // (fw_ack << 32) | elst

pub(crate) fn bcs_timeout_diag() -> Option<(u32, u32, u32, u32, u32, u32)> {
    let f = BCS_TO_FENCE.load(Ordering::Acquire);
    if f == 0 {
        return None;
    }
    let r = BCS_TO_RING.load(Ordering::Acquire);
    let s = BCS_TO_STAT.load(Ordering::Acquire);
    Some(((f >> 32) as u32, f as u32, (r >> 32) as u32, r as u32, s as u32, (s >> 32) as u32))
}

fn forcewake_release(bar: u64) {
    mmio_w32(bar, REG_FORCEWAKE_GT, 0x0001_0000);
    mmio_w32(bar, REG_FORCEWAKE_RENDER, 0x0001_0000);
    let _ = mmio_r32(bar, REG_FORCEWAKE_ACK_GT_MTL);
}

/// Engine-only `GDRST` (`0x941C`) reset for BCS0 (`1 << 2`) or RCS0 (`1 << 1`).
/// Never writes bit 0 (full-GT reset would kill active GuC & GOP display scanout!).
pub(super) fn reset_engine(bar: u64, bit: u32) {
    if bit != (1 << 2) && bit != (1 << 1) {
        return;
    }
    mmio_w32(bar, 0x941C, bit);
    let _ = mmio_r32(bar, 0x941C);
    for _ in 0..100_000 {
        if (mmio_r32(bar, 0x941C) & bit) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

pub(super) fn ensure_forcewake(bar: u64) {
    let gt_ack = mmio_r32(bar, REG_FORCEWAKE_ACK_GT_MTL);
    if (gt_ack & 1) == 0 {
        let _ = forcewake_acquire_any(bar, REG_FORCEWAKE_GT, REG_FORCEWAKE_ACK_GT_MTL, REG_FORCEWAKE_ACK_GT_MTL);
    }
    let rnd_ack = mmio_r32(bar, REG_FORCEWAKE_ACK_RENDER);
    if (rnd_ack & 1) == 0 {
        let _ = forcewake_acquire_any(bar, REG_FORCEWAKE_RENDER, REG_FORCEWAKE_ACK_RENDER, REG_FORCEWAKE_ACK_RENDER);
    }
}

pub(super) fn drain_csb(bar: u64, b: u32, wait_idle: bool) {
    if wait_idle {
        // Wait for ELST idle, no pending active/ctx switch, AND RING_MI_MODE[9] (IDLE) set.
        for _ in 0..50_000 {
            let elst = mmio_r32(bar, b + RING_EXECLIST_STATUS_LO);
            let mi_mode = mmio_r32(bar, b + 0x9C);
            if (elst & 0x80) == 0 && (elst & 1) != 0 && (mi_mode & (1 << 9)) != 0 {
                break;
            }
            core::hint::spin_loop();
        }
    }
    let ptr = mmio_r32(bar, b + RING_CONTEXT_STATUS_PTR_OFF);
    let wr = ptr & 0xF;
    let rd = (ptr >> 8) & 0xF;
    if rd != wr {
        // Verified on real Xe2 silicon (`C=0x190a`): bits [3:0] = wr (0..11), bits [11:8] = rd (0..11),
        // bit 12 (0x1000) is a hardware status bit. ONLY write the 4-bit masked field 0x0F00_0000!
        mmio_w32(bar, b + RING_CONTEXT_STATUS_PTR_OFF, 0x0F00_0000 | (wr << 8));
        let _ = mmio_r32(bar, b + RING_CONTEXT_STATUS_PTR_OFF);
    }
}

fn launch_ctx(bar: u64, b: u32, lrc: u32, ctx_id: u32, first_init: bool) {
    ensure_forcewake(bar);
    drain_csb(bar, b, false);
    if first_init {
        let hws = if b == REG_BCS0_BASE { GGTT_BCS_HWS } else { GGTT_RCS_HWS };
        mmio_w32(bar, b + RING_HWS_PGA_OFF, hws);
        mmio_w32(bar, b + RING_MODE_OFF, 0x80008);
        mmio_w32(bar, b + 0x98, 0xFFFF_FFFF); // Mask RING_HWSTAM
        mmio_w32(bar, b + 0xA8, 0xFFFF_FFFF); // Mask RING_IMR
        let _ = mmio_r32(bar, b + RING_MODE_OFF);
    }
    // 0x319: LRC context descriptor flags verified passing `hw=011` on ThinkPad Lunar Lake Xe2
    // with `XEHP_SW_CTX_ID_SHIFT` at bit 39 (`ctx_id << 7`).
    mmio_w32(bar, b + RING_EL_SQ_LO_OFF, lrc | 0x319);
    mmio_w32(bar, b + RING_EL_SQ_HI_OFF, ctx_id << 7);
    // Clear ELSQ slots 1..7 so hardware never sees stale descriptors
    for slot in 1..8u32 {
        mmio_w32(bar, b + RING_EL_SQ_LO_OFF + slot * 8, 0);
        mmio_w32(bar, b + RING_EL_SQ_HI_OFF + slot * 8, 0);
    }
    let _ = mmio_r32(bar, b + RING_EL_SQ_HI_OFF);
    fence(Ordering::SeqCst);
    mmio_w32(bar, b + RING_EL_CTRL_OFF, 1);
}

// Nonzero 10-bit software context IDs. Wrap only after retiring the previous fence.
#[allow(dead_code)]
pub(super) fn context_id(seq: u64) -> u32 { ((seq - 1) % 1023 + 1) as u32 }

fn xy(x: usize, y: usize) -> u32 {
    (x as u32) | ((y as u32) << 16)
}
fn extent(p: usize, x: usize, y: usize, w: usize, h: usize) -> Option<usize> {
    let right = x.checked_add(w)?;
    let bottom = y.checked_add(h)?;
    if w == 0 || h == 0 || p > 32764 || p & 3 != 0 || right > p / 4 || bottom > 16384 {
        return None;
    }
    let bytes = (bottom - 1) * p + right * 4;
    (bytes <= 64 << 20).then_some(bytes)
}

#[inline]
fn touched_bcs_pages(p: usize, y: usize, h: usize) -> core::ops::Range<usize> {
    let start = y.saturating_mul(p) / 16384;
    let end = y.saturating_add(h).saturating_mul(p).div_ceil(16384);
    start..end
}

#[derive(Clone, Copy, Default)]
struct Plane {
    surf: u32,
    live: u32,
    ctl: u32,
    stride: u32,
    offset: u32,
    size: u32,
}
impl Plane {
    fn read(bar: u64, pipe: u32) -> Self {
        let reg = |off| mmio_r32(bar, 0x70180 + pipe * 0x1000 + off);
        Self {
            ctl: reg(0),
            stride: reg(8),
            size: reg(0x10),
            surf: reg(0x1c),
            offset: reg(0x24),
            live: reg(0x2c),
        }
    }
    fn linear(self, w: usize, h: usize, pitch: usize) -> bool {
        self.ctl & (1 << 31) != 0
            && self.ctl & ((7 << 10) | 3) == 0
            && self.offset == 0
            && (self.stride as usize & 0x7ff) * 64 == pitch
            && (self.size & 0x1fff) as usize + 1 == w
            && ((self.size >> 16) & 0x1fff) as usize + 1 == h
    }
}

#[derive(Default)]
struct GopProbe {
    plane: Plane,
    surf_pte0: u64,
    off_pte0: u64,
    surf_stage: &'static str,
    surf_page: u64,
    surf_entry: u64,
    surf_rd: u32,
    surf_token: u32,
    selected: u64,
    local: bool,
    rd: u32,
    px: u32,
    ok: bool,
}

// GGTT bit 1 denotes device memory. In a PPGTT leaf it grants
// write permission, so translate the domain independently before probing.
const PPGTT_DM: u64 = 1 << 11;
fn scanout_leaf(entry: u64, dma: u64, local: bool) -> Option<u64> {
    let addr = entry & 0x0000_ffff_ffff_f000;
    if entry & 1 == 0 || (entry & 2 != 0) != local || addr == 0
        || (!local && (dma..dma + 0x400000).contains(&addr)) {
        return None;
    }
    Some(addr | 0x19 | if local { PPGTT_DM } else { 0 })
}
fn fill_domain(local_dst: bool) -> u32 {
    if local_dst { 0 } else { 1 << 31 }
}

impl BcsEngine {
    fn pt(&self, va: u64) -> u64 {
        self.dma + ROOT + 0x7000 + (va >> 30) * 0x20000
    }
    fn tables(&self) {
        // Xe2 (Lunar Lake, vm_max_level = 4) hardware walks 5-level PPGTT:
        // PML5 (+0x0000) -> PML4 (+0x1000) -> PDPT (+0x2000) -> PD (+0x3000..+0x6fff) -> PT (+0x7000..+0x86fff)
        let root = self.dma + ROOT;
        let src_dummy = (self.dma + DUMMY_ZERO) | 1;
        let dst_dummy = (self.dma + DUMMY_SINK) | 3;
        unsafe {
            core::ptr::write_bytes((self.dma + DUMMY_ZERO) as *mut u8, 0, 8192);
            *(root as *mut u64) = (root + 0x1000) | 3; // PML5[0] -> PML4
            *((root + 0x1000) as *mut u64) = (root + 0x2000) | 3; // PML4[0] -> PDPT
            for i in 0..4u64 {
                let pd = root + 0x3000 + i * 4096;
                *((root + 0x2000 + i * 8) as *mut u64) = pd | 3; // PDPT[i] -> PD (1 GiB windows)
                for j in 0..32u64 {
                    *((pd + j * 8) as *mut u64) = (self.pt(i << 30) + j * 4096) | 3;
                }
            }
            for i in 0..8u64 {
                *((self.pt(0) + 8 * i) as *mut u64) = (self.dma + SCRATCH + i * 4096) | 3;
            }
            let src_pt = self.pt(SRC) as *mut u64;
            let dst_pt = self.pt(DST) as *mut u64;
            for idx in 0..(32 * 512) {
                *src_pt.add(idx) = src_dummy;
                *dst_pt.add(idx) = dst_dummy;
            }
        }
        clflush_range(self.dma + DUMMY_ZERO, 8192);
        clflush_range(root, 0x87000);
    }

    // Probe both ends through BCS before granting write access. A uniform desktop
    // background is insufficient evidence that two address spaces share a page.
    fn challenge(
        &mut self,
        base: u64,
        pitch: usize,
        x: usize,
        y: usize,
        report: &mut GopProbe,
    ) -> bool {
        let cpu = (base + (pitch * y + 4 * x) as u64) as *mut u32;
        let scratch = self.dma + SCRATCH + 0x7000;
        let old = unsafe { cpu.read_volatile() };
        let token = old ^ 0x005a3cc3;
        unsafe {
            cpu.write_volatile(token);
            (scratch as *mut u32).write_volatile(!token)
        }
        // Drain WC writes and evict any WB alias before asking BCS to read.
        clflush_range(cpu as u64, 4);
        clflush_range(scratch, 64);
        let done = self.bcs_copy_rect_ppgtt(GOP, pitch, x, y, 0x7000, 256, 0, 0, 16, 1);
        clflush_range(scratch, 64);
        let observed = unsafe { (scratch as *const u32).read_volatile() };
        unsafe { cpu.write_volatile(old) }
        clflush_range(cpu as u64, 4);
        report.rd = observed;
        report.px = old;
        done && observed == token
    }

    fn map_gop(&mut self) -> GopProbe {
        let mut info = GopProbe::default();
        let (base, size) = crate::fb::fb_range();
        let (w, h) = crate::fb::dims();
        let (bar2, len) = bar2_range();
        let Some(offset) = base.checked_sub(bar2) else {
            return info;
        };
        if w < 16
            || h == 0
            || size == 0
            || size > 64 << 20
            || offset & 4095 != 0
            || offset.saturating_add(size) > len
        {
            return info;
        }
        let pitch = size as usize / h;
        if extent(pitch, 0, 0, w, h).is_none() || pitch % 64 != 0 || pitch * h != size as usize {
            return info;
        }
        let planes = [Plane::read(self.bar, 0), Plane::read(self.bar, 1)];
        info.plane = planes
            .iter()
            .copied()
            .find(|p| p.ctl >> 31 != 0)
            .unwrap_or_default();
        info.surf_stage = "geometry";
        info.surf_pte0 = ggtt_r64(self.bar, info.plane.surf >> 12);
        info.off_pte0 = ggtt_r64(self.bar, (offset >> 12) as u32);
        let Some(plane) = planes.into_iter().find(|p| p.linear(w, h, pitch)) else {
            return info;
        };
        info.plane = plane;
        let surface = (plane.surf & 0xfffff000) as u64;
        info.surf_pte0 = ggtt_r64(self.bar, (surface >> 12) as u32);
        info.surf_stage = "skipped";
        let live = (plane.live & 0xfffff000) as u64;
        let candidates = [if live == 0 { surface } else { live }, surface, offset];
        let pages = size.div_ceil(4096);
        'candidate: for (idx, start) in candidates.into_iter().enumerate() {
            let end = start.saturating_add(size);
            let overlaps_high = start < 0x1040_0000 && end > GGTT_FW_BASE as u64;
            if self.timed_out
                || end > (1u64 << 32)
                || overlaps_high
                || candidates[..idx].contains(&start)
            {
                continue;
            }
            let is_surf = start == surface;
            let local = ggtt_r64(self.bar, (start >> 12) as u32) & 2 != 0;
            // Real Lunar Lake silicon confirmed that PPGTT DM(bit 11) reads on DSM scanout pages
            // stall BCS0; skip local/DSM scanout probing so BCS0 stays healthy (copy=true, fill=true)
            // while fb.rs uses its fast 64-bit dirty-diff shadow framebuffer for final scanout.
            if local {
                if is_surf {
                    info.surf_stage = "dsm-shadow-fb";
                }
                continue;
            }
            for i in 0..pages {
                let entry = ggtt_r64(self.bar, ((start >> 12) + i) as u32);
                let Some(leaf) = scanout_leaf(entry, self.dma, local) else {
                    if is_surf {
                        info.surf_stage = if entry & 1 == 0 { "absent" }
                            else if (entry & 2 != 0) != local { "mixed" } else { "unsafe-pa" };
                        info.surf_page = i;
                        info.surf_entry = entry;
                    }
                    continue 'candidate;
                };
                // The two markers only prove the endpoints. Require the entire
                // local mapping to match the contiguous BAR2-relative DSM span.
                if local && leaf & !4095 != offset + i * 4096 {
                    if is_surf {
                        info.surf_stage = "dsm-offset";
                        info.surf_page = i;
                        info.surf_entry = entry;
                    }
                    continue 'candidate;
                }
                unsafe { *((self.pt(GOP) + 8 * i) as *mut u64) = leaf; }
            }
            clflush_range(self.pt(GOP), pages as usize * 8);
            for (x,y,stage) in [(0,0,"read-first"), (w-16,h-1,"read-last")] {
                let matched = self.challenge(base, pitch, x, y, &mut info);
                if is_surf && y == 0 {
                    info.surf_rd = info.rd;
                    info.surf_token = info.px ^ 0x005a3cc3;
                }
                if !matched {
                    if is_surf {
                        info.surf_stage = if self.timed_out { "timeout" } else { stage };
                        info.surf_rd = info.rd;
                        info.surf_token = info.px ^ 0x005a3cc3;
                    }
                    continue 'candidate;
                }
            }
            if is_surf { info.surf_stage = "changed"; }
            // Reject PTE changes between discovery and promotion.
            for i in 0..pages {
                let p = (self.pt(GOP) + 8 * i) as *mut u64;
                let entry = ggtt_r64(self.bar, ((start >> 12) + i) as u32);
                if scanout_leaf(entry, self.dma, local) != Some(unsafe { p.read() }) {
                    continue 'candidate;
                }
            }
            for i in 0..pages {
                let p = (self.pt(GOP) + 8 * i) as *mut u64;
                unsafe { p.write(p.read() | 2) }
            }
            clflush_range(self.pt(GOP), pages as usize * 8);
            // Verify the reverse direction and restore the CPU pixel even on timeout.
            let cpu = base as *mut u32;
            let old = unsafe { cpu.read_volatile() };
            let mark = old ^ 0x00c35aa5;
            let scratch = self.dma + SCRATCH + 0x7000;
            unsafe { (scratch as *mut u32).write_volatile(mark) }
            clflush_range(scratch, 64);
            let done = self.bcs_copy_rect_ppgtt(0x7000, 256, 0, 0, GOP, pitch, 0, 0, 1, 1);
            clflush_range(base, 4);
            info.px = unsafe { cpu.read_volatile() };
            unsafe { cpu.write_volatile(old) }
            clflush_range(base, 4);
            if is_surf && (!done || info.px != mark) {
                info.surf_stage = "reverse";
                info.surf_rd = info.px;
                info.surf_token = mark;
            }
            if !done || info.px != mark {
                continue;
            }
            // Repeat the original, unmodified pixel comparison for the diagnostic.
            let done = self.bcs_copy_rect_ppgtt(GOP, pitch, 0, 0, 0x7000, 256, 0, 0, 16, 1);
            clflush_range(scratch, 64);
            info.rd = unsafe { (scratch as *const u32).read_volatile() };
            info.px = unsafe { cpu.read_volatile() };
            if is_surf && (!done || info.rd != old || info.px != old) {
                info.surf_stage = "restore";
                info.surf_rd = info.rd;
                info.surf_token = old;
            }
            if done && info.rd == old && info.px == old {
                self.gop = base;
                self.stride = pitch;
                self.height = h;
                info.ok = true;
                info.selected = start;
                info.local = local;
                if is_surf { info.surf_stage = "ok"; }
                break;
            }
        }
        info
    }

    fn map(
        &mut self,
        window: u64,
        len: usize,
        flush: core::ops::Range<usize>,
        mut page: impl FnMut(usize) -> Option<u64>,
    ) -> bool {
        let count = len.div_ceil(16384);
        if count == 0 || count > 4096 {
            return false;
        }
        let dma = self.dma;
        let pt = self.pt(window) as *mut u64;
        let dummy = if window == SRC {
            (dma + DUMMY_ZERO) | 1
        } else {
            (dma + DUMMY_SINK) | 3
        };
        let prev_used = if window == SRC {
            &mut self.src_pt_used
        } else {
            &mut self.dst_pt_used
        };
        for i in 0..count {
            let valid_pa = page(i).filter(|&pa| {
                pa & 16383 == 0
                    && crate::valid_guest_range(pa, 16384)
                    && !(pa < dma + 0x400000 && pa + 16384 > dma)
            });
            let Some(pa) = valid_pa else {
                let clear_end = (i * 4 + 16).max(*prev_used).min(16384);
                for k in 0..clear_end {
                    unsafe {
                        *pt.add(k) = dummy;
                    }
                }
                clflush_range(pt as u64, clear_end.max(4) * 8);
                *prev_used = 0;
                return false;
            };
            // Flush only the 16 KiB guest pages touched by `[y .. y + h)` before device access.
            if flush.contains(&i) {
                clflush_range(pa, 16384);
            }
            for j in 0..4 {
                unsafe {
                    *pt.add(i * 4 + j) = (pa + j as u64 * 4096) | 3;
                }
            }
        }
        // Replace all retired trailing PTEs (plus 64 KiB prefetch guard) with safe dummy scratch
        // so shrinking surfaces never retain stale guest PTEs in BCS0 PPGTT.
        let new_ptes = count * 4;
        let pte_end = (new_ptes + 16).max(*prev_used).min(16384);
        for k in new_ptes..pte_end {
            unsafe {
                *pt.add(k) = dummy;
            }
        }
        *prev_used = new_ptes;
        clflush_range(pt as u64, pte_end.max(4) * 8);
        true
    }

    // Invalidate speculative CPU refills on touched destination pages after the fence retires.
    fn finish_dst(&self, bytes: usize, flush: core::ops::Range<usize>) -> bool {
        let max_pages = bytes.div_ceil(16384);
        for i in flush.start.min(max_pages)..flush.end.min(max_pages) {
            let pte = unsafe { *((self.pt(DST) + i as u64 * 32) as *const u64) };
            clflush_range(pte & !4095, 16384);
        }
        true
    }

    fn submit(&mut self, cmd: &[u32]) -> bool {
        // Persistent single-context ring buffer + direct RING_TAIL MMIO writes (avoids CSB FIFO exhaustion
        // on Lunar Lake Xe2 `E=40003018`), padding with MI_NOOP so packets never straddle ring wrap.
        let ring = self.dma + 0x110000;
        let out = self.dma + 0x120000;
        if self.timed_out || cmd.len() > 1000 || cmd.len() % 2 != 0 { return false; }
        self.fence_seq += 1;
        let seq = self.fence_seq;
        let old_tail = self.tail;
        let mut pos = (old_tail as usize / 4) & 1023;
        unsafe {
            if pos + cmd.len() + 12 >= 1024 {
                for k in pos..1024 {
                    core::ptr::write_volatile((ring as *mut u32).add(k), 0);
                }
                pos = 0;
            }
            // Invalidate translations before BLT with required Post-Sync Store DW (bit 14).
            for packet in [
                &[
                    (0x26 << 23) | (1 << 18) | (1 << 14) | 3,
                    (GGTT_TEST_OUT + 72) | 4,
                    0,
                    0,
                    0,
                    0,
                ][..],
                cmd,
                &[
                    (0x26 << 23) | (1 << 14) | 3,
                    (GGTT_TEST_OUT + 64) | 4,
                    0,
                    seq as u32,
                    (seq >> 32) as u32,
                    0,
                ],
            ] {
                core::ptr::copy_nonoverlapping(
                    packet.as_ptr(),
                    (ring as *mut u32).add(pos),
                    packet.len(),
                );
                pos += packet.len();
            }
        }
        let tail = (pos * 4) as u32;
        clflush_range(ring, 4096);
        let lrc_phys = self.dma + 0x100000;
        let was_init = self.initialized;
        if !was_init {
            unsafe { core::ptr::write_bytes(lrc_phys as *mut u8, 0, 0x8000); }
            write_context(
                lrc_phys,
                self.dma + ROOT,
                REG_BCS0_BASE,
                GGTT_BCS_RING,
                0,
                tail,
            );
            clflush_range(lrc_phys, 0x8000);
            self.initialized = true;
            launch_ctx(self.bar, REG_BCS0_BASE, GGTT_BCS_LRC, 1, true);
        } else {
            ensure_forcewake(self.bar);
            fence(Ordering::SeqCst);
            mmio_w32(self.bar, REG_BCS0_BASE + RING_TAIL_OFF, tail);
            let _ = mmio_r32(self.bar, REG_BCS0_BASE + RING_TAIL_OFF);
        }
        for iter in 0..2_000_000 {
            clflush_range(out + 64, 64);
            if unsafe { core::ptr::read_volatile((out + 64) as *const u64) } == seq
                && mmio_r32(self.bar, REG_BCS0_BASE + RING_HEAD_OFF) & 0xffc == (tail & 0xffc)
            {
                drain_csb(self.bar, REG_BCS0_BASE, false);
                self.tail = tail % 4096;
                return true;
            }
            // Safe idle lite-restore fallback if engine auto-idled before seeing RING_TAIL MMIO
            if iter == 500_000 && was_init {
                let head_now = mmio_r32(self.bar, REG_BCS0_BASE + RING_HEAD_OFF);
                let elst_now = mmio_r32(self.bar, REG_BCS0_BASE + RING_EXECLIST_STATUS_LO);
                if (head_now & 0xffc) == (old_tail & 0xffc) && (elst_now & 1) != 0 {
                    let reg_state = (lrc_phys + 0x1000) as *mut u32;
                    unsafe {
                        if core::ptr::read_volatile(reg_state.add(4)) == REG_BCS0_BASE + RING_HEAD_OFF
                            && core::ptr::read_volatile(reg_state.add(6)) == REG_BCS0_BASE + RING_TAIL_OFF
                        {
                            core::ptr::write_volatile(reg_state.add(5), old_tail & 0xffc);
                            core::ptr::write_volatile(reg_state.add(7), tail);
                        } else {
                            write_context(
                                lrc_phys,
                                self.dma + ROOT,
                                REG_BCS0_BASE,
                                GGTT_BCS_RING,
                                old_tail & 0xffc,
                                tail,
                            );
                        }
                    }
                    clflush_range(lrc_phys + 0x1000, 4096);
                    launch_ctx(self.bar, REG_BCS0_BASE, GGTT_BCS_LRC, 1, false);
                }
            }
            core::hint::spin_loop();
        }
        // A timeout leaves ownership of the ring and mappings uncertain.
        let fval = unsafe { core::ptr::read_volatile((out + 64) as *const u64) } as u32;
        let head_now = mmio_r32(self.bar, REG_BCS0_BASE + RING_HEAD_OFF);
        let elst_now = mmio_r32(self.bar, REG_BCS0_BASE + RING_EXECLIST_STATUS_LO);
        let csb_ptr = mmio_r32(self.bar, REG_BCS0_BASE + RING_CONTEXT_STATUS_PTR_OFF);
        BCS_TO_RING.store(((head_now as u64) << 32) | (tail as u64), Ordering::Release);
        BCS_TO_STAT.store(((csb_ptr as u64) << 32) | (elst_now as u64), Ordering::Release);
        BCS_TO_FENCE.store(((fval as u64) << 32) | ((seq as u32) as u64).max(1), Ordering::Release);
        self.timed_out = true;
        reset_engine(self.bar, 1 << 2);
        let dma = self.dma;
        if self.src_pt_used > 0 {
            let n = self.src_pt_used.min(16384);
            let pt = self.pt(SRC) as *mut u64;
            let dummy = (dma + DUMMY_ZERO) | 1;
            for k in 0..n {
                unsafe { *pt.add(k) = dummy; }
            }
            clflush_range(pt as u64, n.max(4) * 8);
            self.src_pt_used = 0;
        }
        if self.dst_pt_used > 0 {
            let n = self.dst_pt_used.min(16384);
            let pt = self.pt(DST) as *mut u64;
            let dummy = (dma + DUMMY_SINK) | 3;
            for k in 0..n {
                unsafe { *pt.add(k) = dummy; }
            }
            clflush_range(pt as u64, n.max(4) * 8);
            self.dst_pt_used = 0;
        }
        GOP_READY.store(false, Ordering::Release);
        BCS_COPY_READY.store(false, Ordering::Release);
        BCS_FILL_READY.store(false, Ordering::Release);
        false
    }

    fn bcs_fill_rect_ppgtt(
        &mut self,
        d: u64,
        p: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        color: u32,
        local_dst: bool,
    ) -> bool {
        if extent(p, x, y, w, h).is_none() {
            return false;
        }
        // Xe2 DW1 = MOCS[28:22] (0 -> PAT0 WB) | pitch-1, DW4:5 = address, DW6[31] = target memory, DW7:10 = fill color.
        self.submit(&[
            (2 << 29) | (0x44 << 22) | (2 << 19) | 14,
            p as u32 - 1,
            xy(x, y),
            xy(x + w, y + h),
            d as u32,
            (d >> 32) as u32,
            fill_domain(local_dst),
            color,
            0,
            0,
            0,
            0,
            0,
            (1 << 29) | (((p / 4 - 1) as u32) << 14) | ((y + h - 1) as u32),
            0,
            0,
        ])
    }
    fn bcs_copy_rect_ppgtt(
        &mut self,
        s: u64,
        sp: usize,
        sx: usize,
        sy: usize,
        d: u64,
        dp: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
    ) -> bool {
        if extent(sp, sx, sy, w, h).is_none() || extent(dp, x, y, w, h).is_none() {
            return false;
        }
        // Legacy FAST_COPY has byte pitches and no separate MOCS fields.
        self.submit(&[
            (2 << 29) | (0x42 << 22) | 8,
            (3 << 24) | dp as u32,
            xy(x, y),
            xy(x + w, y + h),
            d as u32,
            (d >> 32) as u32,
            xy(sx, sy),
            sp as u32,
            s as u32,
            (s >> 32) as u32,
        ])
    }
}

pub(crate) fn bcs_fill_phys_rect(
    pages: impl FnMut(usize) -> Option<u64>,
    p: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    color: u32,
) -> bool {
    let Some(n) = extent(p, x, y, w, h) else {
        return false;
    };
    let touched = touched_bcs_pages(p, y, h);
    with_engine(|e| {
        bcs_fill_ready()
            && e.map(DST, n, touched.clone(), pages)
            && e.bcs_fill_rect_ppgtt(DST, p, x, y, w, h, color, false)
            && e.finish_dst(n, touched)
    })
}

pub(crate) fn bcs_copy_phys_rect(
    src: impl FnMut(usize) -> Option<u64>,
    sp: usize,
    sx: usize,
    sy: usize,
    dst: impl FnMut(usize) -> Option<u64>,
    dp: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> bool {
    let (Some(sn), Some(dn)) = (extent(sp, sx, sy, w, h), extent(dp, x, y, w, h)) else {
        return false;
    };
    let s_touched = touched_bcs_pages(sp, sy, h);
    let d_touched = touched_bcs_pages(dp, y, h);
    with_engine(|e| {
        if !bcs_copy_ready() || !e.map(SRC, sn, s_touched, src) || !e.map(DST, dn, d_touched.clone(), dst) {
            return false;
        }
        // Reject aliasing even through distinct guest VAs. Sort a snapshot of source PFNs.
        let keys = unsafe {
            core::slice::from_raw_parts_mut((e.dma + 0x150000) as *mut u64, sn.div_ceil(16384))
        };
        for (i, k) in keys.iter_mut().enumerate() {
            *k = unsafe { *((e.pt(SRC) + i as u64 * 32) as *const u64) };
        }
        keys.sort_unstable();
        for i in 0..dn.div_ceil(16384) {
            if keys
                .binary_search(&unsafe { *((e.pt(DST) + i as u64 * 32) as *const u64) })
                .is_ok()
            {
                return false;
            }
        }
        e.bcs_copy_rect_ppgtt(SRC, sp, sx, sy, DST, dp, x, y, w, h) && e.finish_dst(dn, d_touched)
    })
}

pub fn bcs_copy_surface_16k_to_gop(
    pt: u64,
    start: usize,
    w: usize,
    h: usize,
    p: usize,
    base: u64,
    stride: usize,
    x: usize,
    y: usize,
) -> bool {
    let Some(n) = extent(p, 0, 0, w, h) else {
        return false;
    };
    if pt & 3 != 0 || !crate::valid_guest_range(pt, 16384) || start > 4096 - n.div_ceil(16384) {
        return false;
    }
    let s_touched = touched_bcs_pages(p, 0, h);
    with_engine(|e| {
        bcs_copy_ready() && base != 0
            && base == e.gop
            && stride == e.stride
            && y.saturating_add(h) <= e.height
            && extent(stride, x, y, w, h).is_some()
            && e.map(SRC, n, s_touched, |i| {
                Some(
                    ((unsafe { core::ptr::read_volatile((pt as *const u32).add(start + i)) } >> 2)
                        as u64)
                        << 14,
                )
            })
            && e.bcs_copy_rect_ppgtt(SRC, p, 0, 0, GOP, stride, x, y, w, h)
    })
}

fn test_bcs0_execlist(bar: u64, dma: u64, fast: bool) {
    if STARTED.swap(true, Ordering::AcqRel) { return; }
    let e = unsafe { &mut *core::ptr::addr_of_mut!(ENGINE) };
    e.bar = bar;
    e.dma = dma;
    unsafe {
        core::ptr::write_bytes((dma + 0x100000) as *mut u8, 0, 0x187000);
    }
    clflush_range(dma + 0x100000, 0x187000);
    e.tables();
    ggtt_map_range(bar, GGTT_BCS_LRC, dma + 0x100000, 0x10000);
    ggtt_map_range(bar, GGTT_BCS_RING, dma + 0x110000, 4096);
    ggtt_map_range(bar, GGTT_TEST_OUT, dma + 0x120000, 4096);
    ggtt_map_range(bar, GGTT_BCS_HWS, dma + BCS_HWS_DMA, 4096);
    let done = e.submit(&[(0x20 << 23) | (1 << 22) | 2, GGTT_TEST_OUT, 0, 0xcafe130f]);
    clflush_range(dma + 0x120000, 64);
    let value = unsafe { core::ptr::read_volatile((dma + 0x120000) as *const u32) };
    let _ = writeln!(
        SerialPort,
        "[intel-xe]   BCS0 Execlist test: out={:#010x} (expect 0xcafe130f) HEAD={:#x} TAIL={:#x} ELST={:#x}",
        value,
        mmio_r32(bar, REG_BCS0_BASE + RING_HEAD_OFF),
        mmio_r32(bar, REG_BCS0_BASE + RING_TAIL_OFF),
        mmio_r32(bar, REG_BCS0_BASE + RING_EXECLIST_STATUS_LO)
    );
    let verify = |offset: u64, expected: u32| {
        let a = dma + SCRATCH + offset;
        clflush_range(a, 16384);
        (0..4096)
            .all(|i| unsafe { core::ptr::read_volatile((a as *const u32).add(i)) == expected })
    };
    let read_px0 = |offset: u64| {
        let a = dma + SCRATCH + offset;
        clflush_range(a, 64);
        unsafe { core::ptr::read_volatile(a as *const u32) }
    };

    let read_fence = || {
        clflush_range(dma + 0x120040, 64);
        unsafe { core::ptr::read_volatile((dma + 0x120040) as *const u64) }
    };

    // Stage 1b & 1c: 2nd (slot B) and 3rd (reused slot A) GGTT submits -> verifies LRC reuse
    let sub1b_ok = done
        && value == 0xcafe130f
        && e.submit(&[(0x20 << 23) | (1 << 22) | 2, GGTT_TEST_OUT + 4, 0, 0x2222130f]);
    let sub1c_ok = sub1b_ok
        && e.submit(&[(0x20 << 23) | (1 << 22) | 2, GGTT_TEST_OUT + 8, 0, 0x3333130f]);
    clflush_range(dma + 0x120000, 64);
    let sub1b_val = unsafe { core::ptr::read_volatile((dma + 0x120004) as *const u32) };
    let sub1c_val = unsafe { core::ptr::read_volatile((dma + 0x120008) as *const u32) };
    let sub1c_f = read_fence();
    let sub1c_h = mmio_r32(bar, REG_BCS0_BASE + RING_HEAD_OFF);
    let sub1c_t = mmio_r32(bar, REG_BCS0_BASE + RING_TAIL_OFF);

    // Stage 2: Independent PPGTT MI_STORE_DATA_IMM (bit 22 = 0 -> PPGTT VA 0x1000 == SCRATCH+0x1000)
    // Validates 4-level PPGTT address translation independently of BLT commands.
    let sub2_ok = sub1c_ok
        && sub1b_val == 0x2222130f
        && sub1c_val == 0x3333130f
        && e.submit(&[(0x20 << 23) | 2, 0x1000, 0, 0x55aa130f]);
    let sub2_val = read_px0(0x1000);
    let sub2_f = read_fence();
    let sub2_h = mmio_r32(bar, REG_BCS0_BASE + RING_HEAD_OFF);
    let sub2_t = mmio_r32(bar, REG_BCS0_BASE + RING_TAIL_OFF);

    // Stage 3: Independent XY_FAST_COPY_BLT test (CPU fills SCRATCH+0 -> GPU copies to SCRATCH+16384)
    unsafe {
        let s0 = (dma + SCRATCH) as *mut u32;
        let s1 = (dma + SCRATCH + 16384) as *mut u32;
        for i in 0..4096 {
            core::ptr::write_volatile(s0.add(i), 0x0022aa77);
            core::ptr::write_volatile(s1.add(i), 0);
        }
    }
    clflush_range(dma + SCRATCH, 32768);
    let copy_sub = sub2_ok && sub2_val == 0x55aa130f
        && e.bcs_copy_rect_ppgtt(0, 256, 0, 0, 16384, 256, 0, 0, 64, 64);
    let copy_px0 = read_px0(16384);
    let copy_h = mmio_r32(bar, REG_BCS0_BASE + RING_HEAD_OFF);
    let copy = copy_sub && verify(16384, 0x0022aa77);

    // Stage 4: Probe GOP & 12-submit ring endurance using proven XY_FAST_COPY_BLT first,
    // then test XY_FAST_COLOR_BLT in isolation so a fill timeout never poisons BCS_COPY_READY!
    if fast && copy && !e.timed_out {
        let mut csb12_ok = true;
        for k in 0..12u32 {
            let expect = 0x7000_0000 | k;
            if !e.submit(&[(0x20 << 23) | (1 << 22) | 2, GGTT_TEST_OUT + 16, 0, expect]) {
                csb12_ok = false;
                break;
            }
            clflush_range(dma + 0x120010, 64);
            let got = unsafe { core::ptr::read_volatile((dma + 0x120010) as *const u32) };
            if got != expect {
                csb12_ok = false;
                break;
            }
        }
        let (pre_elst, pre_ptr) = bcs_timeout_diag().map(|d| (d.4, d.5)).unwrap_or((
            mmio_r32(bar, REG_BCS0_BASE + RING_EXECLIST_STATUS_LO),
            mmio_r32(bar, REG_BCS0_BASE + RING_CONTEXT_STATUS_PTR_OFF),
        ));
        let _ = writeln!(
            SerialPort,
            "[intel-xe]   BCS0 csb12=(ok={}, pre_ptr={:#x}, pre_elst={:#x})",
            csb12_ok, pre_ptr, pre_elst
        );
    }

    let mut gop_draw_ok = false;
    let probe = if copy && !e.timed_out { e.map_gop() } else { GopProbe::default() };

    // Stage 5: Independent XY_FAST_COLOR_BLT test (GPU fills SCRATCH+0 with 0x0011cc55).
    // If fill times out, BCS0 is engine-reset and restored for copy-only operation.
    let fill_sub = sub2_ok && sub2_val == 0x55aa130f && !e.timed_out
        && e.bcs_fill_rect_ppgtt(0, 256, 0, 0, 64, 64, 0x0011cc55, false);
    let fill_px0 = read_px0(0);
    let fill_h = mmio_r32(bar, REG_BCS0_BASE + RING_HEAD_OFF);
    let fill = fill_sub && verify(0, 0x0011cc55) && (!copy || verify(16384, 0x0022aa77));
    if !fill && copy && e.timed_out {
        // Recover BCS0 after isolated XY_FAST_COLOR_BLT timeout so proven XY_FAST_COPY_BLT stays live
        e.timed_out = false;
        e.initialized = false;
        e.tail = 0;
        let _ = e.submit(&[(0x20 << 23) | (1 << 22) | 2, GGTT_TEST_OUT, 0, 0xcafe130f]);
    }

    RESULTS.store(fill as u64 | ((copy as u64) << 1), Ordering::Release);
    if fast {
        let p = probe.plane;
        let _ = writeln!(SerialPort,"[intel-xe] GOP plane_surf={:#x} plane_ctl={:#x} live={:#x} stride={:#x} offset={:#x} surf_pte0={:#x} off_pte0={:#x} surf_stage={} page={} entry={:#x} surf_rd={:#x} token={:#x} selected={:#x} rd={:#x} px={:#x} ok={}",
            p.surf,p.ctl,p.live,p.stride,p.offset,probe.surf_pte0,probe.off_pte0,probe.surf_stage,
            probe.surf_page,probe.surf_entry,probe.surf_rd,probe.surf_token,probe.selected,probe.rd,probe.px,probe.ok);
        let (w,h)=crate::fb::dims();
        if e.gop != 0 && w >= 320 && h >= 48 {
            let gop_sub_ok;
            if fill && copy {
                gop_sub_ok = e.bcs_fill_rect_ppgtt(GOP, e.stride, w - 320, h - 48, 320, 48, 0x003566ee, probe.local)
                    && e.bcs_copy_rect_ppgtt(0, 256, 0, 0, GOP, e.stride, w - 64, h - 48, 64, 48);
            } else if fill {
                gop_sub_ok = e.bcs_fill_rect_ppgtt(GOP, e.stride, w - 320, h - 48, 320, 48, 0x003566ee, probe.local);
            } else {
                // Even if fill failed, prove live GOP hardware scanout copy with green 64x48 block
                gop_sub_ok = e.bcs_copy_rect_ppgtt(16384, 256, 0, 0, GOP, e.stride, w - 64, h - 48, 64, 48);
            }
            fence(Ordering::SeqCst);
            // A retired fence alone does not establish scanout alias correctness.
            let sample = e.gop + ((h - 48) * e.stride + (w - 64) * 4) as u64;
            let expected = match (copy, fill) {
                (true, true) => 0x0011cc55, (true, false) => 0x0022aa77, _ => 0x003566ee,
            };
            clflush_range(sample, 4);
            let gop_sample_val = unsafe { core::ptr::read_volatile(sample as *const u32) };
            let blue = e.gop + ((h - 48) * e.stride + (w - 320) * 4) as u64;
            clflush_range(blue, 4);
            let blue_ok = !fill || unsafe { core::ptr::read_volatile(blue as *const u32) } == 0x003566ee;
            gop_draw_ok = gop_sub_ok && blue_ok && gop_sample_val == expected;
            if !gop_draw_ok { e.gop = 0; }
        }
    }
    let pdp0_lo = mmio_r32(bar, REG_BCS0_BASE + 0x270);
    let pdp0_hi = mmio_r32(bar, REG_BCS0_BASE + 0x274);
    let flt_reg = mmio_r32(bar, 0xCEC4);
    let flt_d0 = mmio_r32(bar, 0x4B10);
    let flt_d1 = mmio_r32(bar, 0x4B14);
    let ipehr = mmio_r32(bar, REG_BCS0_BASE + 0x68);
    let acthd = mmio_r32(bar, REG_BCS0_BASE + 0x74);
    let elst = mmio_r32(bar, REG_BCS0_BASE + RING_EXECLIST_STATUS_LO);
    let pat0 = mmio_r32(bar, 0x4800);
    let _ = writeln!(
        SerialPort,
        "[intel-xe]   BCS0 ggtt3=({},{:#x},f={},H={:#x},T={:#x}) ppgtt=({},{:#x},f={},H={:#x},T={:#x})",
        sub1c_ok, sub1c_val, sub1c_f, sub1c_h, sub1c_t,
        sub2_ok, sub2_val, sub2_f, sub2_h, sub2_t
    );
    let _ = writeln!(
        SerialPort,
        "[intel-xe]   BCS0 blt: copy=({},{:#x},H={:#x}) fill=({},{:#x},H={:#x}) gop=(strip={})",
        copy, copy_px0, copy_h,
        fill, fill_px0, fill_h,
        gop_draw_ok
    );
    let _ = writeln!(
        SerialPort,
        "[intel-xe]   BCS0 mmu: PDP0={:#x}:{:#08x} FLT=({:#x},{:#x},{:#x}) CS=({:#x},{:#x},{:#x}) PAT0={:#x}",
        pdp0_hi, pdp0_lo, flt_reg, flt_d0, flt_d1, ipehr, acthd, elst, pat0
    );
    let air = xe2_airc::self_test().ok().filter(|k| k.valid_eot());
    let rcs = air.as_ref().is_some_and(|ps| xe2_3d::init(bar, dma, ps, fast));
    if fast && rcs && e.gop != 0 && copy && !e.timed_out {
        let (w,h) = crate::fb::dims();
        if w >= 384 && h >= 48 && xe2_3d::badge(dma + SCRATCH) {
            e.bcs_copy_rect_ppgtt(0, 256, 0, 0, GOP, e.stride, w-384, h-48, 64, 48);
        }
    }
    // Only BCS completion controls these gates. Never depend on RCS status.
    let (copy_ok, fill_ok) = (copy && !e.timed_out, fill && !e.timed_out);
    let rcs = rcs && xe2_3d::ready();
    GOP_READY.store(e.gop != 0 && copy_ok, Ordering::Release);
    BCS_COPY_READY.store(copy_ok, Ordering::Release);
    BCS_FILL_READY.store(fill_ok, Ordering::Release);
    if fast {
        let _ = writeln!(SerialPort, "[intel-xe] BCS_BLT(copy={},fill={}) RCS_3D={} AIR_XE2={}",
            copy_ok, fill_ok, rcs, air.is_some());
    }
}

#[cfg(test)]
#[test]
fn scanout_domain_translation() {
    let dma = 0x10000000;
    assert_eq!(scanout_leaf(0x800003, dma, true), Some(0x800819));
    assert_eq!(scanout_leaf(0x800001, dma, false), Some(0x800019));
    assert_eq!(scanout_leaf(0x800003, dma, false), None);
    assert_eq!(scanout_leaf(0x800001, dma, true), None);
    assert_eq!(scanout_leaf(0x800002, dma, true), None);
    assert_eq!(scanout_leaf(dma | 1, dma, false), None);
    assert_eq!(fill_domain(true), 0);
    assert_eq!(fill_domain(false), 1 << 31);
}

#[cfg(test)]
#[test]
fn scanout_geometry() {
    let plane=Plane{ctl:1<<31,stride:120,size:(1199<<16)|1919,..Plane::default()};
    assert!(plane.linear(1920,1200,7680));
    for bad in [Plane{ctl:0,..plane},Plane{ctl:(1<<31)|(1<<10),..plane},
        Plane{stride:119,..plane},Plane{offset:1,..plane},Plane{size:0,..plane}] {
        assert!(!bad.linear(1920,1200,7680));
    }
}

#[cfg(test)]
#[test]
fn rectangle_bounds() {
    assert_eq!(extent(256, 0, 0, 64, 64), Some(16384));
    assert_eq!(extent(256, 1, 0, 64, 64), None);
    assert_eq!(extent(256, 0, usize::MAX, 1, 1), None);
    assert_eq!(extent(256, 0, 0, 0, 1), None);
}

/// Probe host PCI bus 0 for an Intel Xe2 GPU (e.g. Arc 130V `8086:64A0`),
/// inspect live hardware state safely without disturbing UEFI GOP, and attempt
/// Phase 1 GuC firmware boot if `lnl_guc.bin` was loaded by UEFI.
pub fn init() -> bool {
    init_ex(false)
}

fn program_pat(bar: u64, fast: bool) -> bool {
    // Xe2 coherency [1:0], L3 [3:2], L4 [5:4]. Use WB one-way for
    // our PAT0 mappings, with explicit CPU flushes at ownership changes.
    const PAT: [u32;5] = [2, 3, 0x3e, 0x3f, 0x3c];
    let mut got = [0;5];
    let saved = [0,1,2,3,4].map(|i| mmio_r32(bar, 0x4800 + i*4));
    for (i, value) in PAT.iter().enumerate() {
        let addr = 0x4800 + i as u32 * 4;
        mmio_w32(bar, addr, *value);
        got[i] = mmio_r32(bar, addr);
    }
    if fast {
        let _ = writeln!(SerialPort, "[intel-xe] PAT0={:#x} PAT1={:#x} PAT2={:#x} PAT3={:#x}", got[0],got[1],got[2],got[3]);
    }
    if got != PAT {
        for (i, value) in saved.into_iter().enumerate() {
            mmio_w32(bar, 0x4800 + i as u32 * 4, value);
        }
        return false;
    }
    true
}

pub fn init_ex(run_bcs_test: bool) -> bool {
    let mut com = SerialPort;

    // 1. Scan PCI Bus 0 for Intel Display Controller (vendor=0x8086, base_class=0x03)
    let mut found: Option<(u8, u8, u16, u32)> = None;
    for dev in 0u8..32 {
        let id = pci::read_config32(0, dev, 0, 0x00);
        let vendor = (id & 0xFFFF) as u16;
        if vendor != 0x8086 {
            continue;
        }
        let dev_id = ((id >> 16) & 0xFFFF) as u16;
        let class_reg = pci::read_config32(0, dev, 0, 0x08);
        let base_class = ((class_reg >> 24) & 0xFF) as u8;
        if base_class == 0x03 {
            found = Some((0, dev, dev_id, class_reg));
            break;
        }
    }

    let Some((bus, dev, dev_id, class_reg)) = found else {
        let _ = writeln!(com, "[intel-xe] No Intel GPU found on PCI bus 0 (software Metal active)");
        return false;
    };

    // 2. Read 64-bit BAR0 (GTTMMADR) and BAR2 (GMADR) without toggling Memory Decode
    //    (toggling PCI decode off would blank the active UEFI GOP eDP panel!).
    let bar0_lo = pci::read_config32(bus, dev, 0, 0x10);
    let bar0_hi = pci::read_config32(bus, dev, 0, 0x14);
    let bar0 = ((bar0_hi as u64) << 32) | ((bar0_lo & !0xF) as u64);

    let bar2_lo = pci::read_config32(bus, dev, 0, 0x18);
    let bar2_hi = pci::read_config32(bus, dev, 0, 0x1C);
    let bar2 = ((bar2_hi as u64) << 32) | ((bar2_lo & !0xF) as u64);

    // Never change Memory Decode on the active display device.
    let cmd = pci::read_config32(bus, dev, 0, 0x04);
    if cmd & 2 == 0 { return false; }
    if cmd & 4 == 0 {
        pci::write_config32(bus, dev, 0, 0x04, (cmd & 0xffff) | 4);
    }

    let _ = writeln!(
        com,
        "[intel-xe] Found {:02x}:{:02x}.0 id=8086:{:04x} ({}) class={:#08x}",
        bus,
        dev,
        dev_id,
        device_name(dev_id),
        class_reg >> 8
    );
    let _ = writeln!(
        com,
        "[intel-xe]   BAR0(GTTMMADR)={:#x} (16 MiB) BAR2(GMADR)={:#x} cmd={:#06x}",
        bar0,
        bar2,
        cmd & 0xFFFF
    );

    if bar0 == 0 {
        let _ = writeln!(com, "[intel-xe] BAR0 unassigned; skipping GPU bringup");
        return false;
    }

    // 3. Verify BAR0 MMIO + GGTT are mapped in current UEFI page tables before any read
    if !is_x64_va_mapped(bar0) || !is_x64_va_mapped(bar0 + GGTT_OFFSET_IN_BAR0) {
        let _ = writeln!(
            com,
            "[intel-xe] BAR0 {:#x} not identity-mapped in UEFI CR3; skipping MMIO probe safely",
            bar0
        );
        return false;
    }

    XE_DEV_ID.store(dev_id as u64, Ordering::Release);
    XE_BAR0.store(bar0, Ordering::Release);
    XE_BAR0_SIZE.store(BAR0_SIZE, Ordering::Release);
    XE_BAR2.store(bar2, Ordering::Release);
    XE_BAR2_SIZE.store(if bar2 != 0 { BAR2_DEFAULT_SIZE } else { 0 }, Ordering::Release);
    XE_READY.store(true, Ordering::Release);

    // 4. Read GMD_ID (Graphics IP Version: bits[31:22]=arch, [21:14]=release, [5:0]=step)
    //    & acquire GT + Render Forcewake
    let gmd_id = mmio_r32(bar0, REG_GMD_ID);
    let ip_major = (gmd_id >> 22) & 0x3FF;
    let ip_minor = (gmd_id >> 14) & 0xFF;
    let ip_rev = gmd_id & 0x3F;

    let fw_gt = if ip_major >= 20 {
        forcewake_acquire_any(bar0, REG_FORCEWAKE_GT, REG_FORCEWAKE_ACK_GT_MTL, REG_FORCEWAKE_ACK_GT_MTL)
    } else {
        forcewake_acquire_any(bar0, REG_FORCEWAKE_GT, REG_FORCEWAKE_ACK_GT_MTL, REG_FORCEWAKE_ACK_GT)
    };
    let fw_render = forcewake_acquire_any(bar0, REG_FORCEWAKE_RENDER, REG_FORCEWAKE_ACK_RENDER, REG_FORCEWAKE_ACK_RENDER);

    let lnl = dev_id == 0x64a0 && gmd_id == 0x05010004 && fw_gt && fw_render;
    let pat_ok = lnl && program_pat(bar0, run_bcs_test);
    let guc_st_init = mmio_r32(bar0, REG_GUC_STATUS);
    let wopcm_sz_init = mmio_r32(bar0, REG_GUC_WOPCM_SIZE);
    let wopcm_off_init = mmio_r32(bar0, REG_DMA_GUC_WOPCM_OFFSET);
    let shim2_init = mmio_r32(bar0, REG_GUC_SHIM_CONTROL2);
    XE_GMD_ID.store(gmd_id as u64, Ordering::Release);
    XE_GUC_ST_INIT.store(guc_st_init as u64, Ordering::Release);
    XE_GUC_ST_FINAL.store(guc_st_init as u64, Ordering::Release);
    XE_WOPCM_FINAL.store(((wopcm_sz_init as u64) << 32) | (wopcm_off_init as u64), Ordering::Release);
    XE_SHIM2.store(shim2_init as u64, Ordering::Release);
    XE_FLAGS.store(
        (if fw_gt { 1 } else { 0 }) | (if fw_render { 2 } else { 0 }) | 8,
        Ordering::Release,
    );
    let bcs_ctl = mmio_r32(bar0, REG_BCS0_BASE + RING_CTL_OFF);
    let rcs_ctl = mmio_r32(bar0, REG_RCS0_BASE + RING_CTL_OFF);

    // Scan lower 64 MiB of GGTT (16,384 PTEs) to see what UEFI GOP already mapped
    let pte0 = ggtt_r64(bar0, 0);
    XE_PTE0.store(pte0, Ordering::Release);
    let mut gop_present_pages = 0u32;
    let mut gop_last_page = 0u32;
    for pg in 0u32..16_384 {
        if (ggtt_r64(bar0, pg) & 1) != 0 {
            gop_present_pages += 1;
            gop_last_page = pg;
        }
    }

    let _ = writeln!(
        com,
        "[intel-xe]   GMD_ID={:#010x} (IP {}.{} rev {}) forcewake(GT={}, Render={})",
        gmd_id, ip_major, ip_minor, ip_rev, fw_gt, fw_render
    );
    let _ = writeln!(
        com,
        "[intel-xe]   init GUC_STATUS={:#010x} WOPCM_SZ={:#010x} WOPCM_OFF={:#010x} BCS0_CTL={:#x} RCS0_CTL={:#x}",
        guc_st_init, wopcm_sz_init, wopcm_off_init, bcs_ctl, rcs_ctl
    );
    let _ = writeln!(
        com,
        "[intel-xe]   GGTT lower 64MiB: {} present pages (last={:#x}); preserving 0..256MiB for GOP",
        gop_present_pages,
        (gop_last_page as u64) * 4096
    );

    // Only attempt Lunar Lake / Xe2 GuC upload on Xe2 (IP major >= 20) when firmware is loaded
    if ip_major < 20 {
        let _ = writeln!(
            com,
            "[intel-xe]   IP major {} < 20 (non-Xe2); stopping at read-only probe",
            ip_major
        );
        forcewake_release(bar0);
        return true;
    }

    let fw_phys = GUC_FW_PHYS.load(Ordering::Acquire);
    let fw_len = GUC_FW_LEN.load(Ordering::Acquire) as usize;
    let dma_phys = DMA_ARENA_PHYS.load(Ordering::Acquire);
    let dma_size = DMA_ARENA_SIZE.load(Ordering::Acquire);
    if fw_phys == 0 || fw_len == 0 || dma_phys == 0 || dma_size < 0x51000 {
        let _ = writeln!(
            com,
            "[intel-xe]   GuC firmware or DMA arena not loaded (fw={:#x}/{} dma={:#x}/{}); skipping GuC boot",
            fw_phys, fw_len, dma_phys, dma_size
        );
        forcewake_release(bar0);
        return true;
    }

    let fw_slice = unsafe { core::slice::from_raw_parts(fw_phys as *const u8, fw_len) };
    let Some(css) = parse_guc_css(fw_slice) else {
        let _ = writeln!(com, "[intel-xe]   GuC CSS header parse failed (len={})", fw_len);
        forcewake_release(bar0);
        return true;
    };
    let _ = writeln!(
        com,
        "[intel-xe]   GuC fw v{}.{}.{} (date={:#010x}): hdr={}B ucode={}B rsa={}B@{:#x}",
        css.ver_major,
        css.ver_minor,
        css.ver_patch,
        css.date,
        css.css_header_size,
        css.ucode_size,
        css.rsa_size,
        css.rsa_offset
    );

    // Fast-Test experiment: test direct Execlist BCS0/RCS0 BEFORE booting GuC to determine
    // whether GuC v70 ukernel interferes with direct Execlist submission on Xe2 (E=40003018).
    if run_bcs_test && pat_ok && dma_size >= 0x400000 && dma_phys & 4095 == 0 && dma_phys <= (1u64 << 48) - 0x400000 {
        let _ = writeln!(com, "[intel-xe]   Fast-Test: skipping GuC boot to test pure Execlist mode");
        test_bcs0_execlist(bar0, dma_phys, true);
        return true;
    }

    // 5. If GuC uKernel is already running (e.g. warm boot), still bring up BCS0/RCS0/xe2_3d
    let cur_ukernel = (guc_st_init >> GS_UKERNEL_SHIFT) & GS_UKERNEL_MASK;
    if cur_ukernel == GS_UKERNEL_READY {
        XE_GUC_READY.store(true, Ordering::Release);
        let _ = writeln!(com, "[intel-xe]   GuC ALREADY READY (GUC_STATUS={:#010x})!", guc_st_init);
        if pat_ok && dma_size >= 0x400000 && dma_phys & 4095 == 0 && dma_phys <= (1u64 << 48) - 0x400000 {
            test_bcs0_execlist(bar0, dma_phys, run_bcs_test);
        }
        return true;
    }

    // 6. Stage RSA-3072 signature into page 0 of DMA arena, flush caches, and map into safe high GGTT
    let rsa_phys = dma_phys;
    let log_phys = dma_phys + 0x10000; // +64 KiB (64 KiB log buffer)
    let ads_phys = dma_phys + 0x20000; // +128 KiB (64 KiB ADS buffer)
    unsafe {
        core::ptr::write_bytes(rsa_phys as *mut u8, 0, 4096);
        core::ptr::copy_nonoverlapping(
            fw_slice.as_ptr().add(css.rsa_offset),
            rsa_phys as *mut u8,
            css.rsa_size,
        );
    }
    let copy_len = css.css_header_size + css.ucode_size;
    if copy_len > (GGTT_RSA_BASE - GGTT_FW_BASE) as usize {
        forcewake_release(bar0);
        return false;
    }
    clflush_range(fw_phys, copy_len);
    clflush_range(rsa_phys, 4096);
    clflush_range(log_phys, 64 * 1024);
    clflush_range(ads_phys, 64 * 1024);

    ggtt_map_range(bar0, GGTT_FW_BASE, fw_phys, copy_len);
    ggtt_map_range(bar0, GGTT_RSA_BASE, rsa_phys, 4096);
    ggtt_map_range(bar0, GGTT_LOG_BASE, log_phys, 64 * 1024);
    ggtt_map_range(bar0, GGTT_ADS_BASE, ads_phys, 64 * 1024);

    // 7. Configure WOPCM if not already locked by BIOS/GOP
    if (wopcm_sz_init & GUC_WOPCM_SIZE_LOCKED) == 0 {
        mmio_w32(bar0, REG_GUC_WOPCM_SIZE, 0x0020_0000 | GUC_WOPCM_SIZE_LOCKED);
    }
    if (wopcm_off_init & GUC_WOPCM_OFFSET_VALID) == 0 {
        mmio_w32(bar0, REG_DMA_GUC_WOPCM_OFFSET, 0x0010_0000 | GUC_WOPCM_OFFSET_VALID);
    }

    // 8. Configure GuC Shim + minimal SOFT_SCRATCH boot parameters + RSA-in-GGTT offset
    //    (Keep SOFT_SCRATCH = 0 for Stage 1 HWConfig-ready boot -> GUC_STATUS = 0x8000f034!)
    mmio_w32(bar0, REG_GUC_SHIM_CONTROL, GUC_SHIM_DEFAULT);
    for i in 0..16u32 {
        mmio_w32(bar0, REG_SOFT_SCRATCH_BASE + i * 4, 0);
    }
    // Pass RSA-3072 signature GGTT address in UOS_RSA_SCRATCH(0) (Xe2 / Gen12.5+ VMA RSA path)
    mmio_w32(bar0, REG_UOS_RSA_SCRATCH_0, GGTT_RSA_BASE);

    // 9. Program GuC DMA engine (GGTT_FW_BASE -> WOPCM offset 0x2000, leaving 0..0x2000 for BootROM stack!)
    mmio_w32(bar0, REG_DMA_COPY_SIZE, copy_len as u32);
    mmio_w32(bar0, REG_DMA_ADDR_0_LOW, GGTT_FW_BASE);
    mmio_w32(bar0, REG_DMA_ADDR_0_HIGH, 0);
    mmio_w32(bar0, REG_DMA_ADDR_1_LOW, 0x2000);
    mmio_w32(bar0, REG_DMA_ADDR_1_HIGH, DMA_ADDRESS_SPACE_WOPCM);
    let _ = mmio_r32(bar0, REG_DMA_ADDR_1_HIGH); // posting read

    let kick = DMA_CTRL_UOS_MOVE | DMA_CTRL_START_DMA;
    mmio_w32(bar0, REG_DMA_CTRL, (kick << 16) | kick);

    // Poll DMA completion
    let mut dma_done = false;
    let mut dma_ctrl_last = 0u32;
    for _ in 0..500_000 {
        dma_ctrl_last = mmio_r32(bar0, REG_DMA_CTRL);
        if (dma_ctrl_last & DMA_CTRL_START_DMA) == 0 {
            dma_done = true;
            break;
        }
        core::hint::spin_loop();
    }

    // Poll GuC BootROM authentication & uKernel ready state
    let mut guc_st = 0u32;
    let mut bootrom_code = 0u32;
    let mut ukernel_code = 0u32;
    for _ in 0..2_000_000 {
        guc_st = mmio_r32(bar0, REG_GUC_STATUS);
        bootrom_code = (guc_st >> GS_BOOTROM_SHIFT) & GS_BOOTROM_MASK;
        ukernel_code = (guc_st >> GS_UKERNEL_SHIFT) & GS_UKERNEL_MASK;
        if ukernel_code == GS_UKERNEL_READY || bootrom_code == GS_BOOTROM_RSA_FAILED {
            break;
        }
        core::hint::spin_loop();
    }

    let wopcm_sz_now = mmio_r32(bar0, REG_GUC_WOPCM_SIZE);
    let wopcm_off_now = mmio_r32(bar0, REG_DMA_GUC_WOPCM_OFFSET);
    XE_GUC_ST_FINAL.store(guc_st as u64, Ordering::Release);
    XE_WOPCM_FINAL.store(((wopcm_sz_now as u64) << 32) | (wopcm_off_now as u64), Ordering::Release);
    if dma_done {
        XE_FLAGS.fetch_or(4, Ordering::AcqRel);
    }
    if ukernel_code == GS_UKERNEL_READY {
        XE_GUC_READY.store(true, Ordering::Release);
        let _ = writeln!(
            com,
            "[intel-xe]   GuC BOOTED & READY! dma_done={} GUC_STATUS={:#010x} (bootrom={:#x} ukernel={:#x})",
            dma_done, guc_st, bootrom_code, ukernel_code
        );

        // 10. Phase 2: Live two-way Host<->GuC HXG MMIO handshake + HWConfig DMA readback + CTB Registration
        let hwcfg_resp = guc_mmio_send(bar0, &[hxg_req_hdr(GUC_ACTION_GET_HWCONFIG, 0), 0, 0]);
        XE_HXG_HWCFG.store(hwcfg_resp as u64, Ordering::Release);

        // 10a. Download the live Arc 130V HWConfig KLV table via GuC DMA writeback into DRAM
        let hwcfg_dwords = (hwcfg_resp & 0x0FFF_FFFF) as usize;
        if hxg_is_success(hwcfg_resp) && hwcfg_dwords > 0 && hwcfg_dwords <= 1024 {
            let hwcfg_phys = dma_phys + 0x50000; // 4 KiB buffer inside 4 MiB DMA arena
            unsafe {
                core::ptr::write_bytes(hwcfg_phys as *mut u8, 0, 4096);
            }
            clflush_range(hwcfg_phys, 4096);
            ggtt_map_range(bar0, GGTT_HWCFG_BUF, hwcfg_phys, 4096);
            let fill_resp = guc_mmio_send(
                bar0,
                &[
                    hxg_req_hdr(GUC_ACTION_GET_HWCONFIG, 0),
                    GGTT_HWCFG_BUF,
                    hwcfg_dwords as u32, // size in dwords (not bytes!)
                ],
            );
            clflush_range(hwcfg_phys, 4096);
            let first_dw = unsafe { core::ptr::read_volatile(hwcfg_phys as *const u32) };
            let second_dw = unsafe { core::ptr::read_volatile((hwcfg_phys + 4) as *const u32) };
            let third_dw = unsafe { core::ptr::read_volatile((hwcfg_phys + 8) as *const u32) };
            XE_HXG_HWCFG_DATA.store(
                ((fill_resp as u64) << 32) | (third_dw as u64),
                Ordering::Release,
            );
            let _ = writeln!(
                com,
                "[intel-xe]   GuC HWConfig DMA writeback: resp={:#010x} dw0..2=({:#x},{:#x},{:#x})",
                fill_resp, first_dw, second_dw, third_dw
            );
            if hxg_is_success(fill_resp) {
                // Parse first 8 KLV entries (key, len_dw, val...) from Arc 130V's live HWConfig table!
                let mut pos = 0usize;
                let mut printed = 0usize;
                let _ = write!(com, "[intel-xe]   Arc 130V HWConfig KLVs:");
                while pos + 2 < hwcfg_dwords && printed < 8 {
                    let k = unsafe { core::ptr::read_volatile((hwcfg_phys as *const u32).add(pos)) };
                    let l = unsafe { core::ptr::read_volatile((hwcfg_phys as *const u32).add(pos + 1)) } as usize;
                    if l == 0 || pos + 2 + l > hwcfg_dwords {
                        break;
                    }
                    let v = unsafe { core::ptr::read_volatile((hwcfg_phys as *const u32).add(pos + 2)) };
                    let _ = write!(com, " [k{}={}]", k, v);
                    pos += 2 + l;
                    printed += 1;
                }
                let _ = writeln!(com);
            }
        }

        // 10b. Skip GuC CTB registration in direct Execlist mode (avoids GuC/Execlist contention).
        XE_HXG_CTB.store(0, Ordering::Release);
        XE_HXG_CTB_CTRL.store(0, Ordering::Release);
        let _ = writeln!(
            com,
            "[intel-xe]   GuC HXG: hwcfg={:#010x} (ok={}, dwords={}) CTB skipped (Execlist mode)",
            hwcfg_resp,
            hxg_is_success(hwcfg_resp),
            hwcfg_resp & 0x0FFF_FFFF,
        );

        // 10c. Inspect BCS0 (0x22000) & RCS0 (0x02000) hardware engine state for Phase 2 Blitter bringup
        let bcs_mode = mmio_r32(bar0, REG_BCS0_BASE + RING_MODE_OFF);
        let bcs_elst = mmio_r32(bar0, REG_BCS0_BASE + RING_EXECLIST_STATUS_LO);
        let bcs_hws = mmio_r32(bar0, REG_BCS0_BASE + RING_HWS_PGA_OFF);
        let rcs_mode = mmio_r32(bar0, REG_RCS0_BASE + RING_MODE_OFF);
        let rcs_elst = mmio_r32(bar0, REG_RCS0_BASE + RING_EXECLIST_STATUS_LO);
        let _ = writeln!(
            com,
            "[intel-xe]   BCS0: MODE={:#010x} ELST={:#010x} HWS={:#010x} | RCS0: MODE={:#010x} ELST={:#010x}",
            bcs_mode, bcs_elst, bcs_hws, rcs_mode, rcs_elst
        );
        if pat_ok && dma_size >= 0x400000 && dma_phys & 4095 == 0 && dma_phys <= (1u64 << 48) - 0x400000
        {
            test_bcs0_execlist(bar0, dma_phys, run_bcs_test);
        } else {
            forcewake_release(bar0);
        }
    } else {
        forcewake_release(bar0);
        let _ = writeln!(
            com,
            "[intel-xe]   GuC load result: dma_done={} dma_ctrl={:#010x} GUC_STATUS={:#010x} (bootrom={:#x}{} ukernel={:#x}) WOPCM=({:#x},{:#x})",
            dma_done,
            dma_ctrl_last,
            guc_st,
            bootrom_code,
            if bootrom_code == GS_BOOTROM_JUMP_PASSED {
                " JUMP_OK"
            } else if bootrom_code == GS_BOOTROM_RSA_FAILED {
                " RSA_FAIL"
            } else {
                ""
            },
            ukernel_code,
            wopcm_sz_now,
            wopcm_off_now
        );
    }

    // Suppress unused-constant warning for future Phase 2 BCS ring submission
    let _ = (RING_HEAD_OFF, RING_TAIL_OFF, RING_START_OFF);
    true
}

/// Reprint a concise 1-line summary of the Intel Xe2 hardware & GuC status
/// right before GUI launch so real-hardware users without a serial cable can read it on-screen.
pub fn log_summary() {
    let dev_id = XE_DEV_ID.load(Ordering::Acquire);
    if dev_id == 0 {
        return;
    }
    let bar0 = XE_BAR0.load(Ordering::Acquire);
    let gmd = XE_GMD_ID.load(Ordering::Acquire) as u32;
    let st0 = XE_GUC_ST_INIT.load(Ordering::Acquire) as u32;
    let st1 = XE_GUC_ST_FINAL.load(Ordering::Acquire) as u32;
    let wopcm = XE_WOPCM_FINAL.load(Ordering::Acquire);
    let shim2 = XE_SHIM2.load(Ordering::Acquire) as u32;
    let pte0 = XE_PTE0.load(Ordering::Acquire);
    let hwcfg = XE_HXG_HWCFG.load(Ordering::Acquire) as u32;
    let hwcfg_data = XE_HXG_HWCFG_DATA.load(Ordering::Acquire);
    let ctb = XE_HXG_CTB.load(Ordering::Acquire);
    let ctb_ctrl = XE_HXG_CTB_CTRL.load(Ordering::Acquire);
    let flags = XE_FLAGS.load(Ordering::Acquire);
    let results = RESULTS.load(Ordering::Acquire);
    let _ = writeln!(SerialPort, "[intel-xe] SUMMARY BCS_BLT=({},{}) ready={} RCS0={:#010x}",
        results & 1 != 0, results & 2 != 0, bcs_ready(), RCS_OUT.load(Ordering::Acquire));
    let _ = writeln!(
        SerialPort,
        "[intel-xe] SUMMARY 8086:{:04x} IP={}.{} GUC={:#x} hwcfg=({}dw,{:#x},v={:#x}) CTB[m{}]=({:#x},{:#x},c={:#x}) ok={}",
        dev_id,
        (gmd >> 22) & 0x3FF,
        (gmd >> 14) & 0xFF,
        st1,
        hwcfg & 0x0FFF_FFFF,
        (hwcfg_data >> 32) as u32,
        hwcfg_data as u32,
        ctb_ctrl as u32,
        (ctb >> 32) as u32,
        ctb as u32,
        (ctb_ctrl >> 32) as u32,
        (flags & (1 << 4)) != 0,
    );
    let _ = (bar0, st0, wopcm, shim2, pte0);
}
