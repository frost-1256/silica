//! Live Ring 0 Hardware Shadow MMU controller (`CR3` + `CR4.PCIDE` + `INVPCID` + lazy `#PF` 16KB -> 4x4KB sync).

use core::arch::asm;
use core::fmt::Write;
use core::sync::atomic::AtomicBool;
use mmu_shadow::{
    DynFrameAlloc, FrameAllocator, GUEST_PAGE_SIZE, HOST_PAGE_SIZE, PageGranule, PageTable,
    ShadowSpace, granule_from_tcr, walk_arm64_with_dfsc,
};
use crate::cpuid::HostCpuFeatures;
use crate::serial::SerialPort;

const CR4_PGE: u64 = 1 << 7;
const CR4_PCIDE: u64 = 1 << 17;
const CR3_NOFLUSH: u64 = 1 << 63;

#[repr(C)]
struct InvpcidDesc {
    pcid: u64,
    addr: u64,
}

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const SMP_MMU_CPUS: usize = 2;
const USER_SLOTS: usize = 32;

static AES_INT_STATUS: AtomicU32 = AtomicU32::new(0);
static AES_FLAG_CMD: AtomicU32 = AtomicU32::new(0);

#[inline]
pub fn aes_is_irq_asserted() -> bool {
    AES_INT_STATUS.load(Ordering::Acquire) != 0
}

struct UserAsidSlot {
    ttbr0: u64,
    lru: u64,
    user_pdpt: PageTable,
    pml4_user: [u64; 255],
    user_alloc: DynFrameAlloc,
}

impl UserAsidSlot {
    const fn new() -> Self {
        Self {
            ttbr0: 0,
            lru: 0,
            user_pdpt: PageTable::empty(),
            pml4_user: [0; 255],
            user_alloc: DynFrameAlloc::empty(),
        }
    }
}

struct LiveMmuState {
    alloc: DynFrameAlloc,
    user_slots: [UserAsidSlot; USER_SLOTS],
    cur_user_slot: usize,
    lru_clock: u64,
    space: Option<ShadowSpace>,
    uefi_pml4: *const PageTable,
    ttbr0_el1: u64,
    ttbr1_el1: u64,
    mair_el1: u64,
    tcr_el1: u64,
    uart_phys_base: u64,
    enabled: bool,
    pcid_enabled: bool,
    invpcid_supported: bool,
    active_pcid: u16,
    pf_resolved: u64,
    tlbi_count: u64,
    mmio_uart_ops: u64,
    uart_rx_buf: Option<u8>,
    last_shootdown_packed: u64,
}

impl LiveMmuState {
    const fn new() -> Self {
        Self {
            alloc: DynFrameAlloc::empty(),
            user_slots: [const { UserAsidSlot::new() }; USER_SLOTS],
            cur_user_slot: 0,
            lru_clock: 0,
            space: None,
            uefi_pml4: core::ptr::null(),
            ttbr0_el1: 0,
            ttbr1_el1: 0,
            mair_el1: 0,
            tcr_el1: 0,
            uart_phys_base: 0x0900_0000,
            enabled: false,
            pcid_enabled: false,
            invpcid_supported: false,
            active_pcid: 1,
            pf_resolved: 0,
            tlbi_count: 0,
            mmio_uart_ops: 0,
            uart_rx_buf: None,
            last_shootdown_packed: 0,
        }
    }
}

static UEFI_PML4_GLOBAL: AtomicU64 = AtomicU64::new(0);
static SAVED_LOW_TABLES_BASE: AtomicU64 = AtomicU64::new(0);
static MONITOR_IMG_BASE: AtomicU64 = AtomicU64::new(0);
static MONITOR_IMG_SIZE: AtomicU64 = AtomicU64::new(0x0600_0000);
static MONITOR_BSP_STACK: AtomicU64 = AtomicU64::new(0);

pub fn set_monitor_image_range(base: u64, size: u64) {
    if base != 0 && size != 0 {
        MONITOR_IMG_BASE.store(base, Ordering::Release);
        MONITOR_IMG_SIZE.store(size, Ordering::Release);
    }
}
static mut SAVED_UEFI_PML4: PageTable = PageTable::empty();
static mut SAVED_UEFI_PDPT0: PageTable = PageTable::empty();
static mut SAVED_UEFI_PD_LOW4: [PageTable; 4] = [const { PageTable::empty() }; 4];
static mut SAVED_UEFI_PT0: PageTable = PageTable::empty();
static mut SAVED_UEFI_HIGH_PDPT: [PageTable; 4] = [const { PageTable::empty() }; 4];

#[inline]
const fn small_to_large_cache(pte: u64) -> u64 {
    (pte & 0x18) | (((pte >> 7) & 1) << 12)
}

#[inline]
const fn large_to_small_cache(pte: u64) -> u64 {
    (pte & 0x18) | (((pte >> 12) & 1) << 7)
}

#[inline]
const fn merge_large_cache(a: u64, b: u64) -> u64 {
    if (a & 0x10) != 0 {
        a
    } else if (b & 0x10) != 0 {
        b
    } else if a != 0 {
        a
    } else {
        b
    }
}

unsafe fn scan_pt_large_cache(src_pt: *const PageTable) -> u64 {
    let mut cache_bits = 0u64;
    for k in 0..512usize {
        let e = unsafe { (*src_pt).entries[k] };
        if (e & 1) != 0 {
            cache_bits = merge_large_cache(cache_bits, small_to_large_cache(e));
        }
    }
    cache_bits
}

/// Snapshot UEFI's identity-map hierarchy into self-contained `< 2 GiB` tables before SMP/MMU
/// transitions. Eliminates all pointers into UEFI's top-of-RAM page tables (`>= 15 GiB` / `>= 31 GiB`)
/// and guarantees `uefi_cr3()` fits in 32 bits for the real-mode AP SIPI trampoline even when UEFI
/// loads `BOOTX64.EFI` above 4 GiB.
pub fn snapshot_uefi_tables() {
    unsafe {
        if UEFI_PML4_GLOBAL.load(Ordering::Acquire) != 0 {
            return;
        }
        let cur_rsp: u64;
        asm!("mov {}, rsp", out(reg) cur_rsp, options(nomem, nostack, preserves_flags));
        if MONITOR_IMG_BASE.load(Ordering::Acquire) == 0 {
            let fn_addr = snapshot_uefi_tables as *const () as u64;
            let bss_addr = core::ptr::addr_of!(LIVE_MMUS) as u64;
            let img_lo = fn_addr.min(bss_addr) & !0x001F_FFFF;
            MONITOR_IMG_BASE.store(img_lo, Ordering::Release);
        }
        MONITOR_BSP_STACK.store(cur_rsp.saturating_sub(0x0080_0000), Ordering::Release);

        let raw_cr3 = read_cr3() & !0xFFF;
        if raw_cr3 == 0 {
            return;
        }
        let src_pml4 = raw_cr3 as *const PageTable;
        let low_base = SAVED_LOW_TABLES_BASE.load(Ordering::Acquire);
        let (dst_pml4, dst_pdpt0, dst_pd_low, dst_pt0, dst_hi_pdpt): (
            &mut PageTable,
            &mut PageTable,
            &mut [PageTable; 4],
            &mut PageTable,
            &mut [PageTable],
        ) = if low_base != 0 {
            let p = low_base as *mut PageTable;
            (
                &mut *p,
                &mut *p.add(1),
                &mut *(p.add(2) as *mut [PageTable; 4]),
                &mut *p.add(6),
                core::slice::from_raw_parts_mut(p.add(7), 256),
            )
        } else {
            (
                &mut *core::ptr::addr_of_mut!(SAVED_UEFI_PML4),
                &mut *core::ptr::addr_of_mut!(SAVED_UEFI_PDPT0),
                &mut *core::ptr::addr_of_mut!(SAVED_UEFI_PD_LOW4),
                &mut *core::ptr::addr_of_mut!(SAVED_UEFI_PT0),
                core::slice::from_raw_parts_mut(
                    core::ptr::addr_of_mut!(SAVED_UEFI_HIGH_PDPT) as *mut PageTable,
                    4,
                ),
            )
        };

        *dst_pml4 = PageTable::empty();
        *dst_pdpt0 = PageTable::empty();
        *dst_pt0 = PageTable::empty();

        // 1. Snapshot 0..4 GiB: first 2 MiB as 4 KiB pages (page 0 unmapped as null guard,
        //    0x8000 AP trampoline Present+RW+Exec), remainder as 2 MiB PS=1 leaves preserving cache/PAT.
        let p0 = (*src_pml4).entries[0];
        let src_pdpt0 = if (p0 & 1) != 0 {
            (p0 & 0x000F_FFFF_FFFF_F000) as *const PageTable
        } else {
            core::ptr::null()
        };

        for g in 0..4usize {
            dst_pd_low[g] = PageTable::empty();
            let pdpte = if !src_pdpt0.is_null() { (*src_pdpt0).entries[g] } else { 0 };
            if (pdpte & 1) != 0 && (pdpte & 0x80) == 0 {
                let src_pd = (pdpte & 0x000F_FFFF_FFFF_F000) as *const PageTable;
                for j in 0..512usize {
                    let pde = (*src_pd).entries[j];
                    let phys_2m = ((g as u64) << 30) | ((j as u64) << 21);
                    if g == 0 && j == 0 {
                        dst_pt0.entries[0] = 0; // Unmap null page 0x0..0x1000
                        if (pde & 1) != 0 && (pde & 0x80) == 0 {
                            let src_pt = (pde & 0x000F_FFFF_FFFF_F000) as *const PageTable;
                            for k in 1..512usize {
                                let pe = (*src_pt).entries[k];
                                let cache_4k = if (pe & 1) != 0 { pe & 0x98 } else { 0 };
                                dst_pt0.entries[k] = ((k as u64) << 12) | cache_4k | 0x03;
                            }
                        } else {
                            let cache_4k = if (pde & 1) != 0 { large_to_small_cache(pde) } else { 0 };
                            for k in 1..512usize {
                                dst_pt0.entries[k] = ((k as u64) << 12) | cache_4k | 0x03;
                            }
                        }
                        let pt0_addr = dst_pt0 as *const PageTable as u64;
                        dst_pd_low[0].entries[0] = (pt0_addr & 0x000F_FFFF_FFFF_F000) | 0x07;
                        continue;
                    }
                    if (pde & 1) != 0 {
                        let cache_bits = if (pde & 0x80) != 0 {
                            pde & 0x1018
                        } else {
                            let src_pt = (pde & 0x000F_FFFF_FFFF_F000) as *const PageTable;
                            scan_pt_large_cache(src_pt)
                        };
                        dst_pd_low[g].entries[j] = phys_2m | cache_bits | 0x83;
                    } else {
                        let def_bits = if phys_2m >= 0xC000_0000 { 0x10 } else { 0 };
                        dst_pd_low[g].entries[j] = phys_2m | def_bits | 0x83;
                    }
                }
            } else {
                let cache_bits = if (pdpte & 1) != 0 {
                    pdpte & 0x1018
                } else if g == 3 {
                    0x10
                } else {
                    0
                };
                for j in 0..512usize {
                    let phys_2m = ((g as u64) << 30) | ((j as u64) << 21);
                    if g == 0 && j == 0 {
                        dst_pt0.entries[0] = 0;
                        let cache_4k = large_to_small_cache(cache_bits);
                        for k in 1..512usize {
                            dst_pt0.entries[k] = ((k as u64) << 12) | cache_4k | 0x03;
                        }
                        let pt0_addr = dst_pt0 as *const PageTable as u64;
                        dst_pd_low[0].entries[0] = (pt0_addr & 0x000F_FFFF_FFFF_F000) | 0x07;
                    } else {
                        dst_pd_low[g].entries[j] = phys_2m | cache_bits | 0x83;
                    }
                }
            }
            let pd_addr = &dst_pd_low[g] as *const PageTable as u64;
            dst_pdpt0.entries[g] = (pd_addr & 0x000F_FFFF_FFFF_F000) | 0x07;
        }

        // 2. Snapshot PRESENT 4..512 GiB slots only (leave unbacked holes empty = 0).
        if !src_pdpt0.is_null() {
            for i in 4..512usize {
                let e = (*src_pdpt0).entries[i];
                if (e & 1) == 0 {
                    continue;
                }
                let phys_1g = (i as u64) << 30;
                let cache_bits = if (e & 0x80) != 0 {
                    e & 0x1018
                } else {
                    let pd = (e & 0x000F_FFFF_FFFF_F000) as *const PageTable;
                    let mut c = 0u64;
                    for j in 0..512usize {
                        let pde = (*pd).entries[j];
                        if (pde & 1) != 0 {
                            let entry_c = if (pde & 0x80) != 0 {
                                pde & 0x1018
                            } else {
                                scan_pt_large_cache((pde & 0x000F_FFFF_FFFF_F000) as *const PageTable)
                            };
                            c = merge_large_cache(c, entry_c);
                        }
                    }
                    c
                };
                dst_pdpt0.entries[i] = phys_1g | cache_bits | 0x83;
            }
        }
        let pdpt0_addr = dst_pdpt0 as *const PageTable as u64;
        dst_pml4.entries[0] = (pdpt0_addr & 0x000F_FFFF_FFFF_F000) | 0x07;

        // 3. Snapshot high 64-bit MMIO/RAM PML4 slots (e.g. PCIe 64-bit BARs >= 512 GiB)
        let mut hi_used = 0usize;
        for i in 1..256usize {
            let pml4e = (*src_pml4).entries[i];
            if (pml4e & 1) != 0 && hi_used < dst_hi_pdpt.len() {
                let src_pdpt = (pml4e & 0x000F_FFFF_FFFF_F000) as *const PageTable;
                dst_hi_pdpt[hi_used] = PageTable::empty();
                for g in 0..512usize {
                    let e = (*src_pdpt).entries[g];
                    if (e & 1) != 0 {
                        let phys_1g = ((i as u64) << 39) | ((g as u64) << 30);
                        let cache_bits = if (e & 0x80) != 0 { e & 0x1018 } else { 0x10 };
                        dst_hi_pdpt[hi_used].entries[g] = phys_1g | cache_bits | 0x83;
                    }
                }
                let hi_addr = &dst_hi_pdpt[hi_used] as *const PageTable as u64;
                dst_pml4.entries[i] = (hi_addr & 0x000F_FFFF_FFFF_F000) | 0x07;
                hi_used += 1;
            }
        }

        let saved_phys = dst_pml4 as *const PageTable as u64;
        UEFI_PML4_GLOBAL.store(saved_phys, Ordering::Release);
        write_cr3(saved_phys);
    }
}
/// Packed SMP shootdown generations: `[31:0]=tlb_gen`, `[47:32]=user_code_gen`, `[63:48]=all_code_gen`.
static TLB_SHOOTDOWN_PACKED: AtomicU64 = AtomicU64::new(0);
/// Per-CPU Dekker flag: `true` while a CPU is reading/executing guest code under its shadow CR3.
static CPU_IN_GUEST: [AtomicBool; SMP_MMU_CPUS] = [const { AtomicBool::new(false) }; SMP_MMU_CPUS];
static mut LIVE_MMUS: [LiveMmuState; SMP_MMU_CPUS] = [const { LiveMmuState::new() }; SMP_MMU_CPUS];

#[inline]
fn bump_shootdown(bump_tlb: bool, bump_user: bool, bump_all: bool) -> (u64, u64) {
    let mut cur = TLB_SHOOTDOWN_PACKED.load(Ordering::SeqCst);
    loop {
        let tlb = (cur as u32).wrapping_add(u32::from(bump_tlb));
        let usr = (((cur >> 32) & 0xFFFF) as u16).wrapping_add(u16::from(bump_user));
        let all = ((cur >> 48) as u16).wrapping_add(u16::from(bump_all));
        let next = (tlb as u64) | ((usr as u64) << 32) | ((all as u64) << 48);
        match TLB_SHOOTDOWN_PACKED.compare_exchange_weak(
            cur,
            next,
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(_) => return (cur, next),
            Err(v) => cur = v,
        }
    }
}

/// Wait for all peer SMP CPUs currently inside guest JIT execution to exit so they are guaranteed
/// to observe the bumped `TLB_SHOOTDOWN_PACKED` generation before executing another guest block.
#[inline]
fn wait_peers_exit_guest(self_idx: usize) {
    if crate::smp::online_cpu_count() <= 1 {
        return;
    }
    core::sync::atomic::fence(Ordering::SeqCst);
    for i in 0..SMP_MMU_CPUS {
        if i == self_idx {
            continue;
        }
        let mut spins = 0u32;
        while CPU_IN_GUEST[i].load(Ordering::SeqCst) {
            core::hint::spin_loop();
            spins += 1;
            if spins >= 2_000_000 {
                break;
            }
        }
    }
}

/// Mark `cpu_idx` as entering guest execution (Dekker protocol with `wait_peers_exit_guest`).
/// Returns `0` when safe to execute with `CPU_IN_GUEST[cpu_idx] == true`, or non-zero (`1`=user,
/// `2`=all, `3`=tlb-only) after flushing shadow MMU and clearing `CPU_IN_GUEST[cpu_idx]`.
#[inline]
pub fn enter_guest_check_shootdown(cpu_idx: usize) -> u8 {
    let idx = cpu_idx.min(SMP_MMU_CPUS - 1);
    CPU_IN_GUEST[idx].store(true, Ordering::SeqCst);
    let cur = TLB_SHOOTDOWN_PACKED.load(Ordering::SeqCst);
    let need = unsafe {
        let st = &(*core::ptr::addr_of!(LIVE_MMUS))[idx];
        st.enabled && st.last_shootdown_packed != cur
    };
    if !need {
        return 0;
    }
    CPU_IN_GUEST[idx].store(false, Ordering::Release);
    let mode = check_tlb_shootdown_cpu(idx);
    if mode == 0 { 3 } else { mode }
}

/// Mark `cpu_idx` as having exited guest execution.
#[inline]
pub fn exit_guest(cpu_idx: usize) {
    CPU_IN_GUEST[cpu_idx.min(SMP_MMU_CPUS - 1)].store(false, Ordering::Release);
}

/// Broadcast an `IC IVAU` / `IC IALLU` JIT code-cache invalidation to peer SMP cores.
pub fn signal_icache_shootdown(all: bool) {
    let (prev, next) = bump_shootdown(false, !all, all);
    let self_idx = mmu_cpu_idx();
    unsafe {
        let st = &mut (*core::ptr::addr_of_mut!(LIVE_MMUS))[self_idx];
        if st.last_shootdown_packed == prev {
            st.last_shootdown_packed = next;
        }
    }
    wait_peers_exit_guest(self_idx);
}

/// Initialize the runtime-allocated shadow page-table pool (below 4 GiB) across all vCPUs and
/// 64 per-ASID user slots. Must be called by the UEFI loader before entering the monitor.
pub fn init_shadow_pool(base_phys: u64, total_pages: usize) {
    unsafe {
        let mmus = &mut *core::ptr::addr_of_mut!(LIVE_MMUS);
        let mut cursor = base_phys as *mut PageTable;
        let mut rem = total_pages;
        // Reserve 263 `< 2 GiB` pages at the front of the pool for `snapshot_uefi_tables()`
        // so `uefi_cr3()` is 32-bit addressable and can hold all active high 64-bit PCIe PML4 slots.
        if rem > 512 && base_phys != 0 && base_phys < 0xF000_0000 {
            SAVED_LOW_TABLES_BASE.store(cursor as u64, Ordering::Release);
            cursor = cursor.add(263);
            rem -= 263;
        }

        let bsp_kern = 4096.min(rem / 4);
        mmus[0].alloc.init(cursor, bsp_kern);
        cursor = cursor.add(bsp_kern);
        rem -= bsp_kern;

        let ap_kern = 2048.min(rem / 8);
        mmus[1].alloc.init(cursor, ap_kern);
        cursor = cursor.add(ap_kern);
        rem -= ap_kern;

        let bsp_per_slot = ((rem * 7) / 8) / USER_SLOTS;
        for s in 0..USER_SLOTS {
            mmus[0].user_slots[s].user_alloc.init(cursor, bsp_per_slot);
            cursor = cursor.add(bsp_per_slot);
            rem -= bsp_per_slot;
        }
        let ap_per_slot = rem / USER_SLOTS;
        for s in 0..USER_SLOTS {
            mmus[1].user_slots[s].user_alloc.init(cursor, ap_per_slot);
            cursor = cursor.add(ap_per_slot);
        }
    }
}

#[inline]
fn mmu_cpu_idx() -> usize {
    crate::smp::current_cpu_id().min(SMP_MMU_CPUS - 1)
}

#[inline]
unsafe fn cur_mmu() -> &'static mut LiveMmuState {
    unsafe { &mut (*core::ptr::addr_of_mut!(LIVE_MMUS))[mmu_cpu_idx()] }
}

#[inline]
fn flush_all_user_slots(state: &mut LiveMmuState, space_pml4: *mut PageTable) {
    for s in 0..USER_SLOTS {
        state.user_slots[s].ttbr0 = 0;
        state.user_slots[s].lru = 0;
        state.user_slots[s].user_alloc.reset_all();
        clear_user_pdpt(&mut state.user_slots[s].user_pdpt);
        state.user_slots[s].pml4_user = [0; 255];
    }
    unsafe {
        if (state.ttbr0_el1 >> 48) == 0 && !state.uefi_pml4.is_null() {
            let uefi_p0 = (*state.uefi_pml4).entries[0];
            if (uefi_p0 & 1) != 0 {
                let uefi_pdpt = (uefi_p0 & 0x000F_FFFF_FFFF_F000) as *const PageTable;
                for i in 4..512 {
                    state.user_slots[state.cur_user_slot].user_pdpt.entries[i] = (*uefi_pdpt).entries[i];
                }
            }
        }
        state.user_slots[state.cur_user_slot].ttbr0 = state.ttbr0_el1;
        state.user_slots[state.cur_user_slot].lru = state.lru_clock;
        clear_user_pml4(space_pml4, state.uefi_pml4);
        let cur_pdpt = &state.user_slots[state.cur_user_slot].user_pdpt;
        (*space_pml4).entries[0] = ((cur_pdpt as *const PageTable as u64) & 0x000F_FFFF_FFFF_F000) | 0x07;
    }
}

pub fn set_uart_phys_base(phys: u64) {
    let base = phys & !(GUEST_PAGE_SIZE - 1);
    unsafe {
        let mmus = &mut *core::ptr::addr_of_mut!(LIVE_MMUS);
        for m in mmus.iter_mut() {
            m.uart_phys_base = base;
        }
    }
}

#[inline]
unsafe fn read_cr3() -> u64 {
    let val: u64;
    unsafe {
        asm!("mov {}, cr3", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

#[inline]
unsafe fn write_cr3(val: u64) {
    unsafe {
        asm!("mov cr3, {}", in(reg) val, options(nostack, preserves_flags));
    }
}

#[inline]
unsafe fn read_cr4() -> u64 {
    let val: u64;
    unsafe {
        asm!("mov {}, cr4", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

#[inline]
unsafe fn write_cr4(val: u64) {
    unsafe {
        asm!("mov cr4, {}", in(reg) val, options(nostack, preserves_flags));
    }
}

#[inline]
unsafe fn invlpg(addr: u64) {
    unsafe {
        asm!("invlpg [{}]", in(reg) addr, options(nostack, preserves_flags));
    }
}

#[inline]
unsafe fn invpcid(inv_type: u64, pcid: u16, addr: u64) {
    let desc = InvpcidDesc {
        pcid: (pcid as u64) & 0x0FFF,
        addr,
    };
    unsafe {
        asm!(
            "invpcid {t}, [{d}]",
            t = in(reg) inv_type,
            d = in(reg) &desc,
            options(nostack, preserves_flags)
        );
    }
}

/// Enable `CR4.PCIDE` (if supported by host CPU) so ASID->PCID switching avoids TLB flushes.
pub fn init_pcid(features: &HostCpuFeatures) -> bool {
    unsafe {
        let state = cur_mmu();
        state.invpcid_supported = features.invpcid;
        if features.pcid {
            let cr4 = read_cr4();
            if (cr4 & CR4_PCIDE) == 0 {
                // Ensure CR3 low 12 bits are 0 before enabling CR4.PCIDE
                let cr3 = read_cr3();
                if (cr3 & 0xFFF) == 0 {
                    write_cr4(cr4 | CR4_PCIDE | CR4_PGE);
                    state.pcid_enabled = true;
                }
            } else {
                if (cr4 & CR4_PGE) == 0 {
                    write_cr4(cr4 | CR4_PGE);
                }
                state.pcid_enabled = true;
            }
        }
        state.pcid_enabled
    }
}

/// Map an ARM64 16-bit ASID (from TTBR[63:48]) into a non-zero 12-bit x86_64 PCID (1..=4095).
#[allow(dead_code)]
#[inline]
const fn asid_to_pcid(asid: u16) -> u16 {
    let p = asid & 0x0FFF;
    if p == 0 { 1 } else { p }
}

#[inline]
fn range_hits_pdpt(base: u64, size: u64, pdpt_idx: usize) -> bool {
    if base == 0 || size == 0 {
        return false;
    }
    let end = base.saturating_add(size).saturating_sub(1);
    let slot_lo = (pdpt_idx as u64) << 30;
    let slot_hi = slot_lo + (1u64 << 30) - 1;
    base <= slot_hi && end >= slot_lo
}

#[inline]
fn range_hits_pml4(base: u64, size: u64, pml4_idx: usize) -> bool {
    if base == 0 || size == 0 {
        return false;
    }
    let end = base.saturating_add(size).saturating_sub(1);
    let slot_lo = (pml4_idx as u64) << 39;
    let slot_hi = slot_lo + (1u64 << 39) - 1;
    base <= slot_hi && end >= slot_lo
}

#[inline]
fn clear_user_pdpt(user_pdpt: &mut PageTable) {
    // Clear EL0 VA ranges (PDPT[4..512]) while dynamically preserving any 1 GiB slot in PML4[0]
    // backing guest RAM, USB-Live RAM disk, NVMe/e1000 BARs, or UEFI GOP FB!
    let (ram_base, ram_end) = crate::guest_ram_range();
    let ram_size = ram_end.saturating_sub(ram_base);
    let (rd_base, rd_size) = crate::virtio_blk::ram_disk_range();
    let nvme_bar0 = crate::nvme::bar0();
    let e1000_bar0 = crate::e1000::bar0();
    let (fb_base, fb_size) = crate::fb::fb_range();
    let (xe_bar0, xe_bar0_sz) = crate::intel_xe::bar0_range();
    let (xe_bar2, xe_bar2_sz) = crate::intel_xe::bar2_range();
    let (xe_dma, xe_dma_sz) = crate::intel_xe::dma_arena_range();
    let mon_img = MONITOR_IMG_BASE.load(Ordering::Relaxed);
    let mon_img_sz = MONITOR_IMG_SIZE.load(Ordering::Relaxed);
    let mon_stk = MONITOR_BSP_STACK.load(Ordering::Relaxed);

    for i in 4..512 {
        let keep = range_hits_pdpt(ram_base, ram_size, i)
            || range_hits_pdpt(rd_base, rd_size, i)
            || range_hits_pdpt(nvme_bar0, 0x10_0000, i)
            || range_hits_pdpt(e1000_bar0, 0x10_0000, i)
            || range_hits_pdpt(fb_base, fb_size, i)
            || range_hits_pdpt(xe_bar0, xe_bar0_sz, i)
            || range_hits_pdpt(xe_bar2, xe_bar2_sz, i)
            || range_hits_pdpt(xe_dma, xe_dma_sz, i)
            || range_hits_pdpt(mon_img, mon_img_sz, i)
            || range_hits_pdpt(mon_stk, 0x0100_0000, i);
        if !keep {
            user_pdpt.entries[i] = 0;
        }
    }
}

#[inline]
unsafe fn clear_user_pml4(pml4: *mut PageTable, uefi_pml4: *const PageTable) {
    let (ram_base, ram_end) = crate::guest_ram_range();
    let ram_size = ram_end.saturating_sub(ram_base);
    let (rd_base, rd_size) = crate::virtio_blk::ram_disk_range();
    let nvme_bar0 = crate::nvme::bar0();
    let e1000_bar0 = crate::e1000::bar0();
    let (fb_base, fb_size) = crate::fb::fb_range();
    let (xe_bar0, xe_bar0_sz) = crate::intel_xe::bar0_range();
    let (xe_bar2, xe_bar2_sz) = crate::intel_xe::bar2_range();
    let (xe_dma, xe_dma_sz) = crate::intel_xe::dma_arena_range();
    let mon_img = MONITOR_IMG_BASE.load(Ordering::Relaxed);
    let mon_img_sz = MONITOR_IMG_SIZE.load(Ordering::Relaxed);
    let mon_stk = MONITOR_BSP_STACK.load(Ordering::Relaxed);

    for i in 1..256 {
        let keep = !uefi_pml4.is_null()
            && (range_hits_pml4(ram_base, ram_size, i)
                || range_hits_pml4(rd_base, rd_size, i)
                || range_hits_pml4(nvme_bar0, 0x10_0000, i)
                || range_hits_pml4(e1000_bar0, 0x10_0000, i)
                || range_hits_pml4(fb_base, fb_size, i)
                || range_hits_pml4(xe_bar0, xe_bar0_sz, i)
                || range_hits_pml4(xe_bar2, xe_bar2_sz, i)
                || range_hits_pml4(xe_dma, xe_dma_sz, i)
                || range_hits_pml4(mon_img, mon_img_sz, i)
                || range_hits_pml4(mon_stk, 0x0100_0000, i));
        if keep {
            unsafe { (*pml4).entries[i] = (*uefi_pml4).entries[i]; }
        } else {
            unsafe { (*pml4).entries[i] = 0; }
        }
    }
}

pub fn uefi_cr3() -> u64 {
    UEFI_PML4_GLOBAL.load(Ordering::Acquire)
}

/// Update guest TTBR0/TTBR1/MAIR registers and, if `enable` is true, switch `CR3`
/// to our Hardware Shadow PML4 (rebuilding high-half guest entries when TTBR changes).
pub fn sync_guest_mmu(ttbr0: u64, ttbr1: u64, mair: u64, tcr: u64, enable: bool) -> bool {
    unsafe {
        let state = cur_mmu();
        // Respect TCR_EL1.A1 (bit 22): when set (ARM64 Linux), ASID lives in TTBR1_EL1[63:48]
        // instead of TTBR0_EL1[63:48]. Fold it into the effective TTBR0 key so user_slots and
        // TLBI ASID matching work identically for both XNU (A1=0) and Linux (A1=1).
        let ttbr0 = if (tcr & (1 << 22)) != 0 {
            (ttbr1 & 0xFFFF_0000_0000_0000) | (ttbr0 & 0x0000_FFFF_FFFF_FFFF)
        } else {
            ttbr0
        };
        let ttbr0_changed = state.enabled && state.ttbr0_el1 != ttbr0;
        let ttbr1_changed = state.enabled
            && (state.ttbr1_el1 & 0x0000_FFFF_FFFF_F000) != (ttbr1 & 0x0000_FFFF_FFFF_F000);
        state.ttbr0_el1 = ttbr0;
        state.ttbr1_el1 = ttbr1;
        state.mair_el1 = mair;
        state.tcr_el1 = tcr;
        state.enabled = enable;
        state.active_pcid = (state.cur_user_slot as u16) + 1;

        if enable && state.space.is_none() {
            let saved_uefi = UEFI_PML4_GLOBAL.load(Ordering::Acquire);
            let uefi_base = if saved_uefi != 0 {
                saved_uefi
            } else {
                let cur_cr3 = read_cr3() & !0xFFF;
                UEFI_PML4_GLOBAL.store(cur_cr3, Ordering::Release);
                cur_cr3
            };
            state.uefi_pml4 = uefi_base as *const PageTable;
            let Some(pml4) = state.alloc.alloc_table() else {
                return false;
            };
            state.cur_user_slot = 0;
            let slot_pcid = 1u16;
            state.active_pcid = slot_pcid;
            let mut space = ShadowSpace::new(pml4, slot_pcid);
            space.copy_pml4_from(state.uefi_pml4);

            let uefi_p0 = (*state.uefi_pml4).entries[0];
            if (uefi_p0 & 1) != 0 {
                let uefi_pdpt = (uefi_p0 & 0x000F_FFFF_FFFF_F000) as *const PageTable;
                for s in 0..USER_SLOTS {
                    for i in 0..512 {
                        state.user_slots[s].user_pdpt.entries[i] = (*uefi_pdpt).entries[i];
                    }
                    state.user_slots[s].ttbr0 = 0;
                    state.user_slots[s].lru = 0;
                }
                let pdpt_ptr = &state.user_slots[0].user_pdpt as *const PageTable as u64;
                (*space.pml4).entries[0] = (pdpt_ptr & 0x000F_FFFF_FFFF_F000) | 0x07;
            }
            clear_user_pml4(space.pml4, state.uefi_pml4);
            state.lru_clock = 1;
            state.user_slots[0].ttbr0 = ttbr0;
            state.user_slots[0].lru = 1;

            let mut new_cr3 = (pml4 as u64) & !0xFFF;
            if state.pcid_enabled {
                new_cr3 |= (slot_pcid as u64) | CR3_NOFLUSH;
            }
            state.space = Some(space);
            write_cr3(new_cr3);
            return true;
        }

        // On TTBR0/TTBR1 switch while MMU is active, switch to cached UserAsidSlot (CR3_NOFLUSH!)
        // or allocate LRU slot on miss.
        if enable && (ttbr0_changed || ttbr1_changed) {
            if let Some(ref mut space) = state.space {
                let mut flush_tlb = false;
                if ttbr0_changed {
                    let old_idx = state.cur_user_slot;
                    for i in 1..256 {
                        state.user_slots[old_idx].pml4_user[i - 1] = (*space.pml4).entries[i];
                    }
                    state.lru_clock = state.lru_clock.wrapping_add(1);
                    let mut hit_idx = None;
                    if ttbr0 != 0 {
                        for s in 0..USER_SLOTS {
                            if state.user_slots[s].ttbr0 == ttbr0 {
                                hit_idx = Some(s);
                                break;
                            }
                        }
                    }
                    if let Some(s) = hit_idx {
                        state.cur_user_slot = s;
                        state.user_slots[s].lru = state.lru_clock;
                        for i in 1..256 {
                            (*space.pml4).entries[i] = state.user_slots[s].pml4_user[i - 1];
                        }
                        let pdpt_ptr = &state.user_slots[s].user_pdpt as *const PageTable as u64;
                        (*space.pml4).entries[0] = (pdpt_ptr & 0x000F_FFFF_FFFF_F000) | 0x07;
                    } else {
                        let mut lru_idx = 0;
                        let mut min_lru = u64::MAX;
                        for s in 0..USER_SLOTS {
                            if state.user_slots[s].ttbr0 == 0 {
                                lru_idx = s;
                                break;
                            }
                            if state.user_slots[s].lru < min_lru {
                                min_lru = state.user_slots[s].lru;
                                lru_idx = s;
                            }
                        }
                        state.cur_user_slot = lru_idx;
                        state.user_slots[lru_idx].ttbr0 = ttbr0;
                        state.user_slots[lru_idx].lru = state.lru_clock;
                        state.user_slots[lru_idx].user_alloc.reset_all();
                        state.user_slots[lru_idx].pml4_user = [0; 255];
                        let user_asid = (ttbr0 >> 48) != 0;
                        if user_asid {
                            clear_user_pdpt(&mut state.user_slots[lru_idx].user_pdpt);
                        } else if !state.uefi_pml4.is_null() {
                            let uefi_p0 = (*state.uefi_pml4).entries[0];
                            if (uefi_p0 & 1) != 0 {
                                let uefi_pdpt = (uefi_p0 & 0x000F_FFFF_FFFF_F000) as *const PageTable;
                                for i in 4..512 {
                                    state.user_slots[lru_idx].user_pdpt.entries[i] = (*uefi_pdpt).entries[i];
                                }
                            }
                        }
                        clear_user_pml4(space.pml4, state.uefi_pml4);
                        let pdpt_ptr = &state.user_slots[lru_idx].user_pdpt as *const PageTable as u64;
                        (*space.pml4).entries[0] = (pdpt_ptr & 0x000F_FFFF_FFFF_F000) | 0x07;
                        flush_tlb = true;
                    }
                }
                let slot_pcid = (state.cur_user_slot as u16) + 1;
                state.active_pcid = slot_pcid;
                let mut flush_globals = false;
                if (ttbr1_changed || state.alloc.used() + 256 >= state.alloc.cap()) && !state.uefi_pml4.is_null() {
                    for i in 256..512 {
                        (*space.pml4).entries[i] = (*state.uefi_pml4).entries[i];
                    }
                    state.alloc.reset_keeping_root();
                    flush_tlb = true;
                    flush_globals = true;
                }
                let mut new_cr3 = (space.pml4 as u64) & !0xFFF;
                if state.pcid_enabled {
                    new_cr3 |= slot_pcid as u64;
                    if !flush_tlb {
                        new_cr3 |= CR3_NOFLUSH;
                    }
                }
                write_cr3(new_cr3);
                if flush_globals {
                    if state.pcid_enabled && state.invpcid_supported {
                        invpcid(2, 0, 0);
                    } else {
                        let cr4 = read_cr4();
                        write_cr4(cr4 & !CR4_PGE);
                        write_cr4(cr4);
                    }
                }
            }
        }
        state.space.is_some()
    }
}

/// Unmap a single 16 KiB guest user page from an inactive `UserAsidSlot` without destroying its
/// remaining cached shadow page tables. Returns `true` if any 4 KiB PTE was present and cleared.
unsafe fn unmap_16k_in_user_slot(slot: &mut UserAsidSlot, va: u64) -> bool {
    if va < 0x1_0000_0000 || (va >> 63) != 0 {
        return false;
    }
    let pml4_idx = ((va >> 39) & 0x1FF) as usize;
    if pml4_idx >= 256 {
        return false;
    }
    let pdpt: *mut PageTable = if pml4_idx == 0 {
        &mut slot.user_pdpt as *mut PageTable
    } else {
        let e = slot.pml4_user[pml4_idx - 1];
        if (e & 1) == 0 {
            return false;
        }
        let p = (e & 0x000F_FFFF_FFFF_F000) as *mut PageTable;
        if !slot.user_alloc.owns_table(p) {
            return false;
        }
        p
    };
    let pdpt_idx = ((va >> 30) & 0x1FF) as usize;
    let pdpt_e = unsafe { (*pdpt).entries[pdpt_idx] };
    if (pdpt_e & 1) == 0 || (pdpt_e & (1 << 7)) != 0 {
        return false;
    }
    let pd = (pdpt_e & 0x000F_FFFF_FFFF_F000) as *mut PageTable;
    if !slot.user_alloc.owns_table(pd) {
        return false;
    }
    let pd_idx = ((va >> 21) & 0x1FF) as usize;
    let pd_e = unsafe { (*pd).entries[pd_idx] };
    if (pd_e & 1) == 0 || (pd_e & (1 << 7)) != 0 {
        return false;
    }
    let pt = (pd_e & 0x000F_FFFF_FFFF_F000) as *mut PageTable;
    if !slot.user_alloc.owns_table(pt) {
        return false;
    }
    let pt_idx = (((va >> 12) & 0x1FF) & !3) as usize;
    let mut cleared = false;
    for i in 0..4usize {
        let entry = unsafe { &mut (*pt).entries[pt_idx + i] };
        if (*entry & 1) != 0 {
            *entry = 0;
            cleared = true;
        }
    }
    cleared
}

/// Handle a guest `TLBI` instruction: invalidate shadow PTEs AND hardware TLB (`invlpg`/`INVPCID`).
/// Returns `0` = no cache flush needed, `1` = flush user JIT blocks only, `2` = flush all JIT blocks.
pub fn handle_tlbi(raw_opcode: u32, rt_val: u64) -> u8 {
    unsafe {
        let state = cur_mmu();
        state.tlbi_count += 1;
        let crm = (raw_opcode >> 8) & 0xF;
        let op2 = (raw_opcode >> 5) & 0x7;
        // Non-range VA TLBIs (CRm=3 or CRm=7, op2=1/3/5/7) invalidate a single page.
        // ASID TLBIs (CRm=3 or CRm=7, op2=2: ASIDE1 / ASIDE1IS) invalidate ONE exiting process ASID
        // — must NOT wipe the kernel shadow PML4, other 63 user slots, or shared dyld JIT blocks!
        // Range TLBIs (CRm=2 or CRm=6, op2=1/3/5/7) invalidate a bounded VA range.
        let is_va_tlbi = matches!(crm, 3 | 7) && matches!(op2, 1 | 3 | 5 | 7);
        let is_asid_tlbi = matches!(crm, 3 | 7) && op2 == 2;
        let is_range_tlbi = matches!(crm, 2 | 6) && matches!(op2, 1 | 3 | 5 | 7);
        let is_user_range_tlbi = is_range_tlbi && ((rt_val >> 36) & 1) == 0;

        let mut flush_mode: u8 = 0;
        if is_va_tlbi {
            // ARM64 TLBI VA operand: bits [43:0] hold VA[55:12]; bit 43 is VA[55] (TTBR1 sign bit)
            let va_low = (rt_val & 0x0000_0FFF_FFFF_FFFF) << 12;
            let va = if ((rt_val >> 43) & 1) != 0 {
                va_low | 0xFF00_0000_0000_0000
            } else {
                va_low
            };
            let va_granule = granule_from_tcr(state.tcr_el1, (va >> 63) != 0);
            let page_va = va & !va_granule.page_mask();
            let ignores_asid = matches!(op2, 3 | 7);
            let tlbi_asid = rt_val >> 48;
            let cur_asid = state.ttbr0_el1 >> 48;
            if (page_va >> 63) == 0 {
                for s in 0..USER_SLOTS {
                    if s != state.cur_user_slot
                        && state.user_slots[s].ttbr0 != 0
                        && (ignores_asid || tlbi_asid == 0 || (state.user_slots[s].ttbr0 >> 48) == tlbi_asid)
                    {
                        if state.pcid_enabled && state.invpcid_supported {
                            if unmap_16k_in_user_slot(&mut state.user_slots[s], page_va) {
                                invpcid(1, (s as u16) + 1, 0);
                            }
                        } else {
                            state.user_slots[s].ttbr0 = 0;
                            state.user_slots[s].user_alloc.reset_all();
                            state.user_slots[s].pml4_user = [0; 255];
                            clear_user_pdpt(&mut state.user_slots[s].user_pdpt);
                        }
                    }
                }
            }
            let cur_s = state.cur_user_slot;
            let kern_alloc = &state.alloc;
            let usr_alloc = &state.user_slots[cur_s].user_alloc;
            // Map 48-bit ARM64 Linux (T1SZ=16) non-canonical VAs to their x86_64 LA48 shadow alias.
            // Must NOT alias when T1SZ >= 17 (e.g. Windows ARM64 T1SZ=17 uses 0xFFFF_C000..0xFFFF_E000 for MiPteBase!).
            let t1sz = (state.tcr_el1 >> 16) & 0x3F;
            let shadow_va = if t1sz == 16 && (0xFFFF_0000_0000_0000..0xFFFF_2000_0000_0000).contains(&page_va) {
                page_va | 0x0000_C000_0000_0000
            } else if (0x0000_8000_0000_0000..0x0001_0000_0000_0000).contains(&page_va) {
                page_va ^ (1u64 << 47)
            } else {
                page_va
            };
            if let Some(ref mut space) = state.space {
                if (page_va >> 63) != 0 || (page_va >= 0x1_0000_0000 && (ignores_asid || tlbi_asid == cur_asid)) {
                    match va_granule {
                        PageGranule::Granule4K => {
                            space.unmap_4k_page_owned(shadow_va, |pt| {
                                kern_alloc.owns_table(pt) || usr_alloc.owns_table(pt)
                            });
                        }
                        PageGranule::Granule16K => {
                            space.unmap_16k_page_owned(shadow_va, |pt| {
                                kern_alloc.owns_table(pt) || usr_alloc.owns_table(pt)
                            });
                        }
                    }
                }
            }
            match va_granule {
                PageGranule::Granule4K => invlpg(shadow_va),
                PageGranule::Granule16K => {
                    for i in 0..4u64 {
                        invlpg(shadow_va + i * HOST_PAGE_SIZE);
                    }
                }
            }
            if (0xFFFF_FE00_0700_0000..0xFFFF_FE00_0C00_0000).contains(&page_va) {
                flush_mode = 2;
            } else if page_va >= 0x1_0000_0000 && (page_va >> 63) == 0 {
                flush_mode = 3; // single 16KB user page only (preserves hot JIT code!)
            }
        } else if is_asid_tlbi {
            // TLBI ASIDE1 / ASIDE1IS (process teardown): evict ONLY the matching user ASID slot
            // while keeping all other 63 processes, the kernel PML4, and shared dyld JIT code hot!
            let tlbi_asid = rt_val >> 48;
            flush_mode = 1;
            let mut matched = false;
            for s in 0..USER_SLOTS {
                if state.user_slots[s].ttbr0 != 0
                    && (tlbi_asid == 0 || (state.user_slots[s].ttbr0 >> 48) == tlbi_asid)
                {
                    matched = true;
                    state.user_slots[s].ttbr0 = 0;
                    state.user_slots[s].user_alloc.reset_all();
                    clear_user_pdpt(&mut state.user_slots[s].user_pdpt);
                    for j in 0..255 {
                        state.user_slots[s].pml4_user[j] = 0;
                    }
                    if s == state.cur_user_slot {
                        if let Some(ref mut space) = state.space {
                            clear_user_pml4(space.pml4, state.uefi_pml4);
                        }
                    }
                    if state.pcid_enabled && state.invpcid_supported {
                        invpcid(1, (s as u16) + 1, 0);
                    }
                }
            }
            if matched && !(state.pcid_enabled && state.invpcid_supported) {
                let cr3 = read_cr3() & !CR3_NOFLUSH;
                write_cr3(cr3);
            }
        } else if is_user_range_tlbi {
            let ignores_asid = matches!(op2, 3 | 7);
            let tlbi_asid = rt_val >> 48;
            let cur_asid = state.ttbr0_el1 >> 48;
            let tg = (rt_val >> 46) & 3;
            let scale = (rt_val >> 44) & 3;
            let num = (rt_val >> 39) & 0x1F;
            let shift = match tg {
                1 => 12u32,
                2 => 14u32,
                3 => 16u32,
                _ => 0u32,
            };
            let num_16k = if shift != 0 && scale <= 1 {
                let bytes = ((num + 1) << (5 * scale + 1)) << shift;
                (bytes + 16383) >> 14
            } else {
                u64::MAX
            };
            // Preserve hot JIT code on bounded data-range unmaps (malloc/IOSurface/vm_deallocate)
            // instead of wiping the entire ASID's compiled code cache!
            flush_mode = if num_16k <= 1024 { 4 } else { 1 };
            if !ignores_asid && tlbi_asid != cur_asid {
                let base_va = ((rt_val & 0x1F_FFFF_FFFF) << shift) & !(GUEST_PAGE_SIZE - 1);
                for s in 0..USER_SLOTS {
                    if s != state.cur_user_slot
                        && state.user_slots[s].ttbr0 != 0
                        && (tlbi_asid == 0 || (state.user_slots[s].ttbr0 >> 48) == tlbi_asid)
                    {
                        if num_16k <= 1024 && state.pcid_enabled && state.invpcid_supported {
                            let mut any = false;
                            for p in 0..num_16k {
                                let va = base_va.wrapping_add(p * GUEST_PAGE_SIZE);
                                if unmap_16k_in_user_slot(&mut state.user_slots[s], va) {
                                    any = true;
                                }
                            }
                            if any {
                                invpcid(1, (s as u16) + 1, 0);
                            }
                        } else {
                            state.user_slots[s].ttbr0 = 0;
                            state.user_slots[s].user_alloc.reset_all();
                            state.user_slots[s].pml4_user = [0; 255];
                            clear_user_pdpt(&mut state.user_slots[s].user_pdpt);
                            if state.pcid_enabled && state.invpcid_supported {
                                invpcid(1, (s as u16) + 1, 0);
                            }
                        }
                    }
                }
            } else if !ignores_asid && tlbi_asid == cur_asid && num_16k <= 1024 {
                let base_va = ((rt_val & 0x1F_FFFF_FFFF) << shift) & !(GUEST_PAGE_SIZE - 1);
                let cur_s = state.cur_user_slot;
                let usr_alloc = &state.user_slots[cur_s].user_alloc;
                if let Some(ref mut space) = state.space {
                    for p in 0..num_16k {
                        let va = base_va.wrapping_add(p * GUEST_PAGE_SIZE);
                        if va >= 0x1_0000_0000
                            && space.unmap_16k_page_owned(va, |pt| usr_alloc.owns_table(pt))
                        {
                            for i in 0..4u64 {
                                invlpg(va + i * HOST_PAGE_SIZE);
                            }
                        }
                    }
                }
            } else if !ignores_asid && tlbi_asid == cur_asid {
                // Large range unmap in current ASID: reset ONLY this process's slot,
                // keeping all other 31 processes' shadow page tables hot!
                let cur_s = state.cur_user_slot;
                clear_user_pdpt(&mut state.user_slots[cur_s].user_pdpt);
                if let Some(ref mut space) = state.space {
                    clear_user_pml4(space.pml4, state.uefi_pml4);
                }
                state.user_slots[cur_s].user_alloc.reset_all();
                state.user_slots[cur_s].pml4_user = [0; 255];
                if state.pcid_enabled && state.invpcid_supported {
                    invpcid(1, state.active_pcid, 0);
                } else {
                    let cr3 = read_cr3() & !CR3_NOFLUSH;
                    write_cr3(cr3);
                }
            } else {
                if let Some(ref mut space) = state.space {
                    let space_pml4 = space.pml4;
                    flush_all_user_slots(state, space_pml4);
                }
                if state.pcid_enabled && state.invpcid_supported {
                    invpcid(2, 0, 0);
                } else {
                    let cr3 = read_cr3() & !CR3_NOFLUSH;
                    write_cr3(cr3);
                }
            }
        } else if is_range_tlbi {
            // Kernel ARMv8.4 Range TLBI (RVAE1IS/RVALE1IS): unmap exact range when <= 256 pages
            // so we don't wipe the entire kernel shadow PML4 on every small buffer unmap!
            flush_mode = 0;
            let tg = (rt_val >> 46) & 3;
            let scale = (rt_val >> 44) & 3;
            let num = (rt_val >> 39) & 0x1F;
            let (shift, sign_mask) = match tg {
                1 => (12u32, !((1u64 << 49) - 1)),
                2 => (14u32, !((1u64 << 51) - 1)),
                3 => (16u32, !((1u64 << 53) - 1)),
                _ => (0u32, 0u64),
            };
            let num_16k = if shift != 0 && scale <= 1 {
                let bytes = ((num + 1) << (5 * scale + 1)) << shift;
                (bytes + 16383) >> 14
            } else {
                u64::MAX
            };
            if num_16k <= 256 {
                let base_va = (((rt_val & 0x1F_FFFF_FFFF) << shift) | sign_mask) & !(GUEST_PAGE_SIZE - 1);
                if let Some(ref mut space) = state.space {
                    for p in 0..num_16k {
                        let va = base_va.wrapping_add(p * GUEST_PAGE_SIZE);
                        if space.unmap_16k_page(va) {
                            for i in 0..4u64 {
                                invlpg(va + i * HOST_PAGE_SIZE);
                            }
                        }
                    }
                }
            } else {
                if let Some(ref mut space) = state.space {
                    if !state.uefi_pml4.is_null() {
                        for i in 256..512 {
                            (*space.pml4).entries[i] = (*state.uefi_pml4).entries[i];
                        }
                        state.alloc.reset_keeping_root();
                    }
                }
                if state.pcid_enabled && state.invpcid_supported {
                    invpcid(2, 0, 0);
                } else {
                    let cr3 = read_cr3() & !CR3_NOFLUSH;
                    write_cr3(cr3);
                    let cr4 = read_cr4();
                    write_cr4(cr4 & !CR4_PGE);
                    write_cr4(cr4);
                }
            }
        } else {
            flush_mode = 2;
            if let Some(ref mut space) = state.space {
                let space_pml4 = space.pml4;
                flush_all_user_slots(state, space_pml4);
                if !state.uefi_pml4.is_null() {
                    for i in 256..512 {
                        (*space_pml4).entries[i] = (*state.uefi_pml4).entries[i];
                    }
                    state.alloc.reset_keeping_root();
                }
            }
            if state.pcid_enabled && state.invpcid_supported {
                invpcid(2, 0, 0);
            } else {
                let cr3 = read_cr3() & !CR3_NOFLUSH;
                write_cr3(cr3);
                let cr4 = read_cr4();
                write_cr4(cr4 & !CR4_PGE);
                write_cr4(cr4);
            }
        }

        // Atomically broadcast cross-core TLBI + code-cache shootdown generations to peer SMP cores,
        // preserving any un-consumed peer shootdown and waiting for peers to exit guest JIT blocks.
        let (prev_packed, new_packed) =
            bump_shootdown(true, flush_mode != 0 && flush_mode != 2, flush_mode == 2);
        if state.last_shootdown_packed == prev_packed {
            state.last_shootdown_packed = new_packed;
        }
        wait_peers_exit_guest(mmu_cpu_idx());

        if state.tlbi_count <= 2 || (state.tlbi_count % 20000) == 0 {
            let mut com = SerialPort;
            let _ = writeln!(
                com,
                "[mmu] Guest TLBI ({:#x}) -> {} (pcid={}, count={})",
                raw_opcode,
                if is_va_tlbi {
                    "unmap-16KB+invlpg"
                } else if is_asid_tlbi {
                    "asid-slot-evict+INVPCID"
                } else if is_user_range_tlbi {
                    "user-range-reset+INVPCID"
                } else if state.pcid_enabled && state.invpcid_supported {
                    "shadow-reset+INVPCID(single-ctx)"
                } else {
                    "shadow-reset+CR3-flush"
                },
                state.active_pcid,
                state.tlbi_count
            );
        }
        flush_mode
    }
}

/// Synchronize this CPU's Hardware Shadow CR3 with any cross-core `TLBI` / `IC` executed by peer CPUs.
/// Returns `0` = no JIT flush, `1` = flush user JIT blocks, `2` = flush all JIT blocks.
#[inline]
pub fn check_tlb_shootdown() -> u8 {
    check_tlb_shootdown_cpu(mmu_cpu_idx())
}

#[inline]
pub fn check_tlb_shootdown_cpu(cpu_idx: usize) -> u8 {
    let cur = TLB_SHOOTDOWN_PACKED.load(Ordering::Acquire);
    unsafe {
        let idx = cpu_idx.min(SMP_MMU_CPUS - 1);
        let state = &mut (*core::ptr::addr_of_mut!(LIVE_MMUS))[idx];
        if !state.enabled || state.last_shootdown_packed == cur {
            return 0;
        }
        let prev = state.last_shootdown_packed;
        state.last_shootdown_packed = cur;
        let tlb_changed = (prev as u32) != (cur as u32);
        let user_changed = ((prev >> 32) & 0xFFFF) != ((cur >> 32) & 0xFFFF);
        let all_changed = (prev >> 48) != (cur >> 48);
        if tlb_changed {
            if let Some(ref mut space) = state.space {
                let space_pml4 = space.pml4;
                flush_all_user_slots(state, space_pml4);
                if !state.uefi_pml4.is_null() {
                    for i in 256..512 {
                        (*space_pml4).entries[i] = (*state.uefi_pml4).entries[i];
                    }
                    state.alloc.reset_keeping_root();
                }
            }
            if state.pcid_enabled && state.invpcid_supported {
                invpcid(2, 0, 0);
            } else {
                let cr3 = read_cr3() & !CR3_NOFLUSH;
                write_cr3(cr3);
                let cr4 = read_cr4();
                write_cr4(cr4 & !CR4_PGE);
                write_cr4(cr4);
            }
        }
        if all_changed {
            2
        } else if user_changed {
            1
        } else {
            0
        }
    }
}

#[derive(Clone, Copy)]
struct JitMovInfo {
    len: usize,
    size: u8,
    reg: u8,
    sign_ext: bool,
}

#[inline]
fn apply_mmio_read(dst: &mut u64, raw: u64, info: JitMovInfo) {
    *dst = if info.sign_ext {
        match info.size {
            1 => (raw as i8) as i64 as u64,
            2 => (raw as i16) as i64 as u64,
            4 => (raw as i32) as i64 as u64,
            _ => raw,
        }
    } else {
        match info.size {
            1 => raw & 0xFF,
            2 => raw & 0xFFFF,
            4 => raw & 0xFFFF_FFFF,
            _ => raw,
        }
    };
}

/// Decode the exact length, width, ModRM target GPR, and sign-extension of a JIT-emitted x86_64 `mov` at `rip`.
unsafe fn decode_jit_mov_info(rip: u64) -> Option<JitMovInfo> {
    let p = rip as *const u8;
    let mut i = 0usize;
    let mut b = unsafe { *p.add(i) };
    let mut has_66 = false;
    let mut rex_w = false;
    let mut rex_r = false;
    if b == 0x66 {
        has_66 = true;
        i += 1;
        b = unsafe { *p.add(i) };
    }
    if (0x40..=0x4F).contains(&b) {
        rex_w = (b & 0x08) != 0;
        rex_r = (b & 0x04) != 0;
        i += 1;
        b = unsafe { *p.add(i) };
    }
    let (size, sign_ext): (u8, bool) = match b {
        0x88 => {
            i += 1;
            (1, false)
        }
        0x63 => {
            i += 1;
            (4, true)
        }
        0x89 | 0x8B => {
            i += 1;
            let sz = if rex_w {
                8
            } else if has_66 {
                2
            } else {
                4
            };
            (sz, false)
        }
        0x0F => {
            let b2 = unsafe { *p.add(i + 1) };
            match b2 {
                0xB6 => {
                    i += 2;
                    (1, false)
                }
                0xBE => {
                    i += 2;
                    (1, true)
                }
                0xB7 => {
                    i += 2;
                    (2, false)
                }
                0xBF => {
                    i += 2;
                    (2, true)
                }
                _ => return None,
            }
        }
        _ => return None,
    };
    let modrm = unsafe { *p.add(i) };
    i += 1;
    let mode = (modrm >> 6) & 3;
    let reg = ((modrm >> 3) & 7) | if rex_r { 8 } else { 0 };
    let rm = modrm & 7;
    let mut sib_no_base = false;
    if mode != 3 && rm == 4 {
        let sib = unsafe { *p.add(i) };
        i += 1; // SIB
        sib_no_base = mode == 0 && (sib & 7) == 5;
    }
    match mode {
        0 => {
            if rm == 5 || sib_no_base {
                i += 4;
            }
        }
        1 => i += 1,
        2 => i += 4,
        _ => {}
    }
    Some(JitMovInfo {
        len: i,
        size,
        reg,
        sign_ext,
    })
}

/// Outcome of handling an x86_64 `#PF` in the Ring 0 shadow MMU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PfResult {
    /// Shadow PTE materialized or MMIO emulated; resume faulting x86_64 instruction.
    Resolved,
    /// Guest ARM64 page table has no valid mapping (or permission fault);
    /// deliver synchronous ARM64 Data Abort to `VBAR_EL1`.
    DataAbort { dfsc: u8, is_write: bool },
    /// Unrecoverable monitor/shadow fault.
    Fatal,
}

/// Called from `isr_pf` on a Ring 0 hardware `#PF`.
/// Handles lazy 16KB->4x4KB Hardware Shadow Paging, PL011 UART MMIO interception,
/// and ARM64 Data Abort reporting for demand-paged guest VAs.
pub fn handle_page_fault(
    cr2: u64,
    err_code: u64,
    regs: *mut crate::idt::SavedGpRegs,
    saved_rip: *mut u64,
) -> PfResult {
    unsafe {
        if (err_code & 0x18) != 0 {
            return PfResult::Fatal;
        }
        let state = cur_mmu();
        if !state.enabled {
            return PfResult::Fatal;
        }
        let Some(ref mut space) = state.space else {
            return PfResult::Fatal;
        };

        // Un-alias 48-bit ARM64 Linux (T1SZ=16) VAs mapped into x86_64 LA48 canonical alias windows:
        // - High linear map: `0xFFFF_C000..0xFFFF_E000` -> `0xFFFF_0000..0xFFFF_2000` (ONLY when T1SZ == 16!)
        // - Low user space (PIE/stack): `0x0000_2000..0x0000_8000` -> `0x0000_A000..0x0001_0000` (ONLY when T0SZ == 16!)
        let t1sz = (state.tcr_el1 >> 16) & 0x3F;
        let t0sz = state.tcr_el1 & 0x3F;
        let guest_va = if t1sz == 16 && (0xFFFF_C000_0000_0000..0xFFFF_E000_0000_0000).contains(&cr2) {
            cr2 & !0x0000_C000_0000_0000
        } else if t0sz == 16 && (0x0000_2000_0000_0000..0x0000_8000_0000_0000).contains(&cr2) {
            cr2 | (1u64 << 47)
        } else {
            cr2
        };

        let ttbr = if (guest_va >> 63) != 0 {
            state.ttbr1_el1
        } else {
            state.ttbr0_el1
        };
        let is_write = (err_code & 2) != 0;

        let (leaf, granule) = match walk_arm64_with_dfsc(
            ttbr,
            guest_va,
            state.mair_el1,
            state.tcr_el1,
            |phys| core::ptr::read_unaligned(phys as *const u64),
            |pa| crate::valid_guest_range(pa, 8),
        ) {
            Ok(l) => l,
            Err(dfsc) => return PfResult::DataAbort { dfsc, is_write },
        };

        let page_mask = granule.page_mask();
        let full_phys = leaf.phys_addr + (cr2 & page_mask);

        // Intercept PL011 UART MMIO page -> bridge directly to PC COM1 (0x3F8)!
        if full_phys >= state.uart_phys_base && full_phys < state.uart_phys_base + 0x1000 {
            let rip = *saved_rip;
            let Some(info) = decode_jit_mov_info(rip) else {
                return PfResult::Fatal;
            };
            let Some(reg_slot) = (*regs).reg_mut(info.reg) else {
                return PfResult::Fatal;
            };
            let reg_off = cr2 & 0xFFF;
            static UART_IMSC: AtomicU32 = AtomicU32::new(0);
            if is_write {
                match reg_off {
                    0x000 => {
                        // PL011 UARTDR: transmit character to COM1
                        let ch = (*reg_slot & 0xFF) as u8;
                        let com = SerialPort;
                        if ch == b'\n' {
                            com.write_byte(b'\r');
                        }
                        com.write_byte(ch);
                        if (UART_IMSC.load(Ordering::Relaxed) & 0x20) != 0 {
                            crate::idt::schedule_delayed_irq(33, 16);
                        }
                    }
                    0x038 => {
                        let v = (*reg_slot & 0x7FF) as u32;
                        UART_IMSC.store(v, Ordering::Relaxed);
                        if (v & 0x20) != 0 {
                            crate::idt::schedule_delayed_irq(33, 16);
                        }
                    }
                    _ => {}
                }
            } else {
                if state.uart_rx_buf.is_none() {
                    state.uart_rx_buf = SerialPort.try_read_byte();
                }
                let rx_ready = state.uart_rx_buf.is_some();
                let ris = 0x20u32 | if rx_ready { 0x10 } else { 0 }; // TXRIS | RXRIS
                let imsc = UART_IMSC.load(Ordering::Relaxed);
                let raw = match reg_off {
                    0x000 => state.uart_rx_buf.take().unwrap_or(0) as u64, // UARTDR: received byte from COM1
                    0x018 => if rx_ready { 0x80 } else { 0x90 }, // UARTFR: TXFE=1, RXFE=(empty)
                    0x038 => imsc as u64,                        // UARTIMSC
                    0x03C => ris as u64,                         // UARTRIS
                    0x040 => (ris & imsc) as u64,                // UARTMIS
                    0xFE0 => 0x11, // UARTPeriphID0
                    0xFE4 => 0x10, // UARTPeriphID1
                    0xFE8 => 0x14, // UARTPeriphID2
                    0xFEC => 0x00, // UARTPeriphID3
                    0xFF0 => 0x0D, // UARTPCellID0
                    0xFF4 => 0xF0, // UARTPCellID1
                    0xFF8 => 0x05, // UARTPCellID2
                    0xFFC => 0xB1, // UARTPCellID3
                    _ => 0,
                };
                apply_mmio_read(reg_slot, raw, info);
            }
            *saved_rip = rip + (info.len as u64);
            state.mmio_uart_ops += 1;
            return PfResult::Resolved;
        }

        // Intercept ARM GICv3 Distributor (GICD: 0x1000_0000..0x1001_0000) &
        // Redistributor (GICR: 0x1001_0000..0x1041_0000) for AppleARMGICv3!
        if (0x1000_0000..0x1041_0000).contains(&full_phys) {
            let rip = *saved_rip;
            let Some(info) = decode_jit_mov_info(rip) else {
                return PfResult::Fatal;
            };
            let Some(reg_slot) = (*regs).reg_mut(info.reg) else {
                return PfResult::Fatal;
            };
            if is_write && full_phys < 0x1001_0000 {
                let off = full_phys - 0x1000_0000;
                if (0x0100..0x0120).contains(&off) {
                    let word_idx = ((off - 0x0100) / 4) as u32;
                    let mask = *reg_slot as u32;
                    if word_idx >= 1 && mask != 0 {
                        static GIC_SPI_LOG_MASK_LO: AtomicU32 = AtomicU32::new(0);
                        static GIC_SPI_LOG_MASK: AtomicU64 = AtomicU64::new(0);
                        let mut rem = mask;
                        while rem != 0 {
                            let bit = rem.trailing_zeros();
                            rem &= !(1u32 << bit);
                            let intid = word_idx * 32 + bit;
                            if (32..128).contains(&intid) {
                                if intid == 65 {
                                    crate::virtio_blk::set_gic_intid(intid);
                                } else if intid == 66 {
                                    crate::virtio_net::set_gic_intid(intid);
                                } else if intid == 67 {
                                    crate::virtio_input::set_gic_intid(intid);
                                } else if intid == 68 {
                                    crate::virtio_input::set_mouse_gic_intid(intid);
                                } else if intid == 49 || intid == 81 {
                                    crate::pv_gpu::set_gic_intid(intid);
                                }
                                if intid < 64 {
                                    let bit_m = 1u32 << (intid - 32);
                                    if (GIC_SPI_LOG_MASK_LO.fetch_or(bit_m, Ordering::AcqRel) & bit_m) == 0 {
                                        let mut com = SerialPort;
                                        let _ = writeln!(com, "[gic] Enabled SPI INTID={}", intid);
                                    }
                                } else {
                                    let bit_m = 1u64 << (intid - 64);
                                    if (GIC_SPI_LOG_MASK.fetch_or(bit_m, Ordering::AcqRel) & bit_m) == 0 {
                                        let mut com = SerialPort;
                                        let _ = writeln!(com, "[gic] Enabled PCIe SPI INTID={}", intid);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !is_write {
                let raw = if full_phys < 0x1001_0000 {
                    // GICD registers
                    let off = full_phys - 0x1000_0000;
                    match off {
                        0x0000 => 0x0000_0053, // GICD_CTLR: DS | ARE_NS | EnableGrp1A | EnableGrp1
                        0x0004 => 0x0078_000F, // GICD_TYPER: IDbits=15 (16-bit INTIDs), ITLinesNumber=15 (512 IRQs)
                        0x0008 => 0x0100_043B, // GICD_IIDR: ARM GICv3
                        0xFFE8 => 0x0000_0030, // GICD_PIDR2: ArchRev=3 (GICv3)
                        _ => 0,
                    }
                } else {
                    // GICR registers (0x20000 stride per CPU: 0x1002_0000 for WoA ACPI, 0x1001_0000 for Linux/macOS FDT)
                    let gicr_base = if crate::uefi_arm64::is_active() {
                        0x1002_0000u64
                    } else {
                        0x1001_0000u64
                    };
                    let rel = full_phys.saturating_sub(gicr_base);
                    let gicr_cpu = rel / 0x20000;
                    let off = rel % 0x20000;
                    let last_bit = if crate::uefi_arm64::is_active()
                        || gicr_cpu + 1 >= (crate::smp::guest_cpu_count() as u64)
                    {
                        0x10u64
                    } else {
                        0u64
                    };
                    match off {
                        0x0000 => 0x0000_0000, // GICR_CTLR
                        0x0004 => 0x0100_043B, // GICR_IIDR
                        0x0008 => (gicr_cpu << 32) | (gicr_cpu << 8) | last_bit, // GICR_TYPER
                        0x000C => gicr_cpu, // GICR_TYPER high 32 bits (32-bit read)
                        0x0014 => 0x0000_0000, // GICR_WAKER: ChildrenAsleep=0
                        0xFFE8 => 0x0000_0030, // GICR_PIDR2: ArchRev=3
                        _ => 0,
                    }
                };
                apply_mmio_read(reg_slot, raw, info);
            }
            *saved_rip = rip + (info.len as u64);
            return PfResult::Resolved;
        }

        // Intercept ARM GICv2m MSI Frame (0x1fff_0000..0x2000_0000) for AppleVirtualPlatformPCIEMSIController
        if (0x1fff_0000..0x2000_0000).contains(&full_phys) {
            let rip = *saved_rip;
            let Some(info) = decode_jit_mov_info(rip) else {
                return PfResult::Fatal;
            };
            let Some(reg_slot) = (*regs).reg_mut(info.reg) else {
                return PfResult::Fatal;
            };
            if !is_write {
                let off = full_phys - 0x1fff_0000;
                let raw = match off {
                    0x0008 => 0x8000_0000 | (0x40u64 << 16) | 0x40u64, // MSI_TYPER: valid(bit31), SPI_BASE=64, SPI_NUM=64
                    0x0FFC => 0x0000_043B,               // MSI_IIDR
                    _ => 0,
                };
                apply_mmio_read(reg_slot, raw, info);
            }
            *saved_rip = rip + (info.len as u64);
            return PfResult::Resolved;
        }

        // Intercept ARM64 `pcie,vmapple1` Bus 0 ECAM (0x4000_0000..0x4010_0000) ->
        // bridge directly to bare-metal x86_64 PCI Configuration Space (NVMe / VirtIO)!
        if (0x4000_0000..0x4010_0000).contains(&full_phys) {
            let rip = *saved_rip;
            let Some(info) = decode_jit_mov_info(rip) else {
                return PfResult::Fatal;
            };
            let Some(reg_slot) = (*regs).reg_mut(info.reg) else {
                return PfResult::Fatal;
            };
            let off = full_phys - 0x4000_0000;
            if is_write {
                crate::pci::ecam_write(off, *reg_slot);
            } else {
                apply_mmio_read(reg_slot, crate::pci::ecam_read(off), info);
            }
            *saved_rip = rip + (info.len as u64);
            return PfResult::Resolved;
        }

        // Intercept VirtIO-Blk PCI BAR0 MMIO (backed by bare-metal Ring 0 NVMe)
        if let Some((bar_start, bar_end)) = crate::virtio_blk::bar0_range() {
            if full_phys >= bar_start && full_phys < bar_end {
                let rip = *saved_rip;
                let Some(info) = decode_jit_mov_info(rip) else {
                    return PfResult::Fatal;
                };
                let Some(reg_slot) = (*regs).reg_mut(info.reg) else {
                    return PfResult::Fatal;
                };
                let off = full_phys - bar_start;
                if is_write {
                    crate::virtio_blk::mmio_write(off, *reg_slot, info.size);
                    if crate::virtio_blk::take_irq_pending() {
                        // Hardware virtio_blk IRQs are already scheduled in process_virtqueue (16 iters).
                    }
                } else {
                    apply_mmio_read(reg_slot, crate::virtio_blk::mmio_read(off, info.size), info);
                }
                *saved_rip = rip + (info.len as u64);
                return PfResult::Resolved;
            }
        }

        // Intercept VirtIO-Net PCI BAR0 MMIO (backed by bare-metal Ring 0 Intel e1000)
        if let Some((bar_start, bar_end)) = crate::virtio_net::bar0_range() {
            if full_phys >= bar_start && full_phys < bar_end {
                let rip = *saved_rip;
                let Some(info) = decode_jit_mov_info(rip) else {
                    return PfResult::Fatal;
                };
                let Some(reg_slot) = (*regs).reg_mut(info.reg) else {
                    return PfResult::Fatal;
                };
                let off = full_phys - bar_start;
                if is_write {
                    crate::virtio_net::mmio_write(off, *reg_slot, info.size);
                    if crate::virtio_net::take_irq_pending() {
                        crate::idt::schedule_delayed_irq(crate::virtio_net::gic_intid(), 500);
                    }
                } else {
                    apply_mmio_read(reg_slot, crate::virtio_net::mmio_read(off, info.size), info);
                }
                *saved_rip = rip + (info.len as u64);
                return PfResult::Resolved;
            }
        }

        // Intercept VirtIO-Input PCI BAR0 MMIO (backed by bare-metal Ring 0 PS/2 Keyboard)
        if let Some((bar_start, bar_end)) = crate::virtio_input::bar0_range() {
            if full_phys >= bar_start && full_phys < bar_end {
                let rip = *saved_rip;
                let Some(info) = decode_jit_mov_info(rip) else {
                    return PfResult::Fatal;
                };
                let Some(reg_slot) = (*regs).reg_mut(info.reg) else {
                    return PfResult::Fatal;
                };
                let off = full_phys - bar_start;
                if is_write {
                    crate::virtio_input::mmio_write(off, *reg_slot, info.size);
                    if crate::virtio_input::take_irq_pending() {
                        crate::idt::schedule_delayed_irq(crate::virtio_input::gic_intid(), 500);
                    }
                } else {
                    apply_mmio_read(reg_slot, crate::virtio_input::mmio_read(off, info.size), info);
                }
                *saved_rip = rip + (info.len as u64);
                return PfResult::Resolved;
            }
        }

        // Intercept VirtIO-Input Mouse PCI BAR0 MMIO (backed by bare-metal Ring 0 PS/2 AUX Mouse)
        if let Some((bar_start, bar_end)) = crate::virtio_input::mouse_bar0_range() {
            if full_phys >= bar_start && full_phys < bar_end {
                let rip = *saved_rip;
                let Some(info) = decode_jit_mov_info(rip) else {
                    return PfResult::Fatal;
                };
                let Some(reg_slot) = (*regs).reg_mut(info.reg) else {
                    return PfResult::Fatal;
                };
                let off = full_phys - bar_start;
                if is_write {
                    crate::virtio_input::mouse_mmio_write(off, *reg_slot, info.size);
                    if crate::virtio_input::take_mouse_irq_pending() {
                        crate::idt::schedule_delayed_irq(crate::virtio_input::mouse_gic_intid(), 500);
                    }
                } else {
                    apply_mmio_read(reg_slot, crate::virtio_input::mouse_mmio_read(off, info.size), info);
                }
                *saved_rip = rip + (info.len as u64);
                return PfResult::Resolved;
            }
        }

        // Intercept AppleParavirtGPU (0x3020_0000..0x3021_0000) & AppleParavirtIOSurface (0x3021_0000..0x3022_0000)
        // (arm-io ranges translates ADT 0x2020_0000 -> phys 0x3020_0000!)
        if (0x3020_0000..0x3022_0000).contains(&full_phys) {
            let rip = *saved_rip;
            let Some(info) = decode_jit_mov_info(rip) else {
                return PfResult::Fatal;
            };
            let Some(reg_slot) = (*regs).reg_mut(info.reg) else {
                return PfResult::Fatal;
            };
            if is_write {
                crate::pv_gpu::mmio_write(full_phys, info.size, *reg_slot);
            } else {
                apply_mmio_read(reg_slot, crate::pv_gpu::mmio_read(full_phys, info.size), info);
            }
            *saved_rip = rip + (info.len as u64);
            return PfResult::Resolved;
        }

        // Intercept AppleS8000AES MMIO (0x3022_0000..0x3023_4000):
        // report DPA seeded (0x3F80 at +0x0C) and complete CMD_FLAG (0x8xxx_xxxx at +0x200) via GIC SPI #50!
        if (0x3022_0000..0x3023_4000).contains(&full_phys) {
            let rip = *saved_rip;
            let Some(info) = decode_jit_mov_info(rip) else {
                return PfResult::Fatal;
            };
            let Some(reg_slot) = (*regs).reg_mut(info.reg) else {
                return PfResult::Fatal;
            };
            let off = full_phys - 0x3022_0000;
            if is_write {
                let val = *reg_slot as u32;
                if off == 0x0018 {
                    AES_INT_STATUS.fetch_and(!val, Ordering::AcqRel);
                } else if off == 0x0200 && (val >> 28) == 0x8 {
                    // CMD_FLAG: latch flag code at +0x30, mark FLAG_COMMAND (bit 5 = 0x20), schedule SPI #50
                    AES_FLAG_CMD.store(val & 0xFF, Ordering::Release);
                    if (val & (1 << 27)) != 0 {
                        AES_INT_STATUS.fetch_or(0x20, Ordering::AcqRel);
                        crate::idt::schedule_delayed_irq(50, 200);
                    }
                }
            } else {
                let raw = match off {
                    0x000C => 0x0000_3F80, // DPA_SEEDED bits for aes-version 3
                    0x0018 => AES_INT_STATUS.load(Ordering::Acquire) as u64,
                    0x0024 => 0x0000_0002, // rAES_QUEUE_STATUS: bit 1 = FIFO_EMPTY
                    0x0030 => AES_FLAG_CMD.load(Ordering::Acquire) as u64, // rAES_BLK_FLAG_COMMAND
                    _ => 0,
                };
                apply_mmio_read(reg_slot, raw, info);
            }
            *saved_rip = rip + (info.len as u64);
            return PfResult::Resolved;
        }

        // Protection fault on already-present non-MMIO page: only fault when read-only or not a write;
        // if guest ARM64 PTE was already promoted to writable (RO->RW), upgrade shadow PTEs in place!
        if (err_code & 1) != 0 {
            if !is_write || !leaf.writable {
                return PfResult::DataAbort { dfsc: 0x0F, is_write };
            }
        }

        let page_va = cr2 & !page_mask;
        let mapped = if (cr2 >> 63) == 0 {
            let cur_s = state.cur_user_slot;
            if state.user_slots[cur_s].user_alloc.used() + 12 >= state.user_slots[cur_s].user_alloc.cap() {
                clear_user_pdpt(&mut state.user_slots[cur_s].user_pdpt);
                clear_user_pml4(space.pml4, state.uefi_pml4);
                state.user_slots[cur_s].user_alloc.reset_all();
                state.user_slots[cur_s].pml4_user = [0; 255];
                let cr3 = read_cr3() & !CR3_NOFLUSH;
                write_cr3(cr3);
            }
            match granule {
                PageGranule::Granule4K => {
                    space.map_4k_page(page_va, leaf, &mut state.user_slots[cur_s].user_alloc)
                }
                PageGranule::Granule16K => {
                    space.map_16k_page(page_va, leaf, &mut state.user_slots[cur_s].user_alloc)
                }
            }
        } else {
            if state.alloc.used() + 128 >= state.alloc.cap() && !state.uefi_pml4.is_null() {
                for i in 256..512 {
                    (*space.pml4).entries[i] = (*state.uefi_pml4).entries[i];
                }
                state.alloc.reset_keeping_root();
                if state.pcid_enabled && state.invpcid_supported {
                    invpcid(2, 0, 0);
                } else {
                    let cr4 = read_cr4();
                    write_cr4(cr4 & !CR4_PGE);
                    write_cr4(cr4);
                }
            }
            match granule {
                PageGranule::Granule4K => space.map_4k_page(page_va, leaf, &mut state.alloc),
                PageGranule::Granule16K => space.map_16k_page(page_va, leaf, &mut state.alloc),
            }
        };
        if mapped.is_err() {
            return PfResult::Fatal;
        }

        match granule {
            PageGranule::Granule4K => invlpg(page_va),
            PageGranule::Granule16K => {
                for i in 0..4u64 {
                    invlpg(page_va + i * HOST_PAGE_SIZE);
                }
            }
        }

        state.pf_resolved += 1;
        if state.pf_resolved <= 5 || (state.pf_resolved % 50000) == 0 {
            let mut com = SerialPort;
            let _ = writeln!(
                com,
                "[#PF] Lazy 16KB shadow map: guest_va={:#x} -> phys={:#x} (4x4KB PTEs, pcid={}, resolved=#{})",
                page_va, leaf.phys_addr, state.active_pcid, state.pf_resolved
            );
        }
        PfResult::Resolved
    }
}

pub fn pf_resolved_count() -> u64 {
    unsafe { cur_mmu().pf_resolved }
}

pub fn tlbi_count() -> u64 {
    unsafe { cur_mmu().tlbi_count }
}

pub fn mmio_uart_ops() -> u64 {
    unsafe { cur_mmu().mmio_uart_ops }
}

/// Execute ARM64 `AT S1E1*` address translation and return the architectural `PAR_EL1` value.
pub fn translate_at(va: u64, ttbr0: u64, ttbr1: u64, mair: u64, tcr: u64, mmu_on: bool) -> u64 {
    if !mmu_on {
        return (0xFFu64 << 56) | (va & 0x0000_FFFF_FFFF_F000) | (0b11 << 7);
    }
    let ttbr = if (va >> 63) != 0 { ttbr1 } else { ttbr0 };
    if let Ok((leaf, granule)) = walk_arm64_with_dfsc(
        ttbr,
        va,
        mair,
        tcr,
        |phys| unsafe { core::ptr::read_unaligned(phys as *const u64) },
        |pa| crate::valid_guest_range(pa, 8),
    ) {
        let pa = (leaf.phys_addr + (va & granule.page_mask())) & 0x0000_FFFF_FFFF_F000;
        (0xFFu64 << 56) | pa | (0b11 << 7)
    } else {
        0x1 | (0x04 << 1)
    }
}
