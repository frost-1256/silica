//! Bare-metal x86_64 SMP bringup (Local APIC INIT-SIPI-SIPI) & PSCI 1.0 backend (`no_std`, zero hypervisor).
//! Brings up physical Application Processors (APs) in Ring 0 Long Mode at `0x8000` and routes
//! ARM64 `PSCI_CPU_ON_64` + GICv3 cross-core SGIs (`ICC_SGI1R_EL1`) directly across host CPU cores.

use core::arch::asm;
use core::fmt::Write;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::serial::SerialPort;

pub const MAX_CPUS: usize = 2;
const AP_TRAMPOLINE_ADDR: u64 = 0x8000; // SIPI vector 0x08 (4KB-aligned low RAM < 1 MiB)
const AP_STACK_SIZE: usize = 64 * 1024;
const AP_CODE_CACHE_SIZE: usize = 4 * 1024 * 1024; // 4 MiB per AP core

#[repr(C, align(4096))]
struct ApStack([u8; AP_STACK_SIZE]);

#[repr(C, align(4096))]
struct ApCodeCache([u8; AP_CODE_CACHE_SIZE]);

static mut AP_STACKS: [ApStack; MAX_CPUS] = [const { ApStack([0; AP_STACK_SIZE]) }; MAX_CPUS];
static mut AP_CODE_CACHES: [ApCodeCache; MAX_CPUS] =
    [const { ApCodeCache([0; AP_CODE_CACHE_SIZE]) }; MAX_CPUS];

static LAPIC_BASE: AtomicU64 = AtomicU64::new(0xFEE0_0000);
static X2APIC_ENABLED: AtomicBool = AtomicBool::new(false);
static ONLINE_CPUS: AtomicU32 = AtomicU32::new(1); // BSP = CPU 0
static CPU_APIC_IDS: [AtomicU32; MAX_CPUS] = [const { AtomicU32::new(u32::MAX) }; MAX_CPUS];

const MAX_MADT_APICS: usize = 64;
static MADT_APIC_COUNT: AtomicU32 = AtomicU32::new(0);
static MADT_APIC_IDS: [AtomicU32; MAX_MADT_APICS] = [const { AtomicU32::new(u32::MAX) }; MAX_MADT_APICS];

/// Register CPU APIC / x2APIC IDs discovered from UEFI ACPI MADT before ExitBootServices.
pub fn set_madt_apic_ids(ids: &[u32]) {
    let n = ids.len().min(MAX_MADT_APICS);
    for (i, &id) in ids[..n].iter().enumerate() {
        MADT_APIC_IDS[i].store(id, Ordering::Relaxed);
    }
    MADT_APIC_COUNT.store(n as u32, Ordering::Release);
}

/// Per-CPU pending GICv3 SGI/SPI bitmasks (written cross-core by `ICC_SGI1R_EL1`).
pub static PER_CPU_PENDING_SGI: [AtomicU64; MAX_CPUS] = [const { AtomicU64::new(0) }; MAX_CPUS];

/// Per-CPU PSCI_CPU_ON wakeup mailbox.
struct ApStartReq {
    started: AtomicBool,  // Host x86_64 AP booted into Ring 0 Long Mode
    guest_go: AtomicBool, // XNU issued PSCI_CPU_ON_64 for this AP
    entry_phys: AtomicU64,
    context_id: AtomicU64,
    mpidr: AtomicU64,
}

impl ApStartReq {
    const fn new() -> Self {
        Self {
            started: AtomicBool::new(false),
            guest_go: AtomicBool::new(false),
            entry_phys: AtomicU64::new(0),
            context_id: AtomicU64::new(0),
            mpidr: AtomicU64::new(0),
        }
    }
}

static AP_REQS: [ApStartReq; MAX_CPUS] = [const { ApStartReq::new() }; MAX_CPUS];

/// 64-bit GDT for AP bringup (placed at `0x8F80`): null (0x00), 64-bit code (0x08), 64-bit data (0x10).
const AP_GDT: [u64; 3] = [
    0x0000_0000_0000_0000,
    0x00AF_9A00_0000_FFFF, // 64-bit Ring 0 CS (L=1, P=1, DPL=0, Exec/Read)
    0x00CF_9200_0000_FFFF, // Ring 0 DS (P=1, DPL=0, Read/Write)
];

#[repr(C, align(16))]
struct RuntimeApGdt([u64; 16]);

#[repr(C, packed)]
struct GdtrDesc {
    limit: u16,
    base: u64,
}

static mut RUNTIME_AP_GDT: RuntimeApGdt = RuntimeApGdt([0; 16]);

/// Return `true` if `addr` lies inside any AP's JIT code cache buffer.
#[inline]
pub fn ap_code_cache_contains(addr: u64) -> bool {
    for i in 1..MAX_CPUS {
        let base = unsafe { (*core::ptr::addr_of!(AP_CODE_CACHES))[i].0.as_ptr() as u64 };
        if (base..base + AP_CODE_CACHE_SIZE as u64).contains(&addr) {
            return true;
        }
    }
    false
}

#[inline]
pub fn current_apic_id() -> u32 {
    if X2APIC_ENABLED.load(Ordering::Relaxed) {
        let lo: u32;
        let _hi: u32;
        unsafe {
            asm!(
                "rdmsr",
                in("ecx") 0x802u32,
                out("eax") lo,
                out("edx") _hi,
                options(nomem, nostack, preserves_flags)
            );
        }
        return lo;
    }
    let base = LAPIC_BASE.load(Ordering::Relaxed);
    unsafe { (read_volatile((base + 0x20) as *const u32) >> 24) & 0xFF }
}

#[inline]
pub fn current_cpu_id() -> usize {
    if ONLINE_CPUS.load(Ordering::Relaxed) <= 1 {
        return 0;
    }
    let apic_id = current_apic_id();
    for cpu_id in 0..MAX_CPUS {
        if CPU_APIC_IDS[cpu_id].load(Ordering::Relaxed) == apic_id {
            return cpu_id;
        }
    }
    0
}

#[inline]
pub fn online_cpu_count() -> u32 {
    ONLINE_CPUS.load(Ordering::Acquire)
}

#[inline]
pub fn guest_cpu_count() -> u32 {
    online_cpu_count().min(2)
}

#[inline]
pub fn is_cpu_online(cpu_id: usize) -> bool {
    if cpu_id == 0 {
        return true;
    }
    if cpu_id >= MAX_CPUS {
        return false;
    }
    AP_REQS[cpu_id].guest_go.load(Ordering::Acquire)
}

#[inline]
pub fn send_sgi(target_cpu: usize, intid: u32) {
    if target_cpu < MAX_CPUS && intid < 64 {
        PER_CPU_PENDING_SGI[target_cpu].fetch_or(1u64 << intid, Ordering::Release);
    }
}

#[inline]
pub fn take_pending_sgi(cpu_id: usize) -> u64 {
    if cpu_id < MAX_CPUS {
        if PER_CPU_PENDING_SGI[cpu_id].load(Ordering::Relaxed) == 0 {
            return 0;
        }
        PER_CPU_PENDING_SGI[cpu_id].swap(0, Ordering::AcqRel)
    } else {
        0
    }
}

/// Read `IA32_APIC_BASE` MSR (0x1B) and detect host Local APIC MMIO base.
pub fn init_bsp() {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!(
            "rdmsr",
            in("ecx") 0x1Bu32,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags)
        );
    }
    let msr = ((hi as u64) << 32) | (lo as u64);
    let x2apic = (msr & (1 << 10)) != 0;
    X2APIC_ENABLED.store(x2apic, Ordering::Release);
    let base = msr & 0xFFFF_FFFF_FFFF_F000;
    if base != 0 {
        LAPIC_BASE.store(base, Ordering::Release);
    }
    let _ = crate::cpuid::detect_tsc_hz();
    let bsp_apic = current_apic_id();
    CPU_APIC_IDS[0].store(bsp_apic, Ordering::Release);
    let mut com = SerialPort;
    let _ = writeln!(
        com,
        "[smp] BSP Local APIC ready: base={:#x} apic_id={} x2apic={}",
        base, bsp_apic, x2apic
    );
    // Temporarily gate AP bringup on bare metal/QEMU until the reproducible SMP=2 EL0
    // thread-migration bug (`mount-phase-1` SIGSEGV / `launchd` SIGTRAP) is root-caused.
    const ENABLE_SMP_AP: bool = false;
    if ENABLE_SMP_AP && (x2apic || base != 0) && boot_ap_early(1) {
        let _ = writeln!(
            com,
            "[smp] Bare-metal SMP verified: {} host x86_64 cores online in Ring 0",
            online_cpu_count()
        );
    }
}

/// Minimal 16-bit Real Mode -> 32-bit Protected Mode -> 64-bit Long Mode AP trampoline
/// copied to physical `0x8000` (SIPI vector `0x08`).
/// Expects GDT descriptor at `0x8F40` (`[limit: u16, base: u32]`), CR3 at `0x8F00`,
/// `entry_fn` at `0x8F08`, `stack_top` at `0x8F10`, `cpu_id` at `0x8F18`.
const AP_TRAMPOLINE_CODE: &[u8] = &[
    // 0x8000 (16-bit real mode):
    0xFA,                               // cli
    0x31, 0xC0,                         // xor ax, ax
    0x8E, 0xD8,                         // mov ds, ax
    0x8E, 0xC0,                         // mov es, ax
    0x8E, 0xD0,                         // mov ss, ax
    0x0F, 0x01, 0x16, 0x40, 0x8F,       // lgdt [0x8F40]
    // Enable PAE (CR4.PAE = bit 5)
    0x0F, 0x20, 0xE0,                   // mov eax, cr4
    0x66, 0x83, 0xC8, 0x20,             // or eax, 0x20
    0x0F, 0x22, 0xE0,                   // mov cr4, eax
    // Load CR3 from [0x8F00]
    0x66, 0xA1, 0x00, 0x8F,             // mov eax, [0x8F00]
    0x0F, 0x22, 0xD8,                   // mov cr3, eax
    // Enable Long Mode + NXE (EFER.LME | EFER.NXE, MSR 0xC0000080) BEFORE CR0.PG
    // so UEFA/firmware NX bits on PML4/PDPT/stack pages never trigger #PF RSVD on AP entry.
    0x66, 0xB9, 0x80, 0x00, 0x00, 0xC0, // mov ecx, 0xC0000080
    0x0F, 0x32,                         // rdmsr
    0x66, 0x0D, 0x00, 0x09, 0x00, 0x00, // or eax, 0x900
    0x0F, 0x30,                         // wrmsr
    // Enable Protected Mode + Paging (CR0.PE | CR0.PG)
    0x0F, 0x20, 0xC0,                   // mov eax, cr0
    0x66, 0x0D, 0x01, 0x00, 0x00, 0x80, // or eax, 0x80000001
    0x0F, 0x22, 0xC0,                   // mov cr0, eax
    // Far jump to 64-bit code segment 0x08:0x8048
    0x66, 0xEA, 0x48, 0x80, 0x00, 0x00, 0x08, 0x00,
];

/// 64-bit landing stub placed at `0x8048`: loads DS/SS/RSP/RDI and jumps to `ap_rust_entry(cpu_id)`.
const AP_LONG_MODE_STUB: &[u8] = &[
    // 0x8048 (64-bit long mode):
    0x66, 0xB8, 0x10, 0x00,             // mov ax, 0x10
    0x8E, 0xD8,                         // mov ds, ax
    0x8E, 0xC0,                         // mov es, ax
    0x8E, 0xD0,                         // mov ss, ax
    0x48, 0x8B, 0x24, 0x25, 0x10, 0x8F, 0x00, 0x00, // mov rsp, [0x8F10]
    0x48, 0x8B, 0x3C, 0x25, 0x18, 0x8F, 0x00, 0x00, // mov rdi, [0x8F18] (cpu_id)
    0x48, 0x8B, 0x04, 0x25, 0x08, 0x8F, 0x00, 0x00, // mov rax, [0x8F08] (entry_fn)
    0xFF, 0xE0,                         // jmp rax
];

#[inline]
fn rdtsc() -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!("rdtsc", out("eax") lo, out("edx") hi, options(nomem, nostack, preserves_flags));
    }
    ((hi as u64) << 32) | (lo as u64)
}

fn delay_us(us: u64) {
    let hz = crate::cpuid::tsc_hz();
    let ticks = hz.saturating_mul(us) / 1_000_000;
    let start = rdtsc();
    while rdtsc().wrapping_sub(start) < ticks {
        core::hint::spin_loop();
    }
}

unsafe fn send_lapic_icr(lapic: u64, x2apic: bool, dest_apic: u32, icr_lo: u32) {
    if x2apic {
        core::sync::atomic::fence(Ordering::SeqCst);
        unsafe {
            asm!(
                "mfence",
                "lfence",
                "wrmsr",
                in("ecx") 0x830u32,
                in("eax") icr_lo,
                in("edx") dest_apic,
                options(nostack)
            );
        }
    } else {
        while (unsafe { read_volatile((lapic + 0x300) as *const u32) } & (1 << 12)) != 0 {
            core::hint::spin_loop();
        }
        unsafe {
            write_volatile((lapic + 0x310) as *mut u32, dest_apic << 24);
            write_volatile((lapic + 0x300) as *mut u32, icr_lo);
        }
        while (unsafe { read_volatile((lapic + 0x300) as *const u32) } & (1 << 12)) != 0 {
            core::hint::spin_loop();
        }
    }
}

/// Wake host x86_64 AP `cpu_id` into Ring 0 Long Mode at startup (waiting for `PSCI_CPU_ON_64`).
fn boot_ap_early(cpu_id: usize) -> bool {
    if cpu_id == 0 || cpu_id >= MAX_CPUS || AP_REQS[cpu_id].started.load(Ordering::Acquire) {
        return false;
    }
    let uefi_cr3 = {
        let saved = crate::mmu::uefi_cr3();
        if saved != 0 {
            saved
        } else {
            let cur: u64;
            unsafe { asm!("mov {}, cr3", out(reg) cur, options(nomem, nostack, preserves_flags)) };
            cur & !0xFFF
        }
    };

    let bsp_apic = CPU_APIC_IDS[0].load(Ordering::Relaxed);
    if uefi_cr3 >= 0x1_0000_0000 {
        let mut com = SerialPort;
        let _ = writeln!(com, "[smp] uefi_cr3={:#x} >= 4GiB, skipping AP bringup", uefi_cr3);
        return false;
    }

    let mut candidates = [u32::MAX; 16];
    let mut cand_count = 0usize;
    let push_cand = |cands: &mut [u32; 16], cnt: &mut usize, id: u32| {
        if id == u32::MAX || id == bsp_apic || *cnt >= cands.len() {
            return;
        }
        if (0..cpu_id).any(|i| CPU_APIC_IDS[i].load(Ordering::Relaxed) == id) {
            return;
        }
        if !cands[..*cnt].contains(&id) {
            cands[*cnt] = id;
            *cnt += 1;
        }
    };

    let madt_n = (MADT_APIC_COUNT.load(Ordering::Acquire) as usize).min(MAX_MADT_APICS);
    for i in 0..madt_n {
        let id = MADT_APIC_IDS[i].load(Ordering::Relaxed);
        push_cand(&mut candidates, &mut cand_count, id);
    }
    if cand_count == 0 {
        let primary_target = if bsp_apic == cpu_id as u32 { 0 } else { cpu_id as u32 };
        for id in [primary_target, 2, 4, 8] {
            push_cand(&mut candidates, &mut cand_count, id);
        }
    }

    let x2apic = X2APIC_ENABLED.load(Ordering::Acquire);
    let lapic = LAPIC_BASE.load(Ordering::Acquire);

    unsafe {
        // Install AP trampoline at 0x8000 and 64-bit landing stub at 0x8048
        let tramp_dst = core::slice::from_raw_parts_mut(AP_TRAMPOLINE_ADDR as *mut u8, 4096);
        tramp_dst[..AP_TRAMPOLINE_CODE.len()].copy_from_slice(AP_TRAMPOLINE_CODE);
        tramp_dst[0x48..0x48 + AP_LONG_MODE_STUB.len()].copy_from_slice(AP_LONG_MODE_STUB);

        // Write 16-entry GDT at 0x8F80..0x9000 (limit=127) and GDTR at 0x8F40.
        // Populate 0x08 (trampoline CS), the AP DS selector (0x18 if bsp_cs == 0x10 else 0x10),
        // AND BSP's UEFI CS selector (used by shared IDT) so AP #PF/exception gates never fault!
        let bsp_cs: u16;
        asm!("mov {0:x}, cs", out(reg) bsp_cs, options(nomem, nostack, preserves_flags));
        let bsp_cs_idx = ((bsp_cs & !7) / 8) as usize;
        let data_sel: u16 = if bsp_cs_idx == 2 { 0x18 } else { 0x10 };
        let data_idx = (data_sel / 8) as usize;
        tramp_dst[0x48 + 2] = data_sel as u8;
        tramp_dst[0x48 + 3] = (data_sel >> 8) as u8;

        let gdt_ptr = (AP_TRAMPOLINE_ADDR + 0x0F80) as *mut u64;
        for i in 0..16usize {
            write_volatile(gdt_ptr.add(i), 0);
            (*core::ptr::addr_of_mut!(RUNTIME_AP_GDT)).0[i] = 0;
        }
        write_volatile(gdt_ptr.add(1), AP_GDT[1]);
        (*core::ptr::addr_of_mut!(RUNTIME_AP_GDT)).0[1] = AP_GDT[1];
        write_volatile(gdt_ptr.add(2), AP_GDT[2]);
        (*core::ptr::addr_of_mut!(RUNTIME_AP_GDT)).0[2] = AP_GDT[2];
        write_volatile(gdt_ptr.add(data_idx), AP_GDT[2]);
        (*core::ptr::addr_of_mut!(RUNTIME_AP_GDT)).0[data_idx] = AP_GDT[2];
        if (2..16).contains(&bsp_cs_idx) {
            write_volatile(gdt_ptr.add(bsp_cs_idx), AP_GDT[1]);
            (*core::ptr::addr_of_mut!(RUNTIME_AP_GDT)).0[bsp_cs_idx] = AP_GDT[1];
        }
        write_volatile((AP_TRAMPOLINE_ADDR + 0x0F40) as *mut u16, 127u16);
        write_volatile((AP_TRAMPOLINE_ADDR + 0x0F42) as *mut u32, (AP_TRAMPOLINE_ADDR + 0x0F80) as u32);

        // Write parameters at 0x8F00..0x8F20 (RSP % 16 == 8 for direct `jmp` to `sysv64` entry!)
        let stack_top = (*core::ptr::addr_of!(AP_STACKS))[cpu_id].0.as_ptr().add(AP_STACK_SIZE) as u64;
        let entry_rsp = (stack_top & !0xF).wrapping_sub(8);
        write_volatile((AP_TRAMPOLINE_ADDR + 0x0F00) as *mut u64, uefi_cr3);
        write_volatile((AP_TRAMPOLINE_ADDR + 0x0F08) as *mut u64, ap_rust_entry as *const () as u64);
        write_volatile((AP_TRAMPOLINE_ADDR + 0x0F10) as *mut u64, entry_rsp);
        write_volatile((AP_TRAMPOLINE_ADDR + 0x0F18) as *mut u64, cpu_id as u64);
        core::sync::atomic::fence(Ordering::SeqCst);
        asm!("mfence", options(nostack));

        for &target_apic in &candidates[..cand_count] {
            CPU_APIC_IDS[cpu_id].store(target_apic, Ordering::Release);
            send_lapic_icr(lapic, x2apic, target_apic, 0x0000_4500); // INIT, level assert
            delay_us(10_000); // 10 ms INIT-SIPI delay per Intel SDM
            send_lapic_icr(lapic, x2apic, target_apic, 0x0000_4608); // 1st SIPI, vector 0x08
            delay_us(200);
            if !AP_REQS[cpu_id].started.load(Ordering::Acquire) {
                send_lapic_icr(lapic, x2apic, target_apic, 0x0000_4608); // 2nd SIPI
                delay_us(200);
            }
            let wait_ticks = crate::cpuid::tsc_hz() / 20; // up to 50 ms
            let start = rdtsc();
            while rdtsc().wrapping_sub(start) < wait_ticks {
                if AP_REQS[cpu_id].started.load(Ordering::Acquire) {
                    return true;
                }
                core::hint::spin_loop();
            }
        }
    }
    let mut com = SerialPort;
    let _ = writeln!(
        com,
        "[smp] cpu{} did not respond to INIT-SIPI (tried {:?}, x2apic={}, lapic={:#x})",
        cpu_id, &candidates[..cand_count], x2apic, lapic
    );
    false
}

/// Handle ARM64 `PSCI_CPU_ON_64` (`0xC400_0003`): dispatch already-online Ring 0 AP `target_mpidr`
/// to execute XNU secondary CPU startup at `entry_phys` with `X0 = context_id`.
pub fn psci_cpu_on(target_mpidr: u64, entry_phys: u64, context_id: u64) -> i64 {
    let cpu_id = (target_mpidr & 0xFF) as usize;
    if cpu_id == 0 || cpu_id >= MAX_CPUS {
        return -2; // PSCI_INVALID_PARAMETERS
    }
    if !AP_REQS[cpu_id].started.load(Ordering::Acquire) {
        return -1; // PSCI_NOT_SUPPORTED (no physical core present)
    }
    if AP_REQS[cpu_id].guest_go.load(Ordering::Acquire) {
        return -4; // PSCI_ALREADY_ON
    }
    AP_REQS[cpu_id].entry_phys.store(entry_phys, Ordering::Release);
    AP_REQS[cpu_id].context_id.store(context_id, Ordering::Release);
    AP_REQS[cpu_id].mpidr.store(target_mpidr, Ordering::Release);
    AP_REQS[cpu_id].guest_go.store(true, Ordering::Release);

    let mut com = SerialPort;
    let _ = writeln!(
        com,
        "[smp] PSCI_CPU_ON: launching AP cpu{} at entry_phys={:#x} ctx={:#x}",
        cpu_id, entry_phys, context_id
    );
    0 // PSCI_SUCCESS
}

/// Ring 0 Long Mode entry point for bare-metal Application Processors (APs).
extern "sysv64" fn ap_rust_entry(cpu_id: u64) -> ! {
    let id = (cpu_id as usize).min(MAX_CPUS - 1);
    // Immediately switch GDTR off the low-RAM trampoline page (0x8F80) onto `.bss` RUNTIME_AP_GDT
    // so EL0/TTBR0 low-VA page mappings at 0x0..0x10000 never corrupt or unmap AP's live GDT!
    unsafe {
        let gdtr = GdtrDesc {
            limit: 127,
            base: core::ptr::addr_of!(RUNTIME_AP_GDT) as u64,
        };
        asm!("lgdt [{}]", in(reg) &gdtr, options(readonly, nostack, preserves_flags));
    }
    // Enable SSE + XSAVE/AVX (`CR4.OSXSAVE` + `XCR0[2:0]`) and IA32_EFER.NXE (bit 11)
    // so Shadow PTE bit 63 (NX) never triggers #PF RSVD (err=0x9) and VEX/FMA/VNNI never #UD!
    crate::cpuid::enable_host_simd();
    unsafe {
        let lo: u32;
        let hi: u32;
        asm!(
            "rdmsr",
            in("ecx") 0xC000_0080u32,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack)
        );
        let new_lo = lo | (1 << 11); // EFER.NXE
        asm!(
            "wrmsr",
            in("ecx") 0xC000_0080u32,
            in("eax") new_lo,
            in("edx") hi,
            options(nomem, nostack)
        );
    }
    crate::idt::load_on_ap();

    // If BSP runs in x2APIC mode, APs wake up in xAPIC mode after INIT-SIPI and MUST enable
    // IA32_APIC_BASE bits (1 << 11) | (1 << 10) before calling `current_apic_id()` (`rdmsr 0x802`)!
    if X2APIC_ENABLED.load(Ordering::Acquire) {
        unsafe {
            let mut lo: u32;
            let hi: u32;
            asm!(
                "rdmsr",
                in("ecx") 0x1Bu32,
                out("eax") lo,
                out("edx") hi,
                options(nomem, nostack)
            );
            if (lo & (1 << 10)) == 0 {
                if (lo & (1 << 11)) == 0 {
                    lo |= 1 << 11;
                    asm!(
                        "wrmsr",
                        in("ecx") 0x1Bu32,
                        in("eax") lo,
                        in("edx") hi,
                        options(nomem, nostack)
                    );
                }
                lo |= (1 << 11) | (1 << 10);
                asm!(
                    "wrmsr",
                    in("ecx") 0x1Bu32,
                    in("eax") lo,
                    in("edx") hi,
                    options(nomem, nostack)
                );
            }
        }
    }

    CPU_APIC_IDS[id].store(current_apic_id(), Ordering::Release);
    ONLINE_CPUS.fetch_add(1, Ordering::AcqRel);
    AP_REQS[id].started.store(true, Ordering::Release);

    // Wait for XNU `PSCI_CPU_ON_64` to release this AP into guest ARM64e execution
    while !AP_REQS[id].guest_go.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }

    let entry_phys = AP_REQS[id].entry_phys.load(Ordering::Acquire);
    let context_id = AP_REQS[id].context_id.load(Ordering::Acquire);
    let mpidr = AP_REQS[id].mpidr.load(Ordering::Acquire);
    let cache_buf = unsafe { &mut (*core::ptr::addr_of_mut!(AP_CODE_CACHES))[id].0 };

    crate::run_ap_vcpu(id, entry_phys, context_id, mpidr, cache_buf)
}
