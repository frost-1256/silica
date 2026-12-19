//! Bare-metal Ring 0 x86_64 Interrupt Descriptor Table (IDT) & exception stubs,
//! including a full register-preserving `#PF` handler for lazy Hardware Shadow Paging.

use core::arch::{asm, naked_asm};
use core::fmt::Write;
use crate::serial::SerialPort;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct IdtEntry {
    offset_low: u16,
    selector: u16,
    ist: u8,
    type_attr: u8,
    offset_mid: u16,
    offset_high: u32,
    zero: u32,
}

impl IdtEntry {
    const MISSING: Self = Self {
        offset_low: 0,
        selector: 0,
        ist: 0,
        type_attr: 0,
        offset_mid: 0,
        offset_high: 0,
        zero: 0,
    };

    fn new(handler: usize, selector: u16) -> Self {
        Self {
            offset_low: (handler & 0xFFFF) as u16,
            selector,
            ist: 0,
            type_attr: 0x8E, // Present, DPL=0, 64-bit Interrupt Gate
            offset_mid: ((handler >> 16) & 0xFFFF) as u16,
            offset_high: ((handler >> 32) & 0xFFFF_FFFF) as u32,
            zero: 0,
        }
    }
}

#[repr(C, packed)]
struct IdtDescriptor {
    limit: u16,
    base: u64,
}

#[repr(C, align(16))]
struct IdtTable([IdtEntry; 256]);

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

static mut IDT: IdtTable = IdtTable([IdtEntry::MISSING; 256]);
static ACTIVE_CPU_PTRS: [AtomicU64; crate::smp::MAX_CPUS] =
    [const { AtomicU64::new(0) }; crate::smp::MAX_CPUS];
static DELAYED_IRQ_ACTIVE_LO: AtomicU64 = AtomicU64::new(0);
static DELAYED_IRQ_ACTIVE_HI: AtomicU64 = AtomicU64::new(0);
static DELAYED_IRQ_TICKS: [AtomicU32; 128] = [const { AtomicU32::new(0) }; 128];
static CODE_CACHE_BASE: AtomicU64 = AtomicU64::new(0);
static CODE_CACHE_END: AtomicU64 = AtomicU64::new(0);

/// Record the BSP JIT code-cache VA span so `#PF`/`#GP` can verify whether `saved_rip` is JIT code.
pub fn set_code_cache_range(base: u64, len: u64) {
    CODE_CACHE_BASE.store(base, Ordering::Release);
    CODE_CACHE_END.store(base.saturating_add(len), Ordering::Release);
}

#[inline]
fn is_in_code_cache(rip: u64) -> bool {
    let base = CODE_CACHE_BASE.load(Ordering::Acquire);
    let end = CODE_CACHE_END.load(Ordering::Acquire);
    (base != 0 && (base..end).contains(&rip)) || crate::smp::ap_code_cache_contains(rip)
}

/// Register the active `CpuState` pointer for the current host CPU so `#PF` can safely deliver
/// guest ARM64 Data Aborts in SMP mode.
pub fn set_active_cpu_ptr(ptr: *mut dbt_arm64e::cpu::CpuState) {
    let cid = crate::smp::current_cpu_id();
    ACTIVE_CPU_PTRS[cid].store(ptr as u64, Ordering::Release);
}

#[inline]
fn get_active_cpu_ptr() -> u64 {
    let cid = crate::smp::current_cpu_id();
    ACTIVE_CPU_PTRS[cid].load(Ordering::Acquire)
}

/// Schedule a GICv3 IRQ to be raised after `delay_iters` DBT loop iterations
/// (so MMIO submit paths finish enqueuing before completion IRQ delivery).
pub fn schedule_delayed_irq(intid: u32, delay_iters: u32) {
    if intid < 128 {
        let idx = intid as usize;
        let d = delay_iters.max(1);
        let mut cur = DELAYED_IRQ_TICKS[idx].load(Ordering::Relaxed);
        while cur == 0 || d < cur {
            match DELAYED_IRQ_TICKS[idx].compare_exchange_weak(
                cur,
                d,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(v) => cur = v,
            }
        }
        if idx < 64 {
            DELAYED_IRQ_ACTIVE_LO.fetch_or(1u64 << idx, Ordering::Release);
        } else {
            DELAYED_IRQ_ACTIVE_HI.fetch_or(1u64 << (idx - 64), Ordering::Release);
        }
    }
}

/// Tick delayed IRQ countdown from the DBT loop; returns `Some(intid)` when ready.
#[inline]
pub fn poll_delayed_irq() -> Option<u32> {
    let lo = DELAYED_IRQ_ACTIVE_LO.load(Ordering::Acquire);
    let hi = DELAYED_IRQ_ACTIVE_HI.load(Ordering::Acquire);
    let mut mask = (lo as u128) | ((hi as u128) << 64);
    if mask == 0 {
        return None;
    }
    let mut fired: Option<u32> = None;
    while mask != 0 {
        let idx = mask.trailing_zeros() as usize;
        mask &= !(1u128 << idx);
        let t = DELAYED_IRQ_TICKS[idx].load(Ordering::Acquire);
        if t == 0 {
            if idx < 64 {
                DELAYED_IRQ_ACTIVE_LO.fetch_and(!(1u64 << idx), Ordering::AcqRel);
            } else {
                DELAYED_IRQ_ACTIVE_HI.fetch_and(!(1u64 << (idx - 64)), Ordering::AcqRel);
            }
            if DELAYED_IRQ_TICKS[idx].load(Ordering::Acquire) != 0 {
                if idx < 64 {
                    DELAYED_IRQ_ACTIVE_LO.fetch_or(1u64 << idx, Ordering::Release);
                } else {
                    DELAYED_IRQ_ACTIVE_HI.fetch_or(1u64 << (idx - 64), Ordering::Release);
                }
            }
        } else if t == 1 {
            if fired.is_none() {
                if DELAYED_IRQ_TICKS[idx]
                    .compare_exchange(1, 0, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    if idx < 64 {
                        DELAYED_IRQ_ACTIVE_LO.fetch_and(!(1u64 << idx), Ordering::AcqRel);
                    } else {
                        DELAYED_IRQ_ACTIVE_HI.fetch_and(!(1u64 << (idx - 64)), Ordering::AcqRel);
                    }
                    // Re-arm bit if another CPU concurrently rescheduled this INTID after we cleared ticks.
                    if DELAYED_IRQ_TICKS[idx].load(Ordering::Acquire) != 0 {
                        if idx < 64 {
                            DELAYED_IRQ_ACTIVE_LO.fetch_or(1u64 << idx, Ordering::Release);
                        } else {
                            DELAYED_IRQ_ACTIVE_HI.fetch_or(1u64 << (idx - 64), Ordering::Release);
                        }
                    }
                    fired = Some(idx as u32);
                }
            }
        } else {
            let _ = DELAYED_IRQ_TICKS[idx].compare_exchange(
                t,
                t - 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }
    }
    fired
}

/// Naked trampoline that cleanly unwinds a JIT basic block (`push rbx; ...`) and returns
/// `ExitReason::DataAbort (9)` to the Ring 0 monitor loop.
#[unsafe(naked)]
extern "C" fn jit_data_abort_trampoline() {
    naked_asm!(
        "mov eax, 9", // ExitReason::DataAbort
        "pop rbx",
        "ret",
    );
}

extern "sysv64" fn rust_exception_handler(vector: u64, err_code: u64, rip: u64, cr2: u64) -> ! {
    let active = get_active_cpu_ptr();
    let guest_pc = if active >= 0x1000 {
        unsafe { (*(active as *const dbt_arm64e::cpu::CpuState)).pc }
    } else {
        0
    };
    {
        struct ExcBuf {
            buf: [u8; 160],
            len: usize,
        }
        impl Write for ExcBuf {
            fn write_str(&mut self, s: &str) -> core::fmt::Result {
                let n = s.len().min(self.buf.len().saturating_sub(self.len));
                self.buf[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
                self.len += n;
                Ok(())
            }
        }
        let mut eb = ExcBuf { buf: [0; 160], len: 0 };
        let _ = write!(
            eb,
            "[Silica EXC] vec={:#x} err={:#x} rip={:#x} cr2={:#x} gpc={:#x}",
            vector, err_code, rip, cr2, guest_pc
        );
        if let Ok(s) = core::str::from_utf8(&eb.buf[..eb.len]) {
            crate::fb::draw_hud_line(s, true);
        }
    }
    let mut com = SerialPort;
    let _ = writeln!(
        com,
        "\n[monitor][EXC] FATAL vector={:#x} err={:#x} rip={:#x} cr2={:#x}",
        vector, err_code, rip, cr2
    );
    if !(vector == 14 && rip == cr2) && ((0x1000..0x1_0000_0000).contains(&rip) || is_in_code_cache(rip)) {
        let bytes = unsafe { core::slice::from_raw_parts(rip as *const u8, 16) };
        let _ = write!(com, "[monitor][EXC] insn@rip:");
        for b in bytes {
            let _ = write!(com, " {:02x}", b);
        }
        let _ = writeln!(com);
    }
    if active >= 0x1000 {
        let cpu = unsafe { &*(active as *const dbt_arm64e::cpu::CpuState) };
        let _ = writeln!(
            com,
            "[monitor][EXC] guest PC={:#x} EL={} SP={:#x} LR={:#x} TTBR0={:#x}",
            cpu.pc, cpu.current_el >> 2, cpu.sp, cpu.x[30], cpu.ttbr0_el1
        );
        let _ = writeln!(
            com,
            "[monitor][EXC] X0={:#x} X1={:#x} X2={:#x} X3={:#x} X8={:#x} X9={:#x}",
            cpu.x[0], cpu.x[1], cpu.x[2], cpu.x[3], cpu.x[8], cpu.x[9]
        );
        let _ = writeln!(
            com,
            "[monitor][EXC] X16={:#x} X19={:#x} X20={:#x} X21={:#x} X22={:#x} X23={:#x}",
            cpu.x[16], cpu.x[19], cpu.x[20], cpu.x[21], cpu.x[22], cpu.x[23]
        );
    }
    loop {
        unsafe {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}

extern "sysv64" fn rust_page_fault_handler(
    cr2: u64,
    err_code: u64,
    regs: *mut SavedGpRegs,
    saved_rip: *mut u64,
    saved_rbx: u64,
) -> u64 {
    match crate::mmu::handle_page_fault(cr2, err_code, regs, saved_rip) {
        crate::mmu::PfResult::Resolved => return 1,
        crate::mmu::PfResult::DataAbort { dfsc, is_write } => {
            let active = get_active_cpu_ptr();
            let rip = unsafe { *saved_rip };
            let in_jit = active != 0 && (saved_rbx == active || unsafe { (*regs).rsi } == active || is_in_code_cache(rip));
            if in_jit {
                let cpu = unsafe { &mut *(active as *mut dbt_arm64e::cpu::CpuState) };
                if cpu.vbar_el1 != 0 {
                    // Populate architectural ARM64 Data Abort syndrome & return state
                    let from_el0 = cpu.current_el == 0;
                    let t1sz = (cpu.tcr_el1 >> 16) & 0x3F;
                    let t0sz = cpu.tcr_el1 & 0x3F;
                    cpu.far_el1 = if t1sz == 16 && (0xFFFF_C000_0000_0000..0xFFFF_E000_0000_0000).contains(&cr2) {
                        cr2 & !0x0000_C000_0000_0000
                    } else if t0sz == 16 && (0x0000_2000_0000_0000..0x0000_8000_0000_0000).contains(&cr2) {
                        cr2 | (1u64 << 47)
                    } else {
                        cr2
                    };
                    cpu.elr_el1 = cpu.pc;
                    cpu.spsr_el1 = (cpu.nzcv & 0xF000_0000)
                        | (cpu.daif & 0x3C0)
                        | (cpu.pan & (1 << 22))
                        | if from_el0 { 0x0 } else { 0x4 | (cpu.sp_sel & 1) };
                    let ec = if from_el0 { 0x24u64 } else { 0x25u64 };
                    cpu.esr_el1 = (ec << 26) | (1u64 << 25) | (u64::from(is_write) << 6) | (dfsc as u64);
                    cpu.excl_addr = 0;
                    cpu.exit_arg = cr2;
                    // Redirect `iretq` to unwind the JIT block and return `ExitReason::DataAbort`!
                    unsafe {
                        *saved_rip = jit_data_abort_trampoline as *const () as u64;
                    }
                    return 1;
                }
            }
        }
        crate::mmu::PfResult::Fatal => {}
    }
    let rip = unsafe { *saved_rip };
    let active = get_active_cpu_ptr();
    if active != 0 && (saved_rbx == active || unsafe { (*regs).rsi } == active || is_in_code_cache(rip)) {
        let cpu = unsafe { &*(active as *const dbt_arm64e::cpu::CpuState) };
        let mut com = SerialPort;
        let _ = writeln!(
            com,
            "[#PF-GUEST] block_pc={:#x} SP={:#x} LR={:#x} TPIDR_EL1={:#x} VBAR_EL1={:#x}",
            cpu.pc, cpu.sp, cpu.x[30], cpu.tpidr_el1, cpu.vbar_el1
        );
        let _ = writeln!(
            com,
            "[#PF-GUEST] X0={:#x} X1={:#x} X2={:#x} X3={:#x} X8={:#x} X9={:#x}",
            cpu.x[0], cpu.x[1], cpu.x[2], cpu.x[3], cpu.x[8], cpu.x[9]
        );
    }
    rust_exception_handler(14, err_code, rip, cr2);
}

#[unsafe(naked)]
extern "C" fn isr_ud() {
    naked_asm!(
        "mov rdi, 6",
        "xor rsi, rsi",
        "mov rdx, [rsp]",
        "xor rcx, rcx",
        "call {handler}",
        handler = sym rust_exception_handler,
    );
}

#[unsafe(naked)]
extern "C" fn isr_df() {
    naked_asm!(
        "mov rdi, 8",
        "mov rsi, [rsp]",
        "mov rdx, [rsp + 8]",
        "xor rcx, rcx",
        "call {handler}",
        handler = sym rust_exception_handler,
    );
}

#[repr(C)]
pub struct SavedGpRegs {
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rax: u64,
}

impl SavedGpRegs {
    #[inline]
    pub fn reg_mut(&mut self, reg: u8) -> Option<&mut u64> {
        match reg {
            0 => Some(&mut self.rax),
            1 => Some(&mut self.rcx),
            2 => Some(&mut self.rdx),
            6 => Some(&mut self.rsi),
            7 => Some(&mut self.rdi),
            8 => Some(&mut self.r8),
            9 => Some(&mut self.r9),
            10 => Some(&mut self.r10),
            11 => Some(&mut self.r11),
            _ => None,
        }
    }
}

static GP_TBI_COUNT: AtomicU64 = AtomicU64::new(0);
static LAST_GP_RIP: [AtomicU64; crate::smp::MAX_CPUS] =
    [const { AtomicU64::new(0) }; crate::smp::MAX_CPUS];
static LAST_GP_VAL: [AtomicU64; crate::smp::MAX_CPUS] =
    [const { AtomicU64::new(0) }; crate::smp::MAX_CPUS];
static LAST_GP_STREAK: [AtomicU64; crate::smp::MAX_CPUS] =
    [const { AtomicU64::new(0) }; crate::smp::MAX_CPUS];

#[inline]
fn try_strip_tbi0(val: &mut u64) -> bool {
    let v = *val;
    // ARM64 TBI0 user pointer: top byte [63:56] != 0, bits [55:47] == 0
    if (v >> 56) != 0 && (v & 0x00FF_8000_0000_0000) == 0 {
        *val = v & 0x00FF_FFFF_FFFF_FFFF;
        true
    } else {
        false
    }
}

extern "sysv64" fn rust_gp_handler(
    err_code: u64,
    saved_rip: *mut u64,
    regs: *mut SavedGpRegs,
    saved_rbx: u64,
) {
    let rip = unsafe { *saved_rip };
    let active = get_active_cpu_ptr();
    if active != 0 && (saved_rbx == active || unsafe { (*regs).rsi } == active || is_in_code_cache(rip)) {
        let r = unsafe { &mut *regs };
        let cid = crate::smp::current_cpu_id();
        let raw_rcx = r.rcx;
        let prev_rip = LAST_GP_RIP[cid].swap(rip, Ordering::Relaxed);
        let prev_val = LAST_GP_VAL[cid].swap(raw_rcx, Ordering::Relaxed);
        let streak = if prev_rip == rip && prev_val == raw_rcx {
            LAST_GP_STREAK[cid].fetch_add(1, Ordering::Relaxed) + 1
        } else {
            LAST_GP_STREAK[cid].store(1, Ordering::Relaxed);
            1
        };
        if streak <= 2 {
            // Strip ARM64 TBI0 tag from scratch address registers used by DBT memory ops
            if try_strip_tbi0(&mut r.rcx)
                || try_strip_tbi0(&mut r.rdx)
                || try_strip_tbi0(&mut r.r8)
                || try_strip_tbi0(&mut r.r9)
                || try_strip_tbi0(&mut r.rax)
            {
                let cnt = GP_TBI_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
                if cnt <= 3 || cnt % 50000 == 0 {
                    let mut com = SerialPort;
                    let cpu = unsafe { &*(active as *const dbt_arm64e::cpu::CpuState) };
                    let _ = writeln!(
                        com,
                        "[tbi0] Stripped non-canonical TBI tag #{} at guest PC={:#x} rip={:#x}",
                        cnt, cpu.pc, rip
                    );
                }
                return;
            }
        }
        // If guest code dereferenced a genuinely non-canonical address, deliver an architectural
        // ARM64 Data Abort (Translation Fault L0) to XNU instead of halting (both EL0 & EL1).
        let cpu = unsafe { &mut *(active as *mut dbt_arm64e::cpu::CpuState) };
        if cpu.vbar_el1 != 0 {
            if let Some(bad_va) = [r.rcx, r.rdx, r.r8, r.r9, r.rax].into_iter().find(|&v| {
                let top = v >> 47;
                top != 0 && top != 0x1_FFFF
            }) {
                let from_el0 = cpu.current_el == 0;
                let mut com = SerialPort;
                let _ = writeln!(
                    com,
                    "[#GP->{}-DA] PC={:#x} FAR={:#x} rip={:#x} TTBR0={:#x}",
                    if from_el0 { "EL0" } else { "EL1" },
                    cpu.pc, bad_va, rip, cpu.ttbr0_el1
                );
                cpu.far_el1 = bad_va;
                cpu.elr_el1 = cpu.pc;
                cpu.spsr_el1 = (cpu.nzcv & 0xF000_0000)
                    | (cpu.daif & 0x3C0)
                    | (cpu.pan & (1 << 22))
                    | if from_el0 { 0x0 } else { 0x4 | (cpu.sp_sel & 1) };
                let ec = if from_el0 { 0x24u64 } else { 0x25u64 };
                cpu.esr_el1 = (ec << 26) | (1u64 << 25) | 0x04;
                cpu.excl_addr = 0;
                cpu.exit_arg = bad_va;
                unsafe {
                    *saved_rip = jit_data_abort_trampoline as *const () as u64;
                }
                return;
            }
        }
        let mut com = SerialPort;
        let _ = writeln!(
            com,
            "[#GP-DETAIL] err={:#x} rip={:#x} streak={} tbi_cnt={} RCX={:#x} RDX={:#x} RAX={:#x} R8={:#x} R9={:#x}",
            err_code, rip, streak, GP_TBI_COUNT.load(Ordering::Relaxed), r.rcx, r.rdx, r.rax, r.r8, r.r9
        );
    }
    rust_exception_handler(13, err_code, rip, 0);
}

#[unsafe(naked)]
extern "C" fn isr_gp() {
    naked_asm!(
        "push rax",
        "push rcx",
        "push rdx",
        "push rsi",
        "push rdi",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "push rbp",
        "mov rbp, rsp",
        "and rsp, -16",
        "sub rsp, 256",
        "movdqu [rsp + 0], xmm0",
        "movdqu [rsp + 16], xmm1",
        "movdqu [rsp + 32], xmm2",
        "movdqu [rsp + 48], xmm3",
        "movdqu [rsp + 64], xmm4",
        "movdqu [rsp + 80], xmm5",
        "movdqu [rsp + 96], xmm6",
        "movdqu [rsp + 112], xmm7",
        "movdqu [rsp + 128], xmm8",
        "movdqu [rsp + 144], xmm9",
        "movdqu [rsp + 160], xmm10",
        "movdqu [rsp + 176], xmm11",
        "movdqu [rsp + 192], xmm12",
        "movdqu [rsp + 208], xmm13",
        "movdqu [rsp + 224], xmm14",
        "movdqu [rsp + 240], xmm15",
        // [rbp + 8] = SavedGpRegs, [rbp + 80] = err_code, [rbp + 88] = rip
        "mov rdi, [rbp + 80]",
        "lea rsi, [rbp + 88]",
        "lea rdx, [rbp + 8]",
        "mov rcx, rbx",
        "call {gp_handler}",
        "movdqu xmm0, [rsp + 0]",
        "movdqu xmm1, [rsp + 16]",
        "movdqu xmm2, [rsp + 32]",
        "movdqu xmm3, [rsp + 48]",
        "movdqu xmm4, [rsp + 64]",
        "movdqu xmm5, [rsp + 80]",
        "movdqu xmm6, [rsp + 96]",
        "movdqu xmm7, [rsp + 112]",
        "movdqu xmm8, [rsp + 128]",
        "movdqu xmm9, [rsp + 144]",
        "movdqu xmm10, [rsp + 160]",
        "movdqu xmm11, [rsp + 176]",
        "movdqu xmm12, [rsp + 192]",
        "movdqu xmm13, [rsp + 208]",
        "movdqu xmm14, [rsp + 224]",
        "movdqu xmm15, [rsp + 240]",
        "mov rsp, rbp",
        "pop rbp",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rdi",
        "pop rsi",
        "pop rdx",
        "pop rcx",
        "pop rax",
        "add rsp, 8",
        "iretq",
        gp_handler = sym rust_gp_handler,
    );
}

#[unsafe(naked)]
extern "C" fn isr_pf() {
    naked_asm!(
        // Save all caller-saved GPRs (9 * 8 = 72 bytes)
        "push rax",
        "push rcx",
        "push rdx",
        "push rsi",
        "push rdi",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        // Save rbp & 16-byte align stack for sysv64 Rust call + full XMM0..XMM15 save
        "push rbp",
        "mov rbp, rsp",
        "and rsp, -16",
        "sub rsp, 256",
        "movdqu [rsp + 0], xmm0",
        "movdqu [rsp + 16], xmm1",
        "movdqu [rsp + 32], xmm2",
        "movdqu [rsp + 48], xmm3",
        "movdqu [rsp + 64], xmm4",
        "movdqu [rsp + 80], xmm5",
        "movdqu [rsp + 96], xmm6",
        "movdqu [rsp + 112], xmm7",
        "movdqu [rsp + 128], xmm8",
        "movdqu [rsp + 144], xmm9",
        "movdqu [rsp + 160], xmm10",
        "movdqu [rsp + 176], xmm11",
        "movdqu [rsp + 192], xmm12",
        "movdqu [rsp + 208], xmm13",
        "movdqu [rsp + 224], xmm14",
        "movdqu [rsp + 240], xmm15",
        // [rbp + 8] = SavedGpRegs, [rbp + 80] = CPU error_code, [rbp + 88] = faulting RIP
        "mov rdi, cr2",
        "mov rsi, [rbp + 80]",
        "lea rdx, [rbp + 8]",
        "lea rcx, [rbp + 88]",
        "mov r8, rbx",
        "call {pf_handler}",
        // Restore XMM0..XMM15, stack & GPRs
        "movdqu xmm0, [rsp + 0]",
        "movdqu xmm1, [rsp + 16]",
        "movdqu xmm2, [rsp + 32]",
        "movdqu xmm3, [rsp + 48]",
        "movdqu xmm4, [rsp + 64]",
        "movdqu xmm5, [rsp + 80]",
        "movdqu xmm6, [rsp + 96]",
        "movdqu xmm7, [rsp + 112]",
        "movdqu xmm8, [rsp + 128]",
        "movdqu xmm9, [rsp + 144]",
        "movdqu xmm10, [rsp + 160]",
        "movdqu xmm11, [rsp + 176]",
        "movdqu xmm12, [rsp + 192]",
        "movdqu xmm13, [rsp + 208]",
        "movdqu xmm14, [rsp + 224]",
        "movdqu xmm15, [rsp + 240]",
        "mov rsp, rbp",
        "pop rbp",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rdi",
        "pop rsi",
        "pop rdx",
        "pop rcx",
        "pop rax",
        // Pop CPU-pushed error code and resume faulting native instruction!
        "add rsp, 8",
        "iretq",
        pf_handler = sym rust_page_fault_handler,
    );
}

/// Install the Ring 0 bare-metal IDT via `lidt`.
pub fn init() {
    unsafe {
        let cs: u16;
        asm!("mov {0:x}, cs", out(reg) cs, options(nomem, nostack, preserves_flags));

        let table = &mut *core::ptr::addr_of_mut!(IDT);
        table.0[6] = IdtEntry::new(isr_ud as *const () as usize, cs);
        table.0[8] = IdtEntry::new(isr_df as *const () as usize, cs);
        table.0[13] = IdtEntry::new(isr_gp as *const () as usize, cs);
        table.0[14] = IdtEntry::new(isr_pf as *const () as usize, cs);

        let desc = IdtDescriptor {
            limit: (core::mem::size_of::<IdtTable>() - 1) as u16,
            base: core::ptr::addr_of!(IDT) as u64,
        };
        asm!("lidt [{}]", in(reg) &desc, options(readonly, nostack, preserves_flags));
    }
}

/// Load the shared Ring 0 IDT on an Application Processor (AP) core.
pub fn load_on_ap() {
    unsafe {
        let desc = IdtDescriptor {
            limit: (core::mem::size_of::<IdtTable>() - 1) as u16,
            base: core::ptr::addr_of!(IDT) as u64,
        };
        asm!("lidt [{}]", in(reg) &desc, options(readonly, nostack, preserves_flags));
    }
}
