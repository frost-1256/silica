//! Baseline Arm64e -> x86_64 basic-block JIT translator.
//!
//! Calling convention of emitted blocks:
//! `extern "sysv64" fn(cpu: *mut CpuState) -> u64` (returns `ExitReason as u64`).
//! Inside translated code: `RBX` holds `cpu: *mut CpuState`.

use crate::cpu::{CpuState, ExitReason, sysreg};
use crate::decode::{AddrMode, AtomicOp, Cond, CselOp, Insn, ShiftOp, VecShiftKind, decode};
use crate::host_isa::{HostIsa, host_isa};
use crate::x64_asm::{Reg64, X64Emitter};

pub type TranslatedBlockFn = unsafe extern "sysv64" fn(*mut CpuState) -> u64;

#[derive(Debug, Clone, Copy)]
pub struct ChainSite {
    /// Offset within the translated block's host code where the 5-byte `jmp rel32` placeholder sits.
    pub patch_offset: usize,
    /// Guest PC of the direct branch target.
    pub target_guest_pc: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct TranslatedBlock {
    pub guest_pc: u64,
    pub host_offset: usize,
    pub host_len: usize,
    /// Byte offset after the `push rbx; mov rbx, rdi` prologue, used as the direct-chaining jump target.
    pub body_offset: usize,
    pub guest_insns: usize,
    pub chain_sites: [Option<ChainSite>; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranslateError {
    CodeCacheFull,
}

const MAX_BLOCK_INSNS: usize = 64;

/// Emit helper to load guest register `reg` (0..=30, 31 = XZR) into `dst`.
fn load_gpr(asm: &mut X64Emitter, dst: Reg64, reg: u8, sp_as_31: bool) {
    if reg == 31 {
        if sp_as_31 {
            asm.mov_rm(dst, Reg64::Rbx, CpuState::OFF_SP);
        } else {
            asm.xor_rr(dst, dst, false);
        }
    } else {
        asm.mov_rm(dst, Reg64::Rbx, CpuState::reg_offset(reg));
    }
}

/// Emit helper to store `src` into guest register `reg` (0..=30, 31 = XZR or SP).
fn store_gpr(asm: &mut X64Emitter, reg: u8, src: Reg64, sp_as_31: bool, is_64: bool) {
    if reg == 31 {
        if sp_as_31 {
            if !is_64 {
                asm.mov32_rr(src, src);
            }
            asm.mov_mr(Reg64::Rbx, CpuState::OFF_SP, src);
        }
        return;
    }
    if !is_64 {
        asm.mov32_rr(src, src);
    }
    asm.mov_mr(Reg64::Rbx, CpuState::reg_offset(reg), src);
}

/// Capture x86_64 RFLAGS (SF, ZF, CF, OF) after ADD/SUB into `CpuState::nzcv` (bits 31..28).
/// Note: for ARM64 SUBS, C = !borrow = !x86_CF. For ADDS, C = x86_CF.
fn capture_nzcv(asm: &mut X64Emitter, invert_carry: bool) {
    // Emit all 4 SETcc instructions first — SETcc does NOT modify RFLAGS!
    asm.setcc_r8(0x8, Reg64::R8); // N = SF
    asm.setcc_r8(0x4, Reg64::R9); // Z = ZF
    asm.setcc_r8(if invert_carry { 0x3 } else { 0x2 }, Reg64::R10); // C = !CF (SUBS) or CF (ADDS)
    asm.setcc_r8(0x0, Reg64::R11); // V = OF

    // Zero-extend and pack into bits [31:28] in R8
    asm.movzx8_rr(Reg64::R8, Reg64::R8);
    asm.shl_ri(Reg64::R8, 31);

    asm.movzx8_rr(Reg64::R9, Reg64::R9);
    asm.shl_ri(Reg64::R9, 30);
    asm.or_rr(Reg64::R8, Reg64::R9, true);

    asm.movzx8_rr(Reg64::R10, Reg64::R10);
    asm.shl_ri(Reg64::R10, 29);
    asm.or_rr(Reg64::R8, Reg64::R10, true);

    asm.movzx8_rr(Reg64::R11, Reg64::R11);
    asm.shl_ri(Reg64::R11, 28);
    asm.or_rr(Reg64::R8, Reg64::R11, true);

    asm.mov_mr(Reg64::Rbx, CpuState::OFF_NZCV, Reg64::R8);
}

/// Evaluate ARM64 condition `cond` from `CpuState::nzcv`:
/// if `cond` is TRUE, moves `R9` into `RAX`; otherwise keeps `RAX` unchanged.
/// Clobbers `R8`, `RCX`, `RDX`.
fn emit_cond_select_rax_r9(asm: &mut X64Emitter, cond: Cond) {
    asm.mov_rm(Reg64::R8, Reg64::Rbx, CpuState::OFF_NZCV);

    // Bit positions in R8: N=31, Z=30, C=29, V=28
    match cond {
        Cond::Eq => {
            asm.bt_ri(Reg64::R8, 30); // CF = Z
            asm.cmovcc_rr(0x2, Reg64::Rax, Reg64::R9); // CMOVB (CF=1)
        }
        Cond::Ne => {
            asm.bt_ri(Reg64::R8, 30); // CF = Z
            asm.cmovcc_rr(0x3, Reg64::Rax, Reg64::R9); // CMOVAE (CF=0)
        }
        Cond::Cs => {
            asm.bt_ri(Reg64::R8, 29); // CF = C
            asm.cmovcc_rr(0x2, Reg64::Rax, Reg64::R9);
        }
        Cond::Cc => {
            asm.bt_ri(Reg64::R8, 29);
            asm.cmovcc_rr(0x3, Reg64::Rax, Reg64::R9);
        }
        Cond::Mi => {
            asm.bt_ri(Reg64::R8, 31); // CF = N
            asm.cmovcc_rr(0x2, Reg64::Rax, Reg64::R9);
        }
        Cond::Pl => {
            asm.bt_ri(Reg64::R8, 31);
            asm.cmovcc_rr(0x3, Reg64::Rax, Reg64::R9);
        }
        Cond::Vs => {
            asm.bt_ri(Reg64::R8, 28); // CF = V
            asm.cmovcc_rr(0x2, Reg64::Rax, Reg64::R9);
        }
        Cond::Vc => {
            asm.bt_ri(Reg64::R8, 28);
            asm.cmovcc_rr(0x3, Reg64::Rax, Reg64::R9);
        }
        Cond::Al | Cond::Nv => {
            asm.mov_rr(Reg64::Rax, Reg64::R9);
        }
        Cond::Hi => {
            asm.sar_ri(Reg64::R8, 29);
            asm.mov_ri64(Reg64::Rcx, 0b11);
            asm.and_rr(Reg64::R8, Reg64::Rcx, true);
            asm.cmp_ri32(Reg64::R8, 0b01);
            asm.cmovcc_rr(0x4, Reg64::Rax, Reg64::R9); // CMOVE
        }
        Cond::Ls => {
            asm.sar_ri(Reg64::R8, 29);
            asm.mov_ri64(Reg64::Rcx, 0b11);
            asm.and_rr(Reg64::R8, Reg64::Rcx, true);
            asm.cmp_ri32(Reg64::R8, 0b01);
            asm.cmovcc_rr(0x5, Reg64::Rax, Reg64::R9); // CMOVNE
        }
        Cond::Ge | Cond::Lt => {
            asm.mov_rr(Reg64::Rcx, Reg64::R8);
            asm.sar_ri(Reg64::R8, 31);
            asm.sar_ri(Reg64::Rcx, 28);
            asm.xor_rr(Reg64::R8, Reg64::Rcx, true);
            asm.bt_ri(Reg64::R8, 0);
            let cc = if cond == Cond::Ge { 0x3 } else { 0x2 };
            asm.cmovcc_rr(cc, Reg64::Rax, Reg64::R9);
        }
        Cond::Gt | Cond::Le => {
            asm.mov_rr(Reg64::Rcx, Reg64::R8);
            asm.mov_rr(Reg64::Rdx, Reg64::R8);
            asm.sar_ri(Reg64::Rcx, 31);
            asm.sar_ri(Reg64::Rdx, 28);
            asm.xor_rr(Reg64::Rcx, Reg64::Rdx, true);
            asm.sar_ri(Reg64::R8, 30);
            asm.or_rr(Reg64::R8, Reg64::Rcx, true);
            asm.bt_ri(Reg64::R8, 0);
            let cc = if cond == Cond::Gt { 0x3 } else { 0x2 };
            asm.cmovcc_rr(cc, Reg64::Rax, Reg64::R9);
        }
    }
}

/// Evaluate ARM64 condition `cond` from `CpuState::nzcv` into x86_64 RFLAGS and return
/// the x86 `jcc` condition code `Some(cc)` that branches when `cond` is TRUE (`None` = always true).
fn emit_cond_test_cc(asm: &mut X64Emitter, cond: Cond) -> Option<u8> {
    if matches!(cond, Cond::Al | Cond::Nv) {
        return None;
    }
    asm.mov_rm(Reg64::R8, Reg64::Rbx, CpuState::OFF_NZCV);
    match cond {
        Cond::Eq => { asm.bt_ri(Reg64::R8, 30); Some(0x2) }
        Cond::Ne => { asm.bt_ri(Reg64::R8, 30); Some(0x3) }
        Cond::Cs => { asm.bt_ri(Reg64::R8, 29); Some(0x2) }
        Cond::Cc => { asm.bt_ri(Reg64::R8, 29); Some(0x3) }
        Cond::Mi => { asm.bt_ri(Reg64::R8, 31); Some(0x2) }
        Cond::Pl => { asm.bt_ri(Reg64::R8, 31); Some(0x3) }
        Cond::Vs => { asm.bt_ri(Reg64::R8, 28); Some(0x2) }
        Cond::Vc => { asm.bt_ri(Reg64::R8, 28); Some(0x3) }
        Cond::Hi => {
            asm.sar_ri(Reg64::R8, 29);
            asm.mov_ri64(Reg64::Rcx, 0b11);
            asm.and_rr(Reg64::R8, Reg64::Rcx, true);
            asm.cmp_ri32(Reg64::R8, 0b01);
            Some(0x4)
        }
        Cond::Ls => {
            asm.sar_ri(Reg64::R8, 29);
            asm.mov_ri64(Reg64::Rcx, 0b11);
            asm.and_rr(Reg64::R8, Reg64::Rcx, true);
            asm.cmp_ri32(Reg64::R8, 0b01);
            Some(0x5)
        }
        Cond::Ge | Cond::Lt => {
            asm.mov_rr(Reg64::Rcx, Reg64::R8);
            asm.sar_ri(Reg64::R8, 31);
            asm.sar_ri(Reg64::Rcx, 28);
            asm.xor_rr(Reg64::R8, Reg64::Rcx, true);
            asm.bt_ri(Reg64::R8, 0);
            Some(if cond == Cond::Ge { 0x3 } else { 0x2 })
        }
        Cond::Gt | Cond::Le => {
            asm.mov_rr(Reg64::Rcx, Reg64::R8);
            asm.mov_rr(Reg64::Rdx, Reg64::R8);
            asm.sar_ri(Reg64::Rcx, 31);
            asm.sar_ri(Reg64::Rdx, 28);
            asm.xor_rr(Reg64::Rcx, Reg64::Rdx, true);
            asm.sar_ri(Reg64::R8, 30);
            asm.or_rr(Reg64::R8, Reg64::Rcx, true);
            asm.bt_ri(Reg64::R8, 0);
            Some(if cond == Cond::Gt { 0x3 } else { 0x2 })
        }
        Cond::Al | Cond::Nv => None,
    }
}

/// Emit a dual-target direct-chained conditional branch given x86 `jcc` condition `cc` for `taken`.
fn emit_chained_cond_branch(
    asm: &mut X64Emitter,
    cc: u8,
    taken: u64,
    next_pc: u64,
) -> [Option<ChainSite>; 2] {
    let j_taken = asm.jcc_rel8_placeholder(cc);
    let p_fall = asm.emit_chain_placeholder_with_budget(CpuState::OFF_CHAIN_BUDGET);
    asm.mov_ri64(Reg64::Rax, next_pc);
    asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
    let j_end = asm.jmp_rel8_placeholder();
    asm.patch_rel8_here(j_taken);
    let p_taken = asm.emit_chain_placeholder_with_budget(CpuState::OFF_CHAIN_BUDGET);
    asm.mov_ri64(Reg64::Rax, taken);
    asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
    asm.patch_rel8_here(j_end);
    [
        Some(ChainSite { patch_offset: p_fall, target_guest_pc: next_pc }),
        Some(ChainSite { patch_offset: p_taken, target_guest_pc: taken }),
    ]
}

/// Emit an inline L1 direct-mapped indirect branch dispatch (`RET`/`RETAA`/`BR`/`BRAA`/`BLR`/`BLRAA`).
/// Expects target guest PC in `RAX`. If `chain_budget > 0` and the 1024-entry L1 table matches
/// `RAX`, jumps straight into the target block's `body_offset` with zero Rust dispatcher exit!
/// For EL0 user blocks (`is_user_block == true`), rejects any `bit 63 == 1` kernel target.
fn emit_indirect_dispatch(asm: &mut X64Emitter, is_user_block: bool) {
    asm.dec_m32(Reg64::Rbx, CpuState::OFF_CHAIN_BUDGET);
    let j_budget = asm.jcc_rel8_placeholder(0xE); // JLE (budget <= 0)
    let j_kern = if is_user_block {
        asm.test_rr(Reg64::Rax, Reg64::Rax, true);
        Some(asm.jcc_rel8_placeholder(0x8)) // JS (bit 63 == 1 -> kernel addr from EL0)
    } else {
        None
    };
    asm.mov_rm(Reg64::Rdx, Reg64::Rbx, CpuState::OFF_INDIRECT_CACHE);
    asm.test_rr(Reg64::Rdx, Reg64::Rdx, true);
    let j_null = asm.jcc_rel8_placeholder(0x4); // JZ (cache disabled)
    asm.mov_rr(Reg64::Rcx, Reg64::Rax);
    asm.and_ri32(Reg64::Rcx, 0xFFC); // ((pc >> 2) & 0x3FF) << 2
    asm.shl_ri(Reg64::Rcx, 2);       // * 16 bytes per entry
    asm.add_rr(Reg64::Rdx, Reg64::Rcx, true);
    asm.cmp_mr(Reg64::Rdx, 0, Reg64::Rax);
    let j_miss = asm.jcc_rel8_placeholder(0x5); // JNE (tag mismatch)
    asm.jmp_m(Reg64::Rdx, 8); // Direct jump to target block body_ptr!
    asm.patch_rel8_here(j_budget);
    if let Some(jk) = j_kern {
        asm.patch_rel8_here(jk);
    }
    asm.patch_rel8_here(j_null);
    asm.patch_rel8_here(j_miss);
    asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
}

fn emit_load_mem(asm: &mut X64Emitter, dst: Reg64, base: Reg64, disp: i32, size_bytes: u8, signed: bool) {
    match (size_bytes, signed) {
        (8, _) => asm.mov_rm(dst, base, disp),
        (4, false) => asm.mov32_rm(dst, base, disp),
        (4, true) => asm.movsxd_rm(dst, base, disp),
        (2, false) => asm.movzx16_rm(dst, base, disp),
        (2, true) => asm.movsx16_rm(dst, base, disp),
        (1, false) => asm.movzx8_rm(dst, base, disp),
        (1, true) => asm.movsx8_rm(dst, base, disp),
        _ => unreachable!(),
    }
}

fn emit_store_mem(asm: &mut X64Emitter, base: Reg64, disp: i32, src: Reg64, size_bytes: u8) {
    match size_bytes {
        8 => asm.mov_mr(base, disp, src),
        4 => asm.mov32_mr(base, disp, src),
        2 => asm.mov16_mr(base, disp, src),
        1 => asm.mov8_mr(base, disp, src),
        _ => unreachable!(),
    }
}

fn emit_shift_imm(asm: &mut X64Emitter, reg: Reg64, shift: ShiftOp, amount: u8, is_64: bool, isa: HostIsa) {
    if amount == 0 {
        return;
    }
    if !is_64 {
        asm.mov32_rr(reg, reg);
    }
    match shift {
        ShiftOp::Lsl => asm.shl_ri(reg, amount),
        ShiftOp::Lsr => asm.shr_ri(reg, amount),
        ShiftOp::Asr => {
            if !is_64 {
                asm.shl_ri(reg, 32);
                asm.sar_ri(reg, 32 + amount);
            } else {
                asm.sar_ri(reg, amount);
            }
        }
        ShiftOp::Ror => {
            if isa.bmi2 {
                asm.rorx_rri(reg, reg, amount, is_64);
            } else {
                asm.ror_ri(reg, amount, is_64);
            }
        }
    }
}

/// Inline ARM64 TBI0 (Top Byte Ignore) strip for EL0 user data pointers (`guest_pc >> 63 == 0`).
/// Clears bits `[63:56]` in 2 cycles without touching `SP` (rn == 31), eliminating hundreds of
/// thousands of Ring 0 `#GP` traps per second on Objective-C / libmalloc tagged pointers while
/// preserving bit 55 (so invalid kernel-space dereferences from EL0 still stay non-canonical and trap!).
#[inline]
/// Canonicalize ARM64 48-bit VAs that fall into x86_64 LA48's non-canonical hole:
/// - Low non-canonical (`bit 63 == 0 && bit 47 == 1`, e.g. Linux PIE `0x0000_AAAA_...` / stack `0x0000_FFFF_...`):
///   clear bit 47 (`va ^ (1 << 47)`) -> `0x0000_2000_... .. 0x0000_7FFF_...`.
/// - High non-canonical (`bit 63 == 1 && bit 47 == 0`, e.g. Linux linear map `0xFFFF_0000_...`):
///   OR `0x0000_C000_0000_0000` -> `0xFFFF_C000_... .. 0xFFFF_DFFF_...`.
/// Leaves all normal canonical x86_64 VAs (including all XNU/macOS VAs) untouched.
fn emit_alias_noncanonical_el1(asm: &mut X64Emitter, reg: Reg64) {
    asm.bt_ri(reg, 63);
    let j_high = asm.jcc_rel8_placeholder(0x2); // JC -> bit 63 == 1
    // bit 63 == 0: check bit 47
    asm.bt_ri(reg, 47);
    let j_low_ok = asm.jcc_rel8_placeholder(0x3); // JNC -> bit 47 == 0 (canonical)
    asm.mov_ri64(Reg64::R11, 1u64 << 47);
    asm.xor_rr(reg, Reg64::R11, true);
    let j_done = asm.jmp_rel8_placeholder();
    // bit 63 == 1: check bit 47
    asm.patch_rel8_here(j_high);
    asm.bt_ri(reg, 47);
    let j_high_ok = asm.jcc_rel8_placeholder(0x2); // JC -> bit 47 == 1 (canonical)
    asm.mov_ri64(Reg64::R11, 0x0000_C000_0000_0000);
    asm.or_rr(reg, Reg64::R11, true);
    asm.patch_rel8_here(j_low_ok);
    asm.patch_rel8_here(j_done);
    asm.patch_rel8_here(j_high_ok);
}

#[inline]
fn emit_strip_tbi0_el0(asm: &mut X64Emitter, reg: Reg64, rn: u8, is_el0: bool) {
    if is_el0 && rn != 31 {
        // Sign-extend from bit 55 (TBI0/TBI1 canonicalization): user pointers (bit 55 == 0)
        // clear top byte [63:56], while EL1 high-VA pointers accessed from low-VA idmap
        // (bit 55 == 1) stay canonical 0xFF.. instead of becoming non-canonical 0x00FF..
        asm.shl_ri(reg, 8);
        asm.sar_ri(reg, 8);
    }
    emit_alias_noncanonical_el1(asm, reg);
}

/// Prepare an EL0 TBI0-stripped & x86_64-canonicalized effective address register without
/// clobbering `base` when `has_writeback` is true.
#[inline]
fn emit_mem_base(asm: &mut X64Emitter, base: Reg64, rn: u8, is_el0: bool, has_writeback: bool) -> Reg64 {
    if has_writeback {
        asm.mov_rr(Reg64::R10, base);
        if is_el0 && rn != 31 {
            asm.shl_ri(Reg64::R10, 8);
            asm.sar_ri(Reg64::R10, 8);
        }
        emit_alias_noncanonical_el1(asm, Reg64::R10);
        Reg64::R10
    } else {
        if is_el0 && rn != 31 {
            asm.shl_ri(base, 8);
            asm.sar_ri(base, 8);
        }
        emit_alias_noncanonical_el1(asm, base);
        base
    }
}

/// Fast-stub PAC canonicalization respecting ARM64e TBI0=1 (Top Byte Ignore for EL0 data):
/// - If bit 55 == 0 (user pointer): strip PAC bits [55:48] while preserving TBI top byte [63:56].
/// - If bit 55 == 1 (kernel pointer): restore canonical upper bits [63:48] = 0xFFFF.
#[inline]
fn emit_pac_strip(asm: &mut X64Emitter, reg: Reg64) {
    let tmp = if reg == Reg64::Rcx { Reg64::Rdx } else { Reg64::Rcx };
    asm.bt_ri(reg, 55);
    let jc_kern = asm.jcc_rel8_placeholder(0x2); // JB/JC (CF=1 -> kernel)
    asm.mov_ri64(tmp, 0xFF00_FFFF_FFFF_FFFF);
    asm.and_rr(reg, tmp, true);
    let jmp_done = asm.jmp_rel8_placeholder();
    asm.patch_rel8_here(jc_kern);
    asm.mov_ri64(tmp, 0xFFFF_0000_0000_0000);
    asm.or_rr(reg, tmp, true);
    asm.patch_rel8_here(jmp_done);
}

/// Translate one Arm64e basic block starting at `guest_pc` (reading instruction words
/// via `fetch_word`) into x86_64 machine code inside `code_buf`, dynamically utilizing
/// the detected host ISA (`x86-64-v3` + optional extensions).
pub fn translate_block<F>(
    guest_pc: u64,
    fetch_word: F,
    code_buf: &mut [u8],
) -> Result<TranslatedBlock, TranslateError>
where
    F: FnMut(u64) -> u32,
{
    translate_block_with_isa(guest_pc, fetch_word, code_buf, host_isa())
}

/// Translate one Arm64e basic block with an explicit `HostIsa` feature set.
pub fn translate_block_with_isa<F>(
    guest_pc: u64,
    mut fetch_word: F,
    code_buf: &mut [u8],
    isa: HostIsa,
) -> Result<TranslatedBlock, TranslateError>
where
    F: FnMut(u64) -> u32,
{
    let mut asm = X64Emitter::new(code_buf);

    // Prologue (sysv64: rdi = *mut CpuState)
    asm.push(Reg64::Rbx);
    asm.mov_rr(Reg64::Rbx, Reg64::Rdi);
    let body_offset = asm.len();

    let is_el0 = (guest_pc >> 63) == 0;
    let mut cur_pc = guest_pc;
    let mut insn_count = 0usize;
    let mut exit_reason = ExitReason::NextBlock;
    let mut terminated = false;
    let mut chain_sites: [Option<ChainSite>; 2] = [None, None];

    while insn_count < MAX_BLOCK_INSNS {
        // Never cross a 4KB guest page boundary inside a single basic block so demand-paged
        // EL0/EL1 instruction fetches (4KB Linux/Windows & 16KB macOS) always fault cleanly at block entry.
        if insn_count > 0 && (cur_pc & 0x0FFF) == 0 {
            break;
        }
        let word = fetch_word(cur_pc);
        let insn = decode(word);
        let next_pc = cur_pc.wrapping_add(4);
        insn_count += 1;

        // Record exact guest PC before any memory-accessing instruction so a Data Abort
        // (#PF -> VBAR_EL1+0x200) captures the exact faulting ELR_EL1 for `ERET` retry.
        if insn.is_mem_op() {
            asm.mov_ri64(Reg64::R11, cur_pc);
            asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::R11);
        }

        match insn {
            Insn::Nop => {}
            Insn::Barrier => {
                // x86_64 is natively TSO; mfence covers full DMB SY / DSB ordering
                asm.mfence();
            }
            Insn::Clrex => {
                asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXCL_ADDR, Reg64::Rax);
            }
            Insn::SysMaint => {
                // IC / DC: no-op in baseline bringup
            }
            Insn::DcZva { rt } => {
                // Zero 64-byte cache line aligned down from X[rt]
                load_gpr(&mut asm, Reg64::Rcx, rt, false);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rt, is_el0);
                asm.mov_ri64(Reg64::Rdx, !63u64);
                asm.and_rr(Reg64::Rcx, Reg64::Rdx, true);
                asm.pxor_xx(0, 0);
                asm.movdqu_mx(Reg64::Rcx, 0, 0);
                asm.movdqu_mx(Reg64::Rcx, 16, 0);
                asm.movdqu_mx(Reg64::Rcx, 32, 0);
                asm.movdqu_mx(Reg64::Rcx, 48, 0);
            }
            Insn::Tlbi { raw } => {
                asm.mov_ri64(Reg64::Rax, next_pc);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                asm.mov_ri64(Reg64::Rax, raw as u64);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXIT_ARG, Reg64::Rax);
                exit_reason = ExitReason::Tlbi;
                terminated = true;
                break;
            }
            Insn::At { rt } => {
                asm.mov_ri64(Reg64::Rax, next_pc);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                load_gpr(&mut asm, Reg64::Rax, rt, false);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXIT_ARG, Reg64::Rax);
                exit_reason = ExitReason::AtTranslate;
                terminated = true;
                break;
            }
            Insn::Ldp { rt, rt2, rn, simm, mode, is_64, signed_word } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                let mem_disp = match mode {
                    AddrMode::SignedOffset => simm as i32,
                    AddrMode::PreIndex => {
                        asm.mov_ri64(Reg64::Rdx, simm as u64);
                        asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                        0
                    }
                    AddrMode::PostIndex => 0,
                };
                let mem_reg = emit_mem_base(&mut asm, Reg64::Rcx, rn, is_el0, mode != AddrMode::SignedOffset);
                let step = if is_64 { 8 } else { 4 };
                if is_64 {
                    asm.mov_rm(Reg64::Rax, mem_reg, mem_disp);
                    asm.mov_rm(Reg64::R8, mem_reg, mem_disp + step);
                } else if signed_word {
                    asm.movsxd_rm(Reg64::Rax, mem_reg, mem_disp);
                    asm.movsxd_rm(Reg64::R8, mem_reg, mem_disp + step);
                } else {
                    asm.mov32_rm(Reg64::Rax, mem_reg, mem_disp);
                    asm.mov32_rm(Reg64::R8, mem_reg, mem_disp + step);
                }
                if mode == AddrMode::PreIndex {
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
                store_gpr(&mut asm, rt, Reg64::Rax, false, is_64 || signed_word);
                store_gpr(&mut asm, rt2, Reg64::R8, false, is_64 || signed_word);
                if mode == AddrMode::PostIndex {
                    asm.mov_ri64(Reg64::Rdx, simm as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::Stp { rt, rt2, rn, simm, mode, is_64 } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                let mem_disp = match mode {
                    AddrMode::SignedOffset => simm as i32,
                    AddrMode::PreIndex => {
                        asm.mov_ri64(Reg64::Rdx, simm as u64);
                        asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                        0
                    }
                    AddrMode::PostIndex => 0,
                };
                let mem_reg = emit_mem_base(&mut asm, Reg64::Rcx, rn, is_el0, mode != AddrMode::SignedOffset);
                load_gpr(&mut asm, Reg64::Rax, rt, false);
                load_gpr(&mut asm, Reg64::R8, rt2, false);
                let step = if is_64 { 8 } else { 4 };
                if is_64 {
                    asm.mov_mr(mem_reg, mem_disp, Reg64::Rax);
                    asm.mov_mr(mem_reg, mem_disp + step, Reg64::R8);
                } else {
                    asm.mov32_mr(mem_reg, mem_disp, Reg64::Rax);
                    asm.mov32_mr(mem_reg, mem_disp + step, Reg64::R8);
                }
                if mode == AddrMode::PreIndex {
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
                if mode == AddrMode::PostIndex {
                    asm.mov_ri64(Reg64::Rdx, simm as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::MsrDaif { imm4, is_set } => {
                asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::OFF_DAIF);
                let bits = ((imm4 & 0xF) as u64) << 6;
                if is_set {
                    asm.mov_ri64(Reg64::Rcx, bits);
                    asm.or_rr(Reg64::Rax, Reg64::Rcx, true);
                } else {
                    asm.mov_ri64(Reg64::Rcx, !bits);
                    asm.and_rr(Reg64::Rax, Reg64::Rcx, true);
                }
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_DAIF, Reg64::Rax);
                // If unmasking IRQ/FIQ while an interrupt is already pending (e.g. Linux `do_idle`
                // calling `local_irq_enable()` right after `WFI`), exit the JIT block immediately
                // so the monitor delivers the pending IRQ before a chained loop re-masks DAIF.I!
                if !is_set && (imm4 & 0x3) != 0 {
                    asm.mov_rm(Reg64::Rcx, Reg64::Rbx, CpuState::OFF_PENDING_SGI);
                    asm.mov_rm(Reg64::Rdx, Reg64::Rbx, CpuState::OFF_PENDING_SPI_HI);
                    asm.or_rr(Reg64::Rcx, Reg64::Rdx, true);
                    asm.test_rr(Reg64::Rcx, Reg64::Rcx, true);
                    let jz_no_irq = asm.jcc_rel8_placeholder(0x4); // JZ -> no pending IRQ
                    asm.mov_ri64(Reg64::Rax, next_pc);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                    asm.mov_ri64(Reg64::Rax, ExitReason::NextBlock as u64);
                    asm.pop(Reg64::Rbx);
                    asm.ret();
                    asm.patch_rel8_here(jz_no_irq);
                }
            }
            Insn::MsrPan { imm1 } => {
                asm.mov_ri64(Reg64::Rax, u64::from(imm1) << 22);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_PAN, Reg64::Rax);
            }
            Insn::MsrSpsel { imm1 } => {
                // Swap `cpu.sp` with banked `sp_el0`/`sp_el1` when `sp_sel` changes!
                let new_sel = (imm1 & 1) as u64;
                asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::OFF_SP_SEL);
                asm.cmp_ri32(Reg64::Rax, new_sel as i32);
                let je_same = asm.jcc_rel8_placeholder(0x4); // JE -> already selected
                // Save current active SP into old bank, load new bank into `cpu.sp`
                asm.mov_rm(Reg64::Rcx, Reg64::Rbx, CpuState::OFF_SP);
                if new_sel == 0 {
                    // Switching 1 -> 0: save SP into SP_EL1, load SP_EL0
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_SP_EL1, Reg64::Rcx);
                    asm.mov_rm(Reg64::Rdx, Reg64::Rbx, CpuState::OFF_SP_EL0);
                } else {
                    // Switching 0 -> 1: save SP into SP_EL0, load SP_EL1
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_SP_EL0, Reg64::Rcx);
                    asm.mov_rm(Reg64::Rdx, Reg64::Rbx, CpuState::OFF_SP_EL1);
                }
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_SP, Reg64::Rdx);
                asm.mov_ri64(Reg64::Rax, new_sel);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_SP_SEL, Reg64::Rax);
                asm.patch_rel8_here(je_same);
            }
            Insn::Mrs { rt, sysreg: sr } => {
                match sr {
                    sysreg::CNTVCT_EL0 | sysreg::CNTPCT_EL0 => {
                        // Direct zero-exit hardware TSC read scaled >> 7
                        asm.rdtscp();
                        asm.shl_ri(Reg64::Rdx, 32);
                        asm.or_rr(Reg64::Rax, Reg64::Rdx, true);
                        asm.shr_ri(Reg64::Rax, 7);
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::PMCCNTR_EL0 => {
                        // Direct zero-exit host CPU cycle counter for Windows ARM64 perf calibration
                        asm.rdtscp();
                        asm.shl_ri(Reg64::Rdx, 32);
                        asm.or_rr(Reg64::Rax, Reg64::Rdx, true);
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::DCZID_EL0 => {
                        // BS=4 -> 2^(4+2) = 64-byte DC ZVA block size, DZP=0 (permitted)
                        asm.mov_ri64(Reg64::Rax, 4);
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::CTR_EL0 => {
                        // 64-byte I/D cache lines (IminLine=4, DminLine=4, PIPT, CWG=4, ERG=4)
                        asm.mov_ri64(Reg64::Rax, 0x8444_C004);
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::CLIDR_EL1 => {
                        // L1 separate I+D (3), L2 unified (4), LoUIS=1, LoC=2, LoUU=1
                        asm.mov_ri64(Reg64::Rax, 0x0A20_0023);
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::CCSIDR_EL1 => {
                        // 64B line (2), 4-way (3), 256 sets (255) = 64 KiB cache
                        asm.mov_ri64(Reg64::Rax, 0x001F_E01A);
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::ID_AA64PFR0_EL1 => {
                        // EL0=AArch64(1), EL1=AArch64(1), FP=0, AdvSIMD=0, GICv3 sysreg=1
                        asm.mov_ri64(Reg64::Rax, 0x0000_0000_0100_0011);
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::ID_AA64MMFR0_EL1 => {
                        // PARange=5 (48-bit PA), ASIDBits=2 (16-bit), TGran16=1, TGran4=0, TGran64=0
                        asm.mov_ri64(Reg64::Rax, 0x0000_0000_0010_0025);
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::ID_AA64ISAR0_EL1 => {
                        // AES+PMULL(2), SHA1(1), SHA2(1), LSE Atomics(2) (CRC32=0 since CRC32* insns not emitted)
                        asm.mov_ri64(Reg64::Rax, 0x0000_0000_0020_1120);
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::ID_AA64DFR0_EL1 => {
                        // DebugVer=6 (ARMv8), PMUv3=1, 6 BRPs, 4 WRPs
                        asm.mov_ri64(Reg64::Rax, 0x0000_0000_0030_5106);
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::ISR_EL1 => {
                        // ISR_EL1[6] (F=0x40): Virtual Timer FIQ pending ((ctl & 3) == 1 && now >= cval)
                        // ISR_EL1[7] (I=0x80): GICv3 SGI IRQ pending (pending_sgi != 0)
                        asm.rdtscp();
                        asm.shl_ri(Reg64::Rdx, 32);
                        asm.or_rr(Reg64::Rax, Reg64::Rdx, true);
                        asm.shr_ri(Reg64::Rax, 7); // RAX = now (scaled)
                        asm.mov_rm(Reg64::Rcx, Reg64::Rbx, CpuState::OFF_CNTV_CVAL_EL0);
                        asm.cmp_rr(Reg64::Rax, Reg64::Rcx, true);
                        asm.setcc_r8(0x3, Reg64::Rdx); // SETAE
                        asm.movzx8_rr(Reg64::Rdx, Reg64::Rdx);
                        asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::OFF_CNTV_CTL_EL0);
                        asm.mov_ri64(Reg64::Rcx, 3);
                        asm.and_rr(Reg64::Rax, Reg64::Rcx, true);
                        asm.cmp_ri32(Reg64::Rax, 1);
                        asm.setcc_r8(0x4, Reg64::Rcx); // SETE
                        asm.movzx8_rr(Reg64::Rcx, Reg64::Rcx);
                        asm.and_rr(Reg64::Rdx, Reg64::Rcx, true);
                        asm.shl_ri(Reg64::Rdx, 6); // bit 6 = F (0x40)
                        asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::OFF_PENDING_SGI);
                        asm.mov_rm(Reg64::Rcx, Reg64::Rbx, CpuState::OFF_PENDING_SPI_HI);
                        asm.or_rr(Reg64::Rax, Reg64::Rcx, true);
                        asm.test_rr(Reg64::Rax, Reg64::Rax, true);
                        asm.setcc_r8(0x5, Reg64::Rax); // SETNE
                        asm.movzx8_rr(Reg64::Rax, Reg64::Rax);
                        asm.shl_ri(Reg64::Rax, 7); // bit 7 = I (0x80)
                        asm.or_rr(Reg64::Rax, Reg64::Rdx, true);
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::ICC_SRE_EL1 => {
                        asm.mov_ri64(Reg64::Rax, 0x7); // SRE | DFB | DIB
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::ICC_RPR_EL1 => {
                        // Running Priority: 0x80 while an IRQ is active, 0xFF (idle) otherwise
                        asm.mov_rm(Reg64::Rcx, Reg64::Rbx, CpuState::OFF_ICC_ACTIVE_MASK);
                        asm.mov_ri64(Reg64::Rax, 0xFF);
                        asm.mov_ri64(Reg64::Rdx, 0x80);
                        asm.test_rr(Reg64::Rcx, Reg64::Rcx, true);
                        asm.cmovcc_rr(0x5, Reg64::Rax, Reg64::Rdx); // CMOVNE -> 0x80
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::ICC_IAR0_EL1 => {
                        asm.mov_ri64(Reg64::Rax, 1023); // Spurious INTID when no external FIQ
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::ICC_IAR1_EL1 => {
                        let arg = (sr as u64) | ((rt as u64) << 16);
                        asm.mov_ri64(Reg64::Rax, next_pc);
                        asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                        asm.mov_ri64(Reg64::Rax, arg);
                        asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXIT_ARG, Reg64::Rax);
                        exit_reason = ExitReason::SysReg;
                        terminated = true;
                        break;
                    }
                    sysreg::CNTV_CTL_EL0 | sysreg::CNTP_CTL_EL0 => {
                        let (ctl_off, cval_off) = if sr == sysreg::CNTP_CTL_EL0 {
                            (CpuState::OFF_CNTP_CTL_EL0, CpuState::OFF_CNTP_CVAL_EL0)
                        } else {
                            (CpuState::OFF_CNTV_CTL_EL0, CpuState::OFF_CNTV_CVAL_EL0)
                        };
                        // Return (ctl & 3) | (ISTATUS=4 if ENABLE && now >= cval)
                        asm.rdtscp();
                        asm.shl_ri(Reg64::Rdx, 32);
                        asm.or_rr(Reg64::Rax, Reg64::Rdx, true);
                        asm.shr_ri(Reg64::Rax, 7); // RAX = now (scaled)
                        asm.mov_rm(Reg64::Rcx, Reg64::Rbx, cval_off);
                        asm.cmp_rr(Reg64::Rax, Reg64::Rcx, true); // now >= cval?
                        asm.setcc_r8(0x3, Reg64::Rdx); // SETAE -> DL = 1 if now >= cval
                        asm.movzx8_rr(Reg64::Rdx, Reg64::Rdx);
                        asm.mov_rm(Reg64::Rax, Reg64::Rbx, ctl_off);
                        asm.mov_ri64(Reg64::Rcx, 3);
                        asm.and_rr(Reg64::Rax, Reg64::Rcx, true);
                        asm.mov_rr(Reg64::Rcx, Reg64::Rax);
                        asm.and_rr(Reg64::Rcx, Reg64::Rdx, true); // bit0 = ENABLE & (now>=cval)
                        asm.shl_ri(Reg64::Rcx, 2); // bit2 = ISTATUS
                        asm.or_rr(Reg64::Rax, Reg64::Rcx, true);
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::CNTV_TVAL_EL0 | sysreg::CNTP_TVAL_EL0 => {
                        let cval_off = if sr == sysreg::CNTP_TVAL_EL0 {
                            CpuState::OFF_CNTP_CVAL_EL0
                        } else {
                            CpuState::OFF_CNTV_CVAL_EL0
                        };
                        asm.rdtscp();
                        asm.shl_ri(Reg64::Rdx, 32);
                        asm.or_rr(Reg64::Rax, Reg64::Rdx, true);
                        asm.shr_ri(Reg64::Rax, 7); // RAX = now (scaled)
                        asm.mov_rm(Reg64::Rcx, Reg64::Rbx, cval_off);
                        asm.sub_rr(Reg64::Rcx, Reg64::Rax, true);
                        asm.mov32_rr(Reg64::Rax, Reg64::Rcx);
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    sysreg::CNTV_CVAL_EL0 | sysreg::CNTP_CVAL_EL0 => {
                        let cval_off = if sr == sysreg::CNTP_CVAL_EL0 {
                            CpuState::OFF_CNTP_CVAL_EL0
                        } else {
                            CpuState::OFF_CNTV_CVAL_EL0
                        };
                        asm.mov_rm(Reg64::Rax, Reg64::Rbx, cval_off);
                        store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    }
                    _ => {
                        let off = match sr {
                            sysreg::TPIDR_EL0 => Some(CpuState::OFF_TPIDR_EL0),
                            sysreg::TPIDRRO_EL0 => Some(CpuState::OFF_TPIDRRO_EL0),
                            sysreg::TPIDR_EL1 => Some(CpuState::OFF_TPIDR_EL1),
                            sysreg::TTBR0_EL1 => Some(CpuState::OFF_TTBR0_EL1),
                            sysreg::TTBR1_EL1 => Some(CpuState::OFF_TTBR1_EL1),
                            sysreg::VBAR_EL1 => Some(CpuState::OFF_VBAR_EL1),
                            sysreg::SCTLR_EL1 => Some(CpuState::OFF_SCTLR_EL1),
                            sysreg::CPACR_EL1 => Some(CpuState::OFF_CPACR_EL1),
                            sysreg::TCR_EL1 => Some(CpuState::OFF_TCR_EL1),
                            sysreg::MAIR_EL1 => Some(CpuState::OFF_MAIR_EL1),
                            sysreg::CNTFRQ_EL0 => Some(CpuState::OFF_CNTFRQ_EL0),
                            sysreg::MIDR_EL1 => Some(CpuState::OFF_MIDR_EL1),
                            sysreg::MPIDR_EL1 => Some(CpuState::OFF_MPIDR_EL1),
                            sysreg::CURRENT_EL => Some(CpuState::OFF_CURRENT_EL),
                            sysreg::SP_EL0 => Some(CpuState::OFF_SP_EL0),
                            sysreg::SPSEL => Some(CpuState::OFF_SP_SEL),
                            sysreg::NZCV => Some(CpuState::OFF_NZCV),
                            sysreg::DAIF => Some(CpuState::OFF_DAIF),
                            sysreg::PAN => Some(CpuState::OFF_PAN),
                            sysreg::PAR_EL1 => Some(CpuState::OFF_PAR_EL1),
                            sysreg::ESR_EL1 => Some(CpuState::OFF_ESR_EL1),
                            sysreg::FAR_EL1 => Some(CpuState::OFF_FAR_EL1),
                            sysreg::ELR_EL1 => Some(CpuState::OFF_ELR_EL1),
                            sysreg::SPSR_EL1 => Some(CpuState::OFF_SPSR_EL1),
                            sysreg::ICC_PMR_EL1 => Some(CpuState::OFF_ICC_PMR_EL1),
                            sysreg::ICC_IGRPEN1_EL1 => Some(CpuState::OFF_ICC_IGRPEN1_EL1),
                            sysreg::APPLE_SPRR_PERM_EL1 => Some(CpuState::OFF_SPRR_PERM_EL1),
                            _ => None,
                        };
                        if let Some(off) = off {
                            asm.mov_rm(Reg64::Rax, Reg64::Rbx, off);
                            store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                        } else {
                            // Unknown sysreg read -> return 0 (fast compatibility stub)
                            asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                            store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                        }
                    }
                }
            }
            Insn::Msr { rt, sysreg: sr } => {
                if sr == sysreg::CNTV_TVAL_EL0 || sr == sysreg::CNTP_TVAL_EL0 {
                    let cval_off = if sr == sysreg::CNTP_TVAL_EL0 {
                        CpuState::OFF_CNTP_CVAL_EL0
                    } else {
                        CpuState::OFF_CNTV_CVAL_EL0
                    };
                    // CNT*_CVAL_EL0 = now + sign_extend_32(Xt)
                    asm.rdtscp();
                    asm.shl_ri(Reg64::Rdx, 32);
                    asm.or_rr(Reg64::Rax, Reg64::Rdx, true);
                    asm.shr_ri(Reg64::Rax, 7); // RAX = now (~24 MHz)
                    load_gpr(&mut asm, Reg64::Rcx, rt, false);
                    asm.shl_ri(Reg64::Rcx, 32);
                    asm.sar_ri(Reg64::Rcx, 32); // sign-extend 32-bit TVAL
                    asm.add_rr(Reg64::Rax, Reg64::Rcx, true);
                    asm.mov_mr(Reg64::Rbx, cval_off, Reg64::Rax);
                } else if sr == sysreg::SPSEL {
                    // Register-form `MSR SPSel, Xt`: swap banked SP_EL0 / SP_EL1 if bit 0 changes!
                    load_gpr(&mut asm, Reg64::Rax, rt, false);
                    asm.mov_ri64(Reg64::Rcx, 1);
                    asm.and_rr(Reg64::Rax, Reg64::Rcx, true); // RAX = new_sel (0 or 1)
                    asm.mov_rm(Reg64::Rdx, Reg64::Rbx, CpuState::OFF_SP_SEL);
                    asm.cmp_rr(Reg64::Rax, Reg64::Rdx, true);
                    let je_same = asm.jcc_rel8_placeholder(0x4); // JE -> unchanged
                    asm.mov_rm(Reg64::Rcx, Reg64::Rbx, CpuState::OFF_SP);
                    asm.test_rr(Reg64::Rax, Reg64::Rax, true);
                    let jnz_to_1 = asm.jcc_rel8_placeholder(0x5); // JNZ -> switching 0 -> 1
                    // Switching 1 -> 0: save SP into SP_EL1, load SP_EL0
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_SP_EL1, Reg64::Rcx);
                    asm.mov_rm(Reg64::Rdx, Reg64::Rbx, CpuState::OFF_SP_EL0);
                    let jmp_done = asm.jmp_rel8_placeholder();
                    // Switching 0 -> 1: save SP into SP_EL0, load SP_EL1
                    asm.patch_rel8_here(jnz_to_1);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_SP_EL0, Reg64::Rcx);
                    asm.mov_rm(Reg64::Rdx, Reg64::Rbx, CpuState::OFF_SP_EL1);
                    asm.patch_rel8_here(jmp_done);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_SP, Reg64::Rdx);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_SP_SEL, Reg64::Rax);
                    asm.patch_rel8_here(je_same);
                } else if sr == sysreg::NZCV {
                    load_gpr(&mut asm, Reg64::Rax, rt, false);
                    asm.mov_ri64(Reg64::Rcx, 0xF000_0000);
                    asm.and_rr(Reg64::Rax, Reg64::Rcx, true);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_NZCV, Reg64::Rax);
                } else {
                let off = match sr {
                    sysreg::TPIDR_EL0 => Some(CpuState::OFF_TPIDR_EL0),
                    sysreg::TPIDRRO_EL0 => Some(CpuState::OFF_TPIDRRO_EL0),
                    sysreg::TPIDR_EL1 => Some(CpuState::OFF_TPIDR_EL1),
                    sysreg::TTBR0_EL1 => Some(CpuState::OFF_TTBR0_EL1),
                    sysreg::TTBR1_EL1 => Some(CpuState::OFF_TTBR1_EL1),
                    sysreg::VBAR_EL1 => Some(CpuState::OFF_VBAR_EL1),
                    sysreg::SCTLR_EL1 => Some(CpuState::OFF_SCTLR_EL1),
                    sysreg::CPACR_EL1 => Some(CpuState::OFF_CPACR_EL1),
                    sysreg::TCR_EL1 => Some(CpuState::OFF_TCR_EL1),
                    sysreg::MAIR_EL1 => Some(CpuState::OFF_MAIR_EL1),
                    sysreg::SP_EL0 => Some(CpuState::OFF_SP_EL0),
                    sysreg::DAIF => Some(CpuState::OFF_DAIF),
                    sysreg::PAN => Some(CpuState::OFF_PAN),
                    sysreg::PAR_EL1 => Some(CpuState::OFF_PAR_EL1),
                    sysreg::ESR_EL1 => Some(CpuState::OFF_ESR_EL1),
                    sysreg::FAR_EL1 => Some(CpuState::OFF_FAR_EL1),
                    sysreg::ELR_EL1 => Some(CpuState::OFF_ELR_EL1),
                    sysreg::SPSR_EL1 => Some(CpuState::OFF_SPSR_EL1),
                    sysreg::CNTV_CTL_EL0 => Some(CpuState::OFF_CNTV_CTL_EL0),
                    sysreg::CNTV_CVAL_EL0 => Some(CpuState::OFF_CNTV_CVAL_EL0),
                    sysreg::CNTP_CTL_EL0 => Some(CpuState::OFF_CNTP_CTL_EL0),
                    sysreg::CNTP_CVAL_EL0 => Some(CpuState::OFF_CNTP_CVAL_EL0),
                    sysreg::ICC_PMR_EL1 => Some(CpuState::OFF_ICC_PMR_EL1),
                    sysreg::ICC_IGRPEN1_EL1 => Some(CpuState::OFF_ICC_IGRPEN1_EL1),
                    sysreg::APPLE_SPRR_PERM_EL1 => Some(CpuState::OFF_SPRR_PERM_EL1),
                    _ => None,
                };
                if let Some(off) = off {
                    load_gpr(&mut asm, Reg64::Rax, rt, false);
                    asm.mov_mr(Reg64::Rbx, off, Reg64::Rax);
                    if sr == sysreg::DAIF {
                        // If writing DAIF unmasks IRQ (bit 7 == 0) while an IRQ is pending,
                        // exit immediately so the monitor delivers it before re-masking.
                        asm.mov_ri64(Reg64::Rcx, 0x80);
                        asm.test_rr(Reg64::Rax, Reg64::Rcx, true);
                        let jnz_masked = asm.jcc_rel8_placeholder(0x5); // JNZ -> still masked
                        asm.mov_rm(Reg64::Rcx, Reg64::Rbx, CpuState::OFF_PENDING_SGI);
                        asm.mov_rm(Reg64::Rdx, Reg64::Rbx, CpuState::OFF_PENDING_SPI_HI);
                        asm.or_rr(Reg64::Rcx, Reg64::Rdx, true);
                        asm.test_rr(Reg64::Rcx, Reg64::Rcx, true);
                        let jz_no_irq = asm.jcc_rel8_placeholder(0x4); // JZ -> no pending IRQ
                        asm.mov_ri64(Reg64::Rax, next_pc);
                        asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                        asm.mov_ri64(Reg64::Rax, ExitReason::NextBlock as u64);
                        asm.pop(Reg64::Rbx);
                        asm.ret();
                        asm.patch_rel8_here(jz_no_irq);
                        asm.patch_rel8_here(jnz_masked);
                    }
                }
                }
                // Trap MMU-activating / page-table / GIC SGI writes to the Ring 0 monitor
                if matches!(
                    sr,
                    sysreg::TTBR0_EL1
                        | sysreg::TTBR1_EL1
                        | sysreg::SCTLR_EL1
                        | sysreg::ICC_SGI1R_EL1
                        | sysreg::ICC_EOIR1_EL1
                ) {
                    let arg = (sr as u64) | ((rt as u64) << 16) | (1 << 21);
                    asm.mov_ri64(Reg64::Rax, next_pc);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                    asm.mov_ri64(Reg64::Rax, arg);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXIT_ARG, Reg64::Rax);
                    exit_reason = ExitReason::SysReg;
                    terminated = true;
                    break;
                }
            }
            Insn::Movz { rd, imm16, shift, is_64 } => {
                let val = (imm16 as u64) << shift;
                asm.mov_ri64(Reg64::Rax, val);
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::Movn { rd, imm16, shift, is_64 } => {
                let val = !((imm16 as u64) << shift);
                asm.mov_ri64(Reg64::Rax, val);
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::Movk { rd, imm16, shift, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rd, false);
                let mask = !(0xFFFFu64 << shift);
                asm.mov_ri64(Reg64::Rcx, mask);
                asm.and_rr(Reg64::Rax, Reg64::Rcx, true);
                let bits = (imm16 as u64) << shift;
                asm.mov_ri64(Reg64::Rcx, bits);
                asm.or_rr(Reg64::Rax, Reg64::Rcx, true);
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::AddImm { rd, rn, imm, set_flags, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, true);
                asm.mov_ri64(Reg64::Rcx, imm);
                asm.add_rr(Reg64::Rax, Reg64::Rcx, is_64);
                if set_flags {
                    capture_nzcv(&mut asm, false);
                }
                store_gpr(&mut asm, rd, Reg64::Rax, !set_flags, is_64);
            }
            Insn::SubImm { rd, rn, imm, set_flags, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, true);
                asm.mov_ri64(Reg64::Rcx, imm);
                asm.sub_rr(Reg64::Rax, Reg64::Rcx, is_64);
                if set_flags {
                    capture_nzcv(&mut asm, true);
                }
                store_gpr(&mut asm, rd, Reg64::Rax, !set_flags, is_64);
            }
            Insn::AddReg { rd, rn, rm, shift, amount, set_flags, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                load_gpr(&mut asm, Reg64::Rcx, rm, false);
                emit_shift_imm(&mut asm, Reg64::Rcx, shift, amount, is_64, isa);
                asm.add_rr(Reg64::Rax, Reg64::Rcx, is_64);
                if set_flags {
                    capture_nzcv(&mut asm, false);
                }
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::SubReg { rd, rn, rm, shift, amount, set_flags, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                load_gpr(&mut asm, Reg64::Rcx, rm, false);
                emit_shift_imm(&mut asm, Reg64::Rcx, shift, amount, is_64, isa);
                asm.sub_rr(Reg64::Rax, Reg64::Rcx, is_64);
                if set_flags {
                    capture_nzcv(&mut asm, true);
                }
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::AddSubExt { rd, rn, rm, is_sub, set_flags, option, shift, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, true);
                load_gpr(&mut asm, Reg64::Rcx, rm, false);
                match option {
                    0b000 => { // UXTB
                        asm.mov_ri64(Reg64::Rdx, 0xFF);
                        asm.and_rr(Reg64::Rcx, Reg64::Rdx, true);
                    }
                    0b001 => { // UXTH
                        asm.mov_ri64(Reg64::Rdx, 0xFFFF);
                        asm.and_rr(Reg64::Rcx, Reg64::Rdx, true);
                    }
                    0b010 => asm.mov32_rr(Reg64::Rcx, Reg64::Rcx), // UXTW
                    0b100 => { // SXTB
                        asm.shl_ri(Reg64::Rcx, 56);
                        asm.sar_ri(Reg64::Rcx, 56);
                    }
                    0b101 => { // SXTH
                        asm.shl_ri(Reg64::Rcx, 48);
                        asm.sar_ri(Reg64::Rcx, 48);
                    }
                    0b110 => { // SXTW
                        asm.shl_ri(Reg64::Rcx, 32);
                        asm.sar_ri(Reg64::Rcx, 32);
                    }
                    _ => {} // UXTX / SXTX
                }
                if shift > 0 {
                    asm.shl_ri(Reg64::Rcx, shift);
                }
                if is_sub {
                    asm.sub_rr(Reg64::Rax, Reg64::Rcx, is_64);
                } else {
                    asm.add_rr(Reg64::Rax, Reg64::Rcx, is_64);
                }
                if set_flags {
                    capture_nzcv(&mut asm, is_sub);
                }
                store_gpr(&mut asm, rd, Reg64::Rax, !set_flags, is_64);
            }
            Insn::AdcSbc { rd, rn, rm, is_sub, set_flags, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                load_gpr(&mut asm, Reg64::Rcx, rm, false);
                asm.mov_rm(Reg64::Rdx, Reg64::Rbx, CpuState::OFF_NZCV);
                asm.bt_ri(Reg64::Rdx, 29); // CF = ARM64 C
                if is_sub {
                    asm.cmc(); // CF = !ARM64 C (borrow)
                    asm.sbb_rr(Reg64::Rax, Reg64::Rcx, is_64);
                } else {
                    asm.adc_rr(Reg64::Rax, Reg64::Rcx, is_64);
                }
                if set_flags {
                    capture_nzcv(&mut asm, is_sub);
                }
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::AndReg { rd, rn, rm, shift, amount, invert, set_flags, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                load_gpr(&mut asm, Reg64::Rcx, rm, false);
                emit_shift_imm(&mut asm, Reg64::Rcx, shift, amount, is_64, isa);
                if invert && isa.bmi1 {
                    asm.andn_rrr(Reg64::Rax, Reg64::Rcx, Reg64::Rax, is_64);
                } else {
                    if invert {
                        asm.not_r(Reg64::Rcx, is_64);
                    }
                    asm.and_rr(Reg64::Rax, Reg64::Rcx, is_64);
                }
                if set_flags {
                    capture_nzcv(&mut asm, false);
                }
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::OrrReg { rd, rn, rm, shift, amount, invert, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                load_gpr(&mut asm, Reg64::Rcx, rm, false);
                emit_shift_imm(&mut asm, Reg64::Rcx, shift, amount, is_64, isa);
                if invert {
                    asm.not_r(Reg64::Rcx, is_64);
                }
                asm.or_rr(Reg64::Rax, Reg64::Rcx, is_64);
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::EorReg { rd, rn, rm, shift, amount, invert, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                load_gpr(&mut asm, Reg64::Rcx, rm, false);
                emit_shift_imm(&mut asm, Reg64::Rcx, shift, amount, is_64, isa);
                if invert {
                    asm.not_r(Reg64::Rcx, is_64);
                }
                asm.xor_rr(Reg64::Rax, Reg64::Rcx, is_64);
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::Clz { rd, rn, is_64 } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, false);
                asm.lzcnt_rr(Reg64::Rax, Reg64::Rcx, is_64);
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::Cls { rd, rn, is_64 } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, false);
                asm.mov_rr(Reg64::Rdx, Reg64::Rcx);
                if !is_64 {
                    asm.shl_ri(Reg64::Rdx, 32);
                }
                asm.sar_ri(Reg64::Rdx, 63);
                asm.xor_rr(Reg64::Rcx, Reg64::Rdx, is_64);
                asm.lzcnt_rr(Reg64::Rax, Reg64::Rcx, is_64);
                asm.mov_ri64(Reg64::Rdx, 1);
                asm.sub_rr(Reg64::Rax, Reg64::Rdx, is_64);
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::Rev { rd, rn, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                asm.bswap_r(Reg64::Rax, is_64);
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::Rev32 { rd, rn } => {
                // Reverse bytes within each 32-bit word of a 64-bit register: ror64(x, 32) then bswap64
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                if isa.bmi2 {
                    asm.rorx_rri(Reg64::Rax, Reg64::Rax, 32, true);
                } else {
                    asm.ror_ri(Reg64::Rax, 32, true);
                }
                asm.bswap_r(Reg64::Rax, true);
                store_gpr(&mut asm, rd, Reg64::Rax, false, true);
            }
            Insn::Rev16 { rd, rn, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                asm.mov_rr(Reg64::Rcx, Reg64::Rax);
                asm.mov_ri64(Reg64::Rdx, 0x00FF_00FF_00FF_00FF);
                asm.and_rr(Reg64::Rax, Reg64::Rdx, is_64);
                asm.shl_ri(Reg64::Rax, 8);
                asm.shr_ri(Reg64::Rcx, 8);
                asm.and_rr(Reg64::Rcx, Reg64::Rdx, is_64);
                asm.or_rr(Reg64::Rax, Reg64::Rcx, is_64);
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::Rbit { rd, rn, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                asm.bswap_r(Reg64::Rax, is_64);
                if isa.gfni {
                    // Single-instruction GFNI bit-reversal within every byte via anti-diagonal matrix
                    asm.movq_xr(0, Reg64::Rax);
                    asm.mov_ri64(Reg64::Rcx, 0x8040_2010_0804_0201);
                    asm.movq_xr(1, Reg64::Rcx);
                    asm.gf2p8affineqb_xxi(0, 1, 0);
                    asm.movq_rx(Reg64::Rax, 0);
                } else {
                    // SWAR fallback: 3 parallel bit-swap steps (nibbles, pairs, bits)
                    for &(mask, shift) in &[
                        (0x0F0F_0F0F_0F0F_0F0Fu64, 4u8),
                        (0x3333_3333_3333_3333u64, 2u8),
                        (0x5555_5555_5555_5555u64, 1u8),
                    ] {
                        asm.mov_rr(Reg64::Rcx, Reg64::Rax);
                        asm.mov_ri64(Reg64::Rdx, mask);
                        asm.and_rr(Reg64::Rax, Reg64::Rdx, true);
                        asm.shl_ri(Reg64::Rax, shift);
                        asm.shr_ri(Reg64::Rcx, shift);
                        asm.and_rr(Reg64::Rcx, Reg64::Rdx, true);
                        asm.or_rr(Reg64::Rax, Reg64::Rcx, true);
                    }
                }
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::AndImm { rd, rn, imm, set_flags, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                asm.mov_ri64(Reg64::Rcx, imm);
                asm.and_rr(Reg64::Rax, Reg64::Rcx, is_64);
                if set_flags {
                    capture_nzcv(&mut asm, false);
                }
                store_gpr(&mut asm, rd, Reg64::Rax, !set_flags, is_64);
            }
            Insn::OrrImm { rd, rn, imm, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                asm.mov_ri64(Reg64::Rcx, imm);
                asm.or_rr(Reg64::Rax, Reg64::Rcx, is_64);
                store_gpr(&mut asm, rd, Reg64::Rax, true, is_64);
            }
            Insn::EorImm { rd, rn, imm, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                asm.mov_ri64(Reg64::Rcx, imm);
                asm.xor_rr(Reg64::Rax, Reg64::Rcx, is_64);
                store_gpr(&mut asm, rd, Reg64::Rax, true, is_64);
            }
            Insn::Sbfm { rd, rn, immr, imms, is_64 } => {
                let width: u8 = if is_64 { 64 } else { 32 };
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                if imms >= immr {
                    // ASR / SXTB / SXTH / SXTW / SBFX: sign-extend bits [imms : immr]
                    let shl = 63 - imms;
                    let sar = shl + immr;
                    if shl > 0 {
                        asm.shl_ri(Reg64::Rax, shl);
                    }
                    if sar > 0 {
                        asm.sar_ri(Reg64::Rax, sar);
                    }
                } else {
                    // SBFIZ: sign-extend low (imms + 1) bits then shift left by (width - immr)
                    let shl_sign = 63 - imms;
                    if shl_sign > 0 {
                        asm.shl_ri(Reg64::Rax, shl_sign);
                        asm.sar_ri(Reg64::Rax, shl_sign);
                    }
                    asm.shl_ri(Reg64::Rax, width - immr);
                }
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::Bfm { rd, rn, immr, imms, is_64 } => {
                let width: u8 = if is_64 { 64 } else { 32 };
                load_gpr(&mut asm, Reg64::Rax, rd, false); // dst
                load_gpr(&mut asm, Reg64::Rcx, rn, false); // src
                if imms >= immr {
                    // BFXIL: insert (src >> immr) & mask into low `bits` of dst
                    let bits = (imms - immr + 1) as u32;
                    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
                    if immr > 0 {
                        asm.shr_ri(Reg64::Rcx, immr);
                    }
                    asm.mov_ri64(Reg64::Rdx, mask);
                    asm.and_rr(Reg64::Rcx, Reg64::Rdx, true);
                    asm.mov_ri64(Reg64::Rdx, !mask);
                    asm.and_rr(Reg64::Rax, Reg64::Rdx, true);
                    asm.or_rr(Reg64::Rax, Reg64::Rcx, is_64);
                } else {
                    // BFI: insert (src & mask) << lsb into dst[lsb .. lsb + bits]
                    let lsb = (width - immr) as u32;
                    let bits = (imms + 1) as u32;
                    let raw_mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
                    let shifted_mask = raw_mask.wrapping_shl(lsb);
                    asm.mov_ri64(Reg64::Rdx, raw_mask);
                    asm.and_rr(Reg64::Rcx, Reg64::Rdx, true);
                    asm.shl_ri(Reg64::Rcx, lsb as u8);
                    asm.mov_ri64(Reg64::Rdx, !shifted_mask);
                    asm.and_rr(Reg64::Rax, Reg64::Rdx, true);
                    asm.or_rr(Reg64::Rax, Reg64::Rcx, is_64);
                }
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::ShiftVar { rd, rn, rm, op, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                load_gpr(&mut asm, Reg64::Rcx, rm, false);
                match op {
                    ShiftOp::Lsl if isa.bmi2 => asm.shlx_rrr(Reg64::Rax, Reg64::Rax, Reg64::Rcx, is_64),
                    ShiftOp::Lsr if isa.bmi2 => asm.shrx_rrr(Reg64::Rax, Reg64::Rax, Reg64::Rcx, is_64),
                    ShiftOp::Asr if isa.bmi2 => asm.sarx_rrr(Reg64::Rax, Reg64::Rax, Reg64::Rcx, is_64),
                    ShiftOp::Lsl => asm.shl_cl(Reg64::Rax, is_64),
                    ShiftOp::Lsr => asm.shr_cl(Reg64::Rax, is_64),
                    ShiftOp::Asr => asm.sar_cl(Reg64::Rax, is_64),
                    ShiftOp::Ror => asm.ror_cl(Reg64::Rax, is_64),
                }
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::Div { rd, rn, rm, signed, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                load_gpr(&mut asm, Reg64::Rcx, rm, false);
                // ARM64: divide by 0 returns 0 without trapping
                asm.test_rr(Reg64::Rcx, Reg64::Rcx, is_64);
                let jz_zero = asm.jcc_rel8_placeholder(0x4); // JZ
                let mut jmp_min_done: Option<usize> = None;
                if signed {
                    // ARM64: SDIV(INT_MIN, -1) returns INT_MIN without trapping (#DE)
                    asm.mov_ri64(Reg64::R8, if is_64 { u64::MAX } else { 0xFFFF_FFFF });
                    asm.cmp_rr(Reg64::Rcx, Reg64::R8, is_64);
                    let jne_normal = asm.jcc_rel8_placeholder(0x5); // JNE
                    asm.mov_ri64(Reg64::R9, if is_64 { 1u64 << 63 } else { 1u64 << 31 });
                    asm.cmp_rr(Reg64::Rax, Reg64::R9, is_64);
                    let je_min = asm.jcc_rel8_placeholder(0x4); // JE -> RAX already holds INT_MIN!
                    jmp_min_done = Some(je_min);
                    asm.patch_rel8_here(jne_normal);

                    asm.sign_ext_ax_dx(is_64);
                    asm.idiv_r(Reg64::Rcx, is_64);
                } else {
                    asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                    asm.div_r(Reg64::Rcx, is_64);
                }
                let jmp_done = asm.jmp_rel8_placeholder();
                asm.patch_rel8_here(jz_zero);
                asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                asm.patch_rel8_here(jmp_done);
                if let Some(j) = jmp_min_done {
                    asm.patch_rel8_here(j);
                }
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::CondSelect { rd, rn, rm, cond, op, is_64 } => {
                // R9 = true value (Rn), RAX = false value (op(Rm))
                load_gpr(&mut asm, Reg64::R9, rn, false);
                load_gpr(&mut asm, Reg64::Rax, rm, false);
                match op {
                    CselOp::Csel => {}
                    CselOp::Csinc => asm.inc_r(Reg64::Rax, is_64),
                    CselOp::Csinv => asm.not_r(Reg64::Rax, is_64),
                    CselOp::Csneg => asm.neg_r(Reg64::Rax, is_64),
                }
                emit_cond_select_rax_r9(&mut asm, cond);
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::Ccmp { rn, rm_or_imm, is_imm, is_cmn, cond, nzcv, is_64 } => {
                // Evaluate condition: RAX = 0 (false), R9 = 1 (true)
                asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                asm.mov_ri64(Reg64::R9, 1);
                emit_cond_select_rax_r9(&mut asm, cond);
                asm.test_rr(Reg64::Rax, Reg64::Rax, false);
                let jz_false = asm.jcc_rel8_placeholder(0x4); // JZ -> false branch

                // True branch: compare Rn with Rm/imm5 and capture NZCV
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                if is_imm {
                    asm.mov_ri64(Reg64::Rcx, rm_or_imm as u64);
                } else {
                    load_gpr(&mut asm, Reg64::Rcx, rm_or_imm, false);
                }
                if is_cmn {
                    asm.add_rr(Reg64::Rax, Reg64::Rcx, is_64);
                    capture_nzcv(&mut asm, false);
                } else {
                    asm.sub_rr(Reg64::Rax, Reg64::Rcx, is_64);
                    capture_nzcv(&mut asm, true);
                }
                let jmp_done = asm.jmp_rel8_placeholder();

                // False branch: write immediate nzcv << 28 into CpuState::nzcv
                asm.patch_rel8_here(jz_false);
                asm.mov_ri64(Reg64::Rax, ((nzcv & 0xF) as u64) << 28);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_NZCV, Reg64::Rax);
                asm.patch_rel8_here(jmp_done);
            }
            Insn::Extr { rd, rn, rm, lsb, is_64 } => {
                let width: u8 = if is_64 { 64 } else { 32 };
                if rn == rm {
                    // ROR #lsb
                    load_gpr(&mut asm, Reg64::Rax, rn, false);
                    if lsb > 0 {
                        if isa.bmi2 {
                            asm.rorx_rri(Reg64::Rax, Reg64::Rax, lsb, is_64);
                        } else {
                            asm.ror_ri(Reg64::Rax, lsb, is_64);
                        }
                    }
                    store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
                } else {
                    // (Rn << (width - lsb)) | (Rm >> lsb)
                    load_gpr(&mut asm, Reg64::Rax, rm, false);
                    if !is_64 {
                        asm.mov32_rr(Reg64::Rax, Reg64::Rax);
                    }
                    if lsb > 0 {
                        asm.shr_ri(Reg64::Rax, lsb);
                        load_gpr(&mut asm, Reg64::Rcx, rn, false);
                        asm.shl_ri(Reg64::Rcx, width - lsb);
                        asm.or_rr(Reg64::Rax, Reg64::Rcx, is_64);
                    }
                    store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
                }
            }
            Insn::Ubfm { rd, rn, immr, imms, is_64 } => {
                let width: u8 = if is_64 { 64 } else { 32 };
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                if !is_64 {
                    asm.mov32_rr(Reg64::Rax, Reg64::Rax);
                }
                if imms == width - 1 {
                    // LSR #immr
                    if immr > 0 {
                        asm.shr_ri(Reg64::Rax, immr);
                    }
                } else if imms + 1 == immr {
                    // LSL #(width - immr)
                    let shift = width - immr;
                    asm.shl_ri(Reg64::Rax, shift);
                } else if imms >= immr {
                    // UBFX #immr, #(imms - immr + 1)
                    if immr > 0 {
                        asm.shr_ri(Reg64::Rax, immr);
                    }
                    let bits = (imms - immr + 1) as u32;
                    if isa.bmi2 && bits > 32 && bits < 64 {
                        asm.mov_ri64(Reg64::Rcx, bits as u64);
                        asm.bzhi_rrr(Reg64::Rax, Reg64::Rax, Reg64::Rcx, true);
                    } else {
                        let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
                        asm.mov_ri64(Reg64::Rcx, mask);
                        asm.and_rr(Reg64::Rax, Reg64::Rcx, true);
                    }
                } else {
                    // General UBFIZ: mask low (imms+1) bits then shift left by (width - immr)
                    let bits = (imms + 1) as u32;
                    if isa.bmi2 && bits > 32 && bits < 64 {
                        asm.mov_ri64(Reg64::Rcx, bits as u64);
                        asm.bzhi_rrr(Reg64::Rax, Reg64::Rax, Reg64::Rcx, true);
                    } else {
                        let mask = (1u64 << bits) - 1;
                        asm.mov_ri64(Reg64::Rcx, mask);
                        asm.and_rr(Reg64::Rax, Reg64::Rcx, true);
                    }
                    asm.shl_ri(Reg64::Rax, width - immr);
                }
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::Madd { rd, rn, rm, ra, is_sub, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                load_gpr(&mut asm, Reg64::Rcx, rm, false);
                asm.imul_rr(Reg64::Rax, Reg64::Rcx, is_64);
                if is_sub {
                    load_gpr(&mut asm, Reg64::Rdx, ra, false);
                    asm.sub_rr(Reg64::Rdx, Reg64::Rax, is_64);
                    store_gpr(&mut asm, rd, Reg64::Rdx, false, is_64);
                } else {
                    if ra != 31 {
                        load_gpr(&mut asm, Reg64::Rdx, ra, false);
                        asm.add_rr(Reg64::Rax, Reg64::Rdx, is_64);
                    }
                    store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
                }
            }
            Insn::Maddl { rd, rn, rm, ra, signed, is_sub } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                load_gpr(&mut asm, Reg64::Rcx, rm, false);
                if signed {
                    asm.shl_ri(Reg64::Rax, 32);
                    asm.sar_ri(Reg64::Rax, 32);
                    asm.shl_ri(Reg64::Rcx, 32);
                    asm.sar_ri(Reg64::Rcx, 32);
                } else {
                    asm.mov32_rr(Reg64::Rax, Reg64::Rax);
                    asm.mov32_rr(Reg64::Rcx, Reg64::Rcx);
                }
                asm.imul_rr(Reg64::Rax, Reg64::Rcx, true);
                if is_sub {
                    load_gpr(&mut asm, Reg64::Rdx, ra, false);
                    asm.sub_rr(Reg64::Rdx, Reg64::Rax, true);
                    store_gpr(&mut asm, rd, Reg64::Rdx, false, true);
                } else {
                    if ra != 31 {
                        load_gpr(&mut asm, Reg64::Rdx, ra, false);
                        asm.add_rr(Reg64::Rax, Reg64::Rdx, true);
                    }
                    store_gpr(&mut asm, rd, Reg64::Rax, false, true);
                }
            }
            Insn::Mulh { rd, rn, rm, signed } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                load_gpr(&mut asm, Reg64::Rcx, rm, false);
                if signed {
                    asm.imul_r64(Reg64::Rcx);
                } else {
                    asm.mul_r64(Reg64::Rcx);
                }
                store_gpr(&mut asm, rd, Reg64::Rdx, false, true);
            }
            Insn::Adr { rd, imm } => {
                let target = cur_pc.wrapping_add_signed(imm);
                asm.mov_ri64(Reg64::Rax, target);
                store_gpr(&mut asm, rd, Reg64::Rax, false, true);
            }
            Insn::Adrp { rd, imm } => {
                let page_base = cur_pc & !0xFFF;
                let target = page_base.wrapping_add_signed(imm);
                asm.mov_ri64(Reg64::Rax, target);
                store_gpr(&mut asm, rd, Reg64::Rax, false, true);
            }
            Insn::LdrLit { rt, offset, size_bytes, signed } => {
                let addr = cur_pc.wrapping_add_signed(offset);
                asm.mov_ri64(Reg64::Rcx, addr);
                emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rcx, 0, size_bytes, signed);
                store_gpr(&mut asm, rt, Reg64::Rax, false, size_bytes == 8 || signed);
            }
            Insn::LdrUoff { rt, rn, offset, size_bytes, signed, target_64 } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rcx, offset as i32, size_bytes, signed);
                store_gpr(&mut asm, rt, Reg64::Rax, false, target_64);
            }
            Insn::StrUoff { rt, rn, offset, size_bytes } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                load_gpr(&mut asm, Reg64::Rax, rt, false);
                emit_store_mem(&mut asm, Reg64::Rcx, offset as i32, Reg64::Rax, size_bytes);
            }
            Insn::Ldra { rt, rn, simm, writeback } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                emit_pac_strip(&mut asm, Reg64::Rcx);
                if simm != 0 {
                    asm.mov_ri64(Reg64::Rdx, simm as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                }
                let mem_reg = emit_mem_base(&mut asm, Reg64::Rcx, rn, is_el0, writeback);
                emit_load_mem(&mut asm, Reg64::Rax, mem_reg, 0, 8, false);
                store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                if writeback {
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::Ldur { rt, rn, simm, size_bytes, signed, target_64 } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rcx, simm as i32, size_bytes, signed);
                store_gpr(&mut asm, rt, Reg64::Rax, false, target_64);
            }
            Insn::Stur { rt, rn, simm, size_bytes } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                load_gpr(&mut asm, Reg64::Rax, rt, false);
                emit_store_mem(&mut asm, Reg64::Rcx, simm as i32, Reg64::Rax, size_bytes);
            }
            Insn::LdrImmIdx { rt, rn, simm, size_bytes, pre_index, signed, target_64 } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                if pre_index {
                    asm.mov_ri64(Reg64::Rdx, simm as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                }
                let mem_reg = emit_mem_base(&mut asm, Reg64::Rcx, rn, is_el0, true);
                emit_load_mem(&mut asm, Reg64::Rax, mem_reg, 0, size_bytes, signed);
                if pre_index {
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
                store_gpr(&mut asm, rt, Reg64::Rax, false, target_64);
                if !pre_index {
                    asm.mov_ri64(Reg64::Rdx, simm as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::StrImmIdx { rt, rn, simm, size_bytes, pre_index } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                if pre_index {
                    asm.mov_ri64(Reg64::Rdx, simm as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                }
                let mem_reg = emit_mem_base(&mut asm, Reg64::Rcx, rn, is_el0, true);
                load_gpr(&mut asm, Reg64::Rax, rt, false);
                emit_store_mem(&mut asm, mem_reg, 0, Reg64::Rax, size_bytes);
                if pre_index {
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
                if !pre_index {
                    asm.mov_ri64(Reg64::Rdx, simm as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::LdrReg { rt, rn, rm, option, shift, size_bytes, signed, target_64 } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                load_gpr(&mut asm, Reg64::Rdx, rm, false);
                match option {
                    0b010 => asm.mov32_rr(Reg64::Rdx, Reg64::Rdx), // UXTW
                    0b110 => {
                        asm.shl_ri(Reg64::Rdx, 32);
                        asm.sar_ri(Reg64::Rdx, 32); // SXTW
                    }
                    _ => {} // LSL / UXTX / SXTX
                }
                if shift > 0 {
                    asm.shl_ri(Reg64::Rdx, shift);
                }
                asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rcx, 0, size_bytes, signed);
                store_gpr(&mut asm, rt, Reg64::Rax, false, target_64);
            }
            Insn::StrReg { rt, rn, rm, option, shift, size_bytes } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                load_gpr(&mut asm, Reg64::Rdx, rm, false);
                match option {
                    0b010 => asm.mov32_rr(Reg64::Rdx, Reg64::Rdx), // UXTW
                    0b110 => {
                        asm.shl_ri(Reg64::Rdx, 32);
                        asm.sar_ri(Reg64::Rdx, 32); // SXTW
                    }
                    _ => {}
                }
                if shift > 0 {
                    asm.shl_ri(Reg64::Rdx, shift);
                }
                asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                load_gpr(&mut asm, Reg64::Rax, rt, false);
                emit_store_mem(&mut asm, Reg64::Rcx, 0, Reg64::Rax, size_bytes);
            }
            Insn::Ldxr { rt, rn, size_bytes } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rcx, 0, size_bytes, false);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXCL_ADDR, Reg64::Rcx);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXCL_VAL, Reg64::Rax);
                store_gpr(&mut asm, rt, Reg64::Rax, false, size_bytes == 8);
            }
            Insn::Stxr { rs, rt, rn, size_bytes } => {
                // Verify exclusive reservation address matches Rn, then hardware-atomic LOCK CMPXCHG (1/2/4/8B)
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                asm.mov_rm(Reg64::R8, Reg64::Rbx, CpuState::OFF_EXCL_ADDR);
                asm.cmp_rr(Reg64::Rcx, Reg64::R8, true);
                let jne_fail = asm.jcc_rel8_placeholder(0x5); // JNE -> fail (status=1)

                load_gpr(&mut asm, Reg64::Rdx, rt, false);
                asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::OFF_EXCL_VAL);
                asm.lock_cmpxchg_mr_size(Reg64::Rcx, Reg64::Rdx, size_bytes);
                asm.setcc_r8(0x5, Reg64::R8); // SETNE (1 on fail, 0 on success)
                asm.movzx8_rr(Reg64::R8, Reg64::R8);
                // Clear reservation after attempt
                asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXCL_ADDR, Reg64::Rax);
                let jmp_done = asm.jmp_rel8_placeholder();

                asm.patch_rel8_here(jne_fail);
                asm.mov_ri64(Reg64::R8, 1);
                asm.patch_rel8_here(jmp_done);
                store_gpr(&mut asm, rs, Reg64::R8, false, false);
            }
            Insn::Ldxp { rt, rt2, rn, is_64 } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                if !is_64 {
                    emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rcx, 0, 8, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXCL_ADDR, Reg64::Rcx);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXCL_VAL, Reg64::Rax);
                    asm.mov_rr(Reg64::Rdx, Reg64::Rax);
                    asm.shr_ri(Reg64::Rdx, 32);
                    store_gpr(&mut asm, rt, Reg64::Rax, false, false);
                    store_gpr(&mut asm, rt2, Reg64::Rdx, false, false);
                } else {
                    emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rcx, 0, 8, false);
                    emit_load_mem(&mut asm, Reg64::Rdx, Reg64::Rcx, 8, 8, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXCL_ADDR, Reg64::Rcx);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXCL_VAL, Reg64::Rax);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXCL_VAL_HI, Reg64::Rdx);
                    store_gpr(&mut asm, rt, Reg64::Rax, false, true);
                    store_gpr(&mut asm, rt2, Reg64::Rdx, false, true);
                }
            }
            Insn::Stxp { rs, rt, rt2, rn, is_64 } => {
                if !is_64 {
                    load_gpr(&mut asm, Reg64::Rcx, rn, true);
                    emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                    asm.mov_rm(Reg64::R8, Reg64::Rbx, CpuState::OFF_EXCL_ADDR);
                    asm.cmp_rr(Reg64::Rcx, Reg64::R8, true);
                    let jne_fail = asm.jcc_rel8_placeholder(0x5);
                    asm.mov_ri64(Reg64::R10, 0xFFFF_FFFF);
                    load_gpr(&mut asm, Reg64::Rdx, rt, false);
                    asm.and_rr(Reg64::Rdx, Reg64::R10, true);
                    load_gpr(&mut asm, Reg64::R9, rt2, false);
                    asm.shl_ri(Reg64::R9, 32);
                    asm.or_rr(Reg64::Rdx, Reg64::R9, true);
                    asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::OFF_EXCL_VAL);
                    asm.lock_cmpxchg_mr(Reg64::Rcx, Reg64::Rdx, true);
                    asm.setcc_r8(0x5, Reg64::R8); // SETNE (1 on fail, 0 on success)
                    asm.movzx8_rr(Reg64::R8, Reg64::R8);
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXCL_ADDR, Reg64::Rax);
                    let jmp_done = asm.jmp_rel8_placeholder();
                    asm.patch_rel8_here(jne_fail);
                    asm.mov_ri64(Reg64::R8, 1);
                    asm.patch_rel8_here(jmp_done);
                    store_gpr(&mut asm, rs, Reg64::R8, false, false);
                } else {
                    load_gpr(&mut asm, Reg64::R8, rn, true);
                    emit_strip_tbi0_el0(&mut asm, Reg64::R8, rn, is_el0);
                    asm.mov_rm(Reg64::R9, Reg64::Rbx, CpuState::OFF_EXCL_ADDR);
                    asm.cmp_rr(Reg64::R8, Reg64::R9, true);
                    let jne_fail = asm.jcc_rel8_placeholder(0x5);
                    asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::OFF_EXCL_VAL);
                    asm.mov_rm(Reg64::Rdx, Reg64::Rbx, CpuState::OFF_EXCL_VAL_HI);
                    load_gpr(&mut asm, Reg64::R9, rt, false);
                    load_gpr(&mut asm, Reg64::Rcx, rt2, false);
                    // Save CpuState pointer (RBX) in RSI (no RSP change across #PF/#GP!)
                    asm.mov_rr(Reg64::Rsi, Reg64::Rbx);
                    asm.mov_rr(Reg64::Rbx, Reg64::R9);
                    asm.lock_cmpxchg16b_m(Reg64::R8);
                    asm.mov_rr(Reg64::Rbx, Reg64::Rsi);
                    asm.setcc_r8(0x5, Reg64::R8); // SETNE
                    asm.movzx8_rr(Reg64::R8, Reg64::R8);
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXCL_ADDR, Reg64::Rax);
                    let jmp_done = asm.jmp_rel8_placeholder();
                    asm.patch_rel8_here(jne_fail);
                    asm.mov_ri64(Reg64::R8, 1);
                    asm.patch_rel8_here(jmp_done);
                    store_gpr(&mut asm, rs, Reg64::R8, false, false);
                }
            }
            Insn::Cas { rs, rt, rn, size_bytes } => {
                // Hardware-atomic LSE Compare-and-Swap (1/2/4/8B) across all SMP cores
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                load_gpr(&mut asm, Reg64::Rax, rs, false);
                load_gpr(&mut asm, Reg64::Rdx, rt, false);
                asm.lock_cmpxchg_mr_size(Reg64::Rcx, Reg64::Rdx, size_bytes);
                if size_bytes == 1 {
                    asm.movzx8_rr(Reg64::Rax, Reg64::Rax);
                } else if size_bytes == 2 {
                    asm.mov_ri64(Reg64::R8, 0xFFFF);
                    asm.and_rr(Reg64::Rax, Reg64::R8, true);
                }
                store_gpr(&mut asm, rs, Reg64::Rax, false, size_bytes == 8);
            }
            Insn::Casp { rs, rt, rn, is_64 } => {
                // Hardware-atomic LSE Compare-and-Swap Pair:
                // - 32-bit pair (is_64=false): single 64-bit `LOCK CMPXCHG [rn], rdx`
                // - 64-bit pair (is_64=true):  single 128-bit `LOCK CMPXCHG16B [r8]`
                if !is_64 {
                    load_gpr(&mut asm, Reg64::Rcx, rn, true);
                    emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                    asm.mov_ri64(Reg64::R10, 0xFFFF_FFFF);
                    load_gpr(&mut asm, Reg64::Rax, rs, false);
                    asm.and_rr(Reg64::Rax, Reg64::R10, true); // zero-extend lo32
                    load_gpr(&mut asm, Reg64::R8, (rs + 1) & 31, false);
                    asm.shl_ri(Reg64::R8, 32);
                    asm.or_rr(Reg64::Rax, Reg64::R8, true);

                    load_gpr(&mut asm, Reg64::Rdx, rt, false);
                    asm.and_rr(Reg64::Rdx, Reg64::R10, true); // zero-extend lo32
                    load_gpr(&mut asm, Reg64::R9, (rt + 1) & 31, false);
                    asm.shl_ri(Reg64::R9, 32);
                    asm.or_rr(Reg64::Rdx, Reg64::R9, true);

                    asm.lock_cmpxchg_mr(Reg64::Rcx, Reg64::Rdx, true);
                    asm.mov_rr(Reg64::Rdx, Reg64::Rax);
                    asm.shr_ri(Reg64::Rdx, 32);
                    store_gpr(&mut asm, rs, Reg64::Rax, false, false);
                    store_gpr(&mut asm, (rs + 1) & 31, Reg64::Rdx, false, false);
                } else {
                    // Save CpuState pointer (RBX) across CMPXCHG16B (which uses RCX:RBX as desired value)
                    load_gpr(&mut asm, Reg64::R8, rn, true);
                    emit_strip_tbi0_el0(&mut asm, Reg64::R8, rn, is_el0);
                    load_gpr(&mut asm, Reg64::Rax, rs, false);
                    load_gpr(&mut asm, Reg64::Rdx, (rs + 1) & 31, false);
                    load_gpr(&mut asm, Reg64::R9, rt, false);
                    load_gpr(&mut asm, Reg64::Rcx, (rt + 1) & 31, false);
                    // Save CpuState pointer (RBX) in RSI (no RSP change across #PF/#GP!)
                    asm.mov_rr(Reg64::Rsi, Reg64::Rbx);
                    asm.mov_rr(Reg64::Rbx, Reg64::R9);
                    asm.lock_cmpxchg16b_m(Reg64::R8);
                    asm.mov_rr(Reg64::Rbx, Reg64::Rsi);
                    store_gpr(&mut asm, rs, Reg64::Rax, false, true);
                    store_gpr(&mut asm, (rs + 1) & 31, Reg64::Rdx, false, true);
                }
            }
            Insn::LdAtomic { rs, rt, rn, op, size_bytes } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                if op == AtomicOp::Add && (size_bytes == 4 || size_bytes == 8) {
                    load_gpr(&mut asm, Reg64::Rax, rs, false);
                    asm.lock_xadd_mr(Reg64::Rcx, Reg64::Rax, size_bytes == 8);
                    store_gpr(&mut asm, rt, Reg64::Rax, false, size_bytes == 8);
                } else {
                    // Hardware-atomic LOCK CMPXCHG retry loop for LDCLR/LDSET/LDEOR/LDADD(8/16)/LD*MAX/MIN
                    emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rcx, 0, size_bytes, false);
                    let loop_start = asm.len();
                    asm.mov_rr(Reg64::Rdx, Reg64::Rax);
                    load_gpr(&mut asm, Reg64::R8, rs, false);
                    match op {
                        AtomicOp::Add => asm.add_rr(Reg64::Rdx, Reg64::R8, true),
                        AtomicOp::Clr => {
                            asm.not_r(Reg64::R8, true);
                            asm.and_rr(Reg64::Rdx, Reg64::R8, true);
                        }
                        AtomicOp::Eor => asm.xor_rr(Reg64::Rdx, Reg64::R8, true),
                        AtomicOp::Set => asm.or_rr(Reg64::Rdx, Reg64::R8, true),
                        AtomicOp::Smax | AtomicOp::Smin | AtomicOp::Umax | AtomicOp::Umin => {
                            let is_64 = size_bytes == 8;
                            if size_bytes < 4 {
                                let shift = 64 - size_bytes * 8;
                                asm.shl_ri(Reg64::Rdx, shift);
                                asm.shl_ri(Reg64::R8, shift);
                                if matches!(op, AtomicOp::Smax | AtomicOp::Smin) {
                                    asm.sar_ri(Reg64::Rdx, shift);
                                    asm.sar_ri(Reg64::R8, shift);
                                } else {
                                    asm.shr_ri(Reg64::Rdx, shift);
                                    asm.shr_ri(Reg64::R8, shift);
                                }
                            }
                            asm.cmp_rr(Reg64::R8, Reg64::Rdx, is_64 || size_bytes < 4);
                            let cc = match op {
                                AtomicOp::Smax => 0xF, // CMOVG (R8 > Rdx)
                                AtomicOp::Smin => 0xC, // CMOVL (R8 < Rdx)
                                AtomicOp::Umax => 0x7, // CMOVA (R8 > Rdx)
                                _ => 0x2,              // CMOVB (R8 < Rdx)
                            };
                            asm.cmovcc_rr(cc, Reg64::Rdx, Reg64::R8);
                        }
                    }
                    asm.lock_cmpxchg_mr_size(Reg64::Rcx, Reg64::Rdx, size_bytes);
                    asm.jcc_rel8_to(0x5, loop_start); // JNE -> retry with updated RAX
                    if size_bytes == 1 {
                        asm.movzx8_rr(Reg64::Rax, Reg64::Rax);
                    } else if size_bytes == 2 {
                        asm.mov_ri64(Reg64::R8, 0xFFFF);
                        asm.and_rr(Reg64::Rax, Reg64::R8, true);
                    }
                    store_gpr(&mut asm, rt, Reg64::Rax, false, size_bytes == 8);
                }
            }
            Insn::Swp { rs, rt, rn, size_bytes } => {
                // LSE atomic swap -> single native `xchg` (8/16/32/64-bit)!
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                load_gpr(&mut asm, Reg64::Rax, rs, false);
                asm.xchg_mr_size(Reg64::Rcx, Reg64::Rax, size_bytes);
                if size_bytes == 1 {
                    asm.movzx8_rr(Reg64::Rax, Reg64::Rax);
                } else if size_bytes == 2 {
                    asm.mov_ri64(Reg64::Rdx, 0xFFFF);
                    asm.and_rr(Reg64::Rax, Reg64::Rdx, true);
                }
                store_gpr(&mut asm, rt, Reg64::Rax, false, size_bytes == 8);
            }
            Insn::VecBitImm { vd, imm64, is_128, is_bic } => {
                let mask = if is_bic { !imm64 } else { imm64 };
                asm.mov_ri64(Reg64::Rcx, mask);
                asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vd));
                if is_bic {
                    asm.and_rr(Reg64::Rax, Reg64::Rcx, true);
                } else {
                    asm.or_rr(Reg64::Rax, Reg64::Rcx, true);
                }
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                if is_128 {
                    asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vd) + 8);
                    if is_bic {
                        asm.and_rr(Reg64::Rax, Reg64::Rcx, true);
                    } else {
                        asm.or_rr(Reg64::Rax, Reg64::Rcx, true);
                    }
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                } else {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::Movi2d { vd, lo64, hi64 } => {
                if lo64 == 0 && hi64 == 0 {
                    asm.pxor_xx(0, 0);
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                } else {
                    asm.mov_ri64(Reg64::Rax, lo64);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                    if hi64 == lo64 {
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                    } else {
                        asm.mov_ri64(Reg64::Rdx, hi64);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
                    }
                }
            }
            Insn::DupGpr { vd, rn, size_bytes, is_128 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                match size_bytes {
                    1 => {
                        asm.movzx8_rr(Reg64::Rax, Reg64::Rax);
                        asm.mov_ri64(Reg64::Rcx, 0x0101_0101_0101_0101);
                        asm.imul_rr(Reg64::Rax, Reg64::Rcx, true);
                    }
                    2 => {
                        asm.mov_ri64(Reg64::Rcx, 0xFFFF);
                        asm.and_rr(Reg64::Rax, Reg64::Rcx, true);
                        asm.mov_ri64(Reg64::Rcx, 0x0001_0001_0001_0001);
                        asm.imul_rr(Reg64::Rax, Reg64::Rcx, true);
                    }
                    4 => {
                        asm.mov32_rr(Reg64::Rax, Reg64::Rax);
                        asm.mov_rr(Reg64::Rcx, Reg64::Rax);
                        asm.shl_ri(Reg64::Rcx, 32);
                        asm.or_rr(Reg64::Rax, Reg64::Rcx, true);
                    }
                    _ => {}
                }
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                if is_128 {
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                } else {
                    asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
                }
            }
            Insn::DupElem { vd, vn, elem_bytes, index, is_128, scalar } => {
                let src_off = (index as i32) * (elem_bytes as i32);
                emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + src_off, elem_bytes, false);
                if !scalar {
                    match elem_bytes {
                        1 => {
                            asm.mov_ri64(Reg64::Rcx, 0x0101_0101_0101_0101);
                            asm.imul_rr(Reg64::Rax, Reg64::Rcx, true);
                        }
                        2 => {
                            asm.mov_ri64(Reg64::Rcx, 0x0001_0001_0001_0001);
                            asm.imul_rr(Reg64::Rax, Reg64::Rcx, true);
                        }
                        4 => {
                            asm.mov_rr(Reg64::Rcx, Reg64::Rax);
                            asm.shl_ri(Reg64::Rcx, 32);
                            asm.or_rr(Reg64::Rax, Reg64::Rcx, true);
                        }
                        _ => {}
                    }
                }
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                if is_128 {
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                } else {
                    asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
                }
            }
            Insn::EorQ { vd, vn, vm, is_128 } => {
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vm));
                asm.pxor_xx(0, 1);
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                if !is_128 {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::VecMinMax { vd, vn, vm, elem_bytes, is_128, signed, is_max } => {
                // Fast SSE2/SSE4.1 packed integer min/max (1/2/4-byte signed & unsigned lanes)
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vm));
                match (elem_bytes, signed, is_max) {
                    (1, false, false) => asm.sse2_xx(0xDA, 0, 1),    // pminub
                    (1, false, true) => asm.sse2_xx(0xDE, 0, 1),     // pmaxub
                    (1, true, false) => asm.sse41_38_xx(0x38, 0, 1), // pminsb
                    (1, true, true) => asm.sse41_38_xx(0x3C, 0, 1),  // pmaxsb
                    (2, true, false) => asm.sse2_xx(0xEA, 0, 1),     // pminsw
                    (2, true, true) => asm.sse2_xx(0xEE, 0, 1),      // pmaxsw
                    (2, false, false) => asm.sse41_38_xx(0x3A, 0, 1), // pminuw
                    (2, false, true) => asm.sse41_38_xx(0x3E, 0, 1),  // pmaxuw
                    (4, true, false) => asm.sse41_38_xx(0x39, 0, 1),  // pminsd
                    (4, true, true) => asm.sse41_38_xx(0x3D, 0, 1),   // pmaxsd
                    (4, false, false) => asm.sse41_38_xx(0x3B, 0, 1), // pminud
                    (4, false, true) => asm.sse41_38_xx(0x3F, 0, 1),  // pmaxud
                    _ => unreachable!(),
                }
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                if !is_128 {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::VecRev { vd, vn, elem_bytes, container_bytes, is_128 } => {
                // Reverse `elem_bytes` elements inside each `container_bytes` chunk via 16B stack temp
                let reg_bytes = if is_128 { 16i32 } else { 8i32 };
                let cb = container_bytes as i32;
                let eb = elem_bytes as i32;
                let per_chunk = cb / eb;
                asm.mov_ri64(Reg64::Rdx, 16);
                asm.sub_rr(Reg64::Rsp, Reg64::Rdx, true);
                let mut base = 0i32;
                while base < reg_bytes {
                    for i in 0..per_chunk {
                        let src_off = base + (per_chunk - 1 - i) * eb;
                        let dst_off = base + i * eb;
                        emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + src_off, elem_bytes, false);
                        emit_store_mem(&mut asm, Reg64::Rsp, dst_off, Reg64::Rax, elem_bytes);
                    }
                    base += cb;
                }
                if is_128 {
                    asm.movdqu_xm(0, Reg64::Rsp, 0);
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                } else {
                    asm.mov_rm(Reg64::Rax, Reg64::Rsp, 0);
                    asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
                }
                asm.mov_ri64(Reg64::Rdx, 16);
                asm.add_rr(Reg64::Rsp, Reg64::Rdx, true);
            }
            Insn::CryptoSha { op, vd, vn, vm } => {
                if isa.sha_ni && matches!(op, 0 | 1 | 2 | 6 | 7 | 8 | 9) {
                    match op {
                        0 | 1 | 2 => {
                            // Inline SHA-NI for SHA1C (0), SHA1P (1), SHA1M (2).
                            // Intel `sha1rnds4` adds round constant K_t per lane, while ARM64
                            // `SHA1C/P/M` expects K_t to already be folded into Vm; subtract K_t first.
                            let k: u64 = match op {
                                0 => 0x5A82_7999_5A82_7999,
                                1 => 0x6ED9_EBA1_6ED9_EBA1,
                                _ => 0x8F1B_BCDC_8F1B_BCDC,
                            };
                            asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vd));
                            asm.pshufd_xxi(0, 0, 0x1B); // [D, C, B, A]
                            asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vm));
                            asm.pshufd_xxi(1, 1, 0x1B); // [W3, W2, W1, W0]
                            asm.mov_ri64(Reg64::Rax, k);
                            asm.movq_xr(3, Reg64::Rax);
                            asm.punpcklqdq_xx(3, 3);    // [K, K, K, K]
                            asm.psubd_xx(1, 3);         // cancel K_t added by sha1rnds4
                            asm.movdqu_xm(2, Reg64::Rbx, CpuState::vreg_offset(vn));
                            asm.pslldq_xi(2, 12);       // [0, 0, 0, E]
                            asm.paddd_xx(1, 2);         // [W3-K, W2-K, W1-K, W0-K+E]
                            asm.sha1rnds4_xxi(0, 1, op);
                            asm.pshufd_xxi(0, 0, 0x1B);
                            asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                        }
                        6 | 7 => {
                            // Inline SHA-NI for SHA256H (6) and SHA256H2 (7)
                            let (x_reg, y_reg) = if op == 6 { (vd, vn) } else { (vn, vd) };
                            asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(x_reg)); // [a,b,c,d]
                            asm.movdqu_xm(2, Reg64::Rbx, CpuState::vreg_offset(y_reg)); // [e,f,g,h]
                            asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vm));    // [wk0..3]
                            asm.movdqa_xx(3, 2);
                            asm.shufps_xxi(3, 1, 0x11); // [f, e, b, a]
                            asm.movdqa_xx(4, 2);
                            asm.shufps_xxi(4, 1, 0xBB); // [h, g, d, c]
                            asm.sha_38_xx(0xCB, 4, 3);  // sha256rnds2 xmm4, xmm3, <xmm0>
                            asm.pshufd_xxi(0, 0, 0x0E); // low dwords = [wk2, wk3]
                            asm.sha_38_xx(0xCB, 3, 4);  // sha256rnds2 xmm3, xmm4, <xmm0>
                            asm.shufps_xxi(3, 4, if op == 6 { 0xBB } else { 0x11 });
                            asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 3);
                        }
                        8 => {
                            // Inline SHA-NI for SHA256SU0 -> sha256msg1
                            asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vd));
                            asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vn));
                            asm.sha_38_xx(0xCC, 0, 1);
                            asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                        }
                        _ => {
                            // Inline SHA-NI for SHA256SU1 -> palignr + paddd + sha256msg2
                            asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vd));
                            asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vn));
                            asm.movdqu_xm(2, Reg64::Rbx, CpuState::vreg_offset(vm));
                            asm.movdqa_xx(3, 2);
                            asm.palignr_xxi(3, 1, 4); // [n1, n2, n3, m0]
                            asm.paddd_xx(0, 3);
                            asm.sha_38_xx(0xCD, 0, 2);
                            asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                        }
                    }
                } else {
                    let packed = (op as u64)
                        | ((vd as u64) << 8)
                        | ((vn as u64) << 16)
                        | ((vm as u64) << 24);
                    asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                    asm.mov_ri64(Reg64::Rsi, packed);
                    asm.mov_ri64(Reg64::Rax, crate::crypto::exec_crypto_sha as *const () as u64);
                    asm.call_r(Reg64::Rax);
                }
            }
            Insn::Eor3 { vd, vn, vm, va } => {
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vm));
                asm.pxor_xx(0, 1);
                asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(va));
                asm.pxor_xx(0, 1);
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
            }
            Insn::Bcax { vd, vn, vm, va } => {
                // Vd = Vn ^ (Vm & ~Va); pandn xmm0, xmm1 => (~xmm0) & xmm1
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(va));
                asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vm));
                asm.pandn_xx(0, 1);
                asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.pxor_xx(0, 1);
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
            }
            Insn::Rax1 { vd, vn, vm } => {
                for half in [0i32, 8] {
                    asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + half);
                    asm.mov_rm(Reg64::Rcx, Reg64::Rbx, CpuState::vreg_offset(vm) + half);
                    asm.mov_rr(Reg64::Rdx, Reg64::Rcx);
                    asm.shl_ri(Reg64::Rcx, 1);
                    asm.shr_ri(Reg64::Rdx, 63);
                    asm.or_rr(Reg64::Rcx, Reg64::Rdx, true);
                    asm.xor_rr(Reg64::Rax, Reg64::Rcx, true);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + half, Reg64::Rax);
                }
            }
            Insn::Xar { vd, vn, vm, imm6 } => {
                for half in [0i32, 8] {
                    asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + half);
                    asm.mov_rm(Reg64::Rcx, Reg64::Rbx, CpuState::vreg_offset(vm) + half);
                    asm.xor_rr(Reg64::Rax, Reg64::Rcx, true);
                    if imm6 != 0 {
                        if isa.bmi2 {
                            asm.rorx_rri(Reg64::Rax, Reg64::Rax, imm6, true);
                        } else {
                            asm.ror_ri(Reg64::Rax, imm6, true);
                        }
                    }
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + half, Reg64::Rax);
                }
            }
            Insn::CryptoAes { op, vd, vn, vm } => {
                if op <= 3 && isa.aesni {
                    match op {
                        0 => {
                            // AESE: aesenclast(Vd ^ Vn, 0)
                            asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vd));
                            asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vn));
                            asm.pxor_xx(0, 1);
                            asm.pxor_xx(2, 2);
                            asm.aes_xx(0xDD, 0, 2);
                            asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                        }
                        1 => {
                            // AESD: aesdeclast(Vd ^ Vn, 0)
                            asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vd));
                            asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vn));
                            asm.pxor_xx(0, 1);
                            asm.pxor_xx(2, 2);
                            asm.aes_xx(0xDF, 0, 2);
                            asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                        }
                        2 => {
                            // AESMC: MixColumns(Vn) = aesenc(aesdeclast(Vn, 0), 0)
                            asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                            asm.pxor_xx(2, 2);
                            asm.aes_xx(0xDF, 0, 2);
                            asm.aes_xx(0xDC, 0, 2);
                            asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                        }
                        _ => {
                            // AESIMC: InvMixColumns(Vn) = aesimc(Vn)
                            asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vn));
                            asm.aes_xx(0xDB, 0, 1);
                            asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                        }
                    }
                } else if op >= 4 && isa.pclmulqdq {
                    // PMULL (4, imm=0x00) / PMULL2 (5, imm=0x11)
                    asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                    asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vm));
                    asm.pclmulqdq_xxi(0, 1, if op == 5 { 0x11 } else { 0x00 });
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                } else {
                    let packed = (op as u64)
                        | ((vd as u64) << 8)
                        | ((vn as u64) << 16)
                        | ((vm as u64) << 24);
                    asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                    asm.mov_ri64(Reg64::Rsi, packed);
                    asm.mov_ri64(Reg64::Rax, crate::crypto::exec_crypto_aes as *const () as u64);
                    asm.call_r(Reg64::Rax);
                }
            }
            Insn::ScalarFp { packed } => {
                let kind = (packed & 0xFF) as u8;
                let rd = ((packed >> 8) & 0x1F) as u8;
                let rn = ((packed >> 16) & 0x1F) as u8;
                let rm = ((packed >> 24) & 0x1F) as u8;
                let sub = ((packed >> 32) & 0xFF) as u8;
                let ra = ((packed >> 40) & 0x1F) as u8;
                let flags = ((packed >> 48) & 0xFF) as u8;
                let is_64_fp = (flags & 2) != 0;
                let is_f16 = (flags & 8) != 0;
                if !is_f16 && kind == 3 && sub <= 3 {
                    let op2 = match sub {
                        0 => 0x59, // mul
                        1 => 0x5E, // div
                        2 => 0x58, // add
                        _ => 0x5C, // sub
                    };
                    asm.movs_xm(is_64_fp, 0, Reg64::Rbx, CpuState::vreg_offset(rn));
                    asm.movs_xm(is_64_fp, 1, Reg64::Rbx, CpuState::vreg_offset(rm));
                    asm.sses_xx(is_64_fp, op2, 0, 1);
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(rd), 0);
                } else if !is_f16 && kind == 4 && sub == 1 {
                    // FABS S/D inline
                    if is_64_fp {
                        asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(rn));
                        asm.mov_ri64(Reg64::Rcx, 0x7FFF_FFFF_FFFF_FFFF);
                        asm.and_rr(Reg64::Rax, Reg64::Rcx, true);
                    } else {
                        asm.mov32_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(rn));
                        asm.mov_ri64(Reg64::Rcx, 0x7FFF_FFFF);
                        asm.and_rr(Reg64::Rax, Reg64::Rcx, false);
                    }
                    asm.xor_rr(Reg64::Rcx, Reg64::Rcx, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(rd), Reg64::Rax);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(rd) + 8, Reg64::Rcx);
                } else if !is_f16 && kind == 4 && sub == 2 {
                    // FNEG S/D inline
                    if is_64_fp {
                        asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(rn));
                        asm.mov_ri64(Reg64::Rcx, 0x8000_0000_0000_0000);
                        asm.xor_rr(Reg64::Rax, Reg64::Rcx, true);
                    } else {
                        asm.mov32_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(rn));
                        asm.mov_ri64(Reg64::Rcx, 0x8000_0000);
                        asm.xor_rr(Reg64::Rax, Reg64::Rcx, false);
                    }
                    asm.xor_rr(Reg64::Rcx, Reg64::Rcx, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(rd), Reg64::Rax);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(rd) + 8, Reg64::Rcx);
                } else if !is_f16 && kind == 4 && sub == 3 {
                    asm.movs_xm(is_64_fp, 0, Reg64::Rbx, CpuState::vreg_offset(rn));
                    asm.sses_xx(is_64_fp, 0x51, 0, 0); // sqrt
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(rd), 0);
                } else if !is_f16 && kind == 4 && (sub == 4 || sub == 5) {
                    // FCVT Dd, Sn (sub=4) or FCVT Sd, Dn (sub=5)
                    let from_64 = sub == 5;
                    asm.movs_xm(from_64, 0, Reg64::Rbx, CpuState::vreg_offset(rn));
                    asm.pxor_xx(1, 1);
                    asm.cvts_xx(from_64, 1, 0);
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(rd), 1);
                } else if !is_f16 && kind == 5 && isa.fma {
                    // Single-rounding FMA3 for FMADD(0), FMSUB(1), FNMADD(2), FNMSUB(3)
                    asm.movs_xm(is_64_fp, 0, Reg64::Rbx, CpuState::vreg_offset(rn));
                    asm.movs_xm(is_64_fp, 1, Reg64::Rbx, CpuState::vreg_offset(rm));
                    asm.movs_xm(is_64_fp, 2, Reg64::Rbx, CpuState::vreg_offset(ra));
                    let op = match sub {
                        0 => 0xA9, // VFMADD213SS/SD:  +(m*n) + a
                        1 => 0xAD, // VFNMADD213SS/SD: -(m*n) + a
                        2 => 0xAF, // VFNMSUB213SS/SD: -(m*n) - a
                        _ => 0xAB, // VFMSUB213SS/SD:  +(m*n) - a
                    };
                    asm.vfma213s_xxx(op, is_64_fp, 0, 1, 2);
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(rd), 0);
                } else if !is_f16 && kind == 5 && sub <= 1 {
                    // FMADD (0: a + n*m) / FMSUB (1: a - n*m) inline SSE2 fallback
                    asm.movs_xm(is_64_fp, 0, Reg64::Rbx, CpuState::vreg_offset(rn));
                    asm.movs_xm(is_64_fp, 1, Reg64::Rbx, CpuState::vreg_offset(rm));
                    asm.sses_xx(is_64_fp, 0x59, 0, 1); // n * m
                    asm.movs_xm(is_64_fp, 2, Reg64::Rbx, CpuState::vreg_offset(ra));
                    if sub == 0 {
                        asm.sses_xx(is_64_fp, 0x58, 2, 0); // a + n * m
                    } else {
                        asm.sses_xx(is_64_fp, 0x5C, 2, 0); // a - n * m
                    }
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(rd), 2);
                } else if !is_f16 && kind == 6 {
                    // FCMP / FCMPE branchless inline SSE2 (`ucomiss`/`ucomisd` -> ARM64 NZCV)
                    asm.movs_xm(is_64_fp, 0, Reg64::Rbx, CpuState::vreg_offset(rn));
                    if (flags & 1) != 0 {
                        asm.pxor_xx(1, 1);
                    } else {
                        asm.movs_xm(is_64_fp, 1, Reg64::Rbx, CpuState::vreg_offset(rm));
                    }
                    asm.ucomis_xx(is_64_fp, 0, 1);
                    asm.mov_ri64(Reg64::Rax, 0x2000_0000); // greater: C=1
                    asm.mov_ri64(Reg64::Rcx, 0x8000_0000); // less: N=1
                    asm.cmovcc_rr(0x2, Reg64::Rax, Reg64::Rcx); // CMOVB (CF=1)
                    asm.mov_ri64(Reg64::Rcx, 0x6000_0000); // equal: Z=1, C=1
                    asm.cmovcc_rr(0x4, Reg64::Rax, Reg64::Rcx); // CMOVE (ZF=1)
                    asm.mov_ri64(Reg64::Rcx, 0x3000_0000); // unordered (NaN): C=1, V=1
                    asm.cmovcc_rr(0xA, Reg64::Rax, Reg64::Rcx); // CMOVP (PF=1)
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_NZCV, Reg64::Rax);
                } else {
                    asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                    asm.mov_ri64(Reg64::Rsi, packed);
                    asm.mov_ri64(Reg64::Rax, crate::fp::exec_scalar_fp as *const () as u64);
                    asm.call_r(Reg64::Rax);
                }
            }
            Insn::VecFpCvt { vd, vn, is_64, is_128, to_int, unsigned, fbits, scalar, is_f16 } => {
                let packed = (vd as u64)
                    | ((vn as u64) << 8)
                    | (u64::from(is_64) << 16)
                    | (u64::from(is_128) << 17)
                    | (u64::from(to_int) << 18)
                    | (u64::from(unsigned) << 19)
                    | (u64::from(scalar) << 20)
                    | (u64::from(is_f16) << 21)
                    | ((fbits as u64) << 24);
                asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                asm.mov_ri64(Reg64::Rsi, packed);
                asm.mov_ri64(Reg64::Rax, crate::fp::exec_vec_fp_cvt as *const () as u64);
                asm.call_r(Reg64::Rax);
            }
            Insn::VecFpThreeSame { vd, vn, vm, is_64, is_128, op } => {
                let is_scalar_or_f16 = (op & 0xC0) != 0;
                let base_op = op & 0x3F;
                if !is_scalar_or_f16 && base_op <= 5 {
                    // Fast inline SSE2 packed FP: FADD(0), FSUB(1), FMUL(2), FDIV(3), FMLA(4), FMLS(5)
                    asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                    asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vm));
                    match base_op {
                        0 => asm.sse_fp_xx(is_64, 0x58, 0, 1), // addps / addpd
                        1 => asm.sse_fp_xx(is_64, 0x5C, 0, 1), // subps / subpd
                        2 => asm.sse_fp_xx(is_64, 0x59, 0, 1), // mulps / mulpd
                        3 => asm.sse_fp_xx(is_64, 0x5E, 0, 1), // divps / divpd
                        4 => {
                            asm.movdqu_xm(2, Reg64::Rbx, CpuState::vreg_offset(vd));
                            if isa.fma {
                                asm.vfma213p_xxx(0xA8, is_64, 0, 1, 2); // VFMADD213PS/PD: d + a * b
                            } else {
                                asm.sse_fp_xx(is_64, 0x59, 0, 1); // a * b
                                asm.sse_fp_xx(is_64, 0x58, 0, 2); // d + a * b
                            }
                        }
                        _ => {
                            asm.movdqu_xm(2, Reg64::Rbx, CpuState::vreg_offset(vd));
                            if isa.fma {
                                asm.vfma213p_xxx(0xAC, is_64, 0, 1, 2); // VFNMADD213PS/PD: d - a * b
                            } else {
                                asm.sse_fp_xx(is_64, 0x59, 0, 1); // a * b
                                asm.sse_fp_xx(is_64, 0x5C, 2, 0); // d - a * b
                                asm.movdqa_xx(0, 2);
                            }
                        }
                    }
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                    if !is_128 && !is_64 {
                        asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                    }
                } else {
                    let packed = (vd as u64)
                        | ((vn as u64) << 8)
                        | ((vm as u64) << 16)
                        | ((op as u64) << 24)
                        | (u64::from(is_64) << 32)
                        | (u64::from(is_128) << 33);
                    asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                    asm.mov_ri64(Reg64::Rsi, packed);
                    asm.mov_ri64(Reg64::Rax, crate::fp::exec_vec_fp_three_same as *const () as u64);
                    asm.call_r(Reg64::Rax);
                }
            }
            Insn::VecFpTwoReg { vd, vn, is_64, is_128, op } => {
                let is_scalar = (op & 0x80) != 0;
                let base_op = op & 0x7F;
                if !is_scalar && base_op == 1 {
                    // Fast inline SSE2 packed FSQRT (sqrtps / sqrtpd)
                    asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                    asm.sse_fp_xx(is_64, 0x51, 0, 0);
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                    if !is_128 && !is_64 {
                        asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                    }
                } else {
                    let packed = (vd as u64)
                        | ((vn as u64) << 8)
                        | ((op as u64) << 16)
                        | (u64::from(is_64) << 24)
                        | (u64::from(is_128) << 25);
                    asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                    asm.mov_ri64(Reg64::Rsi, packed);
                    asm.mov_ri64(Reg64::Rax, crate::fp::exec_vec_fp_two_reg as *const () as u64);
                    asm.call_r(Reg64::Rax);
                }
            }
            Insn::VecFpAcross { vd, vn, is_64, is_128, op } => {
                let packed = (vd as u64)
                    | ((vn as u64) << 8)
                    | ((op as u64) << 16)
                    | (u64::from(is_64) << 24)
                    | (u64::from(is_128) << 25);
                asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                asm.mov_ri64(Reg64::Rsi, packed);
                asm.mov_ri64(Reg64::Rax, crate::fp::exec_vec_fp_across as *const () as u64);
                asm.call_r(Reg64::Rax);
            }
            Insn::VecIntMisc { vd, vn, vm, elem_bytes, is_128, op } => {
                let packed = (vd as u64)
                    | ((vn as u64) << 8)
                    | ((vm as u64) << 16)
                    | ((op as u64) << 24)
                    | ((elem_bytes as u64) << 32)
                    | (u64::from(is_128) << 40);
                asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                asm.mov_ri64(Reg64::Rsi, packed);
                asm.mov_ri64(Reg64::Rax, crate::fp::exec_vec_int_misc as *const () as u64);
                asm.call_r(Reg64::Rax);
            }
            Insn::VecShrn { vd, vn, dst_bytes, shift, high, round, sat_mode } => {
                let packed = (vd as u64)
                    | ((vn as u64) << 8)
                    | ((dst_bytes as u64) << 16)
                    | ((shift as u64) << 24)
                    | (u64::from(high) << 32)
                    | (u64::from(round) << 33)
                    | ((sat_mode as u64) << 34);
                asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                asm.mov_ri64(Reg64::Rsi, packed);
                asm.mov_ri64(Reg64::Rax, crate::fp::exec_vec_shrn as *const () as u64);
                asm.call_r(Reg64::Rax);
            }
            Insn::VecShll { vd, vn, src_bytes, shift, high, unsigned } => {
                let packed = (vd as u64)
                    | ((vn as u64) << 8)
                    | ((src_bytes as u64) << 16)
                    | ((shift as u64) << 24)
                    | (u64::from(high) << 32)
                    | (u64::from(unsigned) << 33);
                asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                asm.mov_ri64(Reg64::Rsi, packed);
                asm.mov_ri64(Reg64::Rax, crate::fp::exec_vec_shll as *const () as u64);
                asm.call_r(Reg64::Rax);
            }
            Insn::VecShiftAcc { vd, vn, elem_bytes, shift, is_128, op } => {
                let packed = (vd as u64)
                    | ((vn as u64) << 8)
                    | ((elem_bytes as u64) << 16)
                    | ((shift as u64) << 24)
                    | ((op as u64) << 32)
                    | (u64::from(is_128) << 40);
                asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                asm.mov_ri64(Reg64::Rsi, packed);
                asm.mov_ri64(Reg64::Rax, crate::fp::exec_vec_shift_acc as *const () as u64);
                asm.call_r(Reg64::Rax);
            }
            Insn::VecFpElem { vd, vn, vm, index, is_64, is_128, op, scalar } => {
                let packed = (vd as u64)
                    | ((vn as u64) << 8)
                    | ((vm as u64) << 16)
                    | ((index as u64) << 24)
                    | ((op as u64) << 32)
                    | (u64::from(is_64) << 40)
                    | (u64::from(is_128) << 41)
                    | (u64::from(scalar) << 42);
                asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                asm.mov_ri64(Reg64::Rsi, packed);
                asm.mov_ri64(Reg64::Rax, crate::fp::exec_vec_fp_elem as *const () as u64);
                asm.call_r(Reg64::Rax);
            }
            Insn::VecIntElem { vd, vn, vm, index, elem_bytes, is_128, scalar, high, op } => {
                let packed = (vd as u64)
                    | ((vn as u64) << 8)
                    | ((vm as u64) << 16)
                    | ((index as u64) << 24)
                    | ((op as u64) << 32)
                    | ((elem_bytes as u64) << 40)
                    | (u64::from(is_128) << 48)
                    | (u64::from(scalar) << 49)
                    | (u64::from(high) << 50);
                asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                asm.mov_ri64(Reg64::Rsi, packed);
                asm.mov_ri64(Reg64::Rax, crate::fp::exec_vec_int_elem as *const () as u64);
                asm.call_r(Reg64::Rax);
            }
            Insn::VecDot { vd, vn, vm, is_128, unsigned } => {
                if isa.avx_vnni {
                    // Inline AVX-VNNI (`VPDPBUSD`, VEX.128) for exact 4x8b->32b UDOT / SDOT
                    asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vd));
                    asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vn));
                    asm.movdqu_xm(2, Reg64::Rbx, CpuState::vreg_offset(vm));
                    asm.mov_ri64(Reg64::Rax, 0x8080_8080_8080_8080);
                    asm.movq_xr(3, Reg64::Rax);
                    asm.punpcklqdq_xx(3, 3); // xmm3 = [0x80; 16]
                    asm.mov_ri64(Reg64::Rax, 0x0101_0101_0101_0101);
                    asm.movq_xr(4, Reg64::Rax);
                    asm.punpcklqdq_xx(4, 4); // xmm4 = [0x01; 16]
                    asm.pxor_xx(5, 5);
                    if unsigned {
                        // sum(u8 * u8) = sum(u8 * ((u8 ^ 0x80) as i8)) + 128 * sum(u8)
                        asm.pxor_xx(2, 3);
                        asm.vpdpbusd_xxx(0, 1, 2);
                        asm.vpdpbusd_xxx(5, 1, 4);
                        asm.pslld_xi(5, 7);
                        asm.paddd_xx(0, 5);
                    } else {
                        // sum(i8 * i8) = sum(((i8 ^ 0x80) as u8) * i8) - 128 * sum(i8)
                        asm.pxor_xx(1, 3);
                        asm.vpdpbusd_xxx(0, 1, 2);
                        asm.vpdpbusd_xxx(5, 4, 2);
                        asm.pslld_xi(5, 7);
                        asm.psubd_xx(0, 5);
                    }
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                    if !is_128 {
                        asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                    }
                } else {
                    let packed = (vd as u64)
                        | ((vn as u64) << 8)
                        | ((vm as u64) << 16)
                        | (u64::from(is_128) << 24)
                        | (u64::from(unsigned) << 25);
                    asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                    asm.mov_ri64(Reg64::Rsi, packed);
                    asm.mov_ri64(Reg64::Rax, crate::fp::exec_vec_dot as *const () as u64);
                    asm.call_r(Reg64::Rax);
                }
            }
            Insn::VecAcross { vd, vn, elem_bytes, is_128, op } => {
                let packed = (vd as u64)
                    | ((vn as u64) << 8)
                    | ((elem_bytes as u64) << 16)
                    | (u64::from(is_128) << 24)
                    | ((op as u64) << 28);
                asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                asm.mov_ri64(Reg64::Rsi, packed);
                asm.mov_ri64(Reg64::Rax, crate::fp::exec_vec_across as *const () as u64);
                asm.call_r(Reg64::Rax);
            }
            Insn::OrrQ { vd, vn, vm, is_128 } => {
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                if vn != vm {
                    asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vm));
                    asm.por_xx(0, 1);
                }
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                if !is_128 {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::AndQ { vd, vn, vm, is_128 } => {
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vm));
                asm.pand_xx(0, 1);
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                if !is_128 {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::BicQ { vd, vn, vm, is_128 } => {
                // pandn xmm0, xmm1 => xmm0 = (~xmm0) & xmm1 = (~Vm) & Vn
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vm));
                asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.pandn_xx(0, 1);
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                if !is_128 {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::OrnQ { vd, vn, vm, is_128 } => {
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vm));
                asm.pcmpeqb_xx(2, 2);
                asm.pxor_xx(0, 2);
                asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.por_xx(0, 1);
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                if !is_128 {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::NotQ { vd, vn, is_128 } => {
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.pcmpeqb_xx(1, 1);
                asm.pxor_xx(0, 1);
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                if !is_128 {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::InsGpr { vd, rn, elem_bytes, index } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                let byte_off = (index as i32) * (elem_bytes as i32);
                emit_store_mem(&mut asm, Reg64::Rbx, CpuState::vreg_offset(vd) + byte_off, Reg64::Rax, elem_bytes);
            }
            Insn::InsElem { vd, vn, elem_bytes, dst_idx, src_idx } => {
                let src_off = (src_idx as i32) * (elem_bytes as i32);
                let dst_off = (dst_idx as i32) * (elem_bytes as i32);
                emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + src_off, elem_bytes, false);
                emit_store_mem(&mut asm, Reg64::Rbx, CpuState::vreg_offset(vd) + dst_off, Reg64::Rax, elem_bytes);
            }
            Insn::Umov { rd, vn, elem_bytes, index, is_64, signed } => {
                let byte_off = (index as i32) * (elem_bytes as i32);
                emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + byte_off, elem_bytes, signed);
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::VecMul { vd, vn, vm, elem_bytes, is_128, mode } => {
                if elem_bytes == 2 || elem_bytes == 4 {
                    // Fast inline SSE2 pmullw (16-bit) / SSE4.1 pmulld (32-bit) + MLA/MLS
                    asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                    asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vm));
                    if elem_bytes == 2 {
                        asm.sse2_xx(0xD5, 0, 1); // pmullw
                    } else {
                        asm.sse41_38_xx(0x40, 0, 1); // pmulld
                    }
                    if mode == 1 {
                        asm.movdqu_xm(2, Reg64::Rbx, CpuState::vreg_offset(vd));
                        asm.sse2_xx(if elem_bytes == 2 { 0xFD } else { 0xFE }, 0, 2); // paddw / paddd
                    } else if mode == 2 {
                        asm.movdqu_xm(2, Reg64::Rbx, CpuState::vreg_offset(vd));
                        asm.sse2_xx(if elem_bytes == 2 { 0xF9 } else { 0xFA }, 2, 0); // psubw / psubd
                        asm.movdqa_xx(0, 2);
                    }
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                    if !is_128 {
                        asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                    }
                } else {
                    let lanes = (if is_128 { 16 } else { 8 }) / (elem_bytes as usize);
                    for i in 0..lanes {
                        let off = (i as i32) * (elem_bytes as i32);
                        emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + off, elem_bytes, false);
                        emit_load_mem(&mut asm, Reg64::Rcx, Reg64::Rbx, CpuState::vreg_offset(vm) + off, elem_bytes, false);
                        asm.imul_rr(Reg64::Rax, Reg64::Rcx, false);
                        if mode == 1 {
                            // MLA: Vd + Vn*Vm
                            emit_load_mem(&mut asm, Reg64::Rdx, Reg64::Rbx, CpuState::vreg_offset(vd) + off, elem_bytes, false);
                            asm.add_rr(Reg64::Rax, Reg64::Rdx, false);
                        } else if mode == 2 {
                            // MLS: Vd - Vn*Vm
                            emit_load_mem(&mut asm, Reg64::Rdx, Reg64::Rbx, CpuState::vreg_offset(vd) + off, elem_bytes, false);
                            asm.sub_rr(Reg64::Rdx, Reg64::Rax, false);
                            asm.mov_rr(Reg64::Rax, Reg64::Rdx);
                        }
                        emit_store_mem(&mut asm, Reg64::Rbx, CpuState::vreg_offset(vd) + off, Reg64::Rax, elem_bytes);
                    }
                    if !is_128 {
                        asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                    }
                }
            }
            Insn::VecAddp { vd, vn, vm, elem_bytes, is_128 } => {
                let reg_bytes = if is_128 { 16i32 } else { 8i32 };
                let eb = elem_bytes as i32;
                let half_lanes = (reg_bytes / eb) / 2;
                asm.mov_ri64(Reg64::Rdx, 16);
                asm.sub_rr(Reg64::Rsp, Reg64::Rdx, true);
                for i in 0..half_lanes {
                    emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + (2 * i) * eb, elem_bytes, false);
                    emit_load_mem(&mut asm, Reg64::Rcx, Reg64::Rbx, CpuState::vreg_offset(vn) + (2 * i + 1) * eb, elem_bytes, false);
                    asm.add_rr(Reg64::Rax, Reg64::Rcx, true);
                    emit_store_mem(&mut asm, Reg64::Rsp, i * eb, Reg64::Rax, elem_bytes);

                    emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vm) + (2 * i) * eb, elem_bytes, false);
                    emit_load_mem(&mut asm, Reg64::Rcx, Reg64::Rbx, CpuState::vreg_offset(vm) + (2 * i + 1) * eb, elem_bytes, false);
                    asm.add_rr(Reg64::Rax, Reg64::Rcx, true);
                    emit_store_mem(&mut asm, Reg64::Rsp, (half_lanes + i) * eb, Reg64::Rax, elem_bytes);
                }
                if is_128 {
                    asm.movdqu_xm(0, Reg64::Rsp, 0);
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                } else {
                    asm.mov_rm(Reg64::Rax, Reg64::Rsp, 0);
                    asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
                }
                asm.mov_ri64(Reg64::Rdx, 16);
                asm.add_rr(Reg64::Rsp, Reg64::Rdx, true);
            }
            Insn::VecAddlp { vd, vn, src_bytes, is_128, signed, accumulate } => {
                let dst_bytes = src_bytes * 2;
                let reg_bytes = if is_128 { 16i32 } else { 8i32 };
                let lanes = reg_bytes / (dst_bytes as i32);
                asm.mov_ri64(Reg64::Rdx, 16);
                asm.sub_rr(Reg64::Rsp, Reg64::Rdx, true);
                for i in 0..lanes {
                    let s0 = (2 * i) * (src_bytes as i32);
                    let s1 = (2 * i + 1) * (src_bytes as i32);
                    let d_off = i * (dst_bytes as i32);
                    emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + s0, src_bytes, signed);
                    emit_load_mem(&mut asm, Reg64::Rcx, Reg64::Rbx, CpuState::vreg_offset(vn) + s1, src_bytes, signed);
                    asm.add_rr(Reg64::Rax, Reg64::Rcx, true);
                    if accumulate {
                        emit_load_mem(&mut asm, Reg64::R8, Reg64::Rbx, CpuState::vreg_offset(vd) + d_off, dst_bytes, false);
                        asm.add_rr(Reg64::Rax, Reg64::R8, true);
                    }
                    emit_store_mem(&mut asm, Reg64::Rsp, d_off, Reg64::Rax, dst_bytes);
                }
                if is_128 {
                    asm.movdqu_xm(0, Reg64::Rsp, 0);
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                } else {
                    asm.mov_rm(Reg64::Rax, Reg64::Rsp, 0);
                    asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
                }
                asm.mov_ri64(Reg64::Rdx, 16);
                asm.add_rr(Reg64::Rsp, Reg64::Rdx, true);
            }
            Insn::VecThreeDiff { vd, vn, vm, src_bytes, high, signed, op } => {
                if op >= 7 {
                    let packed = (vd as u64)
                        | ((vn as u64) << 8)
                        | ((vm as u64) << 16)
                        | ((src_bytes as u64) << 24)
                        | ((op as u64) << 32)
                        | (u64::from(high) << 40)
                        | (u64::from(signed) << 41);
                    asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                    asm.mov_ri64(Reg64::Rsi, packed);
                    asm.mov_ri64(Reg64::Rax, crate::fp::exec_vec_three_diff as *const () as usize as u64);
                    asm.call_r(Reg64::Rax);
                } else {
                // Widening three-different ops: 0=ADDL, 1=ADDW, 2=SUBL, 3=SUBW, 4=MLAL, 5=MLSL, 6=MULL
                let dst_bytes = src_bytes * 2;
                let lanes = 16 / (dst_bytes as i32);
                let src_base = if high { 8i32 } else { 0i32 };
                let is_wide = matches!(op, 1 | 3);
                asm.mov_ri64(Reg64::Rdx, 16);
                asm.sub_rr(Reg64::Rsp, Reg64::Rdx, true);
                for i in 0..lanes {
                    let dst_off = i * (dst_bytes as i32);
                    let src_off = src_base + i * (src_bytes as i32);
                    if is_wide {
                        emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + dst_off, dst_bytes, signed);
                    } else {
                        emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + src_off, src_bytes, signed);
                    }
                    emit_load_mem(&mut asm, Reg64::Rcx, Reg64::Rbx, CpuState::vreg_offset(vm) + src_off, src_bytes, signed);
                    match op {
                        0 | 1 => asm.add_rr(Reg64::Rax, Reg64::Rcx, true),
                        2 | 3 => asm.sub_rr(Reg64::Rax, Reg64::Rcx, true),
                        4 => {
                            asm.imul_rr(Reg64::Rax, Reg64::Rcx, true);
                            emit_load_mem(&mut asm, Reg64::R8, Reg64::Rbx, CpuState::vreg_offset(vd) + dst_off, dst_bytes, false);
                            asm.add_rr(Reg64::Rax, Reg64::R8, true);
                        }
                        5 => {
                            asm.imul_rr(Reg64::Rax, Reg64::Rcx, true);
                            emit_load_mem(&mut asm, Reg64::R8, Reg64::Rbx, CpuState::vreg_offset(vd) + dst_off, dst_bytes, false);
                            asm.sub_rr(Reg64::R8, Reg64::Rax, true);
                            asm.mov_rr(Reg64::Rax, Reg64::R8);
                        }
                        _ => asm.imul_rr(Reg64::Rax, Reg64::Rcx, true),
                    }
                    emit_store_mem(&mut asm, Reg64::Rsp, dst_off, Reg64::Rax, dst_bytes);
                }
                asm.movdqu_xm(0, Reg64::Rsp, 0);
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                asm.mov_ri64(Reg64::Rdx, 16);
                asm.add_rr(Reg64::Rsp, Reg64::Rdx, true);
                }
            }
            Insn::VecAddSub { vd, vn, vm, elem_bytes, is_sub, is_128 } => {
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vm));
                let op = match (elem_bytes, is_sub) {
                    (1, false) => 0xFC, // paddb
                    (2, false) => 0xFD, // paddw
                    (4, false) => 0xFE, // paddd
                    (8, false) => 0xD4, // paddq
                    (1, true) => 0xF8,  // psubb
                    (2, true) => 0xF9,  // psubw
                    (4, true) => 0xFA,  // psubd
                    _ => 0xFB,          // psubq
                };
                asm.sse2_op_xx(op, 0, 1);
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                if !is_128 {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::CmeqZero16b { vd, vn } => {
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.pxor_xx(1, 1);
                asm.pcmpeqb_xx(0, 1);
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
            }
            Insn::VecCmpZero { vd, vn, elem_bytes, is_128, op } => {
                let lanes = (if is_128 { 16 } else { 8 }) / (elem_bytes as usize);
                let signed = op != 0;
                let cc: u8 = match op {
                    0 => 0x4, // JE  (== 0)
                    1 => 0xF, // JG  (> 0)
                    2 => 0xD, // JGE (>= 0)
                    _ => 0xE, // JLE (<= 0)
                };
                for i in 0..lanes {
                    let off = (i as i32) * (elem_bytes as i32);
                    emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + off, elem_bytes, signed);
                    asm.xor_rr(Reg64::Rcx, Reg64::Rcx, false);
                    asm.cmp_rr(Reg64::Rax, Reg64::Rcx, true);
                    asm.setcc_r8(cc, Reg64::Rax);
                    asm.movzx8_rr(Reg64::Rax, Reg64::Rax);
                    asm.neg_r(Reg64::Rax, true); // 1 -> all 1s, 0 -> 0
                    emit_store_mem(&mut asm, Reg64::Rbx, CpuState::vreg_offset(vd) + off, Reg64::Rax, elem_bytes);
                }
                if !is_128 {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::CmltZero { vd, vn, elem_bytes, is_128 } => {
                match elem_bytes {
                    1 => {
                        asm.pxor_xx(0, 0);
                        asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vn));
                        asm.sse2_op_xx(0x64, 0, 1); // pcmpgtb (0 > vn)
                        asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                    }
                    2 => {
                        asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                        asm.psraw_xi(0, 15);
                        asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                    }
                    4 => {
                        asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                        asm.psrad_xi(0, 31);
                        asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                    }
                    _ => {
                        asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn));
                        asm.sar_ri(Reg64::Rax, 63);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                        asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + 8);
                        asm.sar_ri(Reg64::Rax, 63);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                    }
                }
                if !is_128 {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::Uxtl { vd, vn, src_bytes, high } => {
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.pxor_xx(1, 1);
                let op2 = match (src_bytes, high) {
                    (1, false) => 0x60, // punpcklbw
                    (1, true) => 0x68,  // punpckhbw
                    (2, false) => 0x61, // punpcklwd
                    (2, true) => 0x69,  // punpckhwd
                    (4, false) => 0x62, // punpckldq
                    _ => 0x6A,          // punpckhdq
                };
                asm.punpck_xx(op2, 0, 1);
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
            }
            Insn::Sxtl { vd, vn, src_bytes, high } => {
                // Sign-extend low (or high) 64 bits of Vn: 8B->8H, 4H->4S, 2S->2D
                let lanes = 8 / (src_bytes as i32);
                let src_base = if high { 8i32 } else { 0i32 };
                // Use stack temp so vd == vn is 100% aliasing-safe
                asm.mov_ri64(Reg64::Rdx, 16);
                asm.sub_rr(Reg64::Rsp, Reg64::Rdx, true);
                for i in 0..lanes {
                    emit_load_mem(
                        &mut asm,
                        Reg64::Rax,
                        Reg64::Rbx,
                        CpuState::vreg_offset(vn) + src_base + i * (src_bytes as i32),
                        src_bytes,
                        true,
                    );
                    emit_store_mem(&mut asm, Reg64::Rsp, i * ((src_bytes * 2) as i32), Reg64::Rax, src_bytes * 2);
                }
                asm.movdqu_xm(0, Reg64::Rsp, 0);
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                asm.mov_ri64(Reg64::Rdx, 16);
                asm.add_rr(Reg64::Rsp, Reg64::Rdx, true);
            }
            Insn::VecSelect { vd, vn, vm, is_128, mode } => {
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vd));
                asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.movdqu_xm(2, Reg64::Rbx, CpuState::vreg_offset(vm));
                match mode {
                    1 => {
                        // BSL: Vd = (Vd & Vn) | (~Vd & Vm)
                        asm.pand_xx(1, 0);   // xmm1 = Vn & Vd
                        asm.pandn_xx(0, 2);  // xmm0 = (~Vd) & Vm
                        asm.por_xx(0, 1);
                    }
                    2 => {
                        // BIT: Vd = (Vn & Vm) | (Vd & ~Vm)
                        asm.pand_xx(1, 2);   // xmm1 = Vn & Vm
                        asm.pandn_xx(2, 0);  // xmm2 = (~Vm) & Vd
                        asm.por_xx(2, 1);
                        asm.movdqa_xx(0, 2);
                    }
                    _ => {
                        // BIF: Vd = (Vd & Vm) | (Vn & ~Vm)
                        asm.pand_xx(0, 2);   // xmm0 = Vd & Vm
                        asm.pandn_xx(2, 1);  // xmm2 = (~Vm) & Vn
                        asm.por_xx(0, 2);
                    }
                }
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                if !is_128 {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::VecSatXtn { vd, vn, dst_bytes, high, mode, scalar } => {
                let packed = (vd as u64)
                    | ((vn as u64) << 8)
                    | ((dst_bytes as u64) << 16)
                    | ((high as u64) << 24)
                    | ((mode as u64) << 32)
                    | ((scalar as u64) << 40);
                asm.mov_rr(Reg64::Rdi, Reg64::Rbx);
                asm.mov_ri64(Reg64::Rsi, packed);
                asm.mov_ri64(Reg64::Rax, crate::fp::exec_vec_sat_xtn as *const () as u64);
                asm.call_r(Reg64::Rax);
            }
            Insn::Xtn { vd, vn, dst_bytes, high } => {
                let src_bytes = dst_bytes * 2;
                let lanes = 8 / (dst_bytes as i32);
                let dst_base = if high { 8i32 } else { 0i32 };
                asm.mov_ri64(Reg64::Rdx, 16);
                asm.sub_rr(Reg64::Rsp, Reg64::Rdx, true);
                for i in 0..lanes {
                    emit_load_mem(
                        &mut asm,
                        Reg64::Rax,
                        Reg64::Rbx,
                        CpuState::vreg_offset(vn) + i * (src_bytes as i32),
                        dst_bytes,
                        false,
                    );
                    emit_store_mem(&mut asm, Reg64::Rsp, i * (dst_bytes as i32), Reg64::Rax, dst_bytes);
                }
                asm.mov_rm(Reg64::Rax, Reg64::Rsp, 0);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + dst_base, Reg64::Rax);
                if !high {
                    asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
                }
                asm.mov_ri64(Reg64::Rdx, 16);
                asm.add_rr(Reg64::Rsp, Reg64::Rdx, true);
            }
            Insn::VecCmp { vd, vn, vm, elem_bytes, is_128, op } => {
                // op: 0=EQ, 1=GT(signed), 2=GE(signed), 3=HI(unsigned >), 4=HS(unsigned >=), 5=TST ((a&b)!=0)
                let reg_bytes = if is_128 { 16i32 } else { 8i32 };
                let es = elem_bytes as i32;
                let signed = matches!(op, 1 | 2);
                let cc = match op {
                    0 => 0x4, // SETE
                    1 => 0xF, // SETG
                    2 => 0xD, // SETGE
                    3 => 0x7, // SETA
                    5 => 0x5, // SETNE (after TEST)
                    _ => 0x3, // SETAE
                };
                asm.xor_rr(Reg64::R8, Reg64::R8, false);
                let loop_start = asm.current_pos();
                asm.mov_rr(Reg64::R9, Reg64::Rbx);
                asm.add_rr(Reg64::R9, Reg64::R8, true);
                emit_load_mem(&mut asm, Reg64::Rax, Reg64::R9, CpuState::vreg_offset(vn), elem_bytes, signed);
                emit_load_mem(&mut asm, Reg64::Rcx, Reg64::R9, CpuState::vreg_offset(vm), elem_bytes, signed);
                if op == 5 {
                    asm.test_rr(Reg64::Rax, Reg64::Rcx, true);
                } else {
                    asm.cmp_rr(Reg64::Rax, Reg64::Rcx, true);
                }
                asm.setcc_r8(cc, Reg64::Rax);
                asm.movzx8_rr(Reg64::Rax, Reg64::Rax);
                asm.neg_r(Reg64::Rax, true); // 0 -> 0, 1 -> -1 (all 1s)
                emit_store_mem(&mut asm, Reg64::R9, CpuState::vreg_offset(vd), Reg64::Rax, elem_bytes);
                asm.mov_ri64(Reg64::Rdx, es as u64);
                asm.add_rr(Reg64::R8, Reg64::Rdx, true);
                asm.cmp_ri32(Reg64::R8, reg_bytes);
                asm.jcc_rel32_to(0x2, loop_start); // jb
                if !is_128 {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::Addp2d { vd, vn } => {
                asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.mov_rm(Reg64::Rcx, Reg64::Rbx, CpuState::vreg_offset(vn) + 8);
                asm.add_rr(Reg64::Rax, Reg64::Rcx, true);
                asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
            }
            Insn::FmovReg { vd, vn, is_64 } => {
                if is_64 {
                    asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn));
                } else {
                    asm.mov32_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn));
                }
                asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
            }
            Insn::Uminv16b { vd, vn } => {
                // Horizontal unsigned byte min across 16 bytes -> byte 0, upper 15 bytes zeroed
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.pshufd_xxi(1, 0, 0x4E); // swap 64-bit halves
                asm.pminub_xx(0, 1);
                asm.movdqa_xx(1, 0);
                asm.psrlq_xi(1, 32);
                asm.pminub_xx(0, 1);
                asm.movdqa_xx(1, 0);
                asm.psrlq_xi(1, 16);
                asm.pminub_xx(0, 1);
                asm.movdqa_xx(1, 0);
                asm.psrlq_xi(1, 8);
                asm.pminub_xx(0, 1);
                asm.movd_rx(Reg64::Rax, 0);
                asm.movzx8_rr(Reg64::Rax, Reg64::Rax);
                asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
            }
            Insn::Umaxv16b { vd, vn } => {
                // Horizontal unsigned byte max across 16 bytes -> byte 0, upper 15 bytes zeroed
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.pshufd_xxi(1, 0, 0x4E);
                asm.pmaxub_xx(0, 1);
                asm.movdqa_xx(1, 0);
                asm.psrlq_xi(1, 32);
                asm.pmaxub_xx(0, 1);
                asm.movdqa_xx(1, 0);
                asm.psrlq_xi(1, 16);
                asm.pmaxub_xx(0, 1);
                asm.movdqa_xx(1, 0);
                asm.psrlq_xi(1, 8);
                asm.pmaxub_xx(0, 1);
                asm.movd_rx(Reg64::Rax, 0);
                asm.movzx8_rr(Reg64::Rax, Reg64::Rax);
                asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
            }
            Insn::Cnt { vd, vn, is_128 } => {
                if isa.ssse3 {
                    // SSSE3 16-byte parallel nibble-LUT popcount via `PSHUFB`
                    asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                    asm.movdqa_xx(1, 0);
                    asm.mov_ri64(Reg64::Rax, 0x0F0F_0F0F_0F0F_0F0F);
                    asm.movq_xr(3, Reg64::Rax);
                    asm.punpcklqdq_xx(3, 3);
                    asm.pand_xx(0, 3);        // low nibbles
                    asm.psrlw_xi(1, 4);
                    asm.pand_xx(1, 3);        // high nibbles
                    asm.mov_ri64(Reg64::Rax, 0x0302_0201_0201_0100);
                    asm.movq_xr(2, Reg64::Rax);
                    asm.mov_ri64(Reg64::Rax, 0x0403_0302_0302_0201);
                    asm.movq_xr(4, Reg64::Rax);
                    asm.punpcklqdq_xx(2, 4);  // xmm2 = popcount LUT[0..16]
                    asm.movdqa_xx(4, 2);
                    asm.pshufb_xx(2, 0);
                    asm.pshufb_xx(4, 1);
                    asm.paddb_xx(2, 4);
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 2);
                    if !is_128 {
                        asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
                    }
                } else {
                    // SWAR popcount per byte fallback
                    let halves = if is_128 { 2 } else { 1 };
                    for h in 0..halves {
                        let off = (h * 8) as i32;
                        asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + off);
                        asm.mov_rr(Reg64::Rcx, Reg64::Rax);
                        asm.shr_ri(Reg64::Rcx, 1);
                        asm.mov_ri64(Reg64::Rdx, 0x5555_5555_5555_5555);
                        asm.and_rr(Reg64::Rcx, Reg64::Rdx, true);
                        asm.sub_rr(Reg64::Rax, Reg64::Rcx, true);
                        asm.mov_rr(Reg64::Rcx, Reg64::Rax);
                        asm.shr_ri(Reg64::Rcx, 2);
                        asm.mov_ri64(Reg64::Rdx, 0x3333_3333_3333_3333);
                        asm.and_rr(Reg64::Rax, Reg64::Rdx, true);
                        asm.and_rr(Reg64::Rcx, Reg64::Rdx, true);
                        asm.add_rr(Reg64::Rax, Reg64::Rcx, true);
                        asm.mov_rr(Reg64::Rcx, Reg64::Rax);
                        asm.shr_ri(Reg64::Rcx, 4);
                        asm.add_rr(Reg64::Rax, Reg64::Rcx, true);
                        asm.mov_ri64(Reg64::Rdx, 0x0F0F_0F0F_0F0F_0F0F);
                        asm.and_rr(Reg64::Rax, Reg64::Rdx, true);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + off, Reg64::Rax);
                    }
                    if !is_128 {
                        asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
                    }
                }
            }
            Insn::AddpD2d { vd, vn } => {
                asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.mov_rm(Reg64::Rcx, Reg64::Rbx, CpuState::vreg_offset(vn) + 8);
                asm.add_rr(Reg64::Rax, Reg64::Rcx, true);
                asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
            }
            Insn::Uaddlv8b { vd, vn } => {
                // Exact sum of all 8 unsigned bytes in low 64 bits -> 16-bit result in Vd[15:0]
                asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.mov_rr(Reg64::Rcx, Reg64::Rax);
                asm.shr_ri(Reg64::Rcx, 8);
                asm.mov_ri64(Reg64::Rdx, 0x00FF_00FF_00FF_00FF);
                asm.and_rr(Reg64::Rax, Reg64::Rdx, true);
                asm.and_rr(Reg64::Rcx, Reg64::Rdx, true);
                asm.add_rr(Reg64::Rax, Reg64::Rcx, true); // 4 x 16-bit sums
                asm.mov_rr(Reg64::Rcx, Reg64::Rax);
                asm.shr_ri(Reg64::Rcx, 16);
                asm.add_rr(Reg64::Rax, Reg64::Rcx, true);
                asm.mov_rr(Reg64::Rcx, Reg64::Rax);
                asm.shr_ri(Reg64::Rcx, 32);
                asm.add_rr(Reg64::Rax, Reg64::Rcx, true);
                asm.mov_ri64(Reg64::Rdx, 0xFFFF);
                asm.and_rr(Reg64::Rax, Reg64::Rdx, true);
                asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
            }
            Insn::Addv { vd, vn, elem_bytes, is_128 } => {
                let lanes = (if is_128 { 16 } else { 8 }) / (elem_bytes as i32);
                asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                for i in 0..lanes {
                    emit_load_mem(
                        &mut asm,
                        Reg64::Rcx,
                        Reg64::Rbx,
                        CpuState::vreg_offset(vn) + i * (elem_bytes as i32),
                        elem_bytes,
                        false,
                    );
                    asm.add_rr(Reg64::Rax, Reg64::Rcx, true);
                }
                match elem_bytes {
                    1 => asm.movzx8_rr(Reg64::Rax, Reg64::Rax),
                    2 => {
                        asm.mov_ri64(Reg64::Rcx, 0xFFFF);
                        asm.and_rr(Reg64::Rax, Reg64::Rcx, true);
                    }
                    _ => asm.mov32_rr(Reg64::Rax, Reg64::Rax),
                }
                asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
            }
            Insn::VecPermute { vd, vn, vm, elem_bytes, is_128, op } => {
                let reg_bytes = if is_128 { 16i32 } else { 8i32 };
                let lanes = reg_bytes / (elem_bytes as i32);
                let half = lanes / 2;
                let es = elem_bytes as i32;
                // Use 16-byte stack scratch buffer so vd aliasing vn/vm is 100% safe
                asm.mov_ri64(Reg64::Rdx, 16);
                asm.sub_rr(Reg64::Rsp, Reg64::Rdx, true);
                for i in 0..lanes {
                    let (src_v, src_lane) = match op {
                        1 => {
                            // UZP1: even lanes of Vn then even lanes of Vm
                            if i < half { (vn, 2 * i) } else { (vm, 2 * (i - half)) }
                        }
                        5 => {
                            // UZP2: odd lanes of Vn then odd lanes of Vm
                            if i < half { (vn, 2 * i + 1) } else { (vm, 2 * (i - half) + 1) }
                        }
                        3 => {
                            // ZIP1: interleave low halves of Vn and Vm
                            if (i & 1) == 0 { (vn, i / 2) } else { (vm, i / 2) }
                        }
                        7 => {
                            // ZIP2: interleave high halves of Vn and Vm
                            if (i & 1) == 0 { (vn, half + i / 2) } else { (vm, half + i / 2) }
                        }
                        2 => {
                            // TRN1: even lanes interleaved
                            if (i & 1) == 0 { (vn, i) } else { (vm, i - 1) }
                        }
                        _ => {
                            // TRN2: odd lanes interleaved
                            if (i & 1) == 0 { (vn, i + 1) } else { (vm, i) }
                        }
                    };
                    emit_load_mem(
                        &mut asm,
                        Reg64::Rax,
                        Reg64::Rbx,
                        CpuState::vreg_offset(src_v) + src_lane * es,
                        elem_bytes,
                        false,
                    );
                    emit_store_mem(&mut asm, Reg64::Rsp, i * es, Reg64::Rax, elem_bytes);
                }
                if is_128 {
                    asm.movdqu_xm(0, Reg64::Rsp, 0);
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                } else {
                    asm.mov_rm(Reg64::Rax, Reg64::Rsp, 0);
                    asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
                }
                asm.mov_ri64(Reg64::Rdx, 16);
                asm.add_rr(Reg64::Rsp, Reg64::Rdx, true);
            }
            Insn::FmovToGpr { rd, vn, is_64 } => {
                if is_64 {
                    asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn));
                } else {
                    asm.mov32_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn));
                }
                store_gpr(&mut asm, rd, Reg64::Rax, false, is_64);
            }
            Insn::FmovFromGpr { vd, rn, is_64 } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                if !is_64 {
                    asm.mov32_rr(Reg64::Rax, Reg64::Rax);
                }
                asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
            }
            Insn::LdrLitV { vt, offset, size_bytes } => {
                let target_addr = cur_pc.wrapping_add(offset as u64);
                asm.mov_ri64(Reg64::Rcx, target_addr);
                if size_bytes == 16 {
                    asm.movdqu_xm(0, Reg64::Rcx, 0);
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vt), 0);
                } else {
                    emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rcx, 0, size_bytes, false);
                    asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vt), Reg64::Rax);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vt) + 8, Reg64::Rdx);
                }
            }
            Insn::LdStSingle { vt, rn, nregs, elem_bytes, index, is_load, replicate, is_128, post_rm } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                for r in 0..nregs {
                    let v = (vt + r) & 31;
                    let mem_off = (r as i32) * (elem_bytes as i32);
                    if is_load {
                        emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rcx, mem_off, elem_bytes, false);
                        if replicate {
                            match elem_bytes {
                                1 => {
                                    asm.mov_ri64(Reg64::Rdx, 0x0101_0101_0101_0101);
                                    asm.imul_rr(Reg64::Rax, Reg64::Rdx, true);
                                }
                                2 => {
                                    asm.mov_ri64(Reg64::Rdx, 0x0001_0001_0001_0001);
                                    asm.imul_rr(Reg64::Rax, Reg64::Rdx, true);
                                }
                                4 => {
                                    asm.mov_rr(Reg64::Rdx, Reg64::Rax);
                                    asm.shl_ri(Reg64::Rdx, 32);
                                    asm.or_rr(Reg64::Rax, Reg64::Rdx, true);
                                }
                                _ => {}
                            }
                            asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(v), Reg64::Rax);
                            if is_128 {
                                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(v) + 8, Reg64::Rax);
                            } else {
                                asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(v) + 8, Reg64::Rdx);
                            }
                        } else {
                            let byte_off = (index as i32) * (elem_bytes as i32);
                            emit_store_mem(&mut asm, Reg64::Rbx, CpuState::vreg_offset(v) + byte_off, Reg64::Rax, elem_bytes);
                        }
                    } else {
                        let byte_off = (index as i32) * (elem_bytes as i32);
                        emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(v) + byte_off, elem_bytes, false);
                        emit_store_mem(&mut asm, Reg64::Rcx, mem_off, Reg64::Rax, elem_bytes);
                    }
                }
                if let Some(rm) = post_rm {
                    load_gpr(&mut asm, Reg64::Rcx, rn, true);
                    if rm == 31 {
                        asm.mov_ri64(Reg64::Rdx, (nregs as u64) * (elem_bytes as u64));
                        asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    } else {
                        load_gpr(&mut asm, Reg64::Rdx, rm, false);
                        asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    }
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::LdStruct { vt, rn, nregs, interleave, elem_bytes, is_128, post_rm } => {
                let reg_bytes: i32 = if is_128 { 16 } else { 8 };
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                if !interleave {
                    for r in 0..nregs {
                        let v = (vt + r) & 31;
                        let mem_off = (r as i32) * reg_bytes;
                        if is_128 {
                            asm.movdqu_xm(0, Reg64::Rcx, mem_off);
                            asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(v), 0);
                        } else {
                            asm.mov_rm(Reg64::Rax, Reg64::Rcx, mem_off);
                            asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                            asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(v), Reg64::Rax);
                            asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(v) + 8, Reg64::Rdx);
                        }
                    }
                } else {
                    asm.xor_rr(Reg64::R8, Reg64::R8, false);
                    let loop_start = asm.current_pos();
                    asm.mov_rr(Reg64::R9, Reg64::Rbx);
                    asm.add_rr(Reg64::R9, Reg64::R8, true);
                    for r in 0..nregs {
                        let v = (vt + r) & 31;
                        emit_load_mem(
                            &mut asm,
                            Reg64::Rax,
                            Reg64::Rcx,
                            (r as i32) * (elem_bytes as i32),
                            elem_bytes,
                            false,
                        );
                        emit_store_mem(&mut asm, Reg64::R9, CpuState::vreg_offset(v), Reg64::Rax, elem_bytes);
                    }
                    asm.mov_ri64(Reg64::Rdx, (nregs as u64) * (elem_bytes as u64));
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    asm.mov_ri64(Reg64::Rdx, elem_bytes as u64);
                    asm.add_rr(Reg64::R8, Reg64::Rdx, true);
                    asm.cmp_ri32(Reg64::R8, reg_bytes);
                    asm.jcc_rel32_to(0x2, loop_start); // jb
                    if !is_128 {
                        asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                        for r in 0..nregs {
                            let v = (vt + r) & 31;
                            asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(v) + 8, Reg64::Rdx);
                        }
                    }
                }
                if let Some(rm) = post_rm {
                    load_gpr(&mut asm, Reg64::Rcx, rn, true);
                    if rm == 31 {
                        asm.mov_ri64(Reg64::Rdx, (nregs as u64) * (reg_bytes as u64));
                    } else {
                        load_gpr(&mut asm, Reg64::Rdx, rm, false);
                    }
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::StStruct { vt, rn, nregs, interleave, elem_bytes, is_128, post_rm } => {
                let reg_bytes: i32 = if is_128 { 16 } else { 8 };
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                if !interleave {
                    for r in 0..nregs {
                        let v = (vt + r) & 31;
                        let mem_off = (r as i32) * reg_bytes;
                        if is_128 {
                            asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(v));
                            asm.movdqu_mx(Reg64::Rcx, mem_off, 0);
                        } else {
                            asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(v));
                            asm.mov_mr(Reg64::Rcx, mem_off, Reg64::Rax);
                        }
                    }
                } else {
                    asm.xor_rr(Reg64::R8, Reg64::R8, false);
                    let loop_start = asm.current_pos();
                    asm.mov_rr(Reg64::R9, Reg64::Rbx);
                    asm.add_rr(Reg64::R9, Reg64::R8, true);
                    for r in 0..nregs {
                        let v = (vt + r) & 31;
                        emit_load_mem(&mut asm, Reg64::Rax, Reg64::R9, CpuState::vreg_offset(v), elem_bytes, false);
                        emit_store_mem(
                            &mut asm,
                            Reg64::Rcx,
                            (r as i32) * (elem_bytes as i32),
                            Reg64::Rax,
                            elem_bytes,
                        );
                    }
                    asm.mov_ri64(Reg64::Rdx, (nregs as u64) * (elem_bytes as u64));
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    asm.mov_ri64(Reg64::Rdx, elem_bytes as u64);
                    asm.add_rr(Reg64::R8, Reg64::Rdx, true);
                    asm.cmp_ri32(Reg64::R8, reg_bytes);
                    asm.jcc_rel32_to(0x2, loop_start); // jb
                }
                if let Some(rm) = post_rm {
                    load_gpr(&mut asm, Reg64::Rcx, rn, true);
                    if rm == 31 {
                        asm.mov_ri64(Reg64::Rdx, (nregs as u64) * (reg_bytes as u64));
                    } else {
                        load_gpr(&mut asm, Reg64::Rdx, rm, false);
                    }
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::Tbl { vd, vn, vm, len, is_128, is_tbx } => {
                if len == 1 && !is_tbx {
                    // Exact 1-register TBL via SSSE3 PSHUFB:
                    // paddusb(idx, 0x70) maps 0..15 -> 0x70..0x7F (bit7=0, low4=idx)
                    // and 16..255 -> 0x80..0xFF (bit7=1 -> PSHUFB outputs 0).
                    asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                    asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vm));
                    asm.mov_ri64(Reg64::Rax, 0x7070_7070_7070_7070);
                    asm.movq_xr(2, Reg64::Rax);
                    asm.punpcklqdq_xx(2, 2);
                    asm.paddusb_xx(1, 2);
                    asm.pshufb_xx(0, 1);
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                    if !is_128 {
                        asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                    }
                } else {
                    // Multi-register TBL (2..4 regs) or TBX: aliasing-safe byte loop via stack temp
                    let bytes: i32 = if is_128 { 16 } else { 8 };
                    let limit: i32 = (len as i32) * 16;
                    asm.mov_ri64(Reg64::Rdx, 16);
                    asm.sub_rr(Reg64::Rsp, Reg64::Rdx, true);
                    asm.xor_rr(Reg64::R8, Reg64::R8, false);
                    let loop_start = asm.current_pos();
                    asm.mov_rr(Reg64::R9, Reg64::Rbx);
                    asm.add_rr(Reg64::R9, Reg64::R8, true);
                    asm.movzx8_rm(Reg64::Rax, Reg64::R9, CpuState::vreg_offset(vm));
                    asm.cmp_ri32(Reg64::Rax, limit);
                    let jae_oob = asm.jcc_rel8_placeholder(0x3); // jae
                    // In-range: table byte at OFF_V + (((vn * 16) + idx) & 0x1FF)
                    asm.mov_ri64(Reg64::Rdx, (vn as u64) * 16);
                    asm.add_rr(Reg64::Rax, Reg64::Rdx, true);
                    asm.mov_ri64(Reg64::Rdx, 0x1FF);
                    asm.and_rr(Reg64::Rax, Reg64::Rdx, true);
                    asm.add_rr(Reg64::Rax, Reg64::Rbx, true);
                    asm.movzx8_rm(Reg64::Rax, Reg64::Rax, CpuState::OFF_V0);
                    let jmp_store = asm.jmp_rel8_placeholder();
                    asm.patch_rel8_here(jae_oob);
                    if is_tbx {
                        asm.movzx8_rm(Reg64::Rax, Reg64::R9, CpuState::vreg_offset(vd));
                    } else {
                        asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    }
                    asm.patch_rel8_here(jmp_store);
                    asm.mov_rr(Reg64::Rcx, Reg64::Rsp);
                    asm.add_rr(Reg64::Rcx, Reg64::R8, true);
                    asm.mov8_mr(Reg64::Rcx, 0, Reg64::Rax);
                    asm.mov_ri64(Reg64::Rdx, 1);
                    asm.add_rr(Reg64::R8, Reg64::Rdx, true);
                    asm.cmp_ri32(Reg64::R8, bytes);
                    asm.jcc_rel32_to(0x2, loop_start); // jb
                    if is_128 {
                        asm.movdqu_xm(0, Reg64::Rsp, 0);
                        asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                    } else {
                        asm.mov_rm(Reg64::Rax, Reg64::Rsp, 0);
                        asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rdx);
                    }
                    asm.mov_ri64(Reg64::Rdx, 16);
                    asm.add_rr(Reg64::Rsp, Reg64::Rdx, true);
                }
            }
            Insn::Ext { vd, vn, vm, imm4, is_128 } => {
                if is_128 {
                    asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vm));
                    asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vn));
                    asm.palignr_xxi(0, 1, imm4);
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                } else {
                    asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                    asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vm));
                    asm.punpcklqdq_xx(0, 1);
                    if imm4 > 0 {
                        asm.psrldq_xi(0, imm4);
                    }
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::VecShiftImm { vd, vn, elem_bytes, shift, is_128, kind } => {
                let use_sse = matches!(
                    (elem_bytes, kind),
                    (2 | 4 | 8, VecShiftKind::Shl | VecShiftKind::Ushr)
                        | (2 | 4, VecShiftKind::Sshr)
                );
                if use_sse {
                    asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vn));
                    match (elem_bytes, kind) {
                        (2, VecShiftKind::Shl) => asm.psllw_xi(0, shift),
                        (4, VecShiftKind::Shl) => asm.pslld_xi(0, shift),
                        (8, VecShiftKind::Shl) => asm.psllq_xi(0, shift),
                        (2, VecShiftKind::Ushr) => asm.psrlw_xi(0, shift),
                        (4, VecShiftKind::Ushr) => asm.psrld_xi(0, shift),
                        (8, VecShiftKind::Ushr) => asm.psrlq_xi(0, shift),
                        (2, VecShiftKind::Sshr) => asm.psraw_xi(0, shift),
                        (4, VecShiftKind::Sshr) => asm.psrad_xi(0, shift),
                        _ => unreachable!(),
                    }
                    asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vd), 0);
                    if !is_128 {
                        asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                    }
                } else {
                    // Byte-lane or 64-bit signed shift right: lane-by-lane loop
                    let reg_bytes: i32 = if is_128 { 16 } else { 8 };
                    asm.xor_rr(Reg64::R8, Reg64::R8, false);
                    let loop_start = asm.current_pos();
                    asm.mov_rr(Reg64::R9, Reg64::Rbx);
                    asm.add_rr(Reg64::R9, Reg64::R8, true);
                    let signed = matches!(kind, VecShiftKind::Sshr);
                    emit_load_mem(&mut asm, Reg64::Rax, Reg64::R9, CpuState::vreg_offset(vn), elem_bytes, signed);
                    match kind {
                        VecShiftKind::Shl => {
                            if shift > 0 {
                                asm.shl_ri(Reg64::Rax, shift);
                            }
                        }
                        VecShiftKind::Ushr => {
                            if shift > 0 {
                                asm.shr_ri(Reg64::Rax, shift);
                            }
                        }
                        VecShiftKind::Sshr => {
                            if shift > 0 {
                                // x86_64 SAR masks imm8 to 6 bits (64 -> 0); clamp to 63 so
                                // ARM64 SSHR #64 sign-fills the lane with 0 or -1.
                                asm.sar_ri(Reg64::Rax, shift.min((elem_bytes * 8 - 1) as u8));
                            }
                        }
                    }
                    emit_store_mem(&mut asm, Reg64::R9, CpuState::vreg_offset(vd), Reg64::Rax, elem_bytes);
                    asm.mov_ri64(Reg64::Rdx, elem_bytes as u64);
                    asm.add_rr(Reg64::R8, Reg64::Rdx, true);
                    asm.cmp_ri32(Reg64::R8, reg_bytes);
                    asm.jcc_rel32_to(0x2, loop_start); // jb
                    if !is_128 {
                        asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                        asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                    }
                }
            }
            Insn::VecShiftReg { vd, vn, vm, elem_bytes, is_128, signed } => {
                // Per-lane shift by signed low byte of Vm: >=0 => left shift, <0 => right shift
                let reg_bytes = if is_128 { 16i32 } else { 8i32 };
                let es = elem_bytes as i32;
                let es_bits = (elem_bytes * 8) as i32;
                asm.xor_rr(Reg64::R8, Reg64::R8, false);
                let loop_start = asm.current_pos();
                asm.mov_rr(Reg64::R9, Reg64::Rbx);
                asm.add_rr(Reg64::R9, Reg64::R8, true);
                emit_load_mem(&mut asm, Reg64::Rax, Reg64::R9, CpuState::vreg_offset(vn), elem_bytes, signed);
                asm.movsx8_rm(Reg64::Rcx, Reg64::R9, CpuState::vreg_offset(vm));
                asm.test_rr(Reg64::Rcx, Reg64::Rcx, true);
                let js_right = asm.jcc_rel8_placeholder(0x8); // JS -> negative = right shift
                // Left shift by CL (0 if RCX >= es_bits)
                asm.cmp_ri32(Reg64::Rcx, es_bits);
                let jae_lzero = asm.jcc_rel8_placeholder(0x3); // JAE
                asm.shl_cl(Reg64::Rax, true);
                let jmp_store1 = asm.jmp_rel8_placeholder();
                asm.patch_rel8_here(jae_lzero);
                asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                let jmp_store2 = asm.jmp_rel8_placeholder();

                // Right shift by -RCX
                asm.patch_rel8_here(js_right);
                asm.neg_r(Reg64::Rcx, true);
                asm.cmp_ri32(Reg64::Rcx, es_bits);
                let jae_rclamp = asm.jcc_rel8_placeholder(0x3); // JAE
                if signed {
                    asm.sar_cl(Reg64::Rax, true);
                } else {
                    asm.shr_cl(Reg64::Rax, true);
                }
                let jmp_store3 = asm.jmp_rel8_placeholder();
                asm.patch_rel8_here(jae_rclamp);
                if signed {
                    asm.sar_ri(Reg64::Rax, 63);
                } else {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                }

                asm.patch_rel8_here(jmp_store1);
                asm.patch_rel8_here(jmp_store2);
                asm.patch_rel8_here(jmp_store3);
                emit_store_mem(&mut asm, Reg64::R9, CpuState::vreg_offset(vd), Reg64::Rax, elem_bytes);
                asm.mov_ri64(Reg64::Rdx, es as u64);
                asm.add_rr(Reg64::R8, Reg64::Rdx, true);
                asm.cmp_ri32(Reg64::R8, reg_bytes);
                asm.jcc_rel32_to(0x2, loop_start); // jb
                if !is_128 {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::VecFneg { vd, vn, is_64, is_128 } => {
                let sign_mask = if is_64 {
                    0x8000_0000_0000_0000u64
                } else {
                    0x8000_0000_8000_0000u64
                };
                asm.mov_ri64(Reg64::Rcx, sign_mask);
                asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn));
                asm.xor_rr(Reg64::Rax, Reg64::Rcx, true);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd), Reg64::Rax);
                if is_128 {
                    asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vn) + 8);
                    asm.xor_rr(Reg64::Rax, Reg64::Rcx, true);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                } else {
                    asm.xor_rr(Reg64::Rax, Reg64::Rax, false);
                    asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vd) + 8, Reg64::Rax);
                }
            }
            Insn::LdrV { vt, rn, offset, size_bytes, mode } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                let disp = match mode {
                    AddrMode::SignedOffset => offset as i32,
                    AddrMode::PreIndex => {
                        asm.mov_ri64(Reg64::Rdx, offset as u64);
                        asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                        0
                    }
                    AddrMode::PostIndex => 0,
                };
                let mem_reg = emit_mem_base(&mut asm, Reg64::Rcx, rn, is_el0, mode != AddrMode::SignedOffset);
                emit_load_mem(&mut asm, Reg64::Rax, mem_reg, disp, size_bytes, false);
                if mode == AddrMode::PreIndex {
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
                asm.xor_rr(Reg64::R8, Reg64::R8, false);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vt), Reg64::Rax);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vt) + 8, Reg64::R8);
                if mode == AddrMode::PostIndex {
                    asm.mov_ri64(Reg64::Rdx, offset as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::StrV { vt, rn, offset, size_bytes, mode } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                let disp = match mode {
                    AddrMode::SignedOffset => offset as i32,
                    AddrMode::PreIndex => {
                        asm.mov_ri64(Reg64::Rdx, offset as u64);
                        asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                        0
                    }
                    AddrMode::PostIndex => 0,
                };
                let mem_reg = emit_mem_base(&mut asm, Reg64::Rcx, rn, is_el0, mode != AddrMode::SignedOffset);
                asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vt));
                emit_store_mem(&mut asm, mem_reg, disp, Reg64::Rax, size_bytes);
                if mode == AddrMode::PreIndex {
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
                if mode == AddrMode::PostIndex {
                    asm.mov_ri64(Reg64::Rdx, offset as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::LdrVReg { vt, rn, rm, option, shift, size_bytes } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                load_gpr(&mut asm, Reg64::Rdx, rm, false);
                match option {
                    0b010 => asm.mov32_rr(Reg64::Rdx, Reg64::Rdx), // UXTW
                    0b110 => {
                        asm.shl_ri(Reg64::Rdx, 32);
                        asm.sar_ri(Reg64::Rdx, 32);
                    } // SXTW
                    _ => {} // LSL / SXTX
                }
                if shift > 0 {
                    asm.shl_ri(Reg64::Rdx, shift);
                }
                asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                emit_load_mem(&mut asm, Reg64::Rax, Reg64::Rcx, 0, size_bytes, false);
                asm.xor_rr(Reg64::Rdx, Reg64::Rdx, false);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vt), Reg64::Rax);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vt) + 8, Reg64::Rdx);
            }
            Insn::StrVReg { vt, rn, rm, option, shift, size_bytes } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                load_gpr(&mut asm, Reg64::Rdx, rm, false);
                match option {
                    0b010 => asm.mov32_rr(Reg64::Rdx, Reg64::Rdx), // UXTW
                    0b110 => {
                        asm.shl_ri(Reg64::Rdx, 32);
                        asm.sar_ri(Reg64::Rdx, 32);
                    } // SXTW
                    _ => {} // LSL / SXTX
                }
                if shift > 0 {
                    asm.shl_ri(Reg64::Rdx, shift);
                }
                asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vt));
                emit_store_mem(&mut asm, Reg64::Rcx, 0, Reg64::Rax, size_bytes);
            }
            Insn::LdrQReg { vt, rn, rm, option, shift } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                load_gpr(&mut asm, Reg64::Rdx, rm, false);
                match option {
                    0b010 => asm.mov32_rr(Reg64::Rdx, Reg64::Rdx), // UXTW
                    0b110 => {
                        asm.shl_ri(Reg64::Rdx, 32);
                        asm.sar_ri(Reg64::Rdx, 32);
                    } // SXTW
                    _ => {} // LSL / SXTX
                }
                if shift > 0 {
                    asm.shl_ri(Reg64::Rdx, shift);
                }
                asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                asm.movdqu_xm(0, Reg64::Rcx, 0);
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vt), 0);
            }
            Insn::StrQReg { vt, rn, rm, option, shift } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                load_gpr(&mut asm, Reg64::Rdx, rm, false);
                match option {
                    0b010 => asm.mov32_rr(Reg64::Rdx, Reg64::Rdx), // UXTW
                    0b110 => {
                        asm.shl_ri(Reg64::Rdx, 32);
                        asm.sar_ri(Reg64::Rdx, 32);
                    } // SXTW
                    _ => {} // LSL / SXTX
                }
                if shift > 0 {
                    asm.shl_ri(Reg64::Rdx, shift);
                }
                asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                emit_strip_tbi0_el0(&mut asm, Reg64::Rcx, rn, is_el0);
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vt));
                asm.movdqu_mx(Reg64::Rcx, 0, 0);
            }
            Insn::LdrQ { vt, rn, offset, mode } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                let disp = match mode {
                    AddrMode::SignedOffset => offset as i32,
                    AddrMode::PreIndex => {
                        asm.mov_ri64(Reg64::Rdx, offset as u64);
                        asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                        0
                    }
                    AddrMode::PostIndex => 0,
                };
                let mem_reg = emit_mem_base(&mut asm, Reg64::Rcx, rn, is_el0, mode != AddrMode::SignedOffset);
                asm.movdqu_xm(0, mem_reg, disp);
                if mode == AddrMode::PreIndex {
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vt), 0);
                if mode == AddrMode::PostIndex {
                    asm.mov_ri64(Reg64::Rdx, offset as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::StrQ { vt, rn, offset, mode } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                let disp = match mode {
                    AddrMode::SignedOffset => offset as i32,
                    AddrMode::PreIndex => {
                        asm.mov_ri64(Reg64::Rdx, offset as u64);
                        asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                        0
                    }
                    AddrMode::PostIndex => 0,
                };
                let mem_reg = emit_mem_base(&mut asm, Reg64::Rcx, rn, is_el0, mode != AddrMode::SignedOffset);
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vt));
                asm.movdqu_mx(mem_reg, disp, 0);
                if mode == AddrMode::PreIndex {
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
                if mode == AddrMode::PostIndex {
                    asm.mov_ri64(Reg64::Rdx, offset as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::LdpQ { vt, vt2, rn, simm, mode } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                let disp = match mode {
                    AddrMode::SignedOffset => simm as i32,
                    AddrMode::PreIndex => {
                        asm.mov_ri64(Reg64::Rdx, simm as u64);
                        asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                        0
                    }
                    AddrMode::PostIndex => 0,
                };
                let mem_reg = emit_mem_base(&mut asm, Reg64::Rcx, rn, is_el0, mode != AddrMode::SignedOffset);
                asm.movdqu_xm(0, mem_reg, disp);
                asm.movdqu_xm(1, mem_reg, disp + 16);
                if mode == AddrMode::PreIndex {
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vt), 0);
                asm.movdqu_mx(Reg64::Rbx, CpuState::vreg_offset(vt2), 1);
                if mode == AddrMode::PostIndex {
                    asm.mov_ri64(Reg64::Rdx, simm as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::StpQ { vt, vt2, rn, simm, mode } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                let disp = match mode {
                    AddrMode::SignedOffset => simm as i32,
                    AddrMode::PreIndex => {
                        asm.mov_ri64(Reg64::Rdx, simm as u64);
                        asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                        0
                    }
                    AddrMode::PostIndex => 0,
                };
                let mem_reg = emit_mem_base(&mut asm, Reg64::Rcx, rn, is_el0, mode != AddrMode::SignedOffset);
                asm.movdqu_xm(0, Reg64::Rbx, CpuState::vreg_offset(vt));
                asm.movdqu_xm(1, Reg64::Rbx, CpuState::vreg_offset(vt2));
                asm.movdqu_mx(mem_reg, disp, 0);
                asm.movdqu_mx(mem_reg, disp + 16, 1);
                if mode == AddrMode::PreIndex {
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
                if mode == AddrMode::PostIndex {
                    asm.mov_ri64(Reg64::Rdx, simm as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::LdpV { vt, vt2, rn, simm, size_bytes, mode } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                let disp = match mode {
                    AddrMode::SignedOffset => simm as i32,
                    AddrMode::PreIndex => {
                        asm.mov_ri64(Reg64::Rdx, simm as u64);
                        asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                        0
                    }
                    AddrMode::PostIndex => 0,
                };
                let mem_reg = emit_mem_base(&mut asm, Reg64::Rcx, rn, is_el0, mode != AddrMode::SignedOffset);
                emit_load_mem(&mut asm, Reg64::Rax, mem_reg, disp, size_bytes, false);
                emit_load_mem(&mut asm, Reg64::R8, mem_reg, disp + (size_bytes as i32), size_bytes, false);
                if mode == AddrMode::PreIndex {
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
                asm.xor_rr(Reg64::R9, Reg64::R9, false);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vt), Reg64::Rax);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vt) + 8, Reg64::R9);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vt2), Reg64::R8);
                asm.mov_mr(Reg64::Rbx, CpuState::vreg_offset(vt2) + 8, Reg64::R9);
                if mode == AddrMode::PostIndex {
                    asm.mov_ri64(Reg64::Rdx, simm as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            Insn::StpV { vt, vt2, rn, simm, size_bytes, mode } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, true);
                let disp = match mode {
                    AddrMode::SignedOffset => simm as i32,
                    AddrMode::PreIndex => {
                        asm.mov_ri64(Reg64::Rdx, simm as u64);
                        asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                        0
                    }
                    AddrMode::PostIndex => 0,
                };
                let mem_reg = emit_mem_base(&mut asm, Reg64::Rcx, rn, is_el0, mode != AddrMode::SignedOffset);
                asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::vreg_offset(vt));
                asm.mov_rm(Reg64::R8, Reg64::Rbx, CpuState::vreg_offset(vt2));
                emit_store_mem(&mut asm, mem_reg, disp, Reg64::Rax, size_bytes);
                emit_store_mem(&mut asm, mem_reg, disp + (size_bytes as i32), Reg64::R8, size_bytes);
                if mode == AddrMode::PreIndex {
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
                if mode == AddrMode::PostIndex {
                    asm.mov_ri64(Reg64::Rdx, simm as u64);
                    asm.add_rr(Reg64::Rcx, Reg64::Rdx, true);
                    store_gpr(&mut asm, rn, Reg64::Rcx, true, true);
                }
            }
            // Fast-stub Arm64e PAC instructions
            Insn::PacSign { .. } => {
                // Architectural no-op when PAC keys are disabled (ID_AA64ISAR1_EL1.APA/API=0):
                // preserves canonical pointers across non-PAC ERET/sendsig and eliminates
                // overhead on every ARM64e PACIBSP function prologue.
            }
            Insn::PacStrip { rd } => {
                load_gpr(&mut asm, Reg64::Rax, rd, false);
                emit_pac_strip(&mut asm, Reg64::Rax);
                store_gpr(&mut asm, rd, Reg64::Rax, false, true);
            }
            Insn::Pacga { rd, rn, rm } => {
                // Fast-stub PACGA: deterministic 32-bit tag in upper half of Xd from (Xn, Xm)
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                load_gpr(&mut asm, Reg64::Rcx, rm, true); // Rm=31 means SP in PACGA
                asm.xor_rr(Reg64::Rax, Reg64::Rcx, true);
                asm.mov_ri64(Reg64::Rdx, 0x9E37_79B9_7F4A_7C15);
                asm.imul_rr(Reg64::Rax, Reg64::Rdx, true);
                asm.mov_ri64(Reg64::Rdx, 0xFFFF_FFFF_0000_0000);
                asm.and_rr(Reg64::Rax, Reg64::Rdx, true);
                store_gpr(&mut asm, rd, Reg64::Rax, false, true);
            }
            // Terminators
            Insn::B { offset } => {
                let target = cur_pc.wrapping_add_signed(offset);
                let patch_offset = asm.emit_chain_placeholder_with_budget(CpuState::OFF_CHAIN_BUDGET);
                chain_sites[0] = Some(ChainSite {
                    patch_offset,
                    target_guest_pc: target,
                });
                asm.mov_ri64(Reg64::Rax, target);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                terminated = true;
                break;
            }
            Insn::Bl { offset } => {
                let target = cur_pc.wrapping_add_signed(offset);
                asm.mov_ri64(Reg64::Rax, next_pc);
                asm.mov_mr(Reg64::Rbx, CpuState::reg_offset(30), Reg64::Rax);
                let patch_offset = asm.emit_chain_placeholder_with_budget(CpuState::OFF_CHAIN_BUDGET);
                chain_sites[0] = Some(ChainSite {
                    patch_offset,
                    target_guest_pc: target,
                });
                asm.mov_ri64(Reg64::Rax, target);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                terminated = true;
                break;
            }
            Insn::BCond { cond, offset } => {
                let taken = cur_pc.wrapping_add_signed(offset);
                if let Some(cc) = emit_cond_test_cc(&mut asm, cond) {
                    chain_sites = emit_chained_cond_branch(&mut asm, cc, taken, next_pc);
                } else {
                    let patch_offset = asm.emit_chain_placeholder_with_budget(CpuState::OFF_CHAIN_BUDGET);
                    chain_sites[0] = Some(ChainSite { patch_offset, target_guest_pc: taken });
                    asm.mov_ri64(Reg64::Rax, taken);
                    asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                }
                terminated = true;
                break;
            }
            Insn::Cbz { rt, offset, is_64 } => {
                let taken = cur_pc.wrapping_add_signed(offset);
                load_gpr(&mut asm, Reg64::Rcx, rt, false);
                asm.test_rr(Reg64::Rcx, Reg64::Rcx, is_64);
                chain_sites = emit_chained_cond_branch(&mut asm, 0x4, taken, next_pc); // JE (ZF=1)
                terminated = true;
                break;
            }
            Insn::Cbnz { rt, offset, is_64 } => {
                let taken = cur_pc.wrapping_add_signed(offset);
                load_gpr(&mut asm, Reg64::Rcx, rt, false);
                asm.test_rr(Reg64::Rcx, Reg64::Rcx, is_64);
                chain_sites = emit_chained_cond_branch(&mut asm, 0x5, taken, next_pc); // JNE (ZF=0)
                terminated = true;
                break;
            }
            Insn::Tbz { rt, bit, offset } => {
                let taken = cur_pc.wrapping_add_signed(offset);
                load_gpr(&mut asm, Reg64::Rcx, rt, false);
                asm.bt_ri(Reg64::Rcx, bit);
                chain_sites = emit_chained_cond_branch(&mut asm, 0x3, taken, next_pc); // JAE (CF=0)
                terminated = true;
                break;
            }
            Insn::Tbnz { rt, bit, offset } => {
                let taken = cur_pc.wrapping_add_signed(offset);
                load_gpr(&mut asm, Reg64::Rcx, rt, false);
                asm.bt_ri(Reg64::Rcx, bit);
                chain_sites = emit_chained_cond_branch(&mut asm, 0x2, taken, next_pc); // JB (CF=1)
                terminated = true;
                break;
            }
            Insn::Br { rn } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                emit_indirect_dispatch(&mut asm, (guest_pc >> 63) == 0);
                terminated = true;
                break;
            }
            Insn::Blr { rn } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, false);
                asm.mov_ri64(Reg64::Rax, next_pc);
                asm.mov_mr(Reg64::Rbx, CpuState::reg_offset(30), Reg64::Rax);
                asm.mov_rr(Reg64::Rax, Reg64::Rcx);
                emit_indirect_dispatch(&mut asm, (guest_pc >> 63) == 0);
                terminated = true;
                break;
            }
            Insn::Ret { rn } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                emit_indirect_dispatch(&mut asm, (guest_pc >> 63) == 0);
                terminated = true;
                break;
            }
            Insn::Eret { auth } => {
                asm.mov_ri64(Reg64::Rax, u64::from(auth));
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXIT_ARG, Reg64::Rax);
                exit_reason = ExitReason::Eret;
                terminated = true;
                break;
            }
            Insn::Braa { rn } => {
                load_gpr(&mut asm, Reg64::Rax, rn, false);
                emit_pac_strip(&mut asm, Reg64::Rax);
                emit_indirect_dispatch(&mut asm, (guest_pc >> 63) == 0);
                terminated = true;
                break;
            }
            Insn::Blraa { rn } => {
                load_gpr(&mut asm, Reg64::Rcx, rn, false);
                emit_pac_strip(&mut asm, Reg64::Rcx);
                asm.mov_ri64(Reg64::Rax, next_pc);
                asm.mov_mr(Reg64::Rbx, CpuState::reg_offset(30), Reg64::Rax);
                asm.mov_rr(Reg64::Rax, Reg64::Rcx);
                emit_indirect_dispatch(&mut asm, (guest_pc >> 63) == 0);
                terminated = true;
                break;
            }
            Insn::Retaa => {
                // Fast-stub Arm64e RETAA/RETAB: strip PAC tag from X30 and inline-dispatch
                asm.mov_rm(Reg64::Rax, Reg64::Rbx, CpuState::reg_offset(30));
                emit_pac_strip(&mut asm, Reg64::Rax);
                emit_indirect_dispatch(&mut asm, (guest_pc >> 63) == 0);
                terminated = true;
                break;
            }
            Insn::Brk { imm16 } => {
                asm.mov_ri64(Reg64::Rax, cur_pc);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                asm.mov_ri64(Reg64::Rax, imm16 as u64);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXIT_ARG, Reg64::Rax);
                exit_reason = ExitReason::Brk;
                terminated = true;
                break;
            }
            Insn::Svc { imm16 } => {
                asm.mov_ri64(Reg64::Rax, next_pc);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                asm.mov_ri64(Reg64::Rax, imm16 as u64);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXIT_ARG, Reg64::Rax);
                exit_reason = ExitReason::Svc;
                terminated = true;
                break;
            }
            Insn::Hvc { imm16 } => {
                asm.mov_ri64(Reg64::Rax, next_pc);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                asm.mov_ri64(Reg64::Rax, imm16 as u64);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXIT_ARG, Reg64::Rax);
                exit_reason = ExitReason::Hvc;
                terminated = true;
                break;
            }
            Insn::Wfi => {
                asm.mov_ri64(Reg64::Rax, next_pc);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                asm.mov_ri64(Reg64::Rax, 0xD503_207F);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXIT_ARG, Reg64::Rax);
                exit_reason = ExitReason::NextBlock;
                terminated = true;
                break;
            }
            Insn::Hlt { imm16 } => {
                asm.mov_ri64(Reg64::Rax, next_pc);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                asm.mov_ri64(Reg64::Rax, imm16 as u64);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXIT_ARG, Reg64::Rax);
                exit_reason = ExitReason::Hlt;
                terminated = true;
                break;
            }
            Insn::Unknown(raw) => {
                asm.mov_ri64(Reg64::Rax, cur_pc);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
                asm.mov_ri64(Reg64::Rax, raw as u64);
                asm.mov_mr(Reg64::Rbx, CpuState::OFF_EXIT_ARG, Reg64::Rax);
                exit_reason = ExitReason::Unimplemented;
                terminated = true;
                break;
            }
        }

        cur_pc = next_pc;
    }

    if !terminated {
        let patch_offset = asm.emit_chain_placeholder_with_budget(CpuState::OFF_CHAIN_BUDGET);
        chain_sites[0] = Some(ChainSite { patch_offset, target_guest_pc: cur_pc });
        asm.mov_ri64(Reg64::Rax, cur_pc);
        asm.mov_mr(Reg64::Rbx, CpuState::OFF_PC, Reg64::Rax);
    }

    // Epilogue: return ExitReason in RAX
    asm.mov_ri64(Reg64::Rax, exit_reason as u64);
    asm.pop(Reg64::Rbx);
    asm.ret();

    if asm.is_overflow() {
        return Err(TranslateError::CodeCacheFull);
    }

    Ok(TranslatedBlock {
        guest_pc,
        host_offset: 0,
        host_len: asm.len(),
        body_offset,
        guest_insns: insn_count,
        chain_sites,
    })
}
