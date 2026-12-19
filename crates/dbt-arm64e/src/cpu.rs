//! vCPU state for Arm64e guest execution on bare-metal x86_64.

#[repr(u64)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitReason {
    /// Normal end of translated basic block; `cpu.pc` holds next guest PC.
    NextBlock = 0,
    /// Guest executed `SVC #imm`; `cpu.exit_arg` holds `imm`.
    Svc = 1,
    /// Guest executed `HLT #imm`; `cpu.exit_arg` holds `imm`.
    Hlt = 2,
    /// Guest executed `MSR`/`MRS` requiring monitor handling (e.g. TTBR/SCTLR).
    /// `exit_arg` packing: bits[15:0]=sysreg_id, bits[20:16]=rt, bit[21]=is_write.
    SysReg = 3,
    /// Guest hit an unimplemented instruction; `cpu.exit_arg` holds raw opcode.
    Unimplemented = 4,
    /// Guest executed `TLBI` (TLB invalidation); `cpu.exit_arg` holds raw opcode.
    Tlbi = 5,
    /// Guest executed `BRK #imm16` (XNU panic/breakpoint); `cpu.exit_arg` holds `imm16`.
    Brk = 6,
    /// Guest executed `HVC #imm16` / `SMC #imm16` (SMCCC / Apple vma2 PV call).
    Hvc = 7,
    /// Guest executed `AT S1E1R/W` (address translation -> updates `PAR_EL1`).
    AtTranslate = 8,
    /// Guest took a synchronous Data Abort on an unmapped guest page -> deliver to `VBAR_EL1`.
    DataAbort = 9,
    /// Guest executed `ERET` / `ERETAA` / `ERETAB` -> restore `ELR_EL1` & `SPSR_EL1`.
    Eret = 10,
}

impl ExitReason {
    pub fn from_u64(v: u64) -> Self {
        match v {
            0 => Self::NextBlock,
            1 => Self::Svc,
            2 => Self::Hlt,
            3 => Self::SysReg,
            5 => Self::Tlbi,
            6 => Self::Brk,
            7 => Self::Hvc,
            8 => Self::AtTranslate,
            9 => Self::DataAbort,
            10 => Self::Eret,
            _ => Self::Unimplemented,
        }
    }
}

/// Standard ARM64 & Apple Silicon system register 16-bit IDs:
/// `(op0 << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2`
pub mod sysreg {
    pub const fn encode(op0: u8, op1: u8, crn: u8, crm: u8, op2: u8) -> u16 {
        ((op0 as u16) << 14)
            | ((op1 as u16) << 11)
            | ((crn as u16) << 7)
            | ((crm as u16) << 3)
            | (op2 as u16)
    }

    pub const MIDR_EL1: u16 = encode(3, 0, 0, 0, 0);
    pub const MPIDR_EL1: u16 = encode(3, 0, 0, 0, 5);
    pub const ID_AA64PFR0_EL1: u16 = encode(3, 0, 0, 4, 0);
    pub const ID_AA64DFR0_EL1: u16 = encode(3, 0, 0, 5, 0);
    pub const ID_AA64ISAR0_EL1: u16 = encode(3, 0, 0, 6, 0);
    pub const ID_AA64MMFR0_EL1: u16 = encode(3, 0, 0, 7, 0);
    pub const CTR_EL0: u16 = encode(3, 3, 0, 0, 1);
    pub const DCZID_EL0: u16 = encode(3, 3, 0, 0, 7);
    pub const CLIDR_EL1: u16 = encode(3, 1, 0, 0, 1);
    pub const CCSIDR_EL1: u16 = encode(3, 1, 0, 0, 0);
    pub const CSSELR_EL1: u16 = encode(3, 2, 0, 0, 0);
    pub const SCTLR_EL1: u16 = encode(3, 0, 1, 0, 0);
    pub const CPACR_EL1: u16 = encode(3, 0, 1, 0, 2);
    pub const TTBR0_EL1: u16 = encode(3, 0, 2, 0, 0);
    pub const TTBR1_EL1: u16 = encode(3, 0, 2, 0, 1);
    pub const TCR_EL1: u16 = encode(3, 0, 2, 0, 2);
    pub const SPSR_EL1: u16 = encode(3, 0, 4, 0, 0);
    pub const ELR_EL1: u16 = encode(3, 0, 4, 0, 1);
    pub const SP_EL0: u16 = encode(3, 0, 4, 1, 0);
    pub const SPSEL: u16 = encode(3, 0, 4, 2, 0);
    pub const CURRENT_EL: u16 = encode(3, 0, 4, 2, 2);
    pub const NZCV: u16 = encode(3, 3, 4, 2, 0);
    pub const DAIF: u16 = encode(3, 3, 4, 2, 1);
    pub const PAN: u16 = encode(3, 0, 4, 2, 3);
    pub const ESR_EL1: u16 = encode(3, 0, 5, 2, 0);
    pub const FAR_EL1: u16 = encode(3, 0, 6, 0, 0);
    pub const PAR_EL1: u16 = encode(3, 0, 7, 4, 0);
    pub const MAIR_EL1: u16 = encode(3, 0, 10, 2, 0);
    pub const VBAR_EL1: u16 = encode(3, 0, 12, 0, 0);
    pub const ISR_EL1: u16 = encode(3, 0, 12, 1, 0);
    pub const TPIDR_EL0: u16 = encode(3, 3, 13, 0, 2);
    pub const TPIDRRO_EL0: u16 = encode(3, 3, 13, 0, 3);
    pub const TPIDR_EL1: u16 = encode(3, 0, 13, 0, 4);
    pub const CNTFRQ_EL0: u16 = encode(3, 3, 14, 0, 0);
    pub const CNTPCT_EL0: u16 = encode(3, 3, 14, 0, 1);
    pub const CNTVCT_EL0: u16 = encode(3, 3, 14, 0, 2);
    pub const CNTP_TVAL_EL0: u16 = encode(3, 3, 14, 2, 0);
    pub const CNTP_CTL_EL0: u16 = encode(3, 3, 14, 2, 1);
    pub const CNTP_CVAL_EL0: u16 = encode(3, 3, 14, 2, 2);
    pub const PMCCNTR_EL0: u16 = encode(3, 3, 9, 13, 0);
    pub const CNTV_TVAL_EL0: u16 = encode(3, 3, 14, 3, 0);
    pub const CNTV_CTL_EL0: u16 = encode(3, 3, 14, 3, 1);
    pub const CNTV_CVAL_EL0: u16 = encode(3, 3, 14, 3, 2);
    pub const ICC_IAR0_EL1: u16 = encode(3, 0, 12, 8, 0);
    pub const ICC_EOIR0_EL1: u16 = encode(3, 0, 12, 8, 1);
    pub const ICC_IAR1_EL1: u16 = encode(3, 0, 12, 12, 0);
    pub const ICC_EOIR1_EL1: u16 = encode(3, 0, 12, 12, 1);
    pub const ICC_SGI1R_EL1: u16 = encode(3, 0, 12, 11, 5);
    pub const ICC_SRE_EL1: u16 = encode(3, 0, 12, 12, 5);
    pub const ICC_PMR_EL1: u16 = encode(3, 0, 4, 6, 0);
    pub const ICC_RPR_EL1: u16 = encode(3, 0, 12, 11, 3);
    pub const ICC_BPR1_EL1: u16 = encode(3, 0, 12, 12, 3);
    pub const ICC_CTLR_EL1: u16 = encode(3, 0, 12, 12, 4);
    pub const ICC_IGRPEN1_EL1: u16 = encode(3, 0, 12, 12, 7);
    /// Apple Silicon SPRR_PERM_EL1 (`S3_6_C15_C1_5`)
    pub const APPLE_SPRR_PERM_EL1: u16 = encode(3, 6, 15, 1, 5);
}

/// Per-vCPU architectural state, referenced via `RBX` inside translated x86_64 code.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct CpuState {
    /// General-purpose registers X0..X30 (offset 0..248)
    pub x: [u64; 31],
    /// Stack pointer SP (offset 248)
    pub sp: u64,
    /// Guest program counter PC (offset 256)
    pub pc: u64,
    /// PSTATE NZCV flags in bits [31:28] (offset 264)
    pub nzcv: u64,
    /// Auxiliary argument for monitor exits (offset 272)
    pub exit_arg: u64,
    /// System registers (offsets 280..)
    pub tpidr_el0: u64,
    pub tpidr_el1: u64,
    pub ttbr0_el1: u64,
    pub ttbr1_el1: u64,
    pub vbar_el1: u64,
    pub sctlr_el1: u64,
    pub tcr_el1: u64,
    pub mair_el1: u64,
    pub cntfrq_el0: u64,
    pub midr_el1: u64,
    pub mpidr_el1: u64,
    pub current_el: u64,
    pub daif: u64,
    /// Apple Silicon SPRR stub register
    pub sprr_perm_el1: u64,
    /// Exclusive monitor state for LDXR/STXR (backed by x86_64 `lock cmpxchg`)
    pub excl_addr: u64,
    pub excl_val: u64,
    pub cpacr_el1: u64,
    /// Banked stack pointers for `MSR SPSel, #0/#1` (`sp` always holds the active SP)
    pub sp_el0: u64,
    pub sp_el1: u64,
    pub sp_sel: u64,
    /// Physical Address Register updated by `AT S1E1*` instructions
    pub par_el1: u64,
    /// 32 x 128-bit NEON / FP vector registers V0..V31 (Q0..Q31), 16-byte aligned (offset 56*8=448)
    pub v: [[u64; 2]; 32],
    /// Exception state registers for synchronous Data Abort / `ERET` delivery
    pub esr_el1: u64,
    pub far_el1: u64,
    pub elr_el1: u64,
    pub spsr_el1: u64,
    /// PSTATE.PAN bit (bit 22 = `0x0040_0000`)
    pub pan: u64,
    /// ARM Generic Virtual Timer (`CNTV_CTL_EL0` & `CNTV_CVAL_EL0`)
    pub cntv_ctl_el0: u64,
    pub cntv_cval_el0: u64,
    /// Pending GICv3 SGI bitmask (bits 0..15 for SGI INTIDs 0..15)
    pub pending_sgi: u64,
    /// Pending GICv3 SPI bitmask for INTIDs 64..127 (bit N = INTID 64+N)
    pub pending_spi_hi: u64,
    /// User-space read-only Thread ID / pthread TSD base (`TPIDRRO_EL0`)
    pub tpidrro_el0: u64,
    /// Exclusive monitor upper 64-bit value for 128-bit LDXP/STXP pairs
    pub excl_val_hi: u64,
    /// Remaining direct-chained basic blocks before returning to monitor loop (prevents IRQ/timer starvation)
    pub chain_budget: i64,
    /// Pointer to per-CPU 1024-entry L1 indirect branch cache (`[IndirectCacheEntry; 1024]`, 0 = disabled)
    pub indirect_cache: u64,
    /// ARM Generic EL1 Physical Timer (`CNTP_CTL_EL0` & `CNTP_CVAL_EL0` -> PPI 30 for Windows ARM64)
    pub cntp_ctl_el0: u64,
    pub cntp_cval_el0: u64,
    /// GICv3 CPU Interface Priority Mask (`ICC_PMR_EL1`, default 0xFF = unmask all)
    pub icc_pmr_el1: u64,
    /// GICv3 active INTID bitmask (0..63): set on ICC_IAR1_EL1 read, cleared on ICC_EOIR1_EL1 write
    pub icc_active_mask: u64,
    /// GICv3 Group 1 Interrupt Enable (`ICC_IGRPEN1_EL1`, default 1)
    pub icc_igrpen1_el1: u64,
}

impl CpuState {
    pub const fn new() -> Self {
        Self {
            x: [0; 31],
            sp: 0,
            pc: 0,
            nzcv: 0,
            exit_arg: 0,
            tpidr_el0: 0,
            tpidr_el1: 0,
            ttbr0_el1: 0,
            ttbr1_el1: 0,
            vbar_el1: 0,
            sctlr_el1: 0,
            tcr_el1: 0,
            mair_el1: 0,
            cntfrq_el0: 24_000_000,      // Standard Apple Silicon 24 MHz counter frequency
            midr_el1: 0x610F_0220,       // Apple M1 Firestorm MIDR_EL1
            mpidr_el1: 0x8000_0000,      // Core 0
            current_el: 1 << 2,          // EL1
            daif: 0x3C0,                 // DAIF masked on boot
            sprr_perm_el1: 0,
            excl_addr: 0,
            excl_val: 0,
            cpacr_el1: 3 << 20,          // FPEN = 0b11 (FP/NEON enabled)
            sp_el0: 0,
            sp_el1: 0,
            sp_sel: 1,                   // EL1 boots with SPSel = 1 (SP_EL1 active)
            par_el1: 0,
            v: [[0; 2]; 32],
            esr_el1: 0,
            far_el1: 0,
            elr_el1: 0,
            spsr_el1: 0,
            pan: 0,
            cntv_ctl_el0: 0,
            cntv_cval_el0: u64::MAX,
            pending_sgi: 0,
            pending_spi_hi: 0,
            tpidrro_el0: 0,
            excl_val_hi: 0,
            chain_budget: 256,
            indirect_cache: 0,
            cntp_ctl_el0: 0,
            cntp_cval_el0: u64::MAX,
            icc_pmr_el1: 0xFF,
            icc_active_mask: 0,
            icc_igrpen1_el1: 1,
        }
    }

    pub const OFF_X0: i32 = 0;
    pub const OFF_SP: i32 = 31 * 8;
    pub const OFF_PC: i32 = 32 * 8;
    pub const OFF_NZCV: i32 = 33 * 8;
    pub const OFF_EXIT_ARG: i32 = 34 * 8;
    pub const OFF_TPIDR_EL0: i32 = 35 * 8;
    pub const OFF_TPIDR_EL1: i32 = 36 * 8;
    pub const OFF_TTBR0_EL1: i32 = 37 * 8;
    pub const OFF_TTBR1_EL1: i32 = 38 * 8;
    pub const OFF_VBAR_EL1: i32 = 39 * 8;
    pub const OFF_SCTLR_EL1: i32 = 40 * 8;
    pub const OFF_TCR_EL1: i32 = 41 * 8;
    pub const OFF_MAIR_EL1: i32 = 42 * 8;
    pub const OFF_CNTFRQ_EL0: i32 = 43 * 8;
    pub const OFF_MIDR_EL1: i32 = 44 * 8;
    pub const OFF_MPIDR_EL1: i32 = 45 * 8;
    pub const OFF_CURRENT_EL: i32 = 46 * 8;
    pub const OFF_DAIF: i32 = 47 * 8;
    pub const OFF_SPRR_PERM_EL1: i32 = 48 * 8;
    pub const OFF_EXCL_ADDR: i32 = 49 * 8;
    pub const OFF_EXCL_VAL: i32 = 50 * 8;
    pub const OFF_CPACR_EL1: i32 = 51 * 8;
    pub const OFF_SP_EL0: i32 = 52 * 8;
    pub const OFF_SP_EL1: i32 = 53 * 8;
    pub const OFF_SP_SEL: i32 = 54 * 8;
    pub const OFF_PAR_EL1: i32 = 55 * 8;
    // 16-byte aligned (56 * 8 = 448) for `v: [[u64; 2]; 32]`
    pub const OFF_V0: i32 = 56 * 8;
    pub const OFF_ESR_EL1: i32 = 120 * 8;
    pub const OFF_FAR_EL1: i32 = 121 * 8;
    pub const OFF_ELR_EL1: i32 = 122 * 8;
    pub const OFF_SPSR_EL1: i32 = 123 * 8;
    pub const OFF_PAN: i32 = 124 * 8;
    pub const OFF_CNTV_CTL_EL0: i32 = 125 * 8;
    pub const OFF_CNTV_CVAL_EL0: i32 = 126 * 8;
    pub const OFF_PENDING_SGI: i32 = 127 * 8;
    pub const OFF_PENDING_SPI_HI: i32 = 128 * 8;
    pub const OFF_TPIDRRO_EL0: i32 = 129 * 8;
    pub const OFF_EXCL_VAL_HI: i32 = 130 * 8;
    pub const OFF_CHAIN_BUDGET: i32 = 131 * 8;
    pub const OFF_INDIRECT_CACHE: i32 = 132 * 8;
    pub const OFF_CNTP_CTL_EL0: i32 = 133 * 8;
    pub const OFF_CNTP_CVAL_EL0: i32 = 134 * 8;
    pub const OFF_ICC_PMR_EL1: i32 = 135 * 8;
    pub const OFF_ICC_ACTIVE_MASK: i32 = 136 * 8;
    pub const OFF_ICC_IGRPEN1_EL1: i32 = 137 * 8;

    #[inline]
    pub const fn reg_offset(reg: u8) -> i32 {
        (reg as i32) * 8
    }

    #[inline]
    pub const fn vreg_offset(vreg: u8) -> i32 {
        Self::OFF_V0 + (vreg as i32) * 16
    }
}
