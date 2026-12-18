//! Arm64e instruction decoder for XNU early-boot & baseline DBT.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cond {
    Eq = 0x0,
    Ne = 0x1,
    Cs = 0x2,
    Cc = 0x3,
    Mi = 0x4,
    Pl = 0x5,
    Vs = 0x6,
    Vc = 0x7,
    Hi = 0x8,
    Ls = 0x9,
    Ge = 0xA,
    Lt = 0xB,
    Gt = 0xC,
    Le = 0xD,
    Al = 0xE,
    Nv = 0xF,
}

impl Cond {
    pub fn from_u8(v: u8) -> Self {
        match v & 0xF {
            0x0 => Self::Eq,
            0x1 => Self::Ne,
            0x2 => Self::Cs,
            0x3 => Self::Cc,
            0x4 => Self::Mi,
            0x5 => Self::Pl,
            0x6 => Self::Vs,
            0x7 => Self::Vc,
            0x8 => Self::Hi,
            0x9 => Self::Ls,
            0xA => Self::Ge,
            0xB => Self::Lt,
            0xC => Self::Gt,
            0xD => Self::Le,
            0xE => Self::Al,
            _ => Self::Nv,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddrMode {
    SignedOffset,
    PreIndex,
    PostIndex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CselOp {
    Csel,
    Csinc,
    Csinv,
    Csneg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftOp {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicOp {
    Add,
    Clr,
    Eor,
    Set,
    Smax,
    Smin,
    Umax,
    Umin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VecShiftKind {
    Shl,
    Ushr,
    Sshr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Insn {
    Nop,
    /// Barrier (DMB/DSB/ISB)
    Barrier,
    /// Clear exclusive monitor (`CLREX`)
    Clrex,
    /// Cache maintenance (`IC`, `DC`)
    SysMaint,
    /// Data Cache Zero by VA (`DC ZVA, Xt`) — zeroes 64-byte cache line aligned down
    DcZva { rt: u8 },
    /// TLB invalidation (`TLBI`)
    Tlbi { raw: u32 },
    /// Address translation (`AT S1E1R/W, Xt`) -> populates `PAR_EL1`
    At { rt: u8 },
    Movz { rd: u8, imm16: u16, shift: u8, is_64: bool },
    Movk { rd: u8, imm16: u16, shift: u8, is_64: bool },
    Movn { rd: u8, imm16: u16, shift: u8, is_64: bool },
    AddImm { rd: u8, rn: u8, imm: u64, set_flags: bool, is_64: bool },
    SubImm { rd: u8, rn: u8, imm: u64, set_flags: bool, is_64: bool },
    AddReg { rd: u8, rn: u8, rm: u8, shift: ShiftOp, amount: u8, set_flags: bool, is_64: bool },
    SubReg { rd: u8, rn: u8, rm: u8, shift: ShiftOp, amount: u8, set_flags: bool, is_64: bool },
    /// Extended-register ADD/SUB (`UXTW`/`SXTW`/`UXTX` + left shift 0..4)
    AddSubExt { rd: u8, rn: u8, rm: u8, is_sub: bool, set_flags: bool, option: u8, shift: u8, is_64: bool },
    /// Add/Subtract with carry (`ADC`/`ADCS`/`SBC`/`SBCS`)
    AdcSbc { rd: u8, rn: u8, rm: u8, is_sub: bool, set_flags: bool, is_64: bool },
    AndReg { rd: u8, rn: u8, rm: u8, shift: ShiftOp, amount: u8, invert: bool, set_flags: bool, is_64: bool },
    OrrReg { rd: u8, rn: u8, rm: u8, shift: ShiftOp, amount: u8, invert: bool, is_64: bool },
    EorReg { rd: u8, rn: u8, rm: u8, shift: ShiftOp, amount: u8, invert: bool, is_64: bool },
    /// Data-processing 1-source: `CLZ`, `CLS`, `REV`, `REV32`, `RBIT`
    Clz { rd: u8, rn: u8, is_64: bool },
    Cls { rd: u8, rn: u8, is_64: bool },
    Rev { rd: u8, rn: u8, is_64: bool },
    Rev32 { rd: u8, rn: u8 },
    Rev16 { rd: u8, rn: u8, is_64: bool },
    Rbit { rd: u8, rn: u8, is_64: bool },
    /// Logical immediate (`AND`, `ORR`, `EOR`, `ANDS`/`TST`)
    AndImm { rd: u8, rn: u8, imm: u64, set_flags: bool, is_64: bool },
    OrrImm { rd: u8, rn: u8, imm: u64, is_64: bool },
    EorImm { rd: u8, rn: u8, imm: u64, is_64: bool },
    /// Unsigned bitfield move (`LSL`, `LSR`, `UBFX`, `UXTB`, `UXTH`)
    Ubfm { rd: u8, rn: u8, immr: u8, imms: u8, is_64: bool },
    /// Signed bitfield move (`ASR`, `SBFX`, `SXTB`, `SXTH`, `SXTW`)
    Sbfm { rd: u8, rn: u8, immr: u8, imms: u8, is_64: bool },
    /// Bitfield move (`BFI`, `BFXIL`)
    Bfm { rd: u8, rn: u8, immr: u8, imms: u8, is_64: bool },
    /// Variable shift (`LSLV`, `LSRV`, `ASRV`, `RORV`)
    ShiftVar { rd: u8, rn: u8, rm: u8, op: ShiftOp, is_64: bool },
    /// Division (`UDIV`, `SDIV`)
    Div { rd: u8, rn: u8, rm: u8, signed: bool, is_64: bool },
    /// Multiply-add/sub (`MADD`/`MSUB`/`MUL`/`MNEG`)
    Madd { rd: u8, rn: u8, rm: u8, ra: u8, is_sub: bool, is_64: bool },
    /// Widening 32x32->64 multiply-add/sub (`SMADDL`/`SMSUBL`/`UMADDL`/`UMSUBL`)
    Maddl { rd: u8, rn: u8, rm: u8, ra: u8, signed: bool, is_sub: bool },
    /// High 64 bits of 64x64->128 multiply (`SMULH`/`UMULH`)
    Mulh { rd: u8, rn: u8, rm: u8, signed: bool },
    /// Conditional select (`CSEL`, `CSINC`, `CSINV`, `CSNEG`)
    CondSelect { rd: u8, rn: u8, rm: u8, cond: Cond, op: CselOp, is_64: bool },
    /// Conditional compare (`CCMP` / `CCMN`, register or 5-bit imm)
    Ccmp { rn: u8, rm_or_imm: u8, is_imm: bool, is_cmn: bool, cond: Cond, nzcv: u8, is_64: bool },
    /// Extract register (`EXTR` / `ROR #imm`)
    Extr { rd: u8, rn: u8, rm: u8, lsb: u8, is_64: bool },
    Adr { rd: u8, imm: i64 },
    Adrp { rd: u8, imm: i64 },
    /// PC-relative literal load (`LDR Wt/Xt/SW, label`)
    LdrLit { rt: u8, offset: i64, size_bytes: u8, signed: bool },
    /// Load/Store unsigned offset (1/2/4/8 bytes, optional sign-extension on load)
    LdrUoff { rt: u8, rn: u8, offset: u64, size_bytes: u8, signed: bool, target_64: bool },
    StrUoff { rt: u8, rn: u8, offset: u64, size_bytes: u8 },
    /// Load/Store unscaled signed 9-bit offset (`LDUR`/`STUR`)
    Ldur { rt: u8, rn: u8, simm: i64, size_bytes: u8, signed: bool, target_64: bool },
    Stur { rt: u8, rn: u8, simm: i64, size_bytes: u8 },
    /// Load/Store immediate pre-index / post-index (1/2/4/8 bytes)
    LdrImmIdx { rt: u8, rn: u8, simm: i64, size_bytes: u8, pre_index: bool, signed: bool, target_64: bool },
    StrImmIdx { rt: u8, rn: u8, simm: i64, size_bytes: u8, pre_index: bool },
    /// Load/Store register offset `[Xn, Xm/Wm, ext #shift]`
    LdrReg { rt: u8, rn: u8, rm: u8, option: u8, shift: u8, size_bytes: u8, signed: bool, target_64: bool },
    StrReg { rt: u8, rn: u8, rm: u8, option: u8, shift: u8, size_bytes: u8 },
    /// Load/Store pair 64-bit, 32-bit, or signed 32-bit (`LDPSW`): `LDP`/`LDPSW`/`STP`
    Ldp { rt: u8, rt2: u8, rn: u8, simm: i64, mode: AddrMode, is_64: bool, signed_word: bool },
    Stp { rt: u8, rt2: u8, rn: u8, simm: i64, mode: AddrMode, is_64: bool },
    /// Exclusive & LSE atomic operations
    Ldxr { rt: u8, rn: u8, size_bytes: u8 },
    Stxr { rs: u8, rt: u8, rn: u8, size_bytes: u8 },
    Ldxp { rt: u8, rt2: u8, rn: u8, is_64: bool },
    Stxp { rs: u8, rt: u8, rt2: u8, rn: u8, is_64: bool },
    Cas { rs: u8, rt: u8, rn: u8, size_bytes: u8 },
    Casp { rs: u8, rt: u8, rn: u8, is_64: bool },
    LdAtomic { rs: u8, rt: u8, rn: u8, op: AtomicOp, size_bytes: u8 },
    Swp { rs: u8, rt: u8, rn: u8, size_bytes: u8 },
    /// 128-bit NEON / FP Q-register load/store & zeroing (used by XNU bzero/memcpy)
    LdrQ { vt: u8, rn: u8, offset: i64, mode: AddrMode },
    StrQ { vt: u8, rn: u8, offset: i64, mode: AddrMode },
    LdrQReg { vt: u8, rn: u8, rm: u8, option: u8, shift: u8 },
    StrQReg { vt: u8, rn: u8, rm: u8, option: u8, shift: u8 },
    /// Scalar FP/SIMD load/store (`B`/`H`/`S`/`D`, 1/2/4/8 bytes)
    LdrV { vt: u8, rn: u8, offset: i64, size_bytes: u8, mode: AddrMode },
    StrV { vt: u8, rn: u8, offset: i64, size_bytes: u8, mode: AddrMode },
    LdrVReg { vt: u8, rn: u8, rm: u8, option: u8, shift: u8, size_bytes: u8 },
    StrVReg { vt: u8, rn: u8, rm: u8, option: u8, shift: u8, size_bytes: u8 },
    LdpQ { vt: u8, vt2: u8, rn: u8, simm: i64, mode: AddrMode },
    StpQ { vt: u8, vt2: u8, rn: u8, simm: i64, mode: AddrMode },
    LdpV { vt: u8, vt2: u8, rn: u8, simm: i64, size_bytes: u8, mode: AddrMode },
    StpV { vt: u8, vt2: u8, rn: u8, simm: i64, size_bytes: u8, mode: AddrMode },
    Movi2d { vd: u8, lo64: u64, hi64: u64 },
    VecBitImm { vd: u8, imm64: u64, is_128: bool, is_bic: bool },
    DupGpr { vd: u8, rn: u8, size_bytes: u8, is_128: bool },
    DupElem { vd: u8, vn: u8, elem_bytes: u8, index: u8, is_128: bool, scalar: bool },
    EorQ { vd: u8, vn: u8, vm: u8, is_128: bool },
    OrrQ { vd: u8, vn: u8, vm: u8, is_128: bool },
    AndQ { vd: u8, vn: u8, vm: u8, is_128: bool },
    BicQ { vd: u8, vn: u8, vm: u8, is_128: bool },
    OrnQ { vd: u8, vn: u8, vm: u8, is_128: bool },
    NotQ { vd: u8, vn: u8, is_128: bool },
    InsGpr { vd: u8, rn: u8, elem_bytes: u8, index: u8 },
    InsElem { vd: u8, vn: u8, elem_bytes: u8, dst_idx: u8, src_idx: u8 },
    Umov { rd: u8, vn: u8, elem_bytes: u8, index: u8, is_64: bool, signed: bool },
    /// Advanced SIMD integer by element (`MUL`/`MLA`/`MLS`/`SMULL`/`UMULL`/`SMLAL`/`UMLAL`/`SMLSL`/`UMLSL`/`SQDMULL`/`SQDMLAL`/`SQDMLSL`/`SQDMULH`/`SQRDMULH`/`SQRDMLAH`/`SQRDMLSH`/`SDOT`/`UDOT`)
    VecIntElem { vd: u8, vn: u8, vm: u8, index: u8, elem_bytes: u8, is_128: bool, scalar: bool, high: bool, op: u8 },
    VecAddSub { vd: u8, vn: u8, vm: u8, elem_bytes: u8, is_sub: bool, is_128: bool },
    /// Advanced SIMD three different widening ops (`op`: 0=ADDL, 1=ADDW, 2=SUBL, 3=SUBW, 4=MLAL, 5=MLSL, 6=MULL)
    VecThreeDiff { vd: u8, vn: u8, vm: u8, src_bytes: u8, high: bool, signed: bool, op: u8 },
    /// Advanced SIMD pairwise add long / accumulate (`SADDLP`/`UADDLP`/`SADALP`/`UADALP`)
    VecAddlp { vd: u8, vn: u8, src_bytes: u8, is_128: bool, signed: bool, accumulate: bool },
    /// Advanced SIMD vector pairwise add (`ADDP Vd.T, Vn.T, Vm.T`)
    VecAddp { vd: u8, vn: u8, vm: u8, elem_bytes: u8, is_128: bool },
    /// Advanced SIMD integer multiply / multiply-accumulate (`mode`: 0=MUL, 1=MLA, 2=MLS)
    VecMul { vd: u8, vn: u8, vm: u8, elem_bytes: u8, is_128: bool, mode: u8 },
    /// ARMv8.2-A DotProd: `SDOT` / `UDOT Vd.{2S,4S}, Vn.{8B,16B}, Vm.{8B,16B}`
    VecDot { vd: u8, vn: u8, vm: u8, is_128: bool, unsigned: bool },
    /// Advanced SIMD across-lanes (`op`: 0=ADDV, 1=SADDLV, 2=UADDLV, 3=SMAXV, 4=UMAXV, 5=SMINV, 6=UMINV)
    VecAcross { vd: u8, vn: u8, elem_bytes: u8, is_128: bool, op: u8 },
    CmeqZero16b { vd: u8, vn: u8 },
    CmltZero { vd: u8, vn: u8, elem_bytes: u8, is_128: bool },
    /// Advanced SIMD compare against zero (`op`: 0=EQ, 1=GT, 2=GE, 3=LE)
    VecCmpZero { vd: u8, vn: u8, elem_bytes: u8, is_128: bool, op: u8 },
    Uxtl { vd: u8, vn: u8, src_bytes: u8, high: bool },
    Sxtl { vd: u8, vn: u8, src_bytes: u8, high: bool },
    VecCmp { vd: u8, vn: u8, vm: u8, elem_bytes: u8, is_128: bool, op: u8 }, // 0=EQ,1=GT,2=GE,3=HI,4=HS
    Xtn { vd: u8, vn: u8, dst_bytes: u8, high: bool },
    VecSatXtn { vd: u8, vn: u8, dst_bytes: u8, high: bool, mode: u8, scalar: bool },
    VecSelect { vd: u8, vn: u8, vm: u8, is_128: bool, mode: u8 }, // 1=BSL, 2=BIT, 3=BIF
    Addp2d { vd: u8, vn: u8 },
    FmovReg { vd: u8, vn: u8, is_64: bool },
    Uminv16b { vd: u8, vn: u8 },
    Umaxv16b { vd: u8, vn: u8 },
    Cnt { vd: u8, vn: u8, is_128: bool },
    AddpD2d { vd: u8, vn: u8 },
    Uaddlv8b { vd: u8, vn: u8 },
    Addv { vd: u8, vn: u8, elem_bytes: u8, is_128: bool },
    /// Advanced SIMD permute (`UZP1`=1, `TRN1`=2, `ZIP1`=3, `UZP2`=5, `TRN2`=6, `ZIP2`=7)
    VecPermute { vd: u8, vn: u8, vm: u8, elem_bytes: u8, is_128: bool, op: u8 },
    /// Scalar FP <-> GPR bit-copy (`FMOV Wd, Sn` / `FMOV Xd, Dn` / `FMOV Sd, Wn` / `FMOV Dd, Xn`)
    FmovToGpr { rd: u8, vn: u8, is_64: bool },
    FmovFromGpr { vd: u8, rn: u8, is_64: bool },
    /// PC-relative literal load into SIMD/FP register (`LDR St/Dt/Qt, label`)
    LdrLitV { vt: u8, offset: i64, size_bytes: u8 },
    /// Advanced SIMD load/store multiple structures (`LD1..LD4` / `ST1..ST4`)
    LdStruct { vt: u8, rn: u8, nregs: u8, interleave: bool, elem_bytes: u8, is_128: bool, post_rm: Option<u8> },
    StStruct { vt: u8, rn: u8, nregs: u8, interleave: bool, elem_bytes: u8, is_128: bool, post_rm: Option<u8> },
    /// Advanced SIMD single-lane load/store (`LD1..LD4`/`ST1..ST4 {Vt.T}[idx], [Xn]`) or replicate (`LD1R..LD4R`)
    LdStSingle { vt: u8, rn: u8, nregs: u8, elem_bytes: u8, index: u8, is_load: bool, replicate: bool, is_128: bool, post_rm: Option<u8> },
    /// Advanced SIMD table vector lookup (`TBL` / `TBX`, 1..4 table registers)
    Tbl { vd: u8, vn: u8, vm: u8, len: u8, is_128: bool, is_tbx: bool },
    /// Advanced SIMD extract vector from pair (`EXT Vd.{8B,16B}, Vn, Vm, #imm4`)
    Ext { vd: u8, vn: u8, vm: u8, imm4: u8, is_128: bool },
    /// Advanced SIMD shift by immediate (`SHL`, `USHR`, `SSHR`)
    VecShiftImm { vd: u8, vn: u8, elem_bytes: u8, shift: u8, is_128: bool, kind: VecShiftKind },
    /// Advanced SIMD shift by register (`USHL`, `SSHL`)
    VecShiftReg { vd: u8, vn: u8, vm: u8, elem_bytes: u8, is_128: bool, signed: bool },
    /// Advanced SIMD lane min/max (`SMAX`, `UMAX`, `SMIN`, `UMIN`)
    VecMinMax { vd: u8, vn: u8, vm: u8, elem_bytes: u8, is_128: bool, signed: bool, is_max: bool },
    /// Advanced SIMD element reverse (`REV16`, `REV32`, `REV64`)
    VecRev { vd: u8, vn: u8, elem_bytes: u8, container_bytes: u8, is_128: bool },
    /// ARMv8 Crypto SHA-1 / SHA-256 (`op`: 0..=9)
    CryptoSha { op: u8, vd: u8, vn: u8, vm: u8 },
    /// ARMv8 Crypto AES (`AESE`=0, `AESD`=1, `AESMC`=2, `AESIMC`=3) and `PMULL`/`PMULL2` (4/5)
    CryptoAes { op: u8, vd: u8, vn: u8, vm: u8 },
    /// ARMv8.2-SHA3 (`EOR3`, `BCAX`, `RAX1`, `XAR`)
    Eor3 { vd: u8, vn: u8, vm: u8, va: u8 },
    Bcax { vd: u8, vn: u8, vm: u8, va: u8 },
    Rax1 { vd: u8, vn: u8, vm: u8 },
    Xar { vd: u8, vn: u8, vm: u8, imm6: u8 },
    /// Scalar FP operation dispatched to `fp::exec_scalar_fp`
    ScalarFp { packed: u64 },
    /// Advanced SIMD floating-point negate (`FNEG Vd.{2S,4S,2D}, Vn`)
    VecFneg { vd: u8, vn: u8, is_64: bool, is_128: bool },
    /// Advanced SIMD vector FP by element (`op`: 0=FMUL, 1=FMLA, 2=FMLS, 3=FMULX)
    VecFpElem { vd: u8, vn: u8, vm: u8, index: u8, is_64: bool, is_128: bool, op: u8, scalar: bool },
    /// Advanced SIMD vector/scalar FP <-> int (`to_int`, `unsigned`, `is_64`, `is_128`, `fbits`, `scalar`, `is_f16`)
    VecFpCvt { vd: u8, vn: u8, is_64: bool, is_128: bool, to_int: bool, unsigned: bool, fbits: u8, scalar: bool, is_f16: bool },
    /// Advanced SIMD vector FP three-same (`FADD`/`FSUB`/`FMUL`/`FDIV`/`FMLA`/`FMLS`/`FMAX`/`FMIN`/`FADDP`/`FABD`/`FCM*`/`FAC*`)
    VecFpThreeSame { vd: u8, vn: u8, vm: u8, is_64: bool, is_128: bool, op: u8 },
    /// Advanced SIMD vector FP two-register misc (`FABS`/`FSQRT`/`FCM* #0`/`FRINT*`/`FCVT*S`/`FCVT*U`)
    VecFpTwoReg { vd: u8, vn: u8, is_64: bool, is_128: bool, op: u8 },
    /// Advanced SIMD FP across-lanes / scalar pairwise (`FADDP`/`FMAXV`/`FMINV`/`FMAXNMV`/`FMINNMV`)
    VecFpAcross { vd: u8, vn: u8, is_64: bool, is_128: bool, op: u8 },
    /// Advanced SIMD integer misc three-same (`SABD`/`UABD`/`SABA`/`UABA`/`SQADD`/`UQADD`/`SQSUB`/`UQSUB`/`SQDMULH`/`SQRDMULH`/`PMUL`/`SMAXP`/`UMAXP`/`SMINP`/`UMINP`)
    VecIntMisc { vd: u8, vn: u8, vm: u8, elem_bytes: u8, is_128: bool, op: u8 },
    /// Advanced SIMD narrowing right shift (`SHRN`/`RSHRN`/`SQSHRN`/`UQSHRN`/`SQRSHRN`/`UQRSHRN`/`SQSHRUN`/`SQRSHRUN`)
    VecShrn { vd: u8, vn: u8, dst_bytes: u8, shift: u8, high: bool, round: bool, sat_mode: u8 },
    /// Advanced SIMD widening left shift (`SSHLL`/`USHLL`/`SSHLL2`/`USHLL2`)
    VecShll { vd: u8, vn: u8, src_bytes: u8, shift: u8, high: bool, unsigned: bool },
    /// Advanced SIMD shift-accumulate / rounding-shift / shift-insert (`SSRA`/`USRA`/`SRSHR`/`URSHR`/`SRSRA`/`URSRA`/`SRI`/`SLI`)
    VecShiftAcc { vd: u8, vn: u8, elem_bytes: u8, shift: u8, is_128: bool, op: u8 },
    B { offset: i64 },
    Bl { offset: i64 },
    BCond { cond: Cond, offset: i64 },
    Cbz { rt: u8, offset: i64, is_64: bool },
    Cbnz { rt: u8, offset: i64, is_64: bool },
    Tbz { rt: u8, bit: u8, offset: i64 },
    Tbnz { rt: u8, bit: u8, offset: i64 },
    Br { rn: u8 },
    Blr { rn: u8 },
    Ret { rn: u8 },
    /// Exception return (`ERET`, `ERETAA`, `ERETAB`)
    Eret { auth: bool },
    /// System register access (`MRS Xt, sysreg` / `MSR sysreg, Xt`)
    Mrs { rt: u8, sysreg: u16 },
    Msr { rt: u8, sysreg: u16 },
    /// `MSR DAIFSet, #imm4` / `MSR DAIFClr, #imm4`
    MsrDaif { imm4: u8, is_set: bool },
    /// `MSR SPSel, #imm1` (banked SP_EL0 / SP_EL1 switch, required by XNU `start.s`)
    MsrSpsel { imm1: u8 },
    /// `MSR PAN, #imm1` (Privileged Access Never PSTATE bit 22)
    MsrPan { imm1: u8 },
    /// Arm64e fast-stub PAC instructions
    PacSign { rd: u8 },
    PacStrip { rd: u8 },
    Pacga { rd: u8, rn: u8, rm: u8 },
    /// ARMv8.3-A `LDRAA` / `LDRAB` (authenticated 64-bit load)
    Ldra { rt: u8, rn: u8, simm: i64, writeback: bool },
    Braa { rn: u8 },
    Blraa { rn: u8 },
    Retaa,
    Svc { imm16: u16 },
    Hvc { imm16: u16 },
    /// `WFE` / `WFI` (yield to monitor for pending timer FIQ/IRQ delivery)
    Wfi,
    /// `HLT #imm16` / `BRK #imm16`
    Hlt { imm16: u16 },
    Brk { imm16: u16 },
    Unknown(u32),
}

impl Insn {
    pub fn is_terminator(&self) -> bool {
        matches!(
            self,
            Insn::B { .. }
                | Insn::Bl { .. }
                | Insn::BCond { .. }
                | Insn::Cbz { .. }
                | Insn::Cbnz { .. }
                | Insn::Tbz { .. }
                | Insn::Tbnz { .. }
                | Insn::Br { .. }
                | Insn::Blr { .. }
                | Insn::Ret { .. }
                | Insn::Eret { .. }
                | Insn::Braa { .. }
                | Insn::Blraa { .. }
                | Insn::Retaa
                | Insn::Svc { .. }
                | Insn::Hvc { .. }
                | Insn::Hlt { .. }
                | Insn::Brk { .. }
                | Insn::Tlbi { .. }
                | Insn::At { .. }
                | Insn::Unknown(_)
        )
    }

    /// Returns `true` if this instruction accesses guest memory and could raise a Data Abort.
    pub fn is_mem_op(&self) -> bool {
        matches!(
            self,
            Insn::DcZva { .. }
                | Insn::LdrLit { .. }
                | Insn::LdrLitV { .. }
                | Insn::LdrUoff { .. }
                | Insn::StrUoff { .. }
                | Insn::Ldur { .. }
                | Insn::Ldra { .. }
                | Insn::Stur { .. }
                | Insn::LdrImmIdx { .. }
                | Insn::StrImmIdx { .. }
                | Insn::LdrReg { .. }
                | Insn::StrReg { .. }
                | Insn::Ldp { .. }
                | Insn::Stp { .. }
                | Insn::Ldxr { .. }
                | Insn::Stxr { .. }
                | Insn::Ldxp { .. }
                | Insn::Stxp { .. }
                | Insn::Cas { .. }
                | Insn::Casp { .. }
                | Insn::LdAtomic { .. }
                | Insn::Swp { .. }
                | Insn::LdrQ { .. }
                | Insn::StrQ { .. }
                | Insn::LdrQReg { .. }
                | Insn::StrQReg { .. }
                | Insn::LdrV { .. }
                | Insn::StrV { .. }
                | Insn::LdrVReg { .. }
                | Insn::StrVReg { .. }
                | Insn::LdpQ { .. }
                | Insn::StpQ { .. }
                | Insn::LdpV { .. }
                | Insn::StpV { .. }
                | Insn::LdStruct { .. }
                | Insn::StStruct { .. }
                | Insn::LdStSingle { .. }
        )
    }
}

#[inline]
fn sign_extend(val: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((val << shift) as i64) >> shift
}

/// ARMv8-A `DecodeBitMasks` for logical immediate instructions (`AND`/`ORR`/`EOR`/`ANDS`).
pub fn decode_bitmask_imm(n: u8, imms: u8, immr: u8, is_64: bool) -> Option<u64> {
    if !is_64 && n != 0 {
        return None;
    }
    let combined = ((n as u32) << 6) | ((!imms & 0x3F) as u32);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 || len > 6 {
        return None;
    }
    let esize = 1u32 << len;
    let levels = esize - 1;
    let s = (imms as u32) & levels;
    let r = (immr as u32) & levels;
    if s == levels {
        return None;
    }
    let welem = (1u64 << (s + 1)) - 1;
    let emask = if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 };
    let elem = if r == 0 {
        welem
    } else {
        ((welem >> r) | (welem << (esize - r))) & emask
    };

    // Replicate `elem` across 64 (or 32) bits
    let mut result = elem;
    let mut cur = esize;
    let total = if is_64 { 64 } else { 32 };
    while cur < total {
        result |= result << cur;
        cur <<= 1;
    }
    Some(result)
}

/// Decode a single 32-bit Arm64e instruction word.
pub fn decode(word: u32) -> Insn {
    // Exact system/hint/PAC encodings first
    match word {
        // NOP, YIELD, WFE, WFI, SEV, SEVL, BTI
        0xD503_201F | 0xD503_203F | 0xD503_209F | 0xD503_20BF => {
            return Insn::Nop;
        }
        // PACIASP, PACIBSP, PACIAZ, PACIBZ -> fast-stub sign X30
        0xD503_233F | 0xD503_237F | 0xD503_231F | 0xD503_235F => return Insn::PacSign { rd: 30 },
        // PACIA1716, PACIB1716 -> fast-stub sign X17
        0xD503_211F | 0xD503_215F => return Insn::PacSign { rd: 17 },
        // AUTIASP, AUTIBSP, AUTIAZ, AUTIBZ, XPACLRI -> fast-stub strip X30
        0xD503_23BF | 0xD503_23FF | 0xD503_239F | 0xD503_23DF | 0xD503_20FF => {
            return Insn::PacStrip { rd: 30 };
        }
        // AUTIA1716, AUTIB1716 -> fast-stub strip X17
        0xD503_219F | 0xD503_21DF => return Insn::PacStrip { rd: 17 },
        // RETAA, RETAB -> strip X30 and return
        0xD65F_0BFF | 0xD65F_0FFF => return Insn::Retaa,
        // ERET, ERETAA, ERETAB -> exception return from ELR_EL1 / SPSR_EL1
        0xD69F_03E0 => return Insn::Eret { auth: false },
        0xD69F_0BFF | 0xD69F_0FFF => return Insn::Eret { auth: true },
        // WFE / WFI -> yield to monitor loop for timer/IRQ delivery
        0xD503_205F | 0xD503_207F => return Insn::Wfi,
        _ => {}
    }

    // All remaining ARM64 HINT instructions (BTI, CSDB, ESB, PSBCSYNC, etc.): 0xD503_2xxx -> NOP
    if (word & 0xFFFF_F01F) == 0xD503_201F {
        return Insn::Nop;
    }

    // MSR SPSel, #imm4: 1101 0101 0000 0000 0100 CRm(4) 101 11111 = 0xD500_40BF
    if (word & 0xFFFF_F0FF) == 0xD500_40BF {
        let imm1 = ((word >> 8) & 1) as u8;
        return Insn::MsrSpsel { imm1 };
    }

    // MSR PAN, #imm4: 1101 0101 0000 0000 0100 CRm(4) 100 11111 = 0xD500_409F
    if (word & 0xFFFF_F0FF) == 0xD500_409F {
        let imm1 = ((word >> 8) & 1) as u8;
        return Insn::MsrPan { imm1 };
    }

    // Other PSTATE immediate MSRs (PAN, UAO, DIT, SSBS, TCO, ALLINT): 0xD500_4xxx -> NOP
    if (word & 0xFFFF_F01F) == 0xD500_401F {
        return Insn::Nop;
    }

    // MSR DAIFSet / DAIFClr, #imm4: 1101 0101 0000 0011 0100 CRm(4) 11(0|1) 11111
    if (word & 0xFFFF_F0DF) == 0xD503_40DF {
        let imm4 = ((word >> 8) & 0xF) as u8;
        let is_set = ((word >> 5) & 1) == 0; // op2 == 6 (110) => Set, op2 == 7 (111) => Clr
        return Insn::MsrDaif { imm4, is_set };
    }

    // Other op1=3 PSTATE immediate MSRs (DIT, SSBS, TCO): 0xD503_4xxx -> NOP
    if (word & 0xFFFF_F01F) == 0xD503_401F {
        return Insn::Nop;
    }

    // DMB / DSB / ISB / CLREX: 0xD503_3xxx
    // op2 = (word >> 5) & 7: 2=CLREX, 4=DSB, 5=DMB, 6=ISB.
    // On x86_64 TSO, ISB (op2=6), DMB LD (crm&3==1), and DMB ST (crm&3==2) need no mfence!
    if (word & 0xFFFF_F01F) == 0xD503_301F {
        let op2 = (word >> 5) & 7;
        let crm = (word >> 8) & 0xF;
        if op2 == 2 {
            return Insn::Clrex;
        }
        if op2 == 6 || (op2 == 5 && (crm & 3) != 3) {
            return Insn::Nop;
        }
        return Insn::Barrier;
    }

    // XPACI / XPACD: 0xDAC1_43E0 / 0xDAC1_47E0 (check BEFORE general PAC so they always strip!)
    if (word & 0xFFFF_FBE0) == 0xDAC1_43E0 {
        return Insn::PacStrip {
            rd: (word & 0x1F) as u8,
        };
    }

    // PACGA Xd, Xn, Xm: 1 0 0 11010110 Rm 001100 Rn Rd = 0x9AC0_3000
    if (word & 0xFFE0_FC00) == 0x9AC0_3000 {
        return Insn::Pacga {
            rd: (word & 0x1F) as u8,
            rn: ((word >> 5) & 0x1F) as u8,
            rm: ((word >> 16) & 0x1F) as u8,
        };
    }

    // Data-processing (1 source) PAC / AUT: 0xDAC1_0000..0xDAC1_3FFF
    // PACIA/B/DA/DB (op=0..3) & PACIZA/B/DZA/B (op=8..11) -> sign; AUT* (op=4..7, 12..15) -> strip
    if (word & 0xFFFF_C000) == 0xDAC1_0000 {
        let rd = (word & 0x1F) as u8;
        let op = (word >> 10) & 0xF;
        if op <= 0b0011 || (op >= 0b1000 && op <= 0b1011) {
            return Insn::PacSign { rd };
        }
        return Insn::PacStrip { rd };
    }

    // Authenticated indirect branches: BRAAZ, BRABZ, BRAA, BRAB, BLRAAZ, BLRABZ, BLRAA, BLRAB
    // Note: Rn is in bits [9:5], so mask MUST clear bits [9:5]!
    if (word & 0xFFFF_F81F) == 0xD61F_081F || (word & 0xFFFF_F800) == 0xD71F_0800 {
        return Insn::Braa {
            rn: ((word >> 5) & 0x1F) as u8,
        };
    }
    if (word & 0xFFFF_F81F) == 0xD63F_081F || (word & 0xFFFF_F800) == 0xD73F_0800 {
        return Insn::Blraa {
            rn: ((word >> 5) & 0x1F) as u8,
        };
    }

    // BRK #imm16: 1101 0100 001 imm16 00000
    if (word & 0xFFE0_001F) == 0xD420_0000 {
        return Insn::Brk {
            imm16: ((word >> 5) & 0xFFFF) as u16,
        };
    }

    // SYS (TLBI / IC / DC / AT): 1101 0101 0000 1 op1(3) CRn(4) CRm(4) op2(3) Rt(5)
    if (word & 0xFFF8_0000) == 0xD508_0000 {
        // DC ZVA, Xt: op1=3, CRn=7, CRm=4, op2=1 -> 0xD50B_7420
        if (word & 0xFFFF_FFE0) == 0xD50B_7420 {
            return Insn::DcZva { rt: (word & 0x1F) as u8 };
        }
        let crn = (word >> 12) & 0xF;
        let crm = (word >> 8) & 0xF;
        // Trap TLBI and user-space `IC IVAU, Xt` (0xD50B_7520) for self-modifying code.
        // Do NOT trap EL1 `IC IALLUIS` (XNU issues it on every clean page fault in pmap).
        if crn == 8 || (word & 0xFFFF_FFE0) == 0xD50B_7520 {
            return Insn::Tlbi { raw: word };
        }
        if crn == 7 && (crm == 8 || crm == 9) {
            return Insn::At { rt: (word & 0x1F) as u8 };
        }
        return Insn::SysMaint;
    }

    // MRS Xt, sysreg: 1101 0101 0011 op0(1)+op1(3)+CRn(4)+CRm(4)+op2(3) Rt(5)
    // Note: in MRS/MSR encoding, bit 19 is o0 (op0 = 2 + o0).
    if (word & 0xFFF0_0000) == 0xD530_0000 {
        let o0 = ((word >> 19) & 1) as u8;
        let op0 = 2 + o0;
        let op1 = ((word >> 16) & 0x7) as u8;
        let crn = ((word >> 12) & 0xF) as u8;
        let crm = ((word >> 8) & 0xF) as u8;
        let op2 = ((word >> 5) & 0x7) as u8;
        let rt = (word & 0x1F) as u8;
        let sysreg = crate::cpu::sysreg::encode(op0, op1, crn, crm, op2);
        return Insn::Mrs { rt, sysreg };
    }

    // MSR sysreg, Xt: 1101 0101 0001 ...
    if (word & 0xFFF0_0000) == 0xD510_0000 {
        let o0 = ((word >> 19) & 1) as u8;
        let op0 = 2 + o0;
        let op1 = ((word >> 16) & 0x7) as u8;
        let crn = ((word >> 12) & 0xF) as u8;
        let crm = ((word >> 8) & 0xF) as u8;
        let op2 = ((word >> 5) & 0x7) as u8;
        let rt = (word & 0x1F) as u8;
        let sysreg = crate::cpu::sysreg::encode(op0, op1, crn, crm, op2);
        return Insn::Msr { rt, sysreg };
    }

    // SVC #imm16: 1101 0100 000 imm16 00001
    if (word & 0xFFE0_001F) == 0xD400_0001 {
        return Insn::Svc {
            imm16: ((word >> 5) & 0xFFFF) as u16,
        };
    }

    // HVC #imm16 / SMC #imm16: 1101 0100 000 imm16 00010 / 00011
    if (word & 0xFFE0_001E) == 0xD400_0002 {
        return Insn::Hvc {
            imm16: ((word >> 5) & 0xFFFF) as u16,
        };
    }

    // HLT #imm16: 1101 0100 010 imm16 00000
    if (word & 0xFFE0_001F) == 0xD440_0000 {
        return Insn::Hlt {
            imm16: ((word >> 5) & 0xFFFF) as u16,
        };
    }

    // Unconditional branch: B / BL
    if (word & 0x7C00_0000) == 0x1400_0000 {
        let imm26 = (word & 0x03FF_FFFF) as u64;
        let offset = sign_extend(imm26 << 2, 28);
        return if (word >> 31) != 0 {
            Insn::Bl { offset }
        } else {
            Insn::B { offset }
        };
    }

    // Conditional branch: B.cond
    if (word & 0xFF00_0010) == 0x5400_0000 {
        let imm19 = ((word >> 5) & 0x7FFFF) as u64;
        let offset = sign_extend(imm19 << 2, 21);
        let cond = Cond::from_u8((word & 0xF) as u8);
        return Insn::BCond { cond, offset };
    }

    // CBZ / CBNZ
    if (word & 0x7E00_0000) == 0x3400_0000 {
        let is_64 = (word >> 31) != 0;
        let is_nz = ((word >> 24) & 1) != 0;
        let imm19 = ((word >> 5) & 0x7FFFF) as u64;
        let offset = sign_extend(imm19 << 2, 21);
        let rt = (word & 0x1F) as u8;
        return if is_nz {
            Insn::Cbnz { rt, offset, is_64 }
        } else {
            Insn::Cbz { rt, offset, is_64 }
        };
    }

    // TBZ / TBNZ: b5 011011 op b40 imm14 Rt
    if (word & 0x7E00_0000) == 0x3600_0000 {
        let b5 = ((word >> 31) & 1) as u8;
        let is_nz = ((word >> 24) & 1) != 0;
        let b40 = ((word >> 19) & 0x1F) as u8;
        let bit = (b5 << 5) | b40;
        let imm14 = ((word >> 5) & 0x3FFF) as u64;
        let offset = sign_extend(imm14 << 2, 16);
        let rt = (word & 0x1F) as u8;
        return if is_nz {
            Insn::Tbnz { rt, bit, offset }
        } else {
            Insn::Tbz { rt, bit, offset }
        };
    }

    // BR / BLR / RET
    if (word & 0xFFFF_FC1F) == 0xD61F_0000 {
        return Insn::Br {
            rn: ((word >> 5) & 0x1F) as u8,
        };
    }
    if (word & 0xFFFF_FC1F) == 0xD63F_0000 {
        return Insn::Blr {
            rn: ((word >> 5) & 0x1F) as u8,
        };
    }
    if (word & 0xFFFF_FC1F) == 0xD65F_0000 {
        return Insn::Ret {
            rn: ((word >> 5) & 0x1F) as u8,
        };
    }

    // ADR / ADRP
    if (word & 0x1F00_0000) == 0x1000_0000 {
        let is_page = (word >> 31) != 0;
        let immlo = ((word >> 29) & 0b11) as u64;
        let immhi = ((word >> 5) & 0x7FFFF) as u64;
        let rd = (word & 0x1F) as u8;
        let raw_imm = (immhi << 2) | immlo;
        return if is_page {
            Insn::Adrp {
                rd,
                imm: sign_extend(raw_imm << 12, 33),
            }
        } else {
            Insn::Adr {
                rd,
                imm: sign_extend(raw_imm, 21),
            }
        };
    }

    // Move wide immediate: MOVN (00), MOVZ (10), MOVK (11)
    if (word & 0x1F80_0000) == 0x1280_0000 {
        let is_64 = (word >> 31) != 0;
        let opc = (word >> 29) & 0b11;
        let hw = ((word >> 21) & 0b11) as u8;
        let imm16 = ((word >> 5) & 0xFFFF) as u16;
        let rd = (word & 0x1F) as u8;
        let shift = hw * 16;
        return match opc {
            0b00 => Insn::Movn { rd, imm16, shift, is_64 },
            0b10 => Insn::Movz { rd, imm16, shift, is_64 },
            0b11 => Insn::Movk { rd, imm16, shift, is_64 },
            _ => Insn::Unknown(word),
        };
    }

    // Logical immediate: sf opc(2) 100100 N immr(6) imms(6) Rn Rd
    if (word & 0x1F80_0000) == 0x1200_0000 {
        let is_64 = (word >> 31) != 0;
        let opc = (word >> 29) & 0b11;
        let n = ((word >> 22) & 1) as u8;
        let immr = ((word >> 16) & 0x3F) as u8;
        let imms = ((word >> 10) & 0x3F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        if let Some(imm) = decode_bitmask_imm(n, imms, immr, is_64) {
            return match opc {
                0b00 => Insn::AndImm { rd, rn, imm, set_flags: false, is_64 },
                0b01 => Insn::OrrImm { rd, rn, imm, is_64 },
                0b10 => Insn::EorImm { rd, rn, imm, is_64 },
                0b11 => Insn::AndImm { rd, rn, imm, set_flags: true, is_64 },
                _ => Insn::Unknown(word),
            };
        }
        return Insn::Unknown(word);
    }

    // SBFM (ASR/SBFX/SXTB/SXTH/SXTW): sf 00 100110 N immr(6) imms(6) Rn Rd
    if (word & 0x7F80_0000) == 0x1300_0000 {
        let is_64 = (word >> 31) != 0;
        let immr = ((word >> 16) & 0x3F) as u8;
        let imms = ((word >> 10) & 0x3F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        return Insn::Sbfm { rd, rn, immr, imms, is_64 };
    }

    // BFM (BFI / BFXIL): sf 01 100110 N immr(6) imms(6) Rn Rd
    if (word & 0x7F80_0000) == 0x3300_0000 {
        let is_64 = (word >> 31) != 0;
        let immr = ((word >> 16) & 0x3F) as u8;
        let imms = ((word >> 10) & 0x3F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        return Insn::Bfm { rd, rn, immr, imms, is_64 };
    }

    // UBFM (LSL/LSR/UBFX): sf 10 100110 N immr(6) imms(6) Rn Rd
    if (word & 0x7F80_0000) == 0x5300_0000 {
        let is_64 = (word >> 31) != 0;
        let immr = ((word >> 16) & 0x3F) as u8;
        let imms = ((word >> 10) & 0x3F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        return Insn::Ubfm { rd, rn, immr, imms, is_64 };
    }

    // Data-processing (2 source): UDIV, SDIV, LSLV, LSRV, ASRV, RORV
    // sf 0 0 11010110 Rm opcode(6) Rn Rd
    if (word & 0x7FE0_0000) == 0x1AC0_0000 {
        let is_64 = (word >> 31) != 0;
        let rm = ((word >> 16) & 0x1F) as u8;
        let opcode = ((word >> 10) & 0x3F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        return match opcode {
            0b000010 => Insn::Div { rd, rn, rm, signed: false, is_64 },
            0b000011 => Insn::Div { rd, rn, rm, signed: true, is_64 },
            0b001000 => Insn::ShiftVar { rd, rn, rm, op: ShiftOp::Lsl, is_64 },
            0b001001 => Insn::ShiftVar { rd, rn, rm, op: ShiftOp::Lsr, is_64 },
            0b001010 => Insn::ShiftVar { rd, rn, rm, op: ShiftOp::Asr, is_64 },
            0b001011 => Insn::ShiftVar { rd, rn, rm, op: ShiftOp::Ror, is_64 },
            _ => Insn::Unknown(word),
        };
    }

    // EXTR (ROR #imm when Rn == Rm): sf 00 100111 N 0 Rm imms(6) Rn Rd
    if (word & 0x7FA0_0000) == 0x1380_0000 {
        let is_64 = (word >> 31) != 0;
        let rm = ((word >> 16) & 0x1F) as u8;
        let lsb = ((word >> 10) & 0x3F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        return Insn::Extr { rd, rn, rm, lsb, is_64 };
    }

    // CCMP / CCMN (register & immediate): sf op 1 11010010 rm/imm5 cond(4) is_imm 0 Rn 0 nzcv(4)
    if (word & 0x3FE0_0410) == 0x3A40_0000 {
        let is_64 = (word >> 31) != 0;
        let is_cmn = ((word >> 30) & 1) == 0;
        let rm_or_imm = ((word >> 16) & 0x1F) as u8;
        let cond = Cond::from_u8(((word >> 12) & 0xF) as u8);
        let is_imm = ((word >> 11) & 1) != 0;
        let rn = ((word >> 5) & 0x1F) as u8;
        let nzcv = (word & 0xF) as u8;
        return Insn::Ccmp { rn, rm_or_imm, is_imm, is_cmn, cond, nzcv, is_64 };
    }

    // LSE Atomic LDADD / LDCLR / LDEOR / LDSET / SWP (8/16/32/64-bit):
    // size(2) 111 0 00 A R 1 Rs 0 opc(3) 00 Rn Rt
    if (word & 0x3F20_0C00) == 0x3820_0000 {
        let size = (word >> 30) & 0b11;
        let size_bytes = 1u8 << size;
        let rs = ((word >> 16) & 0x1F) as u8;
        let opc = (word >> 12) & 0xF;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        match opc {
            0b0000 => return Insn::LdAtomic { rs, rt, rn, op: AtomicOp::Add, size_bytes },
            0b0001 => return Insn::LdAtomic { rs, rt, rn, op: AtomicOp::Clr, size_bytes },
            0b0010 => return Insn::LdAtomic { rs, rt, rn, op: AtomicOp::Eor, size_bytes },
            0b0011 => return Insn::LdAtomic { rs, rt, rn, op: AtomicOp::Set, size_bytes },
            0b0100 => return Insn::LdAtomic { rs, rt, rn, op: AtomicOp::Smax, size_bytes },
            0b0101 => return Insn::LdAtomic { rs, rt, rn, op: AtomicOp::Smin, size_bytes },
            0b0110 => return Insn::LdAtomic { rs, rt, rn, op: AtomicOp::Umax, size_bytes },
            0b0111 => return Insn::LdAtomic { rs, rt, rn, op: AtomicOp::Umin, size_bytes },
            0b1000 => return Insn::Swp { rs, rt, rn, size_bytes },
            _ => {}
        }
    }

    // NEON MOVI (modified immediate): 0 Q op 0111100000 abc cmode(4) 01 defgh Vd
    if (word & 0x9FF8_0C00) == 0x0F00_0400 {
        let is_128 = ((word >> 30) & 1) != 0;
        let op = ((word >> 29) & 1) != 0;
        let cmode = ((word >> 12) & 0xF) as u8;
        let abc = ((word >> 16) & 0x7) as u8;
        let defgh = ((word >> 5) & 0x1F) as u8;
        let imm8 = (abc << 5) | defgh;
        let vd = (word & 0x1F) as u8;
        let val64 = if op && cmode == 0xE {
            // MOVI Vd.2D, #imm64 (expand 8 bits to 8 bytes)
            let mut v = 0u64;
            for bit in 0..8 {
                if ((imm8 >> bit) & 1) != 0 {
                    v |= 0xFFu64 << (bit * 8);
                }
            }
            v
        } else if !op && cmode == 0xE {
            // MOVI Vd.8B / 16B, #imm8
            u64::from_ne_bytes([imm8; 8])
        } else if (cmode & 0b1001) == 0 {
            // MOVI (!op) / MVNI (op) Vd.2S / 4S, #imm8, LSL #(cmode[2:1]*8)
            let sh = ((cmode >> 1) & 3) * 8;
            let lane = (imm8 as u32) << sh;
            let v = (lane as u64) | ((lane as u64) << 32);
            if op { !v } else { v }
        } else if (cmode & 0b1101) == 0b1000 {
            // MOVI (!op) / MVNI (op) Vd.4H / 8H, #imm8, LSL #(cmode[1]*8)
            let sh = ((cmode >> 1) & 1) * 8;
            let lane = (imm8 as u16) << sh;
            let v = (lane as u64)
                | ((lane as u64) << 16)
                | ((lane as u64) << 32)
                | ((lane as u64) << 48);
            if op { !v } else { v }
        } else if (cmode & 0b1110) == 0b1100 {
            // MOVI (!op) / MVNI (op) Vd.2S / 4S, #imm8, MSL #(8 or 16)
            let sh = if (cmode & 1) == 0 { 8 } else { 16 };
            let lane = ((imm8 as u32) << sh) | ((1u32 << sh) - 1);
            let v = (lane as u64) | ((lane as u64) << 32);
            if op { !v } else { v }
        } else if (cmode & 0b1001) == 0b0001 {
            // ORR (!op) / BIC (op) Vd.2S / 4S, #imm8, LSL #(cmode[2:1]*8)
            let sh = ((cmode >> 1) & 3) * 8;
            let lane = (imm8 as u32) << sh;
            let imm64 = (lane as u64) | ((lane as u64) << 32);
            return Insn::VecBitImm { vd, imm64, is_128, is_bic: op };
        } else if (cmode & 0b1101) == 0b1001 {
            // ORR (!op) / BIC (op) Vd.4H / 8H, #imm8, LSL #(cmode[1]*8)
            let sh = ((cmode >> 1) & 1) * 8;
            let lane = (imm8 as u16) << sh;
            let imm64 = (lane as u64)
                | ((lane as u64) << 16)
                | ((lane as u64) << 32)
                | ((lane as u64) << 48);
            return Insn::VecBitImm { vd, imm64, is_128, is_bic: op };
        } else if cmode == 0b1111 && !op {
            // FMOV Vd.2S / 4S, #imm8 (VFPExpandImm32)
            let a = ((imm8 >> 7) & 1) as u32;
            let b = ((imm8 >> 6) & 1) as u32;
            let not_b = b ^ 1;
            let rep_b = if b != 0 { 0x1Fu32 } else { 0u32 };
            let exp = (not_b << 7) | (rep_b << 2) | (((imm8 >> 4) & 3) as u32);
            let frac = ((imm8 & 0xF) as u32) << 19;
            let f32_bits = (a << 31) | (exp << 23) | frac;
            (f32_bits as u64) | ((f32_bits as u64) << 32)
        } else if cmode == 0b1111 && op && is_128 {
            // FMOV Vd.2D, #imm8 (VFPExpandImm64)
            let a = ((imm8 >> 7) & 1) as u64;
            let b = ((imm8 >> 6) & 1) as u64;
            let not_b = b ^ 1;
            let rep_b = if b != 0 { 0xFFu64 } else { 0u64 };
            let exp = (not_b << 10) | (rep_b << 2) | (((imm8 >> 4) & 3) as u64);
            let frac = ((imm8 & 0xF) as u64) << 48;
            (a << 63) | (exp << 52) | frac
        } else {
            return Insn::Unknown(word);
        };
        let hi64 = if is_128 { val64 } else { 0 };
        return Insn::Movi2d { vd, lo64: val64, hi64 };
    }

    // NEON DUP Vd.<T>, Rn (general): 0 Q 0 01110000 imm5 000011 Rn Rd
    if (word & 0xBFE0_FC00) == 0x0E00_0C00 {
        let is_128 = ((word >> 30) & 1) != 0;
        let imm5 = ((word >> 16) & 0x1F) as u8;
        let size_bytes = if (imm5 & 1) != 0 {
            1
        } else if (imm5 & 2) != 0 {
            2
        } else if (imm5 & 4) != 0 {
            4
        } else if (imm5 & 8) != 0 {
            8
        } else {
            return Insn::Unknown(word);
        };
        return Insn::DupGpr {
            vd: (word & 0x1F) as u8,
            rn: ((word >> 5) & 0x1F) as u8,
            size_bytes,
            is_128,
        };
    }

    // NEON DUP Vd.T, Vn.T[idx] (element): 0 Q 0 01110 000 imm5 000001 Rn Rd = 0x0E00_0400
    if (word & 0xBFE0_FC00) == 0x0E00_0400 {
        let is_128 = ((word >> 30) & 1) != 0;
        let imm5 = ((word >> 16) & 0x1F) as u8;
        let (elem_bytes, index) = if (imm5 & 1) != 0 {
            (1u8, imm5 >> 1)
        } else if (imm5 & 2) != 0 {
            (2u8, imm5 >> 2)
        } else if (imm5 & 4) != 0 {
            (4u8, imm5 >> 3)
        } else if (imm5 & 8) != 0 {
            (8u8, imm5 >> 4)
        } else {
            return Insn::Unknown(word);
        };
        if !(elem_bytes == 8 && !is_128) {
            return Insn::DupElem {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                elem_bytes,
                index,
                is_128,
                scalar: false,
            };
        }
    }

    // NEON Scalar DUP Bd/Hd/Sd/Dd, Vn.Ts[index]: 0 1 0 11110 000 imm5 0000 01 Rn Rd = 0x5E00_0400
    if (word & 0xFFE0_FC00) == 0x5E00_0400 {
        let imm5 = ((word >> 16) & 0x1F) as u8;
        let (elem_bytes, index) = if (imm5 & 1) != 0 {
            (1u8, imm5 >> 1)
        } else if (imm5 & 2) != 0 {
            (2u8, imm5 >> 2)
        } else if (imm5 & 4) != 0 {
            (4u8, imm5 >> 3)
        } else if (imm5 & 8) != 0 {
            (8u8, imm5 >> 4)
        } else {
            return Insn::Unknown(word);
        };
        return Insn::DupElem {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            elem_bytes,
            index,
            is_128: false,
            scalar: true,
        };
    }

    // NEON INS Vd.T[dst], Vn.T[src] (element): 0 1 1 01110 000 imm5 0 imm4 1 Rn Rd = 0x6E00_0400
    if (word & 0xFFE0_8400) == 0x6E00_0400 {
        let imm5 = ((word >> 16) & 0x1F) as u8;
        let imm4 = ((word >> 11) & 0xF) as u8;
        let (elem_bytes, dst_idx, src_idx) = if (imm5 & 1) != 0 {
            (1u8, imm5 >> 1, imm4)
        } else if (imm5 & 2) != 0 {
            (2u8, imm5 >> 2, imm4 >> 1)
        } else if (imm5 & 4) != 0 {
            (4u8, imm5 >> 3, imm4 >> 2)
        } else if (imm5 & 8) != 0 {
            (8u8, imm5 >> 4, imm4 >> 3)
        } else {
            return Insn::Unknown(word);
        };
        return Insn::InsElem {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            elem_bytes,
            dst_idx,
            src_idx,
        };
    }

    // NEON INS Vd.T[idx], Rn (general): 0 1 001110 000 imm5 000111 Rn Rd = 0x4E00_1C00
    if (word & 0xFFE0_FC00) == 0x4E00_1C00 {
        let imm5 = ((word >> 16) & 0x1F) as u8;
        let (elem_bytes, index) = if (imm5 & 1) != 0 {
            (1u8, imm5 >> 1)
        } else if (imm5 & 2) != 0 {
            (2u8, imm5 >> 2)
        } else if (imm5 & 4) != 0 {
            (4u8, imm5 >> 3)
        } else if (imm5 & 8) != 0 {
            (8u8, imm5 >> 4)
        } else {
            return Insn::Unknown(word);
        };
        return Insn::InsGpr {
            vd: (word & 0x1F) as u8,
            rn: ((word >> 5) & 0x1F) as u8,
            elem_bytes,
            index,
        };
    }

    // NEON UMOV/SMOV Wd/Xd, Vn.T[idx]:
    // UMOV: 0 Q 001110 000 imm5 001111 Rn Rd = 0x0E00_3C00
    // SMOV: 0 Q 001110 000 imm5 001011 Rn Rd = 0x0E00_2C00
    if (word & 0xBFE0_FC00) == 0x0E00_3C00 || (word & 0xBFE0_FC00) == 0x0E00_2C00 {
        let is_64 = ((word >> 30) & 1) != 0;
        let signed = ((word >> 12) & 1) == 0;
        let imm5 = ((word >> 16) & 0x1F) as u8;
        let (elem_bytes, index) = if (imm5 & 1) != 0 {
            (1u8, imm5 >> 1)
        } else if (imm5 & 2) != 0 {
            (2u8, imm5 >> 2)
        } else if (imm5 & 4) != 0 {
            (4u8, imm5 >> 3)
        } else if !signed && (imm5 & 8) != 0 {
            (8u8, imm5 >> 4)
        } else {
            return Insn::Unknown(word);
        };
        return Insn::Umov {
            rd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            elem_bytes,
            index,
            is_64,
            signed,
        };
    }

    // NEON EOR Vd.{8B,16B}, Vn, Vm: 0x2E20_1C00 / 0x6E20_1C00
    if (word & 0xBFE0_FC00) == 0x2E20_1C00 {
        return Insn::EorQ {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            vm: ((word >> 16) & 0x1F) as u8,
            is_128: ((word >> 30) & 1) != 0,
        };
    }

    // NEON ORR Vd.{8B,16B}, Vn, Vm (includes `MOV Vd, Vn`): 0x0EA0_1C00 / 0x4EA0_1C00
    if (word & 0xBFE0_FC00) == 0x0EA0_1C00 {
        return Insn::OrrQ {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            vm: ((word >> 16) & 0x1F) as u8,
            is_128: ((word >> 30) & 1) != 0,
        };
    }

    // NEON AND Vd.{8B,16B}, Vn, Vm: 0x0E20_1C00 / 0x4E20_1C00
    if (word & 0xBFE0_FC00) == 0x0E20_1C00 {
        return Insn::AndQ {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            vm: ((word >> 16) & 0x1F) as u8,
            is_128: ((word >> 30) & 1) != 0,
        };
    }

    // NEON BIC Vd.{8B,16B}, Vn, Vm: 0x0E60_1C00 / 0x4E60_1C00
    if (word & 0xBFE0_FC00) == 0x0E60_1C00 {
        return Insn::BicQ {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            vm: ((word >> 16) & 0x1F) as u8,
            is_128: ((word >> 30) & 1) != 0,
        };
    }

    // NEON ORN Vd.{8B,16B}, Vn, Vm: 0x0EE0_1C00 / 0x4EE0_1C00
    if (word & 0xBFE0_FC00) == 0x0EE0_1C00 {
        return Insn::OrnQ {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            vm: ((word >> 16) & 0x1F) as u8,
            is_128: ((word >> 30) & 1) != 0,
        };
    }

    // NEON NOT / MVN Vd.{8B,16B}, Vn: 0 Q 1 01110 00 10000 00101 10 Rn Rd
    if (word & 0xBFFF_FC00) == 0x2E20_5800 {
        return Insn::NotQ {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            is_128: ((word >> 30) & 1) != 0,
        };
    }

    // NEON vector ADDP Vd.T, Vn.T, Vm.T: 0 Q 0 01110 size(2) 1 Rm 10111 1 Rn Rd
    if (word & 0xBF20_FC00) == 0x0E20_BC00 {
        let is_128 = ((word >> 30) & 1) != 0;
        let size = ((word >> 22) & 0b11) as u8;
        if !(size == 3 && !is_128) {
            return Insn::VecAddp {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                vm: ((word >> 16) & 0x1F) as u8,
                elem_bytes: 1u8 << size,
                is_128,
            };
        }
    }

    // NEON SADDLP / UADDLP / SADALP / UADALP:
    // 0 Q U 01110 size(2) 10000 00 acc 10 10 Rn Rd
    if (word & 0x9F3F_BC00) == 0x0E20_2800 {
        let size = ((word >> 22) & 0b11) as u8;
        if size <= 2 {
            return Insn::VecAddlp {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                src_bytes: 1u8 << size,
                is_128: ((word >> 30) & 1) != 0,
                signed: ((word >> 29) & 1) == 0,
                accumulate: ((word >> 14) & 1) != 0,
            };
        }
    }

    // NEON three different (S/UADDL, S/UADDW, S/USUBL, S/USUBW, S/UMLAL, S/UMLSL, S/UMULL,
    // ADDHN/RADDHN, SUBHN/RSUBHN, S/UABAL, S/UABDL, SQDMLAL, SQDMLSL, SQDMULL, PMULL 8-bit):
    // 0 Q U 01110 size(2) 1 Rm opcode(4) 00 Rn Rd
    if (word & 0x9F20_0C00) == 0x0E20_0000 {
        let size = ((word >> 22) & 0b11) as u8;
        let opcode = ((word >> 12) & 0xF) as u8;
        let u_bit = ((word >> 29) & 1) != 0;
        let op = match opcode {
            0b0000 => Some(0u8),                     // S/UADDL
            0b0001 => Some(1u8),                     // S/UADDW
            0b0010 => Some(2u8),                     // S/USUBL
            0b0011 => Some(3u8),                     // S/USUBW
            0b0100 => Some(7u8),                     // ADDHN (U=0) / RADDHN (U=1)
            0b0101 => Some(8u8),                     // SABAL (U=0) / UABAL (U=1)
            0b0110 => Some(9u8),                     // SUBHN (U=0) / RSUBHN (U=1)
            0b0111 => Some(10u8),                    // SABDL (U=0) / UABDL (U=1)
            0b1000 => Some(4u8),                     // S/UMLAL
            0b1001 if !u_bit && size >= 1 => Some(11u8), // SQDMLAL
            0b1010 => Some(5u8),                     // S/UMLSL
            0b1011 if !u_bit && size >= 1 => Some(12u8), // SQDMLSL
            0b1100 => Some(6u8),                     // S/UMULL
            0b1101 if !u_bit && size >= 1 => Some(13u8), // SQDMULL
            0b1110 if !u_bit && size == 0 => Some(14u8), // PMULL (8-bit)
            _ => None,
        };
        if size <= 2 {
            if let Some(op) = op {
                return Insn::VecThreeDiff {
                    vd: (word & 0x1F) as u8,
                    vn: ((word >> 5) & 0x1F) as u8,
                    vm: ((word >> 16) & 0x1F) as u8,
                    src_bytes: 1u8 << size,
                    high: ((word >> 30) & 1) != 0,
                    signed: !u_bit,
                    op,
                };
            }
        }
    }

    // NEON SMAX / UMAX / SMIN / UMIN: 0 Q U 01110 size(2) 1 Rm 0110 op(1) 1 Rn Rd
    if (word & 0x9F20_F400) == 0x0E20_6400 {
        let is_128 = ((word >> 30) & 1) != 0;
        let signed = ((word >> 29) & 1) == 0;
        let size = ((word >> 22) & 0b11) as u8;
        let is_max = ((word >> 11) & 1) == 0;
        if size <= 2 {
            return Insn::VecMinMax {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                vm: ((word >> 16) & 0x1F) as u8,
                elem_bytes: 1u8 << size,
                is_128,
                signed,
                is_max,
            };
        }
    }

    // NEON variable shift by register: SSHL/USHL/SRSHL/URSHL/SQSHL/UQSHL/SQRSHL/UQRSHL
    // Vector: 0 Q U 01110 size(2) 1 Rm 010 R 1 Rn Rd (0x0E20_4400)
    // Scalar: 0 1 U 11110 size(2) 1 Rm 010 R 1 Rn Rd (0x5E20_4400)
    if (word & 0x9F20_CC00) == 0x0E20_4400 || (word & 0xDF20_CC00) == 0x5E20_4400 {
        let scalar = ((word >> 28) & 1) != 0;
        let is_128 = !scalar && ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let size = ((word >> 22) & 0b11) as u8;
        let opcode = ((word >> 11) & 0x1F) as u8; // 01000=SSHL/USHL, 01001=SQSHL/UQSHL, 01010=SRSHL/URSHL, 01011=SQRSHL/UQRSHL
        if (!scalar && !(size == 3 && !is_128)) || (scalar && size == 3) {
            if opcode == 0b01000 && !scalar {
                return Insn::VecShiftReg {
                    vd: (word & 0x1F) as u8,
                    vn: ((word >> 5) & 0x1F) as u8,
                    vm: ((word >> 16) & 0x1F) as u8,
                    elem_bytes: 1u8 << size,
                    is_128,
                    signed: !u_bit,
                };
            }
            let op = match (u_bit, opcode) {
                (false, 0b01010) => Some(27u8), // SRSHL
                (true, 0b01010) => Some(28u8),  // URSHL
                (false, 0b01001) => Some(29u8), // SQSHL
                (true, 0b01001) => Some(30u8),  // UQSHL
                (false, 0b01011) => Some(31u8), // SQRSHL
                (true, 0b01011) => Some(32u8),  // UQRSHL
                _ => None,
            };
            if let Some(op) = op {
                return Insn::VecIntMisc {
                    vd: (word & 0x1F) as u8,
                    vn: ((word >> 5) & 0x1F) as u8,
                    vm: ((word >> 16) & 0x1F) as u8,
                    elem_bytes: 1u8 << size,
                    is_128,
                    op,
                };
            }
        }
    }

    // NEON integer two-reg misc: ABS/NEG (vector & scalar) and CLS/CLZ/RBIT (vector)
    // Vector: 0 Q U 01110 size(2) 10000 opcode(5) 10 Rn Rd (0x0E20_0800)
    // Scalar: 0 1 U 11110 11 10000 01011 10 Rn Rd (0x5EE0_B800 / 0x7EE0_B800)
    if (word & 0x9F3F_0C00) == 0x0E20_0800 || (word & 0xDFFF_FC00) == 0x5EE0_B800 {
        let scalar = ((word >> 28) & 1) != 0;
        let is_128 = !scalar && ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let size = ((word >> 22) & 0b11) as u8;
        let opcode = ((word >> 12) & 0x1F) as u8;
        if scalar || !(size == 3 && !is_128) {
            let op = match (u_bit, opcode) {
                (false, 0b01011) => Some(25u8), // ABS
                (true, 0b01011) => Some(26u8),  // NEG
                (false, 0b00100) if !scalar && size <= 2 => Some(33u8), // CLS
                (true, 0b00100) if !scalar && size <= 2 => Some(34u8),  // CLZ
                (true, 0b00101) if !scalar && size == 1 => Some(35u8),  // RBIT (size=0b01, U=1, op=0b00101)
                (false, 0b00111) => Some(36u8), // SQABS
                (true, 0b00111) => Some(37u8),  // SQNEG
                (false, 0b00011) => Some(38u8), // SUQADD
                (true, 0b00011) => Some(39u8),  // USQADD
                _ => None,
            };
            if let Some(op) = op {
                return Insn::VecIntMisc {
                    vd: (word & 0x1F) as u8,
                    vn: ((word >> 5) & 0x1F) as u8,
                    vm: 0,
                    elem_bytes: if op == 35 { 1 } else { 1u8 << size },
                    is_128,
                    op,
                };
            }
        }
    }

    // ARMv8.2-A DotProd SDOT (U=0) / UDOT (U=1): 0 Q U 01110 10 0 Rm 100101 Rn Rd
    if (word & 0x9FE0_FC00) == 0x0E80_9400 {
        return Insn::VecDot {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            vm: ((word >> 16) & 0x1F) as u8,
            is_128: ((word >> 30) & 1) != 0,
            unsigned: ((word >> 29) & 1) != 0,
        };
    }

    // Advanced SIMD across-lanes (ADDV, SADDLV, UADDLV, SMAXV, UMAXV, SMINV, UMINV):
    // 0 Q U 01110 size(2) 11000 opcode(5) 10 Rn Rd
    if (word & 0x9F3E_0C00) == 0x0E30_0800 {
        let is_128 = ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let size = ((word >> 22) & 0b11) as u8;
        let opcode = (word >> 12) & 0x1F;
        if size <= 2
            && !(size == 2 && !is_128)
            && !(is_128 && size == 0 && u_bit && (opcode == 0b01010 || opcode == 0b11010))
        {
            let op = match (u_bit, opcode) {
                (false, 0b11011) => Some(0u8), // ADDV
                (false, 0b00011) => Some(1u8), // SADDLV
                (true, 0b00011) => Some(2u8),  // UADDLV
                (false, 0b01010) => Some(3u8), // SMAXV
                (true, 0b01010) => Some(4u8),  // UMAXV
                (false, 0b11010) => Some(5u8), // SMINV
                (true, 0b11010) => Some(6u8),  // UMINV
                _ => None,
            };
            if let Some(op) = op {
                return Insn::VecAcross {
                    vd: (word & 0x1F) as u8,
                    vn: ((word >> 5) & 0x1F) as u8,
                    elem_bytes: 1u8 << size,
                    is_128,
                    op,
                };
            }
        }
    }

    // NEON MUL (U=0, op=10011), MLA (U=0, op=10010), MLS (U=1, op=10010): 0 Q U 01110 size(2) 1 Rm 1001 op(1) 1 Rn Rd
    if (word & 0x9F20_F400) == 0x0E20_9400 {
        let is_128 = ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let size = ((word >> 22) & 0b11) as u8;
        let is_mul = ((word >> 11) & 1) != 0;
        if size <= 2 && !(u_bit && is_mul) {
            let mode = if is_mul { 0 } else if !u_bit { 1 } else { 2 };
            return Insn::VecMul {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                vm: ((word >> 16) & 0x1F) as u8,
                elem_bytes: 1u8 << size,
                is_128,
                mode,
            };
        }
    }

    // Scalar SIMD 64-bit integer ADD/SUB (ADD/SUB Dd, Dn, Dm): 0 1 U 11110 11 1 Rm 10000 1 Rn Rd
    if (word & 0xDFE0_FC00) == 0x5EE0_8400 {
        return Insn::VecAddSub {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            vm: ((word >> 16) & 0x1F) as u8,
            elem_bytes: 8,
            is_sub: ((word >> 29) & 1) != 0,
            is_128: false,
        };
    }

    // Scalar SIMD 64-bit integer USHL/SSHL: 0 1 U 11110 11 1 Rm 01000 1 Rn Rd
    if (word & 0xDFE0_FC00) == 0x5EE0_4400 {
        return Insn::VecShiftReg {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            vm: ((word >> 16) & 0x1F) as u8,
            elem_bytes: 8,
            is_128: false,
            signed: ((word >> 29) & 1) == 0,
        };
    }

    // Scalar SIMD 64-bit integer compare (CMEQ/CMTST/CMGT/CMGE/CMHI/CMHS):
    // CMEQ (U=1,op=10001): 0x7EE0_8C00; CMTST (U=0,op=10001): 0x5EE0_8C00
    // CMGT/CMGE (U=0,op=00110/00111): 0x5EE0_3400/0x5EE0_3C00
    // CMHI/CMHS (U=1,op=00110/00111): 0x7EE0_3400/0x7EE0_3C00
    if (word & 0xDFE0_FC00) == 0x5EE0_8C00 || (word & 0xDFE0_F400) == 0x5EE0_3400 {
        let u_bit = ((word >> 29) & 1) != 0;
        let opcode = ((word >> 11) & 0x1F) as u8;
        let op = match (u_bit, opcode) {
            (true, 0b10001) => Some(0),  // CMEQ
            (false, 0b10001) => Some(5), // CMTST
            (false, 0b00110) => Some(1), // CMGT
            (false, 0b00111) => Some(2), // CMGE
            (true, 0b00110) => Some(3),  // CMHI
            (true, 0b00111) => Some(4),  // CMHS
            _ => None,
        };
        if let Some(op) = op {
            return Insn::VecCmp {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                vm: ((word >> 16) & 0x1F) as u8,
                elem_bytes: 8,
                is_128: false,
                op,
            };
        }
    }

    // NEON ADD/SUB vector (8B/16B/4H/8H/2S/4S/2D): 0 Q U 01110 size(2) 1 Rm 10000 1 Rn Rd
    if (word & 0x9F20_FC00) == 0x0E20_8400 {
        let is_128 = ((word >> 30) & 1) != 0;
        let is_sub = ((word >> 29) & 1) != 0;
        let size = ((word >> 22) & 0b11) as u8;
        if !(size == 3 && !is_128) {
            return Insn::VecAddSub {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                vm: ((word >> 16) & 0x1F) as u8,
                elem_bytes: 1u8 << size,
                is_sub,
                is_128,
            };
        }
    }

    // 128-bit NEON CMEQ Vd.16B, Vn.16B, #0: 0x4E20_9800 (SSE2 fast path)
    if (word & 0xFFFF_FC00) == 0x4E20_9800 {
        return Insn::CmeqZero16b {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
        };
    }

    // NEON CMEQ/CMGT/CMGE/CMLE #0 (all sizes): 0 Q U 01110 size(2) 10000 0100 op(1) 10 Rn Rd
    // U=0,op=1 => CMEQ #0 (0); U=0,op=0 => CMGT #0 (1); U=1,op=0 => CMGE #0 (2); U=1,op=1 => CMLE #0 (3)
    if (word & 0x9F3F_EC00) == 0x0E20_8800 {
        let is_128 = ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let size = ((word >> 22) & 0b11) as u8;
        let op_bit = ((word >> 12) & 1) != 0;
        if !(size == 3 && !is_128) {
            let op = match (u_bit, op_bit) {
                (false, true) => 0,  // CMEQ #0
                (false, false) => 1, // CMGT #0
                (true, false) => 2,  // CMGE #0
                (true, true) => 3,   // CMLE #0
            };
            return Insn::VecCmpZero {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                elem_bytes: 1u8 << size,
                is_128,
                op,
            };
        }
    }

    // NEON CMLT Vd.T, Vn.T, #0: 0 Q 0 01110 size(2) 10000 01010 10 Rn Rd
    if (word & 0xBF3F_FC00) == 0x0E20_A800 {
        let is_128 = ((word >> 30) & 1) != 0;
        let size = ((word >> 22) & 0b11) as u8;
        if !(size == 3 && !is_128) {
            return Insn::CmltZero {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                elem_bytes: 1u8 << size,
                is_128,
            };
        }
    }

    // NEON UXTL / UXTL2 (USHLL #0): 0 Q 1 011110 immh(4) 000 101001 Rn Rd
    // Note: non-power-of-two immh (e.g. 0b0101 = USHLL #8) falls through to VecShll below!
    if (word & 0xBF87_FC00) == 0x2F00_A400 {
        let high = ((word >> 30) & 1) != 0;
        let immh = ((word >> 19) & 0xF) as u8;
        let src_bytes = match immh {
            0b0001 => Some(1), // 8B/16B -> 8H
            0b0010 => Some(2), // 4H/8H  -> 4S
            0b0100 => Some(4), // 2S/4S  -> 2D
            _ => None,
        };
        if let Some(src_bytes) = src_bytes {
            return Insn::Uxtl {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                src_bytes,
                high,
            };
        }
    }

    // NEON SXTL / SXTL2 (SSHLL with shift=0): 0 Q 0 011110 immh 000 10100 1 Rn Rd
    // Note: non-power-of-two immh (e.g. 0b0101 = SSHLL #8) falls through to VecShll below!
    if (word & 0xBF87_FC00) == 0x0F00_A400 {
        let high = ((word >> 30) & 1) != 0;
        let immh = ((word >> 19) & 0xF) as u8;
        let src_bytes = match immh {
            0b0001 => Some(1),
            0b0010 => Some(2),
            0b0100 => Some(4),
            _ => None,
        };
        if let Some(src_bytes) = src_bytes {
            return Insn::Sxtl {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                src_bytes,
                high,
            };
        }
    }

    // NEON BSL / BIT / BIF (8B/16B): 0 Q 1 01110 op2(2) 1 Rm 00011 1 Rn Rd (op2: 01=BSL, 10=BIT, 11=BIF)
    if (word & 0xBF20_FC00) == 0x2E20_1C00 {
        let mode = ((word >> 22) & 0b11) as u8;
        if mode >= 1 {
            return Insn::VecSelect {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                vm: ((word >> 16) & 0x1F) as u8,
                is_128: ((word >> 30) & 1) != 0,
                mode,
            };
        }
    }

    // NEON SHLL / SHLL2 (Shift Left Long by element size): 0 Q 1 01110 size(2) 10000 10011 10 Rn Rd
    if (word & 0xBF3F_FC00) == 0x2E21_3800 {
        let size = ((word >> 22) & 0b11) as u8;
        if size <= 2 {
            let src_bytes = 1u8 << size;
            return Insn::VecShll {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                src_bytes,
                shift: src_bytes * 8,
                high: ((word >> 30) & 1) != 0,
                unsigned: true,
            };
        }
    }

    // NEON SQXTUN/SQXTUN2 (0x2E21_2800), SQXTN/SQXTN2 (0x0E21_4800), UQXTN/UQXTN2 (0x2E21_4800),
    // and Scalar SQXTUN (0x7E21_2800), SQXTN (0x5E21_4800), UQXTN (0x7E21_4800)
    if (word & 0x9F3F_FC00) == 0x0E21_2800 || (word & 0x9F3F_FC00) == 0x0E21_4800
        || (word & 0xDF3F_FC00) == 0x5E21_2800 || (word & 0xDF3F_FC00) == 0x5E21_4800
    {
        let scalar = ((word >> 30) & 1) != 0 && ((word >> 28) & 1) == 0 && (word & 0x4000_0000) != 0 && (word & 0x1F00_0000) == 0x1E00_0000;
        let is_scalar = (word & 0x5F00_0000) == 0x5E00_0000;
        let high = !is_scalar && ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let opcode = ((word >> 12) & 0x1F) as u8;
        let size = ((word >> 22) & 0b11) as u8;
        let _ = scalar;
        if size <= 2 {
            let mode = match (u_bit, opcode) {
                (false, 0b10010) if !is_scalar => {
                    return Insn::Xtn {
                        vd: (word & 0x1F) as u8,
                        vn: ((word >> 5) & 0x1F) as u8,
                        dst_bytes: 1u8 << size,
                        high,
                    };
                }
                (true, 0b10010) => 1,  // SQXTUN
                (false, 0b10100) => 2, // SQXTN
                (true, 0b10100) => 3,  // UQXTN
                _ => 0,
            };
            if mode != 0 {
                return Insn::VecSatXtn {
                    vd: (word & 0x1F) as u8,
                    vn: ((word >> 5) & 0x1F) as u8,
                    dst_bytes: 1u8 << size,
                    high,
                    mode,
                    scalar: is_scalar,
                };
            }
        }
    }

    // NEON CMGT (U=0,op=00110) / CMGE (U=0,op=00111) / CMHI (U=1,op=00110) / CMHS (U=1,op=00111):
    // 0 Q U 01110 size(2) 1 Rm 0011 op(1) 1 Rn Rd
    if (word & 0x9F20_F400) == 0x0E20_3400 {
        let is_128 = ((word >> 30) & 1) != 0;
        let unsigned = ((word >> 29) & 1) != 0;
        let size = ((word >> 22) & 0b11) as u8;
        let is_ge = ((word >> 11) & 1) != 0;
        if !(size == 3 && !is_128) {
            let op = match (unsigned, is_ge) {
                (false, false) => 1, // CMGT
                (false, true) => 2,  // CMGE
                (true, false) => 3,  // CMHI
                (true, true) => 4,   // CMHS
            };
            return Insn::VecCmp {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                vm: ((word >> 16) & 0x1F) as u8,
                elem_bytes: 1u8 << size,
                is_128,
                op,
            };
        }
    }

    // NEON CMEQ (U=1) / CMTST (U=0) vector (8B/16B/4H/8H/2S/4S/2D): 0 Q U 01110 size(2) 1 Rm 10001 1 Rn Rd
    if (word & 0x9F20_FC00) == 0x0E20_8C00 {
        let size = ((word >> 22) & 0b11) as u8;
        let is_128 = ((word >> 30) & 1) != 0;
        let is_cmeq = ((word >> 29) & 1) != 0;
        if !(size == 3 && !is_128) {
            return Insn::VecCmp {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                vm: ((word >> 16) & 0x1F) as u8,
                elem_bytes: 1u8 << size,
                is_128,
                op: if is_cmeq { 0 } else { 5 },
            };
        }
    }

    // Scalar NEON ADDP Dd, Vn.2D: 0x5EF1_B800
    if (word & 0xFFFF_FC00) == 0x5EF1_B800 {
        return Insn::Addp2d {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
        };
    }

    // Scalar FP FMOV Sd, Sn (0x1E20_4000) / FMOV Dd, Dn (0x1E60_4000)
    if (word & 0xFFBF_FC00) == 0x1E20_4000 {
        return Insn::FmovReg {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            is_64: ((word >> 22) & 1) != 0,
        };
    }

    // Scalar FP <-> GPR conversions (integer & fixed-point): SCVTF / UCVTF / FCVTZS / FCVTZU / FCVT*S / FCVT*U
    // integer:     sf 0 0 11110 ftype(2) 1 rmode(2) opcode(3) 000000 Rn Rd
    // fixed-point: sf 0 0 11110 ftype(2) 0 rmode(2) opcode(3) scale(6) Rn Rd
    if (word & 0x7F00_0000) == 0x1E00_0000 {
        let is_int = ((word >> 21) & 1) != 0;
        let scale = (word >> 10) & 0x3F;
        let is_64_gpr = (word >> 31) != 0;
        let ftype = (word >> 22) & 0b11;
        let rmode = (word >> 19) & 0b11;
        let opcode = (word >> 16) & 0b111;
        let rn = ((word >> 5) & 0x1F) as u64;
        let rd = (word & 0x1F) as u64;
        let fbits = if is_int { 0u64 } else { (64 - scale) as u64 };
        if (ftype <= 1 || ftype == 3) && ((is_int && scale == 0) || (!is_int && (is_64_gpr || scale >= 32))) {
            let is_64_fp = ftype == 1;
            let is_f16 = ftype == 3;
            if rmode == 0 && (opcode == 0b010 || opcode == 0b011) {
                // SCVTF (010) / UCVTF (011)
                let flags = u64::from(is_64_gpr)
                    | (u64::from(is_64_fp) << 1)
                    | (u64::from(opcode == 0b011) << 2)
                    | (u64::from(is_f16) << 3);
                return Insn::ScalarFp { packed: 0 | (rd << 8) | (rn << 16) | (fbits << 32) | (flags << 48) };
            }
            if is_int && !is_64_gpr && is_64_fp && rmode == 0b11 && opcode == 0b110 {
                // FJCVTZS Wd, Dn (0x1E7E_0000)
                let flags = 0b10u64; // is_64_fp = true, is_64_gpr = false
                return Insn::ScalarFp {
                    packed: 1 | (rd << 8) | (rn << 16) | (5u64 << 24) | (flags << 48),
                };
            }
            if (is_int && (opcode == 0b000 || opcode == 0b001 || (rmode == 0 && (opcode == 0b100 || opcode == 0b101))))
                || (!is_int && rmode == 0b11 && (opcode == 0b000 || opcode == 0b001))
            {
                // FCVT{N,P,M,Z,A}{S,U}: rmode_mode in bits[28:24] of packed (via rm=bits[31:24]) or flags
                // round_mode: 0=nearest-even(N), 1=ceil(P), 2=floor(M), 3=trunc(Z), 4=ties-away(A)
                let rmode_op = if opcode >= 0b100 { 4u64 } else { rmode as u64 };
                let is_unsigned = (opcode & 1) != 0;
                let flags = u64::from(is_64_gpr)
                    | (u64::from(is_64_fp) << 1)
                    | (u64::from(is_unsigned) << 2)
                    | (u64::from(is_f16) << 3);
                return Insn::ScalarFp {
                    packed: 1 | (rd << 8) | (rn << 16) | (rmode_op << 24) | (fbits << 32) | (flags << 48),
                };
            }
        }
    }

    // Scalar SIMD two-reg FP misc (FCVTZS/FCVTZU/FCM* #0/FCVT*S/U/FRECPE/FRSQRTE/FRECPX):
    // 0 1 U 11110 bit23 sz 10000 opcode(5) 10 Rn Rd
    if (word & 0xDF3E_0C00) == 0x5E20_0800 {
        let u_bit = ((word >> 29) & 1) != 0;
        let bit23 = ((word >> 23) & 1) != 0;
        let is_64 = ((word >> 22) & 1) != 0;
        let opcode = ((word >> 12) & 0x1F) as u8;
        let op = match (u_bit, bit23, opcode) {
            (false, true, 0b01101) => Some(2),   // FCMEQ #0
            (false, true, 0b01100) => Some(3),   // FCMGT #0
            (true, true, 0b01100) => Some(4),    // FCMGE #0
            (false, true, 0b01110) => Some(5),   // FCMLT #0
            (true, true, 0b01101) => Some(6),    // FCMLE #0
            (false, false, 0b11010) => Some(13), // FCVTNS
            (true, false, 0b11010) => Some(14),  // FCVTNU
            (false, true, 0b11010) => Some(15),  // FCVTPS
            (true, true, 0b11010) => Some(16),   // FCVTPU
            (false, false, 0b11011) => Some(17), // FCVTMS
            (true, false, 0b11011) => Some(18),  // FCVTMU
            (false, false, 0b11100) => Some(19), // FCVTAS
            (true, false, 0b11100) => Some(20),  // FCVTAU
            (false, true, 0b11011) => Some(26),  // FCVTZS
            (true, true, 0b11011) => Some(27),   // FCVTZU
            (false, true, 0b11101) => Some(24),  // FRECPE
            (true, true, 0b11101) => Some(25),   // FRSQRTE
            _ => None,
        };
        if let Some(op) = op {
            return Insn::VecFpTwoReg {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                is_64,
                is_128: false, // scalar marker (since is_64=true && is_128=false is otherwise invalid for vector)
                op: op | 0x80, // bit 7 = scalar
            };
        }
    }

    // Scalar SIMD three-same FP (FCMEQ/FCMGE/FCMGT/FACGE/FACGT/FABD/FMULX/FRECPS/FRSQRTS):
    // S/D: 0 1 U 11110 bit23 sz 1 Rm opcode(5) 1 Rn Rd (0x5E20_0400)
    // H (FEAT_FP16): 0 1 U 11110 bit23 1 0 Rm 00 opc(3) 1 Rn Rd (0x5E40_0400)
    if (word & 0xDF20_0400) == 0x5E20_0400 || (word & 0xDF60_C400) == 0x5E40_0400 {
        let is_f16 = ((word >> 21) & 1) == 0;
        let opcode = if is_f16 {
            0b11000 | (((word >> 11) & 0x7) as u8)
        } else {
            ((word >> 11) & 0x1F) as u8
        };
        if opcode >= 0b11000 {
            let u_bit = ((word >> 29) & 1) != 0;
            let bit23 = ((word >> 23) & 1) != 0;
            let is_64 = !is_f16 && ((word >> 22) & 1) != 0;
            let op = match (u_bit, bit23, opcode) {
                (false, false, 0b11011) => Some(11), // FMULX
                (false, false, 0b11100) => Some(13), // FCMEQ
                (true, true, 0b11010) => Some(10),   // FABD
                (true, false, 0b11100) => Some(14),  // FCMGE
                (true, true, 0b11100) => Some(15),   // FCMGT
                (true, false, 0b11101) => Some(16),  // FACGE
                (true, true, 0b11101) => Some(17),   // FACGT
                (false, false, 0b11111) => Some(18), // FRECPS
                (false, true, 0b11111) => Some(19),  // FRSQRTS
                _ => None,
            };
            if let Some(op) = op {
                return Insn::VecFpThreeSame {
                    vd: (word & 0x1F) as u8,
                    vn: ((word >> 5) & 0x1F) as u8,
                    vm: ((word >> 16) & 0x1F) as u8,
                    is_64,
                    is_128: false,
                    op: op | 0x80 | if is_f16 { 0x40 } else { 0 }, // bit 7 = scalar, bit 6 = f16
                };
            }
        }
    }

    // Scalar SIMD SCVTF / UCVTF (Vreg int -> Vreg FP): 0 1 U 11110 0 sz 10000 11101 10 Rn Rd
    if (word & 0xDFBF_FC00) == 0x5E21_D800 {
        let unsigned = ((word >> 29) & 1) != 0;
        let is_64_fp = ((word >> 22) & 1) != 0;
        let rn = ((word >> 5) & 0x1F) as u64;
        let rd = (word & 0x1F) as u64;
        let flags = (u64::from(is_64_fp) << 1) | (u64::from(unsigned) << 2);
        return Insn::ScalarFp { packed: 2 | (rd << 8) | (rn << 16) | (flags << 48) };
    }

    // Scalar FP binary ops (FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL):
    // 000 11110 ftype(2) 1 Rm(5) opcode(4) 10 Rn(5) Rd(5)
    if (word & 0xFF20_0C00) == 0x1E20_0800 {
        let ftype = (word >> 22) & 0b11;
        let sub = ((word >> 12) & 0xF) as u64;
        if (ftype <= 1 || ftype == 3) && sub <= 8 {
            let rn = ((word >> 5) & 0x1F) as u64;
            let rm = ((word >> 16) & 0x1F) as u64;
            let rd = (word & 0x1F) as u64;
            let flags = (u64::from(ftype == 1) << 1) | (u64::from(ftype == 3) << 3);
            return Insn::ScalarFp { packed: 3 | (rd << 8) | (rn << 16) | (rm << 24) | (sub << 32) | (flags << 48) };
        }
    }

    // Scalar FP unary ops (FMOV H/FABS/FNEG/FSQRT/FCVT/FRINT*): 000 11110 ftype(2) 1 opcode(6) 10000 Rn Rd
    if (word & 0xFF20_7C00) == 0x1E20_4000 {
        let ftype = (word >> 22) & 0b11;
        let opcode = (word >> 15) & 0x3F;
        let rn = ((word >> 5) & 0x1F) as u64;
        let rd = (word & 0x1F) as u64;
        if ftype <= 1 || ftype == 3 {
            let sub = match opcode {
                0b000000 if ftype == 3 => Some(0u64), // FMOV Hd, Hn
                0b000001 => Some(1u64), // FABS
                0b000010 => Some(2u64), // FNEG
                0b000011 => Some(3u64), // FSQRT
                0b000101 if ftype == 0 => Some(4u64), // FCVT Dd, Sn
                0b000100 if ftype == 1 => Some(5u64), // FCVT Sd, Dn
                0b000111 if ftype == 0 => Some(15u64), // FCVT Hd, Sn
                0b000111 if ftype == 1 => Some(16u64), // FCVT Hd, Dn
                0b000100 if ftype == 3 => Some(17u64), // FCVT Sd, Hn
                0b000101 if ftype == 3 => Some(18u64), // FCVT Dd, Hn
                0b001000 => Some(6u64),              // FRINTN
                0b001001 => Some(7u64),              // FRINTP (ceil)
                0b001010 => Some(8u64),              // FRINTM (floor)
                0b001011 => Some(9u64),              // FRINTZ (trunc)
                0b001100 => Some(19u64),             // FRINTA (nearest, ties away from zero)
                0b001110 | 0b001111 => Some(10u64),  // FRINTX / FRINTI
                0b010000 => Some(11u64),             // FRINT32Z
                0b010001 => Some(12u64),             // FRINT32X
                0b010010 => Some(13u64),             // FRINT64Z
                0b010011 => Some(14u64),             // FRINT64X
                _ => None,
            };
            if let Some(sub) = sub {
                let flags = (u64::from(ftype == 1) << 1) | (u64::from(ftype == 3) << 3);
                return Insn::ScalarFp { packed: 4 | (rd << 8) | (rn << 16) | (sub << 32) | (flags << 48) };
            }
        }
    }

    // Scalar FP 3-source (FMADD/FMSUB/FNMADD/FNMSUB): 000 11111 ftype(2) o1 Rm o0 Ra Rn Rd
    if (word & 0xFF00_0000) == 0x1F00_0000 {
        let ftype = (word >> 22) & 0b11;
        if ftype <= 1 || ftype == 3 {
            let o1 = ((word >> 21) & 1) as u64;
            let o0 = ((word >> 15) & 1) as u64;
            let sub = (o1 << 1) | o0;
            let rm = ((word >> 16) & 0x1F) as u64;
            let ra = ((word >> 10) & 0x1F) as u64;
            let rn = ((word >> 5) & 0x1F) as u64;
            let rd = (word & 0x1F) as u64;
            let flags = (u64::from(ftype == 1) << 1) | (u64::from(ftype == 3) << 3);
            return Insn::ScalarFp {
                packed: 5 | (rd << 8) | (rn << 16) | (rm << 24) | (sub << 32) | (ra << 40) | (flags << 48),
            };
        }
    }

    // Scalar FP compare (FCMP / FCMPE): 000 11110 ftype(2) 1 Rm 00 1000 Rn opc(2) 000
    if (word & 0xFF20_FC07) == 0x1E20_2000 {
        let ftype = (word >> 22) & 0b11;
        if ftype <= 1 || ftype == 3 {
            let cmp_zero = ((word >> 3) & 1) != 0;
            let rm = ((word >> 16) & 0x1F) as u64;
            let rn = ((word >> 5) & 0x1F) as u64;
            let flags = u64::from(cmp_zero) | (u64::from(ftype == 1) << 1) | (u64::from(ftype == 3) << 3);
            return Insn::ScalarFp { packed: 6 | (rn << 16) | (rm << 24) | (flags << 48) };
        }
    }

    // Scalar FP conditional compare (FCCMP / FCCMPE): 000 11110 ftype(2) 1 Rm cond(4) 01 Rn op(1) nzcv(4)
    if (word & 0xFF20_0C00) == 0x1E20_0400 {
        let ftype = (word >> 22) & 0b11;
        if ftype <= 1 || ftype == 3 {
            let rm = ((word >> 16) & 0x1F) as u64;
            let cond = ((word >> 12) & 0xF) as u64;
            let rn = ((word >> 5) & 0x1F) as u64;
            let nzcv = (word & 0xF) as u64;
            let flags = (u64::from(ftype == 1) << 1) | (u64::from(ftype == 3) << 3);
            return Insn::ScalarFp {
                packed: 9 | (rn << 16) | (rm << 24) | (cond << 32) | (nzcv << 40) | (flags << 48),
            };
        }
    }

    // Scalar FP conditional select (FCSEL): 000 11110 ftype(2) 1 Rm cond(4) 11 Rn Rd
    if (word & 0xFF20_0C00) == 0x1E20_0C00 {
        let ftype = (word >> 22) & 0b11;
        if ftype <= 1 || ftype == 3 {
            let rm = ((word >> 16) & 0x1F) as u64;
            let cond = ((word >> 12) & 0xF) as u64;
            let rn = ((word >> 5) & 0x1F) as u64;
            let rd = (word & 0x1F) as u64;
            let flags = (u64::from(ftype == 1) << 1) | (u64::from(ftype == 3) << 3);
            return Insn::ScalarFp { packed: 7 | (rd << 8) | (rn << 16) | (rm << 24) | (cond << 32) | (flags << 48) };
        }
    }

    // Scalar FP move immediate (FMOV Hd/Sd/Dd, #imm8): 000 11110 ftype(2) 1 imm8(8) 100 00000 Rd
    if (word & 0xFF20_1FE0) == 0x1E20_1000 {
        let ftype = (word >> 22) & 0b11;
        if ftype <= 1 || ftype == 3 {
            let imm8 = ((word >> 13) & 0xFF) as u64;
            let rd = (word & 0x1F) as u64;
            let flags = (u64::from(ftype == 1) << 1) | (u64::from(ftype == 3) << 3);
            return Insn::ScalarFp { packed: 8 | (rd << 8) | (imm8 << 32) | (flags << 48) };
        }
    }

    // ARMv8.2-SHA3: EOR3 (0xCE00_0000), BCAX (0xCE20_0000), RAX1 (0xCE60_8C00), XAR (0xCE80_0000)
    if (word & 0xFFE0_8000) == 0xCE00_0000 {
        return Insn::Eor3 {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            va: ((word >> 10) & 0x1F) as u8,
            vm: ((word >> 16) & 0x1F) as u8,
        };
    }
    if (word & 0xFFE0_8000) == 0xCE20_0000 {
        return Insn::Bcax {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            va: ((word >> 10) & 0x1F) as u8,
            vm: ((word >> 16) & 0x1F) as u8,
        };
    }
    if (word & 0xFFE0_FC00) == 0xCE60_8C00 {
        return Insn::Rax1 {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            vm: ((word >> 16) & 0x1F) as u8,
        };
    }
    if (word & 0xFFE0_0000) == 0xCE80_0000 {
        return Insn::Xar {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            imm6: ((word >> 10) & 0x3F) as u8,
            vm: ((word >> 16) & 0x1F) as u8,
        };
    }

    // ARMv8 Crypto AES (AESE/AESD/AESMC/AESIMC): 0100 1110 0010 1000 01 op(2) 10 Rn Rd = 0x4E28_4800
    if (word & 0xFFFF_CC00) == 0x4E28_4800 {
        let op = ((word >> 12) & 0x3) as u8;
        return Insn::CryptoAes {
            op,
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            vm: 0,
        };
    }

    // ARMv8 Crypto PMULL / PMULL2 (1Q, 1D, 1D): 0 Q 0 01110 11 1 Rm 11100 0 Rn Rd = 0x0EE0_E000 / 0x4EE0_E000
    if (word & 0xBFE0_FC00) == 0x0EE0_E000 {
        let is_high = ((word >> 30) & 1) != 0;
        return Insn::CryptoAes {
            op: if is_high { 5 } else { 4 },
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            vm: ((word >> 16) & 0x1F) as u8,
        };
    }

    // ARMv8 Crypto SHA-1 / SHA-256 three-register: 0101 1110 000 Rm(5) 0 opcode(3) 00 Rn(5) Rd(5)
    if (word & 0xFFE0_8C00) == 0x5E00_0000 {
        let opcode = ((word >> 12) & 0x7) as u8;
        let op = match opcode {
            0b000 => Some(0u8), // SHA1C
            0b001 => Some(1u8), // SHA1P
            0b010 => Some(2u8), // SHA1M
            0b011 => Some(3u8), // SHA1SU0
            0b100 => Some(6u8), // SHA256H
            0b101 => Some(7u8), // SHA256H2
            0b110 => Some(9u8), // SHA256SU1
            _ => None,
        };
        if let Some(op) = op {
            return Insn::CryptoSha {
                op,
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                vm: ((word >> 16) & 0x1F) as u8,
            };
        }
    }

    // ARMv8 Crypto SHA-1 / SHA-256 two-register: 0101 1110 0010 1000 00 opcode(2) 10 Rn(5) Rd(5)
    if (word & 0xFFFF_CC00) == 0x5E28_0800 {
        let opcode = ((word >> 12) & 0x3) as u8;
        let op = match opcode {
            0b00 => Some(4u8), // SHA1H
            0b01 => Some(5u8), // SHA1SU1
            0b10 => Some(8u8), // SHA256SU0
            _ => None,
        };
        if let Some(op) = op {
            return Insn::CryptoSha {
                op,
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                vm: 0,
            };
        }
    }

    // NEON REV64 (U=0, op=0), REV32 (U=1, op=0), REV16 (U=0, op=1):
    // 0 Q U 01110 size(2) 10000 0000 op(1) 10 Rn Rd
    if (word & 0x9F3F_EC00) == 0x0E20_0800 {
        let is_128 = ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let size = ((word >> 22) & 0b11) as u8;
        let op = ((word >> 12) & 1) as u8;
        let elem_bytes = 1u8 << size;
        let container_bytes = match (u_bit, op) {
            (false, 0) if size <= 2 => Some(8u8), // REV64 (B/H/S)
            (true, 0) if size <= 1 => Some(4u8),  // REV32 (B/H)
            (false, 1) if size == 0 => Some(2u8), // REV16 (B)
            _ => None,
        };
        if let Some(container_bytes) = container_bytes {
            return Insn::VecRev {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                elem_bytes,
                container_bytes,
                is_128,
            };
        }
    }

    // NEON vector & scalar integer by element:
    // Vector: 0 Q U 01111 0 size L M Rm opc(4) H 0 Rn Rd (0x0F00_0000)
    // Scalar: 0 1 U 11111 size L M Rm opc(4) H 0 Rn Rd (0x5F00_0000)
    if (word & 0x9F00_0400) == 0x0F00_0000 || (word & 0xDF00_0400) == 0x5F00_0000 {
        let scalar = ((word >> 28) & 1) != 0;
        let is_128 = !scalar && ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let size = ((word >> 22) & 0b11) as u8;
        let l_bit = ((word >> 21) & 1) != 0;
        let m_bit = ((word >> 20) & 1) as u8;
        let rm_lo = ((word >> 16) & 0xF) as u8;
        let opc = ((word >> 12) & 0xF) as u8;
        let h_bit = ((word >> 11) & 1) != 0;
        let op = match (u_bit, opc) {
            (false, 0b1000) if !scalar && (size == 1 || size == 2) => Some(0u8),  // MUL
            (true, 0b0000) if !scalar && (size == 1 || size == 2) => Some(1u8),   // MLA
            (true, 0b0100) if !scalar && (size == 1 || size == 2) => Some(2u8),   // MLS
            (false, 0b1010) if !scalar && (size == 1 || size == 2) => Some(3u8),  // SMULL/SMULL2
            (true, 0b1010) if !scalar && (size == 1 || size == 2) => Some(4u8),   // UMULL/UMULL2
            (false, 0b0010) if !scalar && (size == 1 || size == 2) => Some(5u8),  // SMLAL/SMLAL2
            (true, 0b0010) if !scalar && (size == 1 || size == 2) => Some(6u8),   // UMLAL/UMLAL2
            (false, 0b0110) if !scalar && (size == 1 || size == 2) => Some(7u8),  // SMLSL/SMLSL2
            (true, 0b0110) if !scalar && (size == 1 || size == 2) => Some(8u8),   // UMLSL/UMLSL2
            (false, 0b1011) if (size == 1 || size == 2) => Some(9u8),              // SQDMULL/SQDMULL2
            (false, 0b0011) if (size == 1 || size == 2) => Some(10u8),             // SQDMLAL/SQDMLAL2
            (false, 0b0111) if (size == 1 || size == 2) => Some(11u8),             // SQDMLSL/SQDMLSL2
            (false, 0b1100) if (size == 1 || size == 2) => Some(12u8),             // SQDMULH
            (false, 0b1101) if (size == 1 || size == 2) => Some(13u8),             // SQRDMULH
            (true, 0b1101) if (size == 1 || size == 2) => Some(14u8),              // SQRDMLAH
            (true, 0b1111) if (size == 1 || size == 2) => Some(15u8),              // SQRDMLSH
            (false, 0b1110) if !scalar && size == 2 => Some(16u8),                 // SDOT
            (true, 0b1110) if !scalar && size == 2 => Some(17u8),                  // UDOT
            _ => None,
        };
        if let Some(op) = op {
            let (vm, index) = if op >= 16 {
                // SDOT/UDOT by element: Vm = M:Rm[3:0] (5-bit), index = H:L (2-bit)
                ((m_bit << 4) | rm_lo, (u8::from(h_bit) << 1) | u8::from(l_bit))
            } else if size == 1 {
                // 16-bit element: Vm in [0..15] (M=0? No, M is part of index: H:L:M!)
                (rm_lo, (u8::from(h_bit) << 2) | (u8::from(l_bit) << 1) | m_bit)
            } else {
                // 32-bit element: Vm = M:Rm[3:0], index = H:L
                ((m_bit << 4) | rm_lo, (u8::from(h_bit) << 1) | u8::from(l_bit))
            };
            return Insn::VecIntElem {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                vm,
                index,
                elem_bytes: 1u8 << size,
                is_128,
                scalar,
                high: is_128,
                op,
            };
        }
    }

    // NEON vector & scalar FP by element: FMLA / FMLS / FMUL / FMULX
    // F32/F64 Vector: 0 Q U 01111 1 sz L M Rm opc(4) H 0 Rn Rd (0x0F80_0000)
    // F32/F64 Scalar: 0 1 U 11111 1 sz L M Rm opc(4) H 0 Rn Rd (0x5F80_0000)
    // FP16    Vector: 0 Q U 01111 0 0  L M Rm opc(4) H 0 Rn Rd (0x0F00_0000)
    // FP16    Scalar: 0 1 U 11111 0 0  L M Rm opc(4) H 0 Rn Rd (0x5F00_0000)
    if (word & 0x9F80_0400) == 0x0F80_0000
        || (word & 0xDF80_0400) == 0x5F80_0000
        || (word & 0x9FC0_0400) == 0x0F00_0000
        || (word & 0xDFC0_0400) == 0x5F00_0000
    {
        let scalar = ((word >> 28) & 1) != 0;
        let is_128 = !scalar && ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let is_f16 = ((word >> 23) & 1) == 0;
        let is_64 = !is_f16 && ((word >> 22) & 1) != 0;
        let l_bit = ((word >> 21) & 1) != 0;
        let m_bit = ((word >> 20) & 1) != 0;
        let rm_lo = ((word >> 16) & 0xF) as u8;
        let opc = ((word >> 12) & 0xF) as u8;
        let h_bit = ((word >> 11) & 1) != 0;
        let op = match (u_bit, opc) {
            (false, 0b1001) => Some(0u8), // FMUL
            (false, 0b0001) => Some(1u8), // FMLA
            (false, 0b0101) => Some(2u8), // FMLS
            (true, 0b1001) => Some(3u8),  // FMULX
            _ => None,
        };
        if let Some(op) = op {
            if is_f16 || !is_64 || ((scalar || is_128) && !l_bit) {
                let vm = if is_f16 { rm_lo } else { (u8::from(m_bit) << 4) | rm_lo };
                let index = if is_f16 {
                    (u8::from(h_bit) << 2) | (u8::from(l_bit) << 1) | u8::from(m_bit)
                } else if is_64 {
                    u8::from(h_bit)
                } else {
                    (u8::from(h_bit) << 1) | u8::from(l_bit)
                };
                return Insn::VecFpElem {
                    vd: (word & 0x1F) as u8,
                    vn: ((word >> 5) & 0x1F) as u8,
                    vm,
                    index,
                    is_64,
                    is_128,
                    op: op | if is_f16 { 0x8 } else { 0 },
                    scalar,
                };
            }
        }
    }

    // NEON vector FP three-same (S/D: 0x0E20_0400, FEAT_FP16 .4H/.8H: 0x0E40_0400)
    if (word & 0x9F20_0400) == 0x0E20_0400 || (word & 0x9F60_C400) == 0x0E40_0400 {
        let is_f16 = ((word >> 21) & 1) == 0;
        let opcode = if is_f16 {
            0b11000 | (((word >> 11) & 0x7) as u8)
        } else {
            ((word >> 11) & 0x1F) as u8
        };
        if opcode >= 0b11000 {
            let is_128 = ((word >> 30) & 1) != 0;
            let u_bit = ((word >> 29) & 1) != 0;
            let bit23 = ((word >> 23) & 1) != 0;
            let is_64 = !is_f16 && ((word >> 22) & 1) != 0;
            if is_f16 || !(is_64 && !is_128) {
                let op = match (u_bit, bit23, opcode) {
                    (false, false, 0b11000) => Some(8),  // FMAXNM
                    (false, true, 0b11000) => Some(9),   // FMINNM
                    (false, false, 0b11001) => Some(4),  // FMLA
                    (false, true, 0b11001) => Some(5),   // FMLS
                    (false, false, 0b11010) => Some(0),  // FADD
                    (false, true, 0b11010) => Some(1),   // FSUB
                    (false, false, 0b11011) => Some(11), // FMULX
                    (false, false, 0b11100) => Some(13), // FCMEQ
                    (false, false, 0b11110) => Some(6),  // FMAX
                    (false, true, 0b11110) => Some(7),   // FMIN
                    (true, false, 0b11000) => Some(22),  // FMAXNMP
                    (true, true, 0b11000) => Some(23),   // FMINNMP
                    (true, false, 0b11010) => Some(12),  // FADDP
                    (true, true, 0b11010) => Some(10),   // FABD
                    (true, false, 0b11011) => Some(2),   // FMUL
                    (true, false, 0b11100) => Some(14),  // FCMGE
                    (true, true, 0b11100) => Some(15),   // FCMGT
                    (true, false, 0b11101) => Some(16),  // FACGE
                    (true, true, 0b11101) => Some(17),   // FACGT
                    (true, false, 0b11110) => Some(20),  // FMAXP
                    (true, true, 0b11110) => Some(21),   // FMINP
                    (true, false, 0b11111) => Some(3),   // FDIV
                    (false, false, 0b11111) => Some(18), // FRECPS
                    (false, true, 0b11111) => Some(19),  // FRSQRTS
                    _ => None,
                };
                if let Some(op) = op {
                    return Insn::VecFpThreeSame {
                        vd: (word & 0x1F) as u8,
                        vn: ((word >> 5) & 0x1F) as u8,
                        vm: ((word >> 16) & 0x1F) as u8,
                        is_64,
                        is_128,
                        op: op | if is_f16 { 0x40 } else { 0 },
                    };
                }
            }
        }
    }

    // NEON vector FP two-register misc: 0 Q U 01110 bit23 sz 10000 opcode(5) 10 Rn Rd
    if (word & 0x9F3E_0C00) == 0x0E20_0800 {
        let is_128 = ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let bit23 = ((word >> 23) & 1) != 0;
        let is_64 = ((word >> 22) & 1) != 0;
        let opcode = ((word >> 12) & 0x1F) as u8;
        if !(is_64 && !is_128) || (!bit23 && (opcode == 0b10110 || opcode == 0b10111)) {
            let op = match (u_bit, bit23, opcode) {
                (false, true, 0b01111) => Some(0),   // FABS
                (true, true, 0b11111) => Some(1),    // FSQRT
                (false, true, 0b01101) => Some(2),   // FCMEQ #0
                (false, true, 0b01100) => Some(3),   // FCMGT #0
                (true, true, 0b01100) => Some(4),    // FCMGE #0
                (false, true, 0b01110) => Some(5),   // FCMLT #0
                (true, true, 0b01101) => Some(6),    // FCMLE #0
                (false, false, 0b11000) => Some(7),  // FRINTN
                (false, true, 0b11000) => Some(8),   // FRINTP (ceil)
                (false, false, 0b11001) => Some(9),  // FRINTM (floor)
                (false, true, 0b11001) => Some(10),  // FRINTZ (trunc)
                (true, false, 0b11000) => Some(11),  // FRINTA (ties away)
                (true, false, 0b11001) | (true, true, 0b11001) => Some(12), // FRINTX / FRINTI
                (false, false, 0b11010) => Some(13), // FCVTNS
                (true, false, 0b11010) => Some(14),  // FCVTNU
                (false, true, 0b11010) => Some(15),  // FCVTPS (ceil)
                (true, true, 0b11010) => Some(16),   // FCVTPU (ceil)
                (false, false, 0b11011) => Some(17), // FCVTMS (floor)
                (true, false, 0b11011) => Some(18),  // FCVTMU (floor)
                (false, false, 0b11100) => Some(19), // FCVTAS
                (true, false, 0b11100) => Some(20),  // FCVTAU
                (false, false, 0b10110) => Some(21), // FCVTN / FCVTN2
                (true, false, 0b10110) => Some(22),  // FCVTXN / FCVTXN2
                (false, false, 0b10111) => Some(23), // FCVTL / FCVTL2
                (false, true, 0b11101) => Some(24),  // FRECPE
                (true, true, 0b11101) => Some(25),   // FRSQRTE
                (false, false, 0b11110) => Some(28), // FRINT32Z
                (true, false, 0b11110) => Some(29),  // FRINT32X
                (false, false, 0b11111) => Some(30), // FRINT64Z
                (true, false, 0b11111) => Some(31),  // FRINT64X
                _ => None,
            };
            if let Some(op) = op {
                return Insn::VecFpTwoReg {
                    vd: (word & 0x1F) as u8,
                    vn: ((word >> 5) & 0x1F) as u8,
                    is_64,
                    is_128,
                    op,
                };
            }
        }
    }

    // ARMv8.2-FP16 vector & scalar FP two-register misc:
    // Vector: 0 Q U 01110 a 1 11100 opcode(5) 10 Rn Rd (0x0E78_0800)
    // Scalar: 0 1 U 11110 a 1 11100 opcode(5) 10 Rn Rd (0x5E78_0800)
    if (word & 0x9F7E_0C00) == 0x0E78_0800 || (word & 0xDF7E_0C00) == 0x5E78_0800 {
        let is_scalar = ((word >> 28) & 1) != 0;
        let is_128 = !is_scalar && ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let a_bit = ((word >> 23) & 1) != 0;
        let opcode = ((word >> 12) & 0x1F) as u8;
        let op = match (u_bit, a_bit, opcode) {
            (false, true, 0b01111) => Some(0u8),  // FABS
            (true, true, 0b01111) => Some(32u8),  // FNEG
            (true, true, 0b11111) => Some(1u8),   // FSQRT
            (false, true, 0b01101) => Some(2u8),  // FCMEQ #0
            (false, true, 0b01100) => Some(3u8),  // FCMGT #0
            (true, true, 0b01100) => Some(4u8),   // FCMGE #0
            (false, true, 0b01110) => Some(5u8),  // FCMLT #0
            (true, true, 0b01101) => Some(6u8),   // FCMLE #0
            (false, false, 0b11000) => Some(7u8), // FRINTN
            (false, true, 0b11000) => Some(8u8),  // FRINTP
            (false, false, 0b11001) => Some(9u8), // FRINTM
            (false, true, 0b11001) => Some(10u8), // FRINTZ
            (true, false, 0b11000) => Some(11u8), // FRINTA
            (true, false, 0b11001) | (true, true, 0b11001) => Some(12u8), // FRINTX / FRINTI
            (false, false, 0b11010) => Some(13u8), // FCVTNS
            (true, false, 0b11010) => Some(14u8),  // FCVTNU
            (false, true, 0b11010) => Some(15u8),  // FCVTPS
            (true, true, 0b11010) => Some(16u8),   // FCVTPU
            (false, false, 0b11011) => Some(17u8), // FCVTMS
            (true, false, 0b11011) => Some(18u8),  // FCVTMU
            (false, false, 0b11100) => Some(19u8), // FCVTAS
            (true, false, 0b11100) => Some(20u8),  // FCVTAU
            (false, true, 0b11101) => Some(24u8),  // FRECPE
            (true, true, 0b11101) => Some(25u8),   // FRSQRTE
            (false, true, 0b11011) => Some(26u8),  // FCVTZS
            (true, true, 0b11011) => Some(27u8),   // FCVTZU
            (false, false, 0b11101) => Some(33u8), // SCVTF
            (true, false, 0b11101) => Some(34u8),  // UCVTF
            _ => None,
        };
        if let Some(op) = op {
            return Insn::VecFpTwoReg {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                is_64: false,
                is_128,
                op: op | 0x40 | if is_scalar { 0x80 } else { 0 },
            };
        }
    }

    // NEON scalar pairwise FADDP/FMAXP/FMINP/FMAXNMP/FMINNMP Sd/Dd, Vn.2S/2D
    // FADDP: 0x7E30_D800; FMAXP/FMINP: 0x7E30_F800/0x7EB0_F800; FMAXNMP/FMINNMP: 0x7E30_C800/0x7EB0_C800
    if (word & 0xFF3F_CC00) == 0x7E30_C800 {
        let bit23 = ((word >> 23) & 1) != 0;
        let is_64 = ((word >> 22) & 1) != 0;
        let opcode = ((word >> 12) & 0x1F) as u8;
        let op = match (bit23, opcode) {
            (false, 0b01101) => Some(0), // FADDP
            (false, 0b01111) => Some(5), // FMAXP
            (true, 0b01111) => Some(6),  // FMINP
            (false, 0b01100) => Some(7), // FMAXNMP
            (true, 0b01100) => Some(8),  // FMINNMP
            _ => None,
        };
        if let Some(op) = op {
            return Insn::VecFpAcross {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                is_64,
                is_128: true,
                op,
            };
        }
    }

    // NEON FP across-lanes (FMAXV/FMINV/FMAXNMV/FMINNMV): 0 Q U 01110 bit23 sz 11000 opcode(5) 10 Rn Rd
    // U=1 -> F32 (.4S), U=0 -> FP16 (.4H / .8H)
    if (word & 0x9F3E_0C00) == 0x0E30_0800 {
        let is_128 = ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let bit23 = ((word >> 23) & 1) != 0;
        let is_64 = ((word >> 22) & 1) != 0;
        let opcode = ((word >> 12) & 0x1F) as u8;
        if !is_64 {
            let op = match (bit23, opcode) {
                (false, 0b01111) => Some(1u8), // FMAXV
                (true, 0b01111) => Some(2u8),  // FMINV
                (false, 0b01100) => Some(3u8), // FMAXNMV
                (true, 0b01100) => Some(4u8),  // FMINNMV
                _ => None,
            };
            if let Some(op) = op {
                let is_f16 = !u_bit;
                return Insn::VecFpAcross {
                    vd: (word & 0x1F) as u8,
                    vn: ((word >> 5) & 0x1F) as u8,
                    is_64: false,
                    is_128,
                    op: op | if is_f16 { 0x40 } else { 0 },
                };
            }
        }
    }

    // NEON vector FCVTZS / FCVTZU / SCVTF / UCVTF:
    // 0 Q U 01110 bit23 sz 10000 opcode(5) 10 Rn Rd
    if (word & 0x9F3F_0C00) == 0x0E21_0800 {
        let is_128 = ((word >> 30) & 1) != 0;
        let unsigned = ((word >> 29) & 1) != 0;
        let bit23 = ((word >> 23) & 1) != 0;
        let is_64 = ((word >> 22) & 1) != 0;
        let opcode = ((word >> 12) & 0x1F) as u8;
        if !(is_64 && !is_128) {
            if bit23 && opcode == 0b11011 {
                return Insn::VecFpCvt {
                    vd: (word & 0x1F) as u8,
                    vn: ((word >> 5) & 0x1F) as u8,
                    is_64,
                    is_128,
                    to_int: true,
                    unsigned,
                    fbits: 0,
                    scalar: false,
                    is_f16: false,
                };
            }
            if !bit23 && opcode == 0b11101 {
                return Insn::VecFpCvt {
                    vd: (word & 0x1F) as u8,
                    vn: ((word >> 5) & 0x1F) as u8,
                    is_64,
                    is_128,
                    to_int: false,
                    unsigned,
                    fbits: 0,
                    scalar: false,
                    is_f16: false,
                };
            }
        }
    }

    // NEON integer misc three-same: SABD/UABD, SABA/UABA, SQADD/UQADD, SQSUB/UQSUB, SQDMULH/SQRDMULH, PMUL, SMAXP/UMAXP/SMINP/UMINP
    if (word & 0x9F20_0400) == 0x0E20_0400 {
        let is_128 = ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let size = ((word >> 22) & 0b11) as u8;
        let opcode = ((word >> 11) & 0x1F) as u8;
        let op = match (u_bit, opcode) {
            (false, 0b01110) if size <= 2 => Some(0),  // SABD
            (true, 0b01110) if size <= 2 => Some(1),   // UABD
            (false, 0b01111) if size <= 2 => Some(2),  // SABA
            (true, 0b01111) if size <= 2 => Some(3),   // UABA
            (false, 0b00001) => Some(4),               // SQADD
            (true, 0b00001) => Some(5),                // UQADD
            (false, 0b00101) => Some(6),               // SQSUB
            (true, 0b00101) => Some(7),                // UQSUB
            (false, 0b10110) if size == 1 || size == 2 => Some(8),  // SQDMULH
            (true, 0b10110) if size == 1 || size == 2 => Some(9),   // SQRDMULH
            (true, 0b10011) if size == 0 => Some(10),  // PMUL
            (false, 0b10100) if size <= 2 => Some(11), // SMAXP
            (true, 0b10100) if size <= 2 => Some(12),  // UMAXP
            (false, 0b10101) if size <= 2 => Some(13), // SMINP
            (true, 0b10101) if size <= 2 => Some(14),  // UMINP
            (false, 0b00000) if size <= 2 => Some(15), // SHADD
            (true, 0b00000) if size <= 2 => Some(16),  // UHADD
            (false, 0b00010) if size <= 2 => Some(17), // SRHADD
            (true, 0b00010) if size <= 2 => Some(18),  // URHADD
            (false, 0b00100) if size <= 2 => Some(19), // SHSUB
            (true, 0b00100) if size <= 2 => Some(20),  // UHSUB
            (false, 0b01100) if size <= 2 => Some(21), // SMAX
            (true, 0b01100) if size <= 2 => Some(22),  // UMAX
            (false, 0b01101) if size <= 2 => Some(23), // SMIN
            (true, 0b01101) if size <= 2 => Some(24),  // UMIN
            _ => None,
        };
        if let Some(op) = op {
            if !(size == 3 && !is_128) {
                return Insn::VecIntMisc {
                    vd: (word & 0x1F) as u8,
                    vn: ((word >> 5) & 0x1F) as u8,
                    vm: ((word >> 16) & 0x1F) as u8,
                    elem_bytes: 1u8 << size,
                    is_128,
                    op,
                };
            }
        }
    }

    // NEON FNEG Vd.{2S,4S,2D}, Vn: 0 Q 1 01110 1 sz 10000 01111 10 Rn Rd
    if (word & 0xBFBF_FC00) == 0x2EA0_F800 {
        let is_128 = ((word >> 30) & 1) != 0;
        let is_64 = ((word >> 22) & 1) != 0;
        if !(is_64 && !is_128) {
            return Insn::VecFneg {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                is_64,
                is_128,
            };
        }
    }

    // 128-bit NEON UMINV Bd, Vn.16B: 0x6E31_A800 / UMAXV Bd, Vn.16B: 0x6E30_A800
    if (word & 0xFFFF_FC00) == 0x6E31_A800 {
        return Insn::Uminv16b {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
        };
    }
    if (word & 0xFFFF_FC00) == 0x6E30_A800 {
        return Insn::Umaxv16b {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
        };
    }

    // NEON CNT Vd.{8B,16B}, Vn.{8B,16B} (0x0E20_5800 / 0x4E20_5800)
    if (word & 0xBFFF_FC00) == 0x0E20_5800 {
        return Insn::Cnt {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
            is_128: ((word >> 30) & 1) != 0,
        };
    }

    // NEON scalar ADDP Dd, Vn.2D (0x5EE1_B800)
    if (word & 0xFFFF_FC00) == 0x5EE1_B800 {
        return Insn::AddpD2d {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
        };
    }

    // NEON UADDLV Hd, Vn.8B (0x2E30_3800) — unsigned widening sum (16-bit result)
    // Note: ADDV Bd, Vn.8B (0x0E31_B800) falls through to Insn::Addv below for 8-bit wrapping sum.
    if (word & 0xFFFF_FC00) == 0x2E30_3800 {
        return Insn::Uaddlv8b {
            vd: (word & 0x1F) as u8,
            vn: ((word >> 5) & 0x1F) as u8,
        };
    }

    // NEON ADDV (8B/16B/4H/8H/4S): 0 Q 0 01110 size(2) 11000 11011 10 Rn Rd
    if (word & 0xBF3F_FC00) == 0x0E31_B800 {
        let is_128 = ((word >> 30) & 1) != 0;
        let size = ((word >> 22) & 0b11) as u8;
        if size <= 2 && !(size == 2 && !is_128) {
            return Insn::Addv {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                elem_bytes: 1u8 << size,
                is_128,
            };
        }
    }

    // NEON Permute (UZP1=1, TRN1=2, ZIP1=3, UZP2=5, TRN2=6, ZIP2=7):
    // 0 Q 0 01110 size(2) 0 Rm(5) 0 op(3) 10 Rn Rd
    if (word & 0xBF20_8C00) == 0x0E00_0800 {
        let is_128 = ((word >> 30) & 1) != 0;
        let size = ((word >> 22) & 0b11) as u8;
        let op = ((word >> 12) & 0x7) as u8;
        if matches!(op, 1 | 2 | 3 | 5 | 6 | 7) && !(size == 3 && !is_128) {
            return Insn::VecPermute {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                vm: ((word >> 16) & 0x1F) as u8,
                elem_bytes: 1u8 << size,
                is_128,
                op,
            };
        }
    }

    // Scalar FMOV GPR <-> FP (16-bit H / 32-bit S / 64-bit D)
    if (word & 0x7FFF_FC00) == 0x1EE6_0000 {
        return Insn::Umov { rd: (word & 0x1F) as u8, vn: ((word >> 5) & 0x1F) as u8, elem_bytes: 2, index: 0, is_64: (word >> 31) != 0, signed: false };
    }
    if (word & 0x7FFF_FC00) == 0x1EE7_0000 {
        let rd = (word & 0x1F) as u64;
        let rn = ((word >> 5) & 0x1F) as u64;
        return Insn::ScalarFp { packed: 10 | (rd << 8) | (rn << 16) | (8u64 << 48) };
    }
    if (word & 0xFFFF_FC00) == 0x1E26_0000 {
        return Insn::FmovToGpr { rd: (word & 0x1F) as u8, vn: ((word >> 5) & 0x1F) as u8, is_64: false };
    }
    if (word & 0xFFFF_FC00) == 0x9E66_0000 {
        return Insn::FmovToGpr { rd: (word & 0x1F) as u8, vn: ((word >> 5) & 0x1F) as u8, is_64: true };
    }
    if (word & 0xFFFF_FC00) == 0x1E27_0000 {
        return Insn::FmovFromGpr { vd: (word & 0x1F) as u8, rn: ((word >> 5) & 0x1F) as u8, is_64: false };
    }
    if (word & 0xFFFF_FC00) == 0x9E67_0000 {
        return Insn::FmovFromGpr { vd: (word & 0x1F) as u8, rn: ((word >> 5) & 0x1F) as u8, is_64: true };
    }
    // FMOV Xd, Vn.D[1] (0x9EAE_0000) / FMOV Vd.D[1], Xn (0x9EAF_0000)
    if (word & 0xFFFF_FC00) == 0x9EAE_0000 {
        return Insn::Umov { rd: (word & 0x1F) as u8, vn: ((word >> 5) & 0x1F) as u8, elem_bytes: 8, index: 1, is_64: true, signed: false };
    }
    if (word & 0xFFFF_FC00) == 0x9EAF_0000 {
        return Insn::InsGpr { vd: (word & 0x1F) as u8, rn: ((word >> 5) & 0x1F) as u8, elem_bytes: 8, index: 1 };
    }

    // Advanced SIMD load/store single structure (LD1..LD4 / ST1..ST4 single lane, LD1R..LD4R replicate)
    // No post-index: 0 Q 001101 0 L R 00000 opcode(3) S size(2) Rn Rt
    // Post-index:    0 Q 001101 1 L R Rm(5) opcode(3) S size(2) Rn Rt
    if (word & 0xBF9F_0000) == 0x0D00_0000 || (word & 0xBF80_0000) == 0x0D80_0000 {
        let is_128 = ((word >> 30) & 1) != 0;
        let is_post = ((word >> 23) & 1) != 0;
        let is_load = ((word >> 22) & 1) != 0;
        let r_bit = ((word >> 21) & 1) as u8;
        let post_rm = if is_post { Some(((word >> 16) & 0x1F) as u8) } else { None };
        let opcode = ((word >> 13) & 0x7) as u8;
        let s_bit = ((word >> 12) & 1) as u8;
        let size = ((word >> 10) & 0x3) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let vt = (word & 0x1F) as u8;
        let q_bit = u8::from(is_128);
        if is_load && opcode == 0b110 {
            let nregs = ((s_bit << 1) | r_bit) + 1;
            let elem_bytes = 1u8 << size;
            return Insn::LdStSingle {
                vt,
                rn,
                nregs,
                elem_bytes,
                index: 0,
                is_load: true,
                replicate: true,
                is_128,
                post_rm,
            };
        } else if opcode < 0b110 {
            let nregs = (((opcode & 1) << 1) | r_bit) + 1;
            let decoded = match opcode >> 1 {
                0b00 => Some((1u8, (q_bit << 3) | (s_bit << 2) | size)),
                0b01 if (size & 1) == 0 => Some((2u8, (q_bit << 2) | (s_bit << 1) | (size >> 1))),
                0b10 if size == 0b00 => Some((4u8, (q_bit << 1) | s_bit)),
                0b10 if size == 0b01 && s_bit == 0 => Some((8u8, q_bit)),
                _ => None,
            };
            if let Some((elem_bytes, index)) = decoded {
                return Insn::LdStSingle {
                    vt,
                    rn,
                    nregs,
                    elem_bytes,
                    index,
                    is_load,
                    replicate: false,
                    is_128,
                    post_rm,
                };
            }
        }
    }

    // Advanced SIMD load/store multiple structures (LD1..LD4 / ST1..ST4)
    // No post-index: 0 Q 001100 0 L 000000 opcode(4) size(2) Rn(5) Rt(5)
    // Post-index:    0 Q 001100 1 L 0 Rm(5) opcode(4) size(2) Rn(5) Rt(5)
    if (word & 0xBFBF_0000) == 0x0C00_0000 || (word & 0xBFA0_0000) == 0x0C80_0000 {
        let is_128 = ((word >> 30) & 1) != 0;
        let is_post = ((word >> 23) & 1) != 0;
        let is_load = ((word >> 22) & 1) != 0;
        let post_rm = if is_post { Some(((word >> 16) & 0x1F) as u8) } else { None };
        let opcode = ((word >> 12) & 0xF) as u8;
        let size = ((word >> 10) & 0x3) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let vt = (word & 0x1F) as u8;
        let elem_bytes = 1u8 << size;
        let spec = match opcode {
            0b0000 => Some((4u8, true)),  // LD4 / ST4
            0b0010 => Some((4u8, false)), // LD1 / ST1 (4 regs)
            0b0100 => Some((3u8, true)),  // LD3 / ST3
            0b0110 => Some((3u8, false)), // LD1 / ST1 (3 regs)
            0b0111 => Some((1u8, false)), // LD1 / ST1 (1 reg)
            0b1000 => Some((2u8, true)),  // LD2 / ST2
            0b1010 => Some((2u8, false)), // LD1 / ST1 (2 regs)
            _ => None,
        };
        if let Some((nregs, interleave)) = spec {
            if !(elem_bytes == 8 && !is_128 && interleave) {
                return if is_load {
                    Insn::LdStruct { vt, rn, nregs, interleave, elem_bytes, is_128, post_rm }
                } else {
                    Insn::StStruct { vt, rn, nregs, interleave, elem_bytes, is_128, post_rm }
                };
            }
        }
    }

    // Advanced SIMD table vector lookup: TBL / TBX
    // 0 Q 001110 00 0 Rm(5) 0 len(2) op(1) 00 Rn(5) Rd(5)
    if (word & 0xBFE0_8C00) == 0x0E00_0000 {
        let is_128 = ((word >> 30) & 1) != 0;
        let vm = ((word >> 16) & 0x1F) as u8;
        let len = (((word >> 13) & 0b11) + 1) as u8;
        let is_tbx = ((word >> 12) & 1) != 0;
        let vn = ((word >> 5) & 0x1F) as u8;
        let vd = (word & 0x1F) as u8;
        return Insn::Tbl { vd, vn, vm, len, is_128, is_tbx };
    }

    // Advanced SIMD EXT: 0 Q 1 01110 00 0 Rm(5) 0 imm4(4) 0 Rn(5) Rd(5)
    if (word & 0xBFE0_8400) == 0x2E00_0000 {
        let is_128 = ((word >> 30) & 1) != 0;
        let imm4 = ((word >> 11) & 0xF) as u8;
        if is_128 || imm4 < 8 {
            return Insn::Ext {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                vm: ((word >> 16) & 0x1F) as u8,
                imm4,
                is_128,
            };
        }
    }

    // Advanced SIMD shift by immediate (vector & scalar 64-bit): SHL, USHR, SSHR, SSRA, USRA, SRSHR, URSHR, SRI, SLI
    // Vector: 0 Q U 011110 immh(4) immb(3) opcode(5) 1 Rn(5) Rd(5) (0x0F00_0400)
    // Scalar: 0 1 U 111110 immh(4) immb(3) opcode(5) 1 Rn(5) Rd(5) (0x5F00_0400, immh=1xxx)
    if (word & 0x9F80_0400) == 0x0F00_0400 || (word & 0xDF80_0400) == 0x5F00_0400 {
        let is_scalar = ((word >> 28) & 1) != 0;
        let immh = ((word >> 19) & 0xF) as u8;
        if immh != 0 && (!is_scalar || (immh & 0b1000) != 0) {
            let is_128 = !is_scalar && ((word >> 30) & 1) != 0;
            let u_bit = ((word >> 29) & 1) != 0;
            let immb = ((word >> 16) & 0x7) as u8;
            let opcode = ((word >> 11) & 0x1F) as u8;
            let vn = ((word >> 5) & 0x1F) as u8;
            let vd = (word & 0x1F) as u8;
            let (elem_bytes, shift_l) = if (immh & 0b1000) != 0 {
                (8u8, ((immh & 0x7) << 3) | immb)
            } else if (immh & 0b0100) != 0 {
                (4u8, ((immh & 0x3) << 3) | immb)
            } else if (immh & 0b0010) != 0 {
                (2u8, ((immh & 0x1) << 3) | immb)
            } else {
                (1u8, immb)
            };
            let esize_bits = elem_bytes * 8;
            if (immh & 0b1000) == 0 && (0b10000..=0b10011).contains(&opcode) {
                let sat_mode = match (u_bit, (opcode >> 1) & 1) {
                    (false, 0) => 0, // SHRN / RSHRN
                    (false, 1) => 1, // SQSHRN / SQRSHRN
                    (true, 1) => 2,  // UQSHRN / UQRSHRN
                    _ => 3,          // SQSHRUN / SQRSHRUN
                };
                return Insn::VecShrn {
                    vd,
                    vn,
                    dst_bytes: elem_bytes,
                    shift: esize_bits - shift_l,
                    high: is_128,
                    round: (opcode & 1) != 0,
                    sat_mode,
                };
            } else if (immh & 0b1000) == 0 && opcode == 0b10100 {
                return Insn::VecShll {
                    vd,
                    vn,
                    src_bytes: elem_bytes,
                    shift: shift_l,
                    high: is_128,
                    unsigned: u_bit,
                };
            } else if !u_bit && opcode == 0b01010 {
                return Insn::VecShiftImm {
                    vd,
                    vn,
                    elem_bytes,
                    shift: shift_l,
                    is_128,
                    kind: VecShiftKind::Shl,
                };
            } else if opcode == 0b00000 {
                let kind = if u_bit { VecShiftKind::Ushr } else { VecShiftKind::Sshr };
                return Insn::VecShiftImm {
                    vd,
                    vn,
                    elem_bytes,
                    shift: esize_bits - shift_l,
                    is_128,
                    kind,
                };
            } else if opcode == 0b11100 || opcode == 0b11111 {
                // Vector fixed-point SCVTF(11100,U=0) / UCVTF(11100,U=1) / FCVTZS(11111,U=0) / FCVTZU(11111,U=1)
                if elem_bytes >= 2 && !(elem_bytes == 8 && !is_128) {
                    return Insn::VecFpCvt {
                        vd,
                        vn,
                        is_64: elem_bytes == 8,
                        is_128,
                        to_int: opcode == 0b11111,
                        unsigned: u_bit,
                        fbits: esize_bits - shift_l,
                        scalar: is_scalar,
                        is_f16: elem_bytes == 2,
                    };
                }
            } else {
                let acc_op = match (u_bit, opcode) {
                    (false, 0b00010) => Some((0u8, esize_bits - shift_l)), // SSRA
                    (true, 0b00010) => Some((1u8, esize_bits - shift_l)),  // USRA
                    (false, 0b00100) => Some((2u8, esize_bits - shift_l)), // SRSHR
                    (true, 0b00100) => Some((3u8, esize_bits - shift_l)),  // URSHR
                    (false, 0b00110) => Some((4u8, esize_bits - shift_l)), // SRSRA
                    (true, 0b00110) => Some((5u8, esize_bits - shift_l)),  // URSRA
                    (true, 0b01000) => Some((6u8, esize_bits - shift_l)),  // SRI
                    (true, 0b01010) => Some((7u8, shift_l)),               // SLI
                    _ => None,
                };
                if let Some((op, shift)) = acc_op {
                    return Insn::VecShiftAcc { vd, vn, elem_bytes, shift, is_128, op };
                }
            }
        }
    }

    // Scalar SIMD fixed-point SCVTF / UCVTF / FCVTZS / FCVTZU:
    // 0 1 U 111110 immh(4) immb(3) opcode(5) 1 Rn(5) Rd(5)
    if (word & 0xDF80_0400) == 0x5F00_0400 {
        let immh = ((word >> 19) & 0xF) as u8;
        let opcode = ((word >> 11) & 0x1F) as u8;
        if immh >= 2 && (opcode == 0b11100 || opcode == 0b11111) {
            let u_bit = ((word >> 29) & 1) != 0;
            let immb = ((word >> 16) & 0x7) as u8;
            let (elem_bytes, shift_l) = if (immh & 0b1000) != 0 {
                (8u8, ((immh & 0x7) << 3) | immb)
            } else if (immh & 0b0100) != 0 {
                (4u8, ((immh & 0x3) << 3) | immb)
            } else {
                (2u8, ((immh & 0x1) << 3) | immb)
            };
            let esize_bits = elem_bytes * 8;
            return Insn::VecFpCvt {
                vd: (word & 0x1F) as u8,
                vn: ((word >> 5) & 0x1F) as u8,
                is_64: elem_bytes == 8,
                is_128: false,
                to_int: opcode == 0b11111,
                unsigned: u_bit,
                fbits: esize_bits - shift_l,
                scalar: true,
                is_f16: elem_bytes == 2,
            };
        }
    }

    // SIMD/FP LDP/STP/LDNP/STNP (S=32b, D=64b, Q=128b): opc(2) 101 1 0 mode(2) L imm7 Vt2 Rn Vt
    if (word & 0x3E00_0000) == 0x2C00_0000 {
        let opc = (word >> 30) & 0b11;
        let mode_bits = (word >> 23) & 0b11;
        let mode = match mode_bits {
            0b00 => Some(AddrMode::SignedOffset), // LDNP / STNP
            0b01 => Some(AddrMode::PostIndex),
            0b10 => Some(AddrMode::SignedOffset),
            0b11 => Some(AddrMode::PreIndex),
            _ => None,
        };
        if let Some(mode) = mode {
            let is_load = ((word >> 22) & 1) != 0;
            let imm7 = ((word >> 15) & 0x7F) as u64;
            let vt2 = ((word >> 10) & 0x1F) as u8;
            let rn = ((word >> 5) & 0x1F) as u8;
            let vt = (word & 0x1F) as u8;
            match opc {
                0b10 => {
                    let simm = sign_extend(imm7, 7) * 16;
                    return if is_load {
                        Insn::LdpQ { vt, vt2, rn, simm, mode }
                    } else {
                        Insn::StpQ { vt, vt2, rn, simm, mode }
                    };
                }
                0b00 | 0b01 => {
                    let size_bytes = if opc == 0b01 { 8u8 } else { 4u8 };
                    let simm = sign_extend(imm7, 7) * (size_bytes as i64);
                    return if is_load {
                        Insn::LdpV { vt, vt2, rn, simm, size_bytes, mode }
                    } else {
                        Insn::StpV { vt, vt2, rn, simm, size_bytes, mode }
                    };
                }
                _ => {}
            }
        }
    }

    // 128-bit NEON LDR/STR Q-register unsigned offset: 00 111 1 01 1 L imm12 Rn Vt
    if (word & 0xFF80_0000) == 0x3D80_0000 {
        let is_load = ((word >> 22) & 1) != 0;
        let imm12 = ((word >> 10) & 0xFFF) as i64;
        let rn = ((word >> 5) & 0x1F) as u8;
        let vt = (word & 0x1F) as u8;
        return if is_load {
            Insn::LdrQ { vt, rn, offset: imm12 * 16, mode: AddrMode::SignedOffset }
        } else {
            Insn::StrQ { vt, rn, offset: imm12 * 16, mode: AddrMode::SignedOffset }
        };
    }

    // 128-bit NEON LDR/STR Q-register register-offset: 00 111 1 00 1 L 1 Rm option(3) S 10 Rn Vt
    if (word & 0xFFA0_0C00) == 0x3CA0_0800 {
        let is_load = ((word >> 22) & 1) != 0;
        let rm = ((word >> 16) & 0x1F) as u8;
        let option = ((word >> 13) & 0b111) as u8;
        let s_bit = ((word >> 12) & 1) != 0;
        let rn = ((word >> 5) & 0x1F) as u8;
        let vt = (word & 0x1F) as u8;
        let shift = if s_bit { 4 } else { 0 };
        return if is_load {
            Insn::LdrQReg { vt, rn, rm, option, shift }
        } else {
            Insn::StrQReg { vt, rn, rm, option, shift }
        };
    }

    // Scalar FP/SIMD register-offset LDR/STR (B/H/S/D): size(2) 111 1 00 0 L 1 Rm option(3) S 10 Rn Vt
    if (word & 0x3FA0_0C00) == 0x3C20_0800 {
        let size = ((word >> 30) & 3) as u8;
        let is_load = ((word >> 22) & 1) != 0;
        let rm = ((word >> 16) & 0x1F) as u8;
        let option = ((word >> 13) & 0x7) as u8;
        let s_bit = ((word >> 12) & 1) != 0;
        let rn = ((word >> 5) & 0x1F) as u8;
        let vt = (word & 0x1F) as u8;
        let size_bytes = 1u8 << size;
        let shift = if s_bit { size } else { 0 };
        return if is_load {
            Insn::LdrVReg { vt, rn, rm, option, shift, size_bytes }
        } else {
            Insn::StrVReg { vt, rn, rm, option, shift, size_bytes }
        };
    }

    // 128-bit NEON LDUR/STUR & Pre/Post-index Q-register: 00 111 1 00 1 L 0 imm9 idx(2) Rn Vt
    if (word & 0xFFA0_0000) == 0x3C80_0000 {
        let is_load = ((word >> 22) & 1) != 0;
        let imm9 = ((word >> 12) & 0x1FF) as u64;
        let simm = sign_extend(imm9, 9);
        let idx = (word >> 10) & 0b11;
        let mode = match idx {
            0b00 => Some(AddrMode::SignedOffset),
            0b01 => Some(AddrMode::PostIndex),
            0b11 => Some(AddrMode::PreIndex),
            _ => None,
        };
        if let Some(mode) = mode {
            let rn = ((word >> 5) & 0x1F) as u8;
            let vt = (word & 0x1F) as u8;
            return if is_load {
                Insn::LdrQ { vt, rn, offset: simm, mode }
            } else {
                Insn::StrQ { vt, rn, offset: simm, mode }
            };
        }
    }

    // Scalar FP/SIMD LDR/STR unsigned offset (B/H/S/D: V=1, opc[1]=0): size 111 1 01 0 L imm12 Rn Vt
    if (word & 0x3F80_0000) == 0x3D00_0000 {
        let size = (word >> 30) & 0b11;
        let is_load = ((word >> 22) & 1) != 0;
        let imm12 = ((word >> 10) & 0xFFF) as i64;
        let rn = ((word >> 5) & 0x1F) as u8;
        let vt = (word & 0x1F) as u8;
        let size_bytes = 1u8 << size;
        let offset = imm12 * (size_bytes as i64);
        return if is_load {
            Insn::LdrV { vt, rn, offset, size_bytes, mode: AddrMode::SignedOffset }
        } else {
            Insn::StrV { vt, rn, offset, size_bytes, mode: AddrMode::SignedOffset }
        };
    }

    // Scalar FP/SIMD LDUR/STUR & Pre/Post-index (B/H/S/D: V=1, opc[1]=0)
    if (word & 0x3FA0_0000) == 0x3C00_0000 {
        let size = (word >> 30) & 0b11;
        let is_load = ((word >> 22) & 1) != 0;
        let imm9 = ((word >> 12) & 0x1FF) as u64;
        let simm = sign_extend(imm9, 9);
        let idx = (word >> 10) & 0b11;
        let mode = match idx {
            0b00 => Some(AddrMode::SignedOffset),
            0b01 => Some(AddrMode::PostIndex),
            0b11 => Some(AddrMode::PreIndex),
            _ => None,
        };
        if let Some(mode) = mode {
            let rn = ((word >> 5) & 0x1F) as u8;
            let vt = (word & 0x1F) as u8;
            let size_bytes = 1u8 << size;
            return if is_load {
                Insn::LdrV { vt, rn, offset: simm, size_bytes, mode }
            } else {
                Insn::StrV { vt, rn, offset: simm, size_bytes, mode }
            };
        }
    }

    // Add/Sub with carry: ADC / ADCS / SBC / SBCS: sf op S 11010000 Rm 000000 Rn Rd
    if (word & 0x1FE0_FC00) == 0x1A00_0000 {
        return Insn::AdcSbc {
            rd: (word & 0x1F) as u8,
            rn: ((word >> 5) & 0x1F) as u8,
            rm: ((word >> 16) & 0x1F) as u8,
            is_sub: ((word >> 30) & 1) != 0,
            set_flags: ((word >> 29) & 1) != 0,
            is_64: (word >> 31) != 0,
        };
    }

    // Conditional select: CSEL, CSINC, CSINV, CSNEG
    // sf op 0 11010100 Rm cond(4) 0 op2 Rn Rd
    if (word & 0x3FE0_0800) == 0x1A80_0000 {
        let is_64 = (word >> 31) != 0;
        let op = ((word >> 30) & 1) as u8;
        let rm = ((word >> 16) & 0x1F) as u8;
        let cond = Cond::from_u8(((word >> 12) & 0xF) as u8);
        let op2 = ((word >> 10) & 1) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let csel_op = match (op, op2) {
            (0, 0) => CselOp::Csel,
            (0, 1) => CselOp::Csinc,
            (1, 0) => CselOp::Csinv,
            _ => CselOp::Csneg,
        };
        return Insn::CondSelect { rd, rn, rm, cond, op: csel_op, is_64 };
    }

    // Data-processing (3 source): MADD/MSUB, SMADDL/SMSUBL, UMADDL/UMSUBL, SMULH/UMULH
    // sf 00 11011 op31(3) Rm o0 Ra Rn Rd
    if (word & 0x7F00_0000) == 0x1B00_0000 {
        let is_64 = (word >> 31) != 0;
        let op31 = (word >> 21) & 0x7;
        let rm = ((word >> 16) & 0x1F) as u8;
        let o0 = ((word >> 15) & 1) != 0;
        let ra = ((word >> 10) & 0x1F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        return match op31 {
            0b000 => Insn::Madd { rd, rn, rm, ra, is_sub: o0, is_64 },
            0b001 => Insn::Maddl { rd, rn, rm, ra, signed: true, is_sub: o0 },
            0b101 => Insn::Maddl { rd, rn, rm, ra, signed: false, is_sub: o0 },
            0b010 if !o0 => Insn::Mulh { rd, rn, rm, signed: true },
            0b110 if !o0 => Insn::Mulh { rd, rn, rm, signed: false },
            _ => Insn::Unknown(word),
        };
    }

    // Add/Sub immediate: sf op S 10001 sh imm12 Rn Rd
    if (word & 0x1F00_0000) == 0x1100_0000 {
        let is_64 = (word >> 31) != 0;
        let is_sub = ((word >> 30) & 1) != 0;
        let set_flags = ((word >> 29) & 1) != 0;
        let shift = ((word >> 22) & 0b11) as u8;
        let imm12 = ((word >> 10) & 0xFFF) as u64;
        let imm = if shift == 1 { imm12 << 12 } else { imm12 };
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        return if is_sub {
            Insn::SubImm { rd, rn, imm, set_flags, is_64 }
        } else {
            Insn::AddImm { rd, rn, imm, set_flags, is_64 }
        };
    }

    // Data-processing (1 source): RBIT, CLZ, REV, REV32
    // sf 1 0 11010110 00000 opcode(6) Rn Rd
    if (word & 0x7FFF_0000) == 0x5AC0_0000 {
        let is_64 = (word >> 31) != 0;
        let opcode = ((word >> 10) & 0x3F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        return match opcode {
            0b000000 => Insn::Rbit { rd, rn, is_64 },
            0b000001 => Insn::Rev16 { rd, rn, is_64 },
            0b000100 => Insn::Clz { rd, rn, is_64 },
            0b000101 => Insn::Cls { rd, rn, is_64 },
            0b000010 => {
                if is_64 {
                    Insn::Rev32 { rd, rn }
                } else {
                    Insn::Rev { rd, rn, is_64: false }
                }
            }
            0b000011 => Insn::Rev { rd, rn, is_64 },        // REV
            _ => Insn::Unknown(word),
        };
    }

    // ARMv8.4-RCPC2 LDAPUR* / STLUR*: size 111 0(V=0) 01 0 opc 0 imm9 00 Rn Rt
    if (word & 0x3F20_0C00) == 0x1900_0000 {
        let size = (word >> 30) & 0b11;
        let opc = (word >> 22) & 0b11;
        let imm9 = ((word >> 12) & 0x1FF) as u64;
        let simm = sign_extend(imm9, 9);
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        let size_bytes = 1u8 << size;
        if size == 3 && opc == 0b10 {
            return Insn::Nop; // PRFUM
        }
        return match opc {
            0b00 => Insn::Stur { rt, rn, simm, size_bytes },
            0b01 => Insn::Ldur { rt, rn, simm, size_bytes, signed: false, target_64: size_bytes == 8 },
            0b10 if size <= 2 => Insn::Ldur { rt, rn, simm, size_bytes, signed: true, target_64: true },
            0b11 if size <= 1 => Insn::Ldur { rt, rn, simm, size_bytes, signed: true, target_64: false },
            _ => Insn::Unknown(word),
        };
    }

    // PC-relative literal load (SIMD/FP): LDR St (00), LDR Dt (01), LDR Qt (10)
    // opc(2) 011 1 00 imm19 Vt
    if (word & 0x3F00_0000) == 0x1C00_0000 {
        let opc = (word >> 30) & 0b11;
        let imm19 = ((word >> 5) & 0x7FFFF) as u64;
        let offset = sign_extend(imm19 << 2, 21);
        let vt = (word & 0x1F) as u8;
        let size_bytes = match opc {
            0b00 => 4,
            0b01 => 8,
            0b10 => 16,
            _ => return Insn::Unknown(word),
        };
        return Insn::LdrLitV { vt, offset, size_bytes };
    }

    // PC-relative literal load: LDR Wt (00), LDR Xt (01), LDRSW Xt (10)
    // opc(2) 011 0 00 imm19 Rt
    if (word & 0x3F00_0000) == 0x1800_0000 {
        let opc = (word >> 30) & 0b11;
        let imm19 = ((word >> 5) & 0x7FFFF) as u64;
        let offset = sign_extend(imm19 << 2, 21);
        let rt = (word & 0x1F) as u8;
        return match opc {
            0b00 => Insn::LdrLit { rt, offset, size_bytes: 4, signed: false },
            0b01 => Insn::LdrLit { rt, offset, size_bytes: 8, signed: false },
            0b10 => Insn::LdrLit { rt, offset, size_bytes: 4, signed: true },
            0b11 => Insn::Nop, // PRFM literal
            _ => Insn::Unknown(word),
        };
    }

    // Add/Sub shifted register (any LSL/LSR/ASR imm6): sf op S 01011 shift(2) 0 Rm imm6 Rn Rd
    if (word & 0x1F20_0000) == 0x0B00_0000 {
        let is_64 = (word >> 31) != 0;
        let is_sub = ((word >> 30) & 1) != 0;
        let set_flags = ((word >> 29) & 1) != 0;
        let shift_bits = (word >> 22) & 0b11;
        let shift = match shift_bits {
            0b00 => ShiftOp::Lsl,
            0b01 => ShiftOp::Lsr,
            0b10 => ShiftOp::Asr,
            _ => return Insn::Unknown(word),
        };
        let rm = ((word >> 16) & 0x1F) as u8;
        let amount = ((word >> 10) & 0x3F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        return if is_sub {
            Insn::SubReg { rd, rn, rm, shift, amount, set_flags, is_64 }
        } else {
            Insn::AddReg { rd, rn, rm, shift, amount, set_flags, is_64 }
        };
    }

    // Add/Sub extended register: sf op S 01011 00 1 Rm option(3) imm3 Rn Rd
    if (word & 0x1FE0_0000) == 0x0B20_0000 {
        let is_64 = (word >> 31) != 0;
        let is_sub = ((word >> 30) & 1) != 0;
        let set_flags = ((word >> 29) & 1) != 0;
        let rm = ((word >> 16) & 0x1F) as u8;
        let option = ((word >> 13) & 0x7) as u8;
        let shift = ((word >> 10) & 0x7) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        return Insn::AddSubExt { rd, rn, rm, is_sub, set_flags, option, shift, is_64 };
    }

    // Logical shifted register (any shift + N bit): AND/BIC/ORR/ORN(MVN)/EOR/EON/ANDS/BICS
    // sf opc(2) 01010 shift(2) N Rm imm6 Rn Rd
    if (word & 0x1F00_0000) == 0x0A00_0000 {
        let is_64 = (word >> 31) != 0;
        let opc = (word >> 29) & 0b11;
        let shift = match (word >> 22) & 0b11 {
            0b00 => ShiftOp::Lsl,
            0b01 => ShiftOp::Lsr,
            0b10 => ShiftOp::Asr,
            _ => ShiftOp::Ror,
        };
        let invert = ((word >> 21) & 1) != 0;
        let rm = ((word >> 16) & 0x1F) as u8;
        let amount = ((word >> 10) & 0x3F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        return match opc {
            0b00 => Insn::AndReg { rd, rn, rm, shift, amount, invert, set_flags: false, is_64 },
            0b01 => Insn::OrrReg { rd, rn, rm, shift, amount, invert, is_64 },
            0b10 => Insn::EorReg { rd, rn, rm, shift, amount, invert, is_64 },
            0b11 => Insn::AndReg { rd, rn, rm, shift, amount, invert, set_flags: true, is_64 },
            _ => Insn::Unknown(word),
        };
    }

    // ARMv8.3-A Load-Acquire RCpc (LDAPRB/LDAPRH/LDAPR 32/64-bit):
    // size(2) 111 000 1 0 1 11111 1100 00 Rn Rt
    if (word & 0x3FFF_FC00) == 0x38BF_C000 {
        let size = (word >> 30) & 0b11;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        let size_bytes = 1u8 << size;
        return Insn::LdrUoff {
            rt,
            rn,
            offset: 0,
            size_bytes,
            signed: false,
            target_64: size_bytes == 8,
        };
    }

    // Load-Acquire / Store-Release (LDAR/LDARH/LDARB/STLR/STLRH/STLRB, 8/16/32/64-bit)
    // x86_64 is natively TSO, so Release/Acquire loads & stores map directly to native mov!
    // size(2) 001000 1 L 0 11111 1 11111 Rn Rt
    if (word & 0x3FBF_FC00) == 0x089F_FC00 {
        let size = (word >> 30) & 0b11;
        let is_load = ((word >> 22) & 1) != 0;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        let size_bytes = 1u8 << size;
        return if is_load {
            Insn::LdrUoff {
                rt,
                rn,
                offset: 0,
                size_bytes,
                signed: false,
                target_64: size_bytes == 8,
            }
        } else {
            Insn::StrUoff { rt, rn, offset: 0, size_bytes }
        };
    }

    // Exclusive load/store pair (LDXP/LDAXP/STXP/STLXP, 32-bit pair & 64-bit pair)
    // 1 sz 001000 0 L 1 Rs o0 Rt2 Rn Rt = 0x8820_0000
    if (word & 0xBFA0_0000) == 0x8820_0000 {
        let is_64 = ((word >> 30) & 1) != 0;
        let is_load = ((word >> 22) & 1) != 0;
        let rs = ((word >> 16) & 0x1F) as u8;
        let rt2 = ((word >> 10) & 0x1F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        return if is_load {
            Insn::Ldxp { rt, rt2, rn, is_64 }
        } else {
            Insn::Stxp { rs, rt, rt2, rn, is_64 }
        };
    }

    // Exclusive load/store (LDXR/LDAXR/STXR/STLXR, 8/16/32/64-bit)
    // size(2) 001000 0 L 0 Rs o0 Rt2(11111) Rn Rt
    if (word & 0x3FA0_7C00) == 0x0800_7C00 {
        let size = (word >> 30) & 0b11;
        let size_bytes = 1u8 << size;
        let is_load = (word >> 22) & 1 != 0;
        let rs = ((word >> 16) & 0x1F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        return if is_load {
            Insn::Ldxr { rt, rn, size_bytes }
        } else {
            Insn::Stxr { rs, rt, rn, size_bytes }
        };
    }

    // LSE Compare-and-Swap Pair (CASP/CASPA/CASPL/CASPAL, 32-bit pair & 64-bit pair)
    // 0 sz 001000 0 L 1 Rs o0 11111 Rn Rt
    if (word & 0xBFA0_7C00) == 0x0820_7C00 {
        let is_64 = (word >> 30) & 1 != 0;
        let rs = ((word >> 16) & 0x1F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        return Insn::Casp { rs, rt, rn, is_64 };
    }

    // LSE Compare-and-Swap (CASB/CASH/CAS, 8/16/32/64-bit)
    // size(2) 001000 1 L 1 Rs o0 11111 Rn Rt
    if (word & 0x3FA0_7C00) == 0x08A0_7C00 {
        let size = (word >> 30) & 0b11;
        let rs = ((word >> 16) & 0x1F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        return Insn::Cas { rs, rt, rn, size_bytes: 1u8 << size };
    }

    // Load/Store Pair 64-bit, 32-bit, & LDPSW: LDP / LDPSW / STP / LDNP / STNP
    // opc(00=32b, 01=LDPSW, 10=64b) 101 0 0 mode(2) L imm7 Rt2 Rn Rt
    if (word & 0x3E00_0000) == 0x2800_0000 {
        let opc = (word >> 30) & 0b11;
        let is_load = ((word >> 22) & 1) != 0;
        let mode_bits = (word >> 23) & 0b11;
        let valid_opc = match opc {
            0b00 | 0b10 => true,
            0b01 => is_load && mode_bits != 0, // LDPSW (no LDNPSW)
            _ => false,
        };
        if valid_opc {
            let is_64 = opc == 0b10;
            let signed_word = opc == 0b01;
            let mode = match mode_bits {
                0b00 => AddrMode::SignedOffset, // LDNP / STNP
                0b01 => AddrMode::PostIndex,
                0b10 => AddrMode::SignedOffset,
                _ => AddrMode::PreIndex,
            };
            let imm7 = ((word >> 15) & 0x7F) as u64;
            let scale = if is_64 { 8 } else { 4 };
            let simm = sign_extend(imm7, 7) * scale;
            let rt2 = ((word >> 10) & 0x1F) as u8;
            let rn = ((word >> 5) & 0x1F) as u8;
            let rt = (word & 0x1F) as u8;
            return if is_load {
                Insn::Ldp { rt, rt2, rn, simm, mode, is_64, signed_word }
            } else {
                Insn::Stp { rt, rt2, rn, simm, mode, is_64 }
            };
        }
    }

    // ARMv8.3-A LDRAA / LDRAB: 1 1 1 1 1 0 0 0 M 0 1 S imm9(9) W 1 Rn Rt
    if (word & 0xFF20_0400) == 0xF820_0400 {
        let imm10 = (((word >> 22) & 1) << 9) | ((word >> 12) & 0x1FF);
        let simm = (((imm10 as i32) << 22) >> 22) as i64 * 8;
        return Insn::Ldra {
            rt: (word & 0x1F) as u8,
            rn: ((word >> 5) & 0x1F) as u8,
            simm,
            writeback: ((word >> 11) & 1) != 0,
        };
    }

    // Load/Store unscaled signed 9-bit offset (GPR ONLY: V bit 26 == 0):
    // size 111 0(V=0) 00 opc 0 imm9 00 Rn Rt
    // Unscaled LDUR/STUR (bits[11:10] == 00) and Unprivileged LDTR/STTR (bits[11:10] == 10)
    if (word & 0x3F20_0C00) == 0x3800_0000 || (word & 0x3F20_0C00) == 0x3800_0800 {
        let size = (word >> 30) & 0b11;
        let opc = (word >> 22) & 0b11;
        let imm9 = ((word >> 12) & 0x1FF) as u64;
        let simm = sign_extend(imm9, 9);
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        let size_bytes = 1u8 << size;
        if size == 3 && opc == 0b10 {
            return Insn::Nop; // PRFUM
        }
        return match opc {
            0b00 => Insn::Stur { rt, rn, simm, size_bytes },
            0b01 => Insn::Ldur {
                rt,
                rn,
                simm,
                size_bytes,
                signed: false,
                target_64: size_bytes == 8,
            },
            0b10 => Insn::Ldur {
                rt,
                rn,
                simm,
                size_bytes,
                signed: true,
                target_64: true,
            },
            0b11 => Insn::Ldur {
                rt,
                rn,
                simm,
                size_bytes,
                signed: true,
                target_64: false,
            },
            _ => Insn::Unknown(word),
        };
    }

    // Load/Store unsigned offset (GPR ONLY: V bit 26 == 0)
    if (word & 0x3F00_0000) == 0x3900_0000 {
        let size = (word >> 30) & 0b11;
        let opc = (word >> 22) & 0b11;
        let imm12 = ((word >> 10) & 0xFFF) as u64;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        let size_bytes = 1u8 << size;
        let offset = imm12 * (size_bytes as u64);
        if size == 3 && opc == 0b10 {
            return Insn::Nop; // PRFM unsigned offset
        }
        return match opc {
            0b00 => Insn::StrUoff { rt, rn, offset, size_bytes },
            0b01 => Insn::LdrUoff {
                rt,
                rn,
                offset,
                size_bytes,
                signed: false,
                target_64: size_bytes == 8,
            },
            0b10 => Insn::LdrUoff {
                rt,
                rn,
                offset,
                size_bytes,
                signed: true,
                target_64: true,
            },
            0b11 => Insn::LdrUoff {
                rt,
                rn,
                offset,
                size_bytes,
                signed: true,
                target_64: false,
            },
            _ => Insn::Unknown(word),
        };
    }

    // Load/Store immediate pre-index (11) & post-index (01) (GPR ONLY: V bit 26 == 0)
    if (word & 0x3F20_0400) == 0x3800_0400 {
        let size = (word >> 30) & 0b11;
        let opc = (word >> 22) & 0b11;
        let imm9 = ((word >> 12) & 0x1FF) as u64;
        let simm = sign_extend(imm9, 9);
        let pre_index = ((word >> 11) & 1) != 0;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        let size_bytes = 1u8 << size;
        if size == 3 && opc == 0b10 {
            return Insn::Nop; // PRFUM
        }
        return match opc {
            0b00 => Insn::StrImmIdx { rt, rn, simm, size_bytes, pre_index },
            0b01 => Insn::LdrImmIdx { rt, rn, simm, size_bytes, pre_index, signed: false, target_64: size_bytes == 8 },
            0b10 => Insn::LdrImmIdx { rt, rn, simm, size_bytes, pre_index, signed: true, target_64: true },
            0b11 => Insn::LdrImmIdx { rt, rn, simm, size_bytes, pre_index, signed: true, target_64: false },
            _ => Insn::Unknown(word),
        };
    }

    // Load/Store register offset (GPR ONLY: V bit 26 == 0, including LDRSW/LDRSH/LDRSB)
    if (word & 0x3F20_0C00) == 0x3820_0800 {
        let size = (word >> 30) & 0b11;
        let opc = (word >> 22) & 0b11;
        let rm = ((word >> 16) & 0x1F) as u8;
        let option = ((word >> 13) & 0x7) as u8;
        let s_bit = ((word >> 12) & 1) != 0;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        let size_bytes = 1u8 << size;
        let shift = if s_bit { size as u8 } else { 0 };
        if size == 3 && opc == 0b10 {
            return Insn::Nop; // PRFM register offset
        }
        return match opc {
            0b00 => Insn::StrReg { rt, rn, rm, option, shift, size_bytes },
            0b01 => Insn::LdrReg {
                rt,
                rn,
                rm,
                option,
                shift,
                size_bytes,
                signed: false,
                target_64: size_bytes == 8,
            },
            0b10 => Insn::LdrReg {
                rt,
                rn,
                rm,
                option,
                shift,
                size_bytes,
                signed: true,
                target_64: true,
            },
            0b11 => Insn::LdrReg {
                rt,
                rn,
                rm,
                option,
                shift,
                size_bytes,
                signed: true,
                target_64: false,
            },
            _ => Insn::Unknown(word),
        };
    }

    Insn::Unknown(word)
}
