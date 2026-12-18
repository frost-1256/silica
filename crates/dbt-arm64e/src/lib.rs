#![no_std]

pub mod cache;
pub mod cpu;
pub mod crypto;
pub mod decode;
pub mod fp;
pub mod host_isa;
pub mod jit;
pub mod x64_asm;

pub use cache::BlockCache;
pub use cpu::{CpuState, ExitReason, sysreg};
pub use decode::{AddrMode, Cond, Insn, decode};
pub use host_isa::{HostIsa, host_isa};
pub use jit::{TranslateError, TranslatedBlock, TranslatedBlockFn, translate_block, translate_block_with_isa};

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper to allocate an RWX page on Linux for native execution tests of the JIT.
    unsafe fn alloc_rwx(size: usize) -> *mut u8 {
        unsafe extern "C" {
            fn mmap(
                addr: *mut core::ffi::c_void,
                length: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: isize,
            ) -> *mut core::ffi::c_void;
        }
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        const PROT_EXEC: i32 = 4;
        const MAP_PRIVATE: i32 = 0x02;
        const MAP_ANONYMOUS: i32 = 0x20;
        let ptr = unsafe {
            mmap(
                core::ptr::null_mut(),
                size,
                PROT_READ | PROT_WRITE | PROT_EXEC,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr as isize, -1, "mmap RWX failed");
        ptr as *mut u8
    }

    #[test]
    fn jit_executes_arm64e_loop_and_pac_natively_on_x86_64() {
        // Arm64e program: computes sum 1..=10 in X0 using a PACIASP/RETAA function!
        // main (pc=0x0):
        //   0x00: MOVZ X1, #10        -> 0xD280_0141
        //   0x04: BL   +0x08 (0x0C)   -> 0x9400_0002
        //   0x08: HLT  #0x1           -> 0xD440_0020
        // sum_fn (pc=0x0C):
        //   0x0C: PACIASP             -> 0xD503_233F
        //   0x10: MOVZ X0, #0         -> 0xD280_0000
        // loop (pc=0x14):
        //   0x14: ADD  X0, X0, X1     -> 0x8B01_0000
        //   0x18: SUBS X1, X1, #1     -> 0xF100_0421
        //   0x1C: B.NE -0x08 (0x14)   -> 0x54FF_FFC1
        //   0x20: RETAA               -> 0xD65F_0BFF
        let program: [u32; 9] = [
            0xD280_0141, // MOVZ X1, #10
            0x9400_0002, // BL +8 -> 0x0C
            0xD440_0020, // HLT #1
            0xD503_233F, // PACIASP
            0xD280_0000, // MOVZ X0, #0
            0x8B01_0000, // ADD X0, X0, X1
            0xF100_0421, // SUBS X1, X1, #1
            0x54FF_FFC1, // B.NE -8 -> 0x14
            0xD65F_0BFF, // RETAA
        ];

        let base_addr = program.as_ptr() as u64;
        let rwx = unsafe { alloc_rwx(4096) };
        let code_slice = unsafe { core::slice::from_raw_parts_mut(rwx, 4096) };

        let mut cpu = CpuState::new();
        cpu.pc = base_addr;

        let mut steps = 0;
        loop {
            steps += 1;
            assert!(steps < 100, "infinite loop detected");

            let tb = translate_block(
                cpu.pc,
                |addr| unsafe { core::ptr::read_unaligned(addr as *const u32) },
                code_slice,
            )
            .unwrap();
            assert!(tb.host_len > 0);

            let func: TranslatedBlockFn = unsafe { core::mem::transmute(code_slice.as_ptr()) };
            let reason = ExitReason::from_u64(unsafe { func(&mut cpu) });
            match reason {
                ExitReason::NextBlock => continue,
                ExitReason::Hlt => {
                    assert_eq!(cpu.exit_arg, 1);
                    break;
                }
                other => panic!("unexpected exit reason: {other:?} at pc={:#x}", cpu.pc),
            }
        }

        assert_eq!(cpu.x[0], 55, "sum(1..=10) should be 55");
        assert_eq!(cpu.x[1], 0);
    }

    #[test]
    fn jit_executes_arm64e_string_copy_with_ldrb_post_and_svc() {
        let msg = b"Hello Arm64e!\0";
        let mut dst = [0u8; 32];

        // Program: copy NUL-terminated string from [X0] to [X1], counting bytes in X2, then SVC #0x80
        // 0x00: MOVZ X2, #0            -> 0xD280_0002
        // 0x04: LDRB W3, [X0], #1      -> 0x3840_1403
        // 0x08: CBZ  W3, +0x10 (0x18)  -> 0x3400_0083
        // 0x0C: STRB W3, [X1, #0]      -> 0x3900_0023
        // 0x10: ADD  X1, X1, #1        -> 0x9100_0421
        // 0x14: ADD  X2, X2, #1        -> 0x9100_0442
        // 0x18: B    -0x14 (0x04)      -> wait: CBZ target should be 0x1C!
        // Let's make CBZ jump +0x14 (5 insns = 0x14 -> 0x1C): imm19 = 5 -> 0x3400_00A3
        // 0x1C: SVC  #0x80             -> 0xD400_1001
        let program: [u32; 8] = [
            0xD280_0002, // 0x00: MOVZ X2, #0
            0x3840_1403, // 0x04: LDRB W3, [X0], #1
            0x3400_00A3, // 0x08: CBZ  W3, +0x14 -> 0x1C
            0x3900_0023, // 0x0C: STRB W3, [X1, #0]
            0x9100_0421, // 0x10: ADD  X1, X1, #1
            0x9100_0442, // 0x14: ADD  X2, X2, #1
            0x17FF_FFFB, // 0x18: B    -0x14 -> 0x04
            0xD400_1001, // 0x1C: SVC  #0x80
        ];

        let rwx = unsafe { alloc_rwx(4096) };
        let code_slice = unsafe { core::slice::from_raw_parts_mut(rwx, 4096) };

        let mut cpu = CpuState::new();
        cpu.pc = program.as_ptr() as u64;
        cpu.x[0] = msg.as_ptr() as u64;
        cpu.x[1] = dst.as_mut_ptr() as u64;

        loop {
            translate_block(
                cpu.pc,
                |addr| unsafe { core::ptr::read_unaligned(addr as *const u32) },
                code_slice,
            )
            .unwrap();
            let func: TranslatedBlockFn = unsafe { core::mem::transmute(code_slice.as_ptr()) };
            match ExitReason::from_u64(unsafe { func(&mut cpu) }) {
                ExitReason::NextBlock => continue,
                ExitReason::Svc => {
                    assert_eq!(cpu.exit_arg, 0x80);
                    break;
                }
                other => panic!("unexpected exit: {other:?}"),
            }
        }

        assert_eq!(cpu.x[2], 13);
        assert_eq!(&dst[..13], b"Hello Arm64e!");
    }

    #[test]
    fn jit_executes_stp_ldp_mrs_rdtscp_tbnz_and_block_cache() {
        let mut stack = [0u64; 16];
        let stack_top = unsafe { stack.as_mut_ptr().add(16) as u64 };

        // 0x00: STP X0, X1, [SP, #-16]! -> 0xA9BF_07E0 (imm7=-2=0x7E, Rt2=1, Rn=31, Rt=0)
        // 0x04: MRS X2, CNTVCT_EL0      -> 0xD53B_E042 (op0=3(o0=1),op1=3,CRn=14,CRm=0,op2=2,Rt=2)
        // 0x08: MRS X3, MIDR_EL1        -> 0xD538_0003 (op0=3,op1=0,CRn=0,CRm=0,op2=0,Rt=3)
        // 0x0C: LDP X4, X5, [SP], #16   -> 0xA8C1_17E4 (imm7=+2, Rt2=5, Rn=31, Rt=4)
        // 0x10: TBNZ X3, #30, +0x08     -> 0x37F0_0043 (bit 30 of Apple MIDR 0x610F0220 is 1 -> jumps to 0x18!)
        // 0x14: HLT #0x99               -> 0xD440_1320 (skipped)
        // 0x18: MSR SCTLR_EL1, X0       -> 0xD518_1000 (traps to monitor with ExitReason::SysReg!)
        // 0x1C: HLT #0x7                -> 0xD440_00E0
        let program: [u32; 8] = [
            0xA9BF_07E0,
            0xD53B_E042,
            0xD538_0003,
            0xA8C1_17E4,
            0x37F0_0043,
            0xD440_1320,
            0xD518_1000,
            0xD440_00E0,
        ];

        let rwx = unsafe { alloc_rwx(16384) };
        let code_slice = unsafe { core::slice::from_raw_parts_mut(rwx, 16384) };
        let mut cache: BlockCache<'_, 64> = BlockCache::new(code_slice);

        let mut cpu = CpuState::new();
        cpu.pc = program.as_ptr() as u64;
        cpu.sp = stack_top;
        cpu.x[0] = 0xDEAD_BEEF_1234_5678;
        cpu.x[1] = 0xCAFE_BABE_8765_4321;

        let mut saw_sctlr_trap = false;
        loop {
            let func = cache
                .get_or_translate(cpu.pc, |addr| unsafe {
                    core::ptr::read_unaligned(addr as *const u32)
                })
                .unwrap();
            match ExitReason::from_u64(unsafe { func(&mut cpu) }) {
                ExitReason::NextBlock => continue,
                ExitReason::SysReg => {
                    let sr = (cpu.exit_arg & 0xFFFF) as u16;
                    assert_eq!(sr, sysreg::SCTLR_EL1);
                    saw_sctlr_trap = true;
                }
                ExitReason::Hlt => {
                    assert_eq!(cpu.exit_arg, 7);
                    break;
                }
                other => panic!("unexpected exit: {other:?}"),
            }
        }

        assert!(saw_sctlr_trap);
        assert_eq!(cpu.sp, stack_top);
        assert_eq!(cpu.x[4], 0xDEAD_BEEF_1234_5678);
        assert_eq!(cpu.x[5], 0xCAFE_BABE_8765_4321);
        assert_eq!(cpu.x[3], 0x610F_0220);
        assert_ne!(cpu.x[2], 0, "CNTVCT_EL0 via RDTSCP should be non-zero");
        assert_eq!(cpu.sctlr_el1, 0xDEAD_BEEF_1234_5678);
        assert!(cache.misses >= 2);
    }

    #[test]
    fn jit_executes_xnu_isa_bitmask_sbfm_div_csel_mem_and_atomics() {
        // Test bitmask decoder directly first
        // ORR X0, XZR, #0xFF -> N=1, immr=0, imms=7
        assert_eq!(decode::decode_bitmask_imm(1, 7, 0, true), Some(0xFF));
        // 0xFFFF_FFFF_FFFF_C000 (16KB page mask: 50 ones rotated left by 14 => immr=50, imms=49, N=1)
        assert_eq!(
            decode::decode_bitmask_imm(1, 49, 50, true),
            Some(0xFFFF_FFFF_FFFF_C000)
        );

        let mut mem = [0u64; 8];
        mem[0] = 0x1111_2222_3333_4444;
        mem[1] = 0x0000_0000_FFFF_FFFC; // -4 as i32 for LDRSW
        mem[2] = 0xAAAA_BBBB_CCCC_DDDD;

        // Program:
        //  0: ORR  X0, XZR, #0xFF            -> 0xB240_1FE0 (N=1,immr=0,imms=7,Rn=31,Rd=0)
        //  1: ANDS XZR, X0, #0xFF            -> 0xF240_1C1F (Z=0 -> NE!)
        //  2: CSINC X1, XZR, XZR, EQ         -> 0x9A9F_07E1 (EQ is false -> XZR + 1 = 1!)
        //  3: MOVZ X2, #42                   -> 0xD280_0542
        //  4: MOVZ X3, #6                    -> 0xD280_00C3
        //  5: UDIV X4, X2, X3                -> 0x9AC3_0844 (42 / 6 = 7)
        //  6: UDIV X5, X2, XZR               -> 0x9ADF_0845 (42 / 0 = 0, no trap!)
        //  7: LDRSW X6, [X10, #8]            -> 0xB980_0946 (loads -4 sign-extended to u64::MAX - 3)
        //  8: MOVZ X7, #2                    -> 0xD280_0047
        //  9: LDR  X8, [X10, X7, LSL #3]     -> 0xF867_7948 (loads mem[2] = 0xAAAA_BBBB_CCCC_DDDD)
        // 10: MOVZ X9, #0x77                 -> 0xD280_0EE9
        // 11: LDXR X11, [X10]                -> 0xC85F_7D4B (loads mem[0])
        // 12: STXR W12, X9, [X10]            -> 0xC80C_7D49 (atomic swap mem[0] -> 0x77, W12=0)
        // 13: MOVZ X13, #0x99                -> 0xD280_132D
        // 14: CAS  X9, X13, [X10]            -> 0xC8A9_7D4D (expected=0x77 matches -> mem[0]=0x99, X9=0x77)
        // 15: ASR  X14, X6, #1               -> 0x9341_FCCE (SBFM: -4 >> 1 = -2)
        // 16: HLT  #0x5                      -> 0xD440_00A0
        let program: [u32; 17] = [
            0xB240_1FE0,
            0xF240_1C1F,
            0x9A9F_07E1,
            0xD280_0542,
            0xD280_00C3,
            0x9AC3_0844,
            0x9ADF_0845,
            0xB980_0946,
            0xD280_0047,
            0xF867_7948,
            0xD280_0EE9,
            0xC85F_7D4B,
            0xC80C_7D49,
            0xD280_132D,
            0xC8A9_7D4D,
            0x9341_FCCE,
            0xD440_00A0,
        ];

        let rwx = unsafe { alloc_rwx(16384) };
        let code_slice = unsafe { core::slice::from_raw_parts_mut(rwx, 16384) };
        let mut cache: BlockCache<'_, 64> = BlockCache::new(code_slice);

        let mut cpu = CpuState::new();
        cpu.pc = program.as_ptr() as u64;
        cpu.x[10] = mem.as_mut_ptr() as u64;

        loop {
            let func = cache
                .get_or_translate(cpu.pc, |addr| unsafe {
                    core::ptr::read_unaligned(addr as *const u32)
                })
                .unwrap();
            match ExitReason::from_u64(unsafe { func(&mut cpu) }) {
                ExitReason::NextBlock => continue,
                ExitReason::Hlt => {
                    assert_eq!(cpu.exit_arg, 5);
                    break;
                }
                other => panic!("unexpected exit: {other:?} arg={:#x}", cpu.exit_arg),
            }
        }

        assert_eq!(cpu.x[0], 0xFF);
        assert_eq!(cpu.x[1], 1);
        assert_eq!(cpu.x[4], 7);
        assert_eq!(cpu.x[5], 0);
        assert_eq!(cpu.x[6] as i64, -4);
        assert_eq!(cpu.x[8], 0xAAAA_BBBB_CCCC_DDDD);
        assert_eq!(cpu.x[11], 0x1111_2222_3333_4444);
        assert_eq!(cpu.x[12], 0, "STXR should succeed (status 0)");
        assert_eq!(cpu.x[9], 0x77, "CAS should return previous value 0x77");
        assert_eq!(mem[0], 0x99, "CAS should atomically store 0x99");
        assert_eq!(cpu.x[14] as i64, -2, "ASR -4 >> 1 == -2");
    }

    #[test]
    fn jit_executes_pac_variants_ldur_stur_ldr_lit_bic_clz_rev_daif_and_brk() {
        let mut frame = [0u64; 8];
        let fp = unsafe { frame.as_mut_ptr().add(4) as u64 };

        // Program:
        //  0 (0x00): MSR  DAIFClr, #0xF           -> 0xD503_4FFF (clears DAIF -> 0)
        //  1 (0x04): MSR  DAIFSet, #0x2           -> 0xD503_42DF (sets IRQ mask bit 7 -> 0x80)
        //  2 (0x08): LDR  X0, +0x28 (0x30: lit64) -> 0x5800_0140
        //  3 (0x0C): STUR X0, [X29, #-8]          -> 0xF81F_83A0
        //  4 (0x10): LDUR X1, [X29, #-8]          -> 0xF85F_83A1
        //  5 (0x14): REV  X2, X1                  -> 0xDAC0_0C22
        //  6 (0x18): MOVZ X3, #0x100              -> 0xD280_2003
        //  7 (0x1C): CLZ  X4, X3                  -> 0xDAC0_1064 (64 - 9 = 55)
        //  8 (0x20): ADD  X5, X3, X3, LSL #2      -> 0x8B03_0865 (0x100 + 0x400 = 0x500)
        //  9 (0x24): BIC  X6, X5, X3              -> 0x8A23_00A6 (0x500 & ~0x100 = 0x400)
        // 10 (0x28): BRK  #0x123                  -> 0xD420_2460
        // 11 (0x2C): NOP                          -> 0xD503_201F
        // 12..13 (0x30): literal u64 = 0x0102_0304_0506_0708
        let program: [u32; 14] = [
            0xD503_4FFF,
            0xD503_42DF,
            0x5800_0140,
            0xF81F_83A0,
            0xF85F_83A1,
            0xDAC0_0C22,
            0xD280_2003,
            0xDAC0_1064,
            0x8B03_0865,
            0x8A23_00A6,
            0xD420_2460,
            0xD503_201F,
            0x0506_0708, // lit low 32
            0x0102_0304, // lit high 32
        ];

        let rwx = unsafe { alloc_rwx(16384) };
        let code_slice = unsafe { core::slice::from_raw_parts_mut(rwx, 16384) };
        let mut cache: BlockCache<'_, 64> = BlockCache::new(code_slice);

        let mut cpu = CpuState::new();
        cpu.pc = program.as_ptr() as u64;
        cpu.x[29] = fp;

        loop {
            let func = cache
                .get_or_translate(cpu.pc, |addr| unsafe {
                    core::ptr::read_unaligned(addr as *const u32)
                })
                .unwrap();
            match ExitReason::from_u64(unsafe { func(&mut cpu) }) {
                ExitReason::NextBlock => continue,
                ExitReason::Brk => {
                    assert_eq!(cpu.exit_arg, 0x123);
                    break;
                }
                other => panic!("unexpected exit: {other:?} arg={:#x}", cpu.exit_arg),
            }
        }

        assert_eq!(cpu.daif, 0x80);
        assert_eq!(cpu.x[0], 0x0102_0304_0506_0708);
        assert_eq!(cpu.x[1], 0x0102_0304_0506_0708);
        assert_eq!(cpu.x[2], 0x0807_0605_0403_0201);
        assert_eq!(cpu.x[4], 55);
        assert_eq!(cpu.x[5], 0x500);
        assert_eq!(cpu.x[6], 0x400);
    }

    #[test]
    fn jit_executes_neon_q_bzero_memcpy_ldadd_swp_ccmp_and_extr() {
        let mut buf = [0xAAu8; 64];
        let mut atomic_word: u64 = 10;

        // Program:
        //  0: MOVI V0.16B, #0           -> 0x4F00_E400
        //  1: STP  Q0, Q0, [X0], #32    -> 0xAC81_0000 (zeros buf[0..32], advances X0 += 32)
        //  2: STP  Q0, Q0, [X0]         -> 0xAD00_0000 (zeros buf[32..64])
        //  3: MOVZ X1, #5               -> 0xD280_00A1
        //  4: LDADD X1, X2, [X10]       -> 0xF821_0142 (atomic_word: 10 -> 15, X2 = 10)
        //  5: MOVZ X3, #99              -> 0xD280_0C63
        //  6: SWP  X3, X4, [X10]        -> 0xF823_8144 (atomic_word: 15 -> 99, X4 = 15)
        //  7: MOVZ X5, #0x1234          -> 0xD282_4685
        //  8: ROR  X6, X5, #4 (EXTR)    -> 0x93C5_10A6 (0x1234 ror 4 = 0x4000_0000_0000_0123)
        //  9: SUBS XZR, X4, #15         -> 0xF100_3C9F (Z=1 -> EQ true)
        // 10: CCMP X2, #10, #0, EQ      -> 0xFA4A_0840 (EQ true -> compares X2==10 -> Z=1!)
        // 11: CSINC X7, XZR, XZR, NE    -> 0x9A9F_17E7 (NE false -> X7 = 1)
        // 12: HLT  #0x9                 -> 0xD440_0120
        let program: [u32; 13] = [
            0x4F00_E400,
            0xAC81_0000,
            0xAD00_0000,
            0xD280_00A1,
            0xF821_0142,
            0xD280_0C63,
            0xF823_8144,
            0xD282_4685,
            0x93C5_10A6,
            0xF100_3C9F,
            0xFA4A_0840,
            0x9A9F_17E7,
            0xD440_0120,
        ];

        let rwx = unsafe { alloc_rwx(16384) };
        let code_slice = unsafe { core::slice::from_raw_parts_mut(rwx, 16384) };
        let mut cache: BlockCache<'_, 64> = BlockCache::new(code_slice);

        let mut cpu = CpuState::new();
        cpu.pc = program.as_ptr() as u64;
        cpu.x[0] = buf.as_mut_ptr() as u64;
        cpu.x[10] = (&mut atomic_word as *mut u64) as u64;
        cpu.v[0] = [0xDEAD, 0xBEEF];

        loop {
            let func = cache
                .get_or_translate(cpu.pc, |addr| unsafe {
                    core::ptr::read_unaligned(addr as *const u32)
                })
                .unwrap();
            match ExitReason::from_u64(unsafe { func(&mut cpu) }) {
                ExitReason::NextBlock => continue,
                ExitReason::Hlt => {
                    assert_eq!(cpu.exit_arg, 9);
                    break;
                }
                other => panic!("unexpected exit: {other:?} arg={:#x}", cpu.exit_arg),
            }
        }

        assert!(buf.iter().all(|&b| b == 0), "NEON STP Q0,Q0 should bzero all 64 bytes");
        assert_eq!(cpu.x[2], 10);
        assert_eq!(cpu.x[4], 15);
        assert_eq!(atomic_word, 99);
        assert_eq!(cpu.x[6], 0x4000_0000_0000_0123);
        assert_eq!(cpu.x[7], 1);
    }

    #[test]
    fn regression_codex_findings_xpac_braa_spsel_sdiv_min_and_stxr() {
        // 1. XPACI X0 (0xDAC1_43E0) must decode to PacStrip, NOT PacSign!
        assert_eq!(decode(0xDAC1_43E0), Insn::PacStrip { rd: 0 });
        assert_eq!(decode(0xDAC1_47E5), Insn::PacStrip { rd: 5 }); // XPACD X5
        // 2. BRAAZ X5 (0xD61F_08BF) & BLRAAZ X7 (0xD63F_08FF) must match Rn != 0!
        assert_eq!(decode(0xD61F_08BF), Insn::Braa { rn: 5 });
        assert_eq!(decode(0xD63F_08FF), Insn::Blraa { rn: 7 });
        // 3. SIMD LDR S0, [X0] (0xBD40_0000, V=1) must NOT mis-decode as GPR LdrUoff!
        assert!(!matches!(decode(0xBD40_0000), Insn::LdrUoff { .. }));

        // 4. Runtime test: MSR SPSel #0/#1 banked SP, SDIV(INT_MIN, -1), STXR wrong addr fails
        let mut word_a: u64 = 1;
        let mut word_b: u64 = 2;
        // 0: MSR  SPSel, #0           -> 0xD500_40BF (switch SP_EL1 -> SP_EL0)
        // 1: ADD  SP, SP, #0x10       -> 0x9100_43FF (modifies SP_EL0)
        // 2: MSR  SPSel, #1           -> 0xD500_41BF (switch SP_EL0 -> SP_EL1)
        // 3: SDIV X2, X0, X1          -> 0x9AC1_0C02 (INT_MIN / -1 == INT_MIN, no #DE!)
        // 4: LDXR X3, [X10]           -> 0xC85F_7D43 (reserve word_a)
        // 5: STXR W4, X3, [X11]       -> 0xC804_7D63 (wrong address word_b -> must fail with W4=1!)
        // 6: HLT  #0x3                -> 0xD440_0060
        let program: [u32; 7] = [
            0xD500_40BF,
            0x9100_43FF,
            0xD500_41BF,
            0x9AC1_0C02,
            0xC85F_7D43,
            0xC804_7D63,
            0xD440_0060,
        ];

        let rwx = unsafe { alloc_rwx(16384) };
        let code_slice = unsafe { core::slice::from_raw_parts_mut(rwx, 16384) };
        let mut cache: BlockCache<'_, 64> = BlockCache::new(code_slice);

        let mut cpu = CpuState::new();
        cpu.pc = program.as_ptr() as u64;
        cpu.sp = 0x1000;
        cpu.sp_el1 = 0x1000;
        cpu.sp_el0 = 0x2000;
        cpu.x[0] = i64::MIN as u64;
        cpu.x[1] = (-1i64) as u64;
        cpu.x[10] = (&mut word_a as *mut u64) as u64;
        cpu.x[11] = (&mut word_b as *mut u64) as u64;

        loop {
            let func = cache
                .get_or_translate(cpu.pc, |addr| unsafe {
                    core::ptr::read_unaligned(addr as *const u32)
                })
                .unwrap();
            match ExitReason::from_u64(unsafe { func(&mut cpu) }) {
                ExitReason::NextBlock => continue,
                ExitReason::Hlt => break,
                other => panic!("unexpected exit: {other:?}"),
            }
        }

        assert_eq!(cpu.sp, 0x1000, "SP_EL1 should be restored");
        assert_eq!(cpu.sp_el0, 0x2010, "SP_EL0 should have been incremented by 0x10");
        assert_eq!(cpu.x[2] as i64, i64::MIN, "SDIV(INT_MIN, -1) must return INT_MIN");
        assert_eq!(cpu.x[4], 1, "STXR to unreserved address must fail with 1");
        assert_eq!(word_b, 2, "word_b must remain untouched");
    }

    #[test]
    fn jit_executes_corecrypto_neon_and_at_par_el1() {
        // Verify CpuState::v alignment & offset matches OFF_V0 exactly
        assert_eq!(core::mem::offset_of!(CpuState, v), CpuState::OFF_V0 as usize);
        assert_eq!(core::mem::offset_of!(CpuState, par_el1), CpuState::OFF_PAR_EL1 as usize);

        // Verify decode of AT S1E1R X0, LD4, TBL, SHL, EXT, UMAXV, FNEG, CMLT, UZP1, DUP elem
        assert_eq!(decode(0xD508_7800), Insn::At { rt: 0 });
        assert!(matches!(decode(0x4C40_0044), Insn::LdStruct { vt: 4, rn: 2, nregs: 4, interleave: true, elem_bytes: 1, is_128: true, .. }));
        assert!(matches!(decode(0x4E00_0090), Insn::Tbl { vd: 16, vn: 4, vm: 0, len: 1, is_128: true, is_tbx: false }));
        assert!(matches!(decode(0x4F38_5673), Insn::VecShiftImm { vd: 19, vn: 19, elem_bytes: 4, shift: 24, is_128: true, .. }));
        assert!(matches!(decode(0x6E00_4000), Insn::Ext { vd: 0, vn: 0, vm: 0, imm4: 8, is_128: true }));
        assert!(matches!(decode(0x6E30_A880), Insn::Umaxv16b { vd: 0, vn: 4 }));
        assert!(matches!(decode(0x6EE0_F800), Insn::VecFneg { vd: 0, vn: 0, is_64: true, is_128: true }));
        assert!(matches!(decode(0x4EA0_A821), Insn::CmltZero { vd: 1, vn: 1, elem_bytes: 4, is_128: true }));
        assert!(matches!(decode(0x4E41_1841), Insn::VecPermute { vd: 1, vn: 2, vm: 1, elem_bytes: 2, is_128: true, op: 1 }));
        assert!(matches!(decode(0x4E18_0484), Insn::DupElem { vd: 4, vn: 4, elem_bytes: 8, index: 1, is_128: true, scalar: false }));

        // Runtime test: LD4 -> TBL (with OOB index >= 16 -> 0) -> SHL 4S #8 -> EXT #4 -> UMAXV -> UMOV -> AT -> MRS PAR_EL1
        let mut src = [0u8; 64];
        for i in 0..16 {
            src[i * 4] = (i as u8) + 1;
            src[i * 4 + 1] = 0x10 + (i as u8);
            src[i * 4 + 2] = 0x20 + (i as u8);
            src[i * 4 + 3] = 0x30 + (i as u8);
        }
        let program: [u32; 7] = [
            0x4C40_0044, // LD4 {V4.16B..V7.16B}, [X2]
            0x4E00_0090, // TBL V16.16B, {V4.16B}, V0.16B (V0 has indices [0, 15, 0x10, 0xFF, ...])
            0x6E30_A880, // UMAXV B0, V4.16B -> max(1..=16) = 16
            0x0E01_3C01, // UMOV W1, V0.B[0] -> X1 = 16
            0xD508_7800, // AT S1E1R, X0 -> exits with ExitReason::AtTranslate
            0xD538_7403, // MRS X3, PAR_EL1
            0xD440_0020, // HLT #1
        ];

        let rwx = unsafe { alloc_rwx(16384) };
        let code_slice = unsafe { core::slice::from_raw_parts_mut(rwx, 16384) };
        let mut cache: BlockCache<'_, 64> = BlockCache::new(code_slice);

        let mut cpu = CpuState::new();
        cpu.pc = program.as_ptr() as u64;
        cpu.x[0] = 0xFFFF_FE00_0700_4000;
        cpu.x[2] = src.as_ptr() as u64;
        // V0 indices: byte 0 = 0 (=> 1), byte 1 = 15 (=> 16), byte 2 = 0x10 (OOB => 0), byte 3 = 0xFF (OOB => 0)
        cpu.v[0] = [0x0000_0000_FF10_0F00, 0xFFFF_FFFF_FFFF_FFFF];

        let mut saw_at = false;
        loop {
            let func = cache
                .get_or_translate(cpu.pc, |addr| unsafe {
                    core::ptr::read_unaligned(addr as *const u32)
                })
                .unwrap();
            match ExitReason::from_u64(unsafe { func(&mut cpu) }) {
                ExitReason::NextBlock => continue,
                ExitReason::AtTranslate => {
                    assert_eq!(cpu.exit_arg, 0xFFFF_FE00_0700_4000);
                    cpu.par_el1 = 0xFF00_0000_5300_4180;
                    saw_at = true;
                }
                ExitReason::Hlt => break,
                other => panic!("unexpected exit: {other:?}"),
            }
        }

        assert!(saw_at, "AT S1E1R must trap to monitor");
        assert_eq!(cpu.x[1], 16, "UMAXV + UMOV should yield max byte 16");
        assert_eq!(cpu.x[3], 0xFF00_0000_5300_4180, "MRS PAR_EL1 should return monitor-populated PA");
        assert_eq!(cpu.v[16][0] & 0xFFFF_FFFF, 0x0000_1001, "TBL must map [0,15,0x10,0xFF] -> [1,16,0,0]");
    }

    #[test]
    fn jit_executes_inline_scalar_fp_and_conditional_chaining() {
        // Test inline SSE2 FABS, FNEG, FCVT S<->D, FMADD, FMSUB, FCMP (<, ==, >, NaN), FSQRT
        // plus conditional direct chaining on B.NE / CBZ with chain_budget.
        let program: [u32; 14] = [
            0x1E60_C001, // FABS D1, D0        (D0 = -9.0 -> D1 = 9.0)
            0x1E61_C022, // FSQRT D2, D1       (D2 = 3.0)
            0x1E61_4043, // FNEG D3, D2        (D3 = -3.0)
            0x1E62_4044, // FCVT S4, D2        (S4 = 3.0f32)
            0x1E22_C085, // FCVT D5, S4        (D5 = 3.0f64)
            0x1F45_0426, // FMADD D6, D1, D5, D1 (D6 = 9.0*3.0 + 9.0 = 36.0)
            0x1F45_84C7, // FMSUB D7, D6, D5, D1 (D7 = 9.0 - 36.0*3.0 = -99.0)
            0x1E65_2040, // FCMP D2, D5        (3.0 == 3.0 -> Z=1, C=1, N=0, V=0 => 0x60000000)
            0x5400_0041, // B.NE +8            (not taken -> fallthrough)
            // Loop: X0 starts at 20, decrements until 0 via SUBS + B.NE (triggers conditional chaining!)
            0xF100_0400, // SUBS X0, X0, #1
            0x54FF_FFE1, // B.NE -4            (taken 19 times -> chains directly to self!)
            0x1E61_2060, // FCMP D3, D1        (-3.0 < 9.0 -> N=1 => 0x80000000)
            0x1E68_2020, // FCMP D1, D8        (9.0 vs NaN -> C=1, V=1 => 0x30000000)
            0xD440_0020, // HLT #1
        ];

        let rwx = unsafe { alloc_rwx(32768) };
        let code_slice = unsafe { core::slice::from_raw_parts_mut(rwx, 32768) };
        let mut cache: BlockCache<'_, 64> = BlockCache::new(code_slice);

        let mut cpu = CpuState::new();
        cpu.pc = program.as_ptr() as u64;
        cpu.x[0] = 20;
        cpu.v[0][0] = (-9.0f64).to_bits();
        cpu.v[8][0] = f64::NAN.to_bits();

        let mut dispatches = 0u32;
        loop {
            cpu.chain_budget = 64;
            let func = cache
                .get_or_translate(cpu.pc, |addr| unsafe {
                    core::ptr::read_unaligned(addr as *const u32)
                })
                .unwrap();
            dispatches += 1;
            match ExitReason::from_u64(unsafe { func(&mut cpu) }) {
                ExitReason::NextBlock => continue,
                ExitReason::Hlt => break,
                other => panic!("unexpected exit: {other:?}"),
            }
        }

        assert_eq!(f64::from_bits(cpu.v[1][0]), 9.0);
        assert_eq!(f64::from_bits(cpu.v[2][0]), 3.0);
        assert_eq!(f64::from_bits(cpu.v[3][0]), -3.0);
        assert_eq!(f32::from_bits(cpu.v[4][0] as u32), 3.0f32);
        assert_eq!(f64::from_bits(cpu.v[5][0]), 3.0);
        assert_eq!(f64::from_bits(cpu.v[6][0]), 36.0);
        assert_eq!(f64::from_bits(cpu.v[7][0]), -99.0);
        assert_eq!(cpu.x[0], 0, "loop counter must reach 0");
        assert_eq!(cpu.nzcv, 0x3000_0000, "FCMP with NaN must yield C=1, V=1 (0x3000_0000)");
        assert!(cache.chains_patched >= 1, "conditional B.NE loop should patch a direct chain");
        assert!(dispatches < 10, "chained 20-iter loop should need far fewer than 20 dispatches (got {dispatches})");
    }

    #[test]
    fn jit_executes_inline_indirect_branch_cache() {
        // Loop 40 times calling a leaf function via BLR X2 -> leaf adds 3 to X1 and returns via RET.
        // With the 1024-entry L1 indirect branch cache enabled, BLR and RET jump directly in JIT
        // without exiting to the Rust dispatcher!
        let program: [u32; 8] = [
            // loop_head (idx 0):
            0xD63F_0040, // BLR X2          (calls leaf at idx 5)
            0xF100_0400, // SUBS X0, X0, #1
            0x54FF_FFC1, // B.NE -8         (back to idx 0)
            0xD440_0020, // HLT #1
            0xD503_201F, // NOP
            // leaf (idx 5):
            0x9100_0C21, // ADD X1, X1, #3
            0xD65F_03C0, // RET             (returns to idx 1)
            0xD503_201F, // NOP
        ];

        let rwx = unsafe { alloc_rwx(32768) };
        let code_slice = unsafe { core::slice::from_raw_parts_mut(rwx, 32768) };
        let mut cache: BlockCache<'_, 64> = BlockCache::new(code_slice);

        let mut cpu = CpuState::new();
        cpu.pc = program.as_ptr() as u64;
        cpu.x[0] = 40;
        cpu.x[1] = 0;
        cpu.x[2] = unsafe { program.as_ptr().add(5) as u64 };
        cpu.indirect_cache = cache.indirect_table_ptr();

        let mut dispatches = 0u32;
        loop {
            cpu.chain_budget = 256;
            let func = cache
                .get_or_translate(cpu.pc, |addr| unsafe {
                    core::ptr::read_unaligned(addr as *const u32)
                })
                .unwrap();
            dispatches += 1;
            match ExitReason::from_u64(unsafe { func(&mut cpu) }) {
                ExitReason::NextBlock => continue,
                ExitReason::Hlt => break,
                other => panic!("unexpected exit: {other:?}"),
            }
        }

        assert_eq!(cpu.x[0], 0);
        assert_eq!(cpu.x[1], 120, "40 * 3 must equal 120");
        // Without inline indirect cache, 40 iterations of BLR + RET = 80+ Rust dispatches.
        // With L1 indirect cache + conditional chaining, only ~4 dispatches are needed!
        assert!(
            dispatches <= 6,
            "inline indirect branch cache should eliminate BLR/RET dispatcher exits (got {dispatches})"
        );
    }

    fn run_program_with_isa(program: &[u32], init: &CpuState, isa: HostIsa) -> CpuState {
        let rwx = unsafe { alloc_rwx(16384) };
        let code_slice = unsafe { core::slice::from_raw_parts_mut(rwx, 16384) };
        let mut cpu = init.clone();
        cpu.pc = program.as_ptr() as u64;
        for _ in 0..32 {
            let tb = translate_block_with_isa(
                cpu.pc,
                |addr| unsafe { core::ptr::read_unaligned(addr as *const u32) },
                code_slice,
                isa,
            )
            .unwrap();
            assert!(tb.host_len > 0);
            let func: TranslatedBlockFn = unsafe { core::mem::transmute(code_slice.as_ptr()) };
            match ExitReason::from_u64(unsafe { func(&mut cpu) }) {
                ExitReason::NextBlock => continue,
                ExitReason::Hlt => return cpu,
                other => panic!("unexpected exit reason: {other:?} at pc={:#x}", cpu.pc),
            }
        }
        panic!("test program did not reach HLT");
    }

    #[test]
    fn host_isa_bmi_gfni_ssse3_match_baseline_bit_exact() {
        let hw = HostIsa::detect_hardware();
        let sw = HostIsa::baseline();

        let program: [u32; 13] = [
            0x8A21_0002, // BIC  X2, X0, X1
            0xEA21_0003, // BICS X3, X0, X1
            0x9AC5_2004, // LSLV X4, X0, X5
            0x9AC5_2406, // LSRV X6, X0, X5
            0x9AC5_2807, // ASRV X7, X0, X5
            0x93C0_3408, // ROR  X8, X0, #13
            0xDAC0_0809, // REV32 X9, X0
            0xDAC0_000A, // RBIT X10, X0
            0x5AC0_000B, // RBIT W11, W0
            0xD345_B00C, // UBFX X12, X0, #5, #40
            0x4E20_5802, // CNT  V2.16B, V0.16B
            0x0E20_5803, // CNT  V3.8B, V0.8B
            0xD440_0020, // HLT  #1
        ];

        let mut init = CpuState::new();
        init.x[0] = 0xF123_4567_89AB_CDEF;
        init.x[1] = 0x0F0F_F0F0_5555_AAAA;
        init.x[5] = 7;
        init.v[0] = [0xFF80_7F55_AA0F_F001, 0x0011_2233_4455_6677];

        let out_hw = run_program_with_isa(&program, &init, hw);
        let out_sw = run_program_with_isa(&program, &init, sw);

        for r in 0..=12 {
            assert_eq!(out_hw.x[r], out_sw.x[r], "GPR X{r} mismatch (hw vs sw)");
        }
        assert_eq!(out_hw.nzcv, out_sw.nzcv, "NZCV mismatch on BICS");
        assert_eq!(out_hw.v[2], out_sw.v[2], "CNT V2.16B mismatch");
        assert_eq!(out_hw.v[3], out_sw.v[3], "CNT V3.8B mismatch");
        assert_eq!(out_hw.x[10], init.x[0].reverse_bits(), "RBIT 64-bit exact");
        assert_eq!(out_hw.x[11], (init.x[0] as u32).reverse_bits() as u64, "RBIT 32-bit exact");
    }

    #[test]
    fn host_isa_aesni_pclmul_shani_match_baseline_bit_exact() {
        let hw = HostIsa::detect_hardware();
        let sw = HostIsa::baseline();

        let aes_prog: [u32; 7] = [
            0x4E28_4820, // AESE   V0.16B, V1.16B
            0x4E28_5822, // AESD   V2.16B, V1.16B
            0x4E28_6803, // AESMC  V3.16B, V0.16B
            0x4E28_7864, // AESIMC V4.16B, V3.16B
            0x0EE1_E005, // PMULL  V5.1Q, V0.1D, V1.1D
            0x4EE1_E006, // PMULL2 V6.1Q, V0.2D, V1.2D
            0xD440_0020, // HLT #1
        ];
        let mut init = CpuState::new();
        init.v[0] = [0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210];
        init.v[1] = [0x2B7E_1516_28AE_D2A6, 0xABF7_1588_09CF_4F3C];
        init.v[2] = [0xDEAF_BEEF_CAFE_BABE, 0x1357_9BDF_2468_ACE0];

        let out_hw = run_program_with_isa(&aes_prog, &init, hw);
        let out_sw = run_program_with_isa(&aes_prog, &init, sw);
        for v in 0..=6 {
            assert_eq!(out_hw.v[v], out_sw.v[v], "AES/PMULL V{v} mismatch (hw vs sw)");
        }
        // AESIMC(AESMC(x)) must recover x identically!
        assert_eq!(out_hw.v[4], out_hw.v[0], "AESIMC(AESMC(x)) == x");

        let sha_prog: [u32; 8] = [
            0x5E02_4020, // SHA256H   Q0, Q1, V2.4S
            0x5E02_5023, // SHA256H2  Q3, Q1, V2.4S
            0x5E28_2824, // SHA256SU0 V4.4S, V1.4S
            0x5E02_6025, // SHA256SU1 V5.4S, V1.4S, V2.4S
            0x5E02_0026, // SHA1C     Q6, S1, V2.4S
            0x5E02_1027, // SHA1P     Q7, S1, V2.4S
            0x5E02_2028, // SHA1M     Q8, S1, V2.4S
            0xD440_0020, // HLT #1
        ];
        let mut sinit = CpuState::new();
        sinit.v[0] = [0xBB67_AE85_6A09_E667, 0xA54F_F53A_3C6E_F372];
        sinit.v[1] = [0x9B05_688C_510E_527F, 0x5BE0_CD19_1F83_D9AB];
        sinit.v[2] = [0x7137_4491_428A_2F98, 0xE9B5_DBA5_B5C0_FBCF];
        sinit.v[3] = sinit.v[1];
        sinit.v[4] = [0x8000_0000_6162_6380, 0x0000_0018_0000_0000];
        sinit.v[5] = [0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00];
        sinit.v[6] = [0xEFCD_AB89_6745_2301, 0x1032_5476_98BA_DCFE];
        sinit.v[7] = sinit.v[6];
        sinit.v[8] = sinit.v[6];

        let sout_hw = run_program_with_isa(&sha_prog, &sinit, hw);
        let sout_sw = run_program_with_isa(&sha_prog, &sinit, sw);
        for v in 0..=8 {
            assert_eq!(sout_hw.v[v], sout_sw.v[v], "SHA-NI V{v} mismatch (hw vs sw)");
        }
    }

    #[test]
    fn host_isa_fma3_vnni_and_f16c_match_exact() {
        let hw = HostIsa::detect_hardware();
        let sw = HostIsa::baseline();

        // Scalar FMADD/FMSUB/FNMADD/FNMSUB + Vector FMLA/FMLS
        let fma_prog: [u32; 7] = [
            0x1F41_0804, // FMADD  D4, D0, D1, D2  (a + n*m)
            0x1F41_8805, // FMSUB  D5, D0, D1, D2  (a - n*m)
            0x1F61_0806, // FNMADD D6, D0, D1, D2  (-(a + n*m))
            0x1F61_8807, // FNMSUB D7, D0, D1, D2  (n*m - a)
            0x4E61_CC08, // FMLA   V8.2D, V0.2D, V1.2D
            0x4EE1_CC09, // FMLS   V9.2D, V0.2D, V1.2D
            0xD440_0020, // HLT #1
        ];
        let mut finit = CpuState::new();
        finit.v[0] = [3.5f64.to_bits(), (-2.25f64).to_bits()];
        finit.v[1] = [4.0f64.to_bits(), 8.0f64.to_bits()];
        finit.v[2] = [10.0f64.to_bits(), 0];
        finit.v[8] = [1.5f64.to_bits(), 100.0f64.to_bits()];
        finit.v[9] = [1.5f64.to_bits(), 100.0f64.to_bits()];

        let fout_hw = run_program_with_isa(&fma_prog, &finit, hw);
        let fout_sw = run_program_with_isa(&fma_prog, &finit, sw);
        for v in [4, 5, 6, 7, 8, 9] {
            assert_eq!(fout_hw.v[v], fout_sw.v[v], "FMA V{v} mismatch (hw vs sw)");
        }
        assert_eq!(f64::from_bits(fout_hw.v[4][0]), 24.0);
        assert_eq!(f64::from_bits(fout_hw.v[5][0]), -4.0);
        assert_eq!(f64::from_bits(fout_hw.v[6][0]), -24.0);
        assert_eq!(f64::from_bits(fout_hw.v[7][0]), 4.0);

        // AVX-VNNI SDOT & UDOT (including worst-case -128*-128 and 255*255 lanes!)
        let dot_prog: [u32; 5] = [
            0x4E82_9420, // SDOT V0.4S, V1.16B, V2.16B
            0x6E82_9423, // UDOT V3.4S, V1.16B, V2.16B
            0x0E82_9424, // SDOT V4.2S, V1.8B, V2.8B
            0x2E82_9425, // UDOT V5.2S, V1.8B, V2.8B
            0xD440_0020, // HLT #1
        ];
        let mut dinit = CpuState::new();
        dinit.v[0] = [0x1234_5678_9ABC_DEF0, 0xFFFF_FFFE_0000_0005];
        dinit.v[3] = [0xDEAD_BEEF_1111_2222, 0xCAFE_BABE_3333_4444];
        dinit.v[4] = [0x0000_0001_FFFF_FFFF, 0xAAAA_BBBB_CCCC_DDDD];
        dinit.v[5] = [0x0000_0009_0000_0007, 0xAAAA_BBBB_CCCC_DDDD];
        // Lane 0: 0x80 * 0x80 (-128 * -128), Lane 1: 0xFF * 0xFF, Lane 2: 0x7F * 0x80, Lane 3: mixed
        dinit.v[1] = [0xFFFF_FFFF_8080_8080, 0x01FE_7F80_7F7F_7F7F];
        dinit.v[2] = [0xFFFF_FFFF_8080_8080, 0xFE01_807F_8080_8080];

        let dout_hw = run_program_with_isa(&dot_prog, &dinit, hw);
        let dout_sw = run_program_with_isa(&dot_prog, &dinit, sw);
        for v in [0, 3, 4, 5] {
            assert_eq!(dout_hw.v[v], dout_sw.v[v], "SDOT/UDOT V{v} mismatch (hw vs sw)");
        }

        // F16C exhaustive f16->f32 check for all non-NaN 16-bit floats (0..=0xFFFF)
        for h in 0u16..=0xFFFF {
            let exp = (h >> 10) & 0x1F;
            let frac = h & 0x03FF;
            if exp == 31 && frac != 0 {
                // Both produce NaN (F16C quiets sNaN)
                assert!(fp::f16_bits_to_f32_with_isa(h, hw).is_nan());
                continue;
            }
            let f_hw = fp::f16_bits_to_f32_with_isa(h, hw);
            let f_sw = fp::f16_bits_to_f32_with_isa(h, sw);
            assert_eq!(f_hw.to_bits(), f_sw.to_bits(), "F16C->F32 mismatch at h={h:#06x}");
            // Round-trip exact half-precision value back to f16
            assert_eq!(fp::f32_to_f16_bits_with_isa(f_hw, hw), h, "F32->F16C round-trip mismatch at h={h:#06x}");
        }
    }

    #[test]
    fn jit_el0_strips_tbi0_inline_and_preserves_writeback_tag() {
        let mut buf = [0x1122_3344_5566_7788u64, 0x99AA_BBCC_DDEE_FF00u64, 0, 0];
        let base_ptr = buf.as_mut_ptr() as u64;
        assert_eq!(base_ptr >> 56, 0, "host pointer must fit in low 56 bits");
        let tagged = base_ptr | (0xABu64 << 56);

        // EL0 program (PC < 0x8000_0000_0000_0000):
        //   LDR X1, [X0, #8]        -> 0xF940_0401
        //   LDP X2, X3, [X0], #16   -> 0xA8C1_0C02 (post-index: must preserve 0xAB tag in X0!)
        //   STR X1, [X0, #0]        -> 0xF900_0001 (stores into buf[2] using still-tagged X0!)
        //   HLT #1                  -> 0xD440_0020
        let prog: [u32; 4] = [
            0xF940_0401,
            0xA8C1_0C02,
            0xF900_0001,
            0xD440_0020,
        ];
        let mut init = CpuState::new();
        init.x[0] = tagged;

        let out = run_program_with_isa(&prog, &init, HostIsa::detect_hardware());
        assert_eq!(out.x[1], 0x99AA_BBCC_DDEE_FF00);
        assert_eq!(out.x[2], 0x1122_3344_5566_7788);
        assert_eq!(out.x[3], 0x99AA_BBCC_DDEE_FF00);
        assert_eq!(out.x[0], tagged + 16, "post-index writeback must preserve TBI0 tag 0xAB");
        assert_eq!(buf[2], 0x99AA_BBCC_DDEE_FF00, "STR via tagged pointer must succeed inline");
    }

    #[test]
    fn regression_audit_addv8b_clrex_and_casp128() {
        // 1. ADDV B0, V1.8B (0x0E31_B820) must wrap to 8-bit (0x80 + 0x80 = 0x00, NOT 0x0100)
        // 2. CLREX (0xD503_3F5F) must clear cpu.excl_addr
        // 3. 128-bit CASP X0, X1, X2, X3, [X4] (0x48A0_7C82) must work without corrupting RBX/RSP
        #[repr(align(16))]
        struct AlignedPair([u64; 2]);
        let mut pair = AlignedPair([0x1111_2222_3333_4444, 0x5555_6666_7777_8888]);
        let prog: [u32; 4] = [
            0x0E31_B820, // ADDV B0, V1.8B
            0xD503_3F5F, // CLREX
            0x4820_7C82, // CASP X0, X1, X2, X3, [X4]
            0xD440_0020, // HLT #1
        ];
        let mut init = CpuState::new();
        init.v[1] = [0x0000_0000_0000_8080, 0]; // 0x80 + 0x80 = 0x100 -> 8-bit wrap = 0x00
        init.excl_addr = 0x1234_5678;
        init.x[0] = 0x1111_2222_3333_4444;
        init.x[1] = 0x5555_6666_7777_8888;
        init.x[2] = 0xAAAA_BBBB_CCCC_DDDD;
        init.x[3] = 0xEEEE_FFFF_0000_1111;
        init.x[4] = pair.0.as_mut_ptr() as u64;

        let out = run_program_with_isa(&prog, &init, HostIsa::detect_hardware());
        assert_eq!(out.v[0], [0, 0], "ADDV.8B must truncate carry bits above bit 7");
        assert_eq!(out.excl_addr, 0, "CLREX must clear exclusive monitor address");
        assert_eq!(pair.0, [0xAAAA_BBBB_CCCC_DDDD, 0xEEEE_FFFF_0000_1111], "CASP 128-bit must swap pair");
    }
}
