//! ARM64 scalar floating-point (`f32`/`f64`) execution helpers invoked from JIT code.

use crate::cpu::CpuState;

#[inline]
fn get_f16(cpu: &CpuState, v: usize) -> f32 {
    f16_bits_to_f32(cpu.v[v][0] as u16)
}

#[inline]
fn set_f16(cpu: &mut CpuState, v: usize, val: f32) {
    cpu.v[v] = [f32_to_f16_bits(val) as u64, 0];
}

#[inline]
fn set_f16_bits(cpu: &mut CpuState, v: usize, bits: u16) {
    cpu.v[v] = [bits as u64, 0];
}

#[inline]
fn get_f32(cpu: &CpuState, v: usize) -> f32 {
    f32::from_bits(cpu.v[v][0] as u32)
}

#[inline]
fn get_f64(cpu: &CpuState, v: usize) -> f64 {
    f64::from_bits(cpu.v[v][0])
}

#[inline]
fn set_f32(cpu: &mut CpuState, v: usize, val: f32) {
    cpu.v[v] = [val.to_bits() as u64, 0];
}

#[inline]
fn set_f64(cpu: &mut CpuState, v: usize, val: f64) {
    cpu.v[v] = [val.to_bits(), 0];
}

#[inline]
fn get_gpr(cpu: &CpuState, r: usize) -> u64 {
    if r == 31 { 0 } else { cpu.x[r] }
}

#[inline]
fn set_gpr(cpu: &mut CpuState, r: usize, val: u64, is_64: bool) {
    if r < 31 {
        cpu.x[r] = if is_64 { val } else { val & 0xFFFF_FFFF };
    }
}

#[inline]
fn f64_to_u64_sat(x: f64) -> u64 {
    if x.is_nan() || x <= 0.0 {
        0
    } else if x >= 18446744073709551616.0 {
        u64::MAX
    } else {
        x as u64
    }
}

#[inline]
fn f64_to_i64_sat(x: f64) -> i64 {
    if x.is_nan() {
        0
    } else if x >= 9223372036854775808.0 {
        i64::MAX
    } else if x <= -9223372036854775808.0 {
        i64::MIN
    } else {
        x as i64
    }
}

#[inline]
fn f64_to_u32_sat(x: f64) -> u32 {
    if x.is_nan() || x <= 0.0 {
        0
    } else if x >= (u32::MAX as f64) {
        u32::MAX
    } else {
        x as u32
    }
}

#[inline]
fn f64_to_i32_sat(x: f64) -> i32 {
    if x.is_nan() {
        0
    } else if x >= (i32::MAX as f64) {
        i32::MAX
    } else if x <= (i32::MIN as f64) {
        i32::MIN
    } else {
        x as i32
    }
}

#[inline]
fn cond_holds(nzcv: u64, cond: u8) -> bool {
    let n = ((nzcv >> 31) & 1) != 0;
    let z = ((nzcv >> 30) & 1) != 0;
    let c = ((nzcv >> 29) & 1) != 0;
    let v = ((nzcv >> 28) & 1) != 0;
    let base = match cond >> 1 {
        0 => z,
        1 => c,
        2 => n,
        3 => v,
        4 => c && !z,
        5 => n == v,
        6 => (n == v) && !z,
        _ => true,
    };
    if (cond & 1) != 0 && (cond >> 1) != 7 {
        !base
    } else {
        base
    }
}

/// Decode ARM64 8-bit FP immediate (`FMOV Sd/Dd, #imm8`) into `f64`.
fn decode_fp_imm8(imm8: u8) -> f64 {
    let sign = ((imm8 >> 7) & 1) as u64;
    let exp_hi = ((imm8 >> 6) & 1) as u64;
    let exp_lo = ((imm8 >> 4) & 3) as u64;
    let frac = (imm8 & 0xF) as u64;
    // IEEE-754 f64: sign(1) | (!exp_hi)(1) | exp_hi x 8 | exp_lo(2) | frac(4) | 0(48)
    let exp = ((!exp_hi & 1) << 10) | (if exp_hi != 0 { 0x3FC } else { 0 }) | exp_lo;
    let bits = (sign << 63) | (exp << 52) | (frac << 48);
    f64::from_bits(bits)
}

/// ARMv8 IEEE-754 FMAX/FMIN/FMAXNM/FMINNM helpers (NaN propagation & +/-0.0 tie-breaking).
#[inline]
fn arm_fmax_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() { return a; }
    if b.is_nan() { return b; }
    if a == 0.0 && b == 0.0 {
        return if a.to_bits() == 0 { a } else { b };
    }
    if a > b { a } else { b }
}
#[inline]
fn arm_fmin_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() { return a; }
    if b.is_nan() { return b; }
    if a == 0.0 && b == 0.0 {
        return if a.to_bits() != 0 { a } else { b };
    }
    if a < b { a } else { b }
}
#[inline]
fn arm_fmaxnm_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() { return b; }
    if b.is_nan() { return a; }
    if a == 0.0 && b == 0.0 {
        return if a.to_bits() == 0 { a } else { b };
    }
    if a > b { a } else { b }
}
#[inline]
fn arm_fminnm_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() { return b; }
    if b.is_nan() { return a; }
    if a == 0.0 && b == 0.0 {
        return if a.to_bits() != 0 { a } else { b };
    }
    if a < b { a } else { b }
}

/// Execute a decoded scalar FP operation.
///
/// `packed` layout:
/// - bits[7:0]:   kind
///   - 0: IntToFp (GPR -> FP; flags: bit0=is_64_gpr, bit1=is_64_fp, bit2=unsigned)
///   - 1: FpToInt (FP -> GPR; flags: bit0=is_64_gpr, bit1=is_64_fp, bit2=unsigned)
///   - 2: SimdIntToFp (Vreg int -> Vreg FP; flags: bit1=is_64_fp, bit2=unsigned)
///   - 3: FpBinOp (op in bits[39:32]: 0=MUL,1=DIV,2=ADD,3=SUB,4=MAX,5=MIN,6=MAXNM,7=MINNM,8=NMUL; bit1=is_64_fp)
///   - 4: FpUnary (op in bits[39:32]: 1=ABS,2=NEG,3=SQRT,4=CVT_S_TO_D,5=CVT_D_TO_S; bit1=is_64_fp)
///   - 5: FpMulAdd (op in bits[39:32]: 0=MADD,1=MSUB,2=NMADD,3=NMSUB; ra in bits[47:40]; bit1=is_64_fp)
///   - 6: FpCmp (flags: bit0=cmp_zero, bit1=is_64_fp)
///   - 7: FpCsel (cond in bits[39:32]; bit1=is_64_fp)
///   - 8: FpMovImm (imm8 in bits[39:32]; bit1=is_64_fp)
/// - bits[15:8]:  rd / vd
/// - bits[23:16]: rn / vn
/// - bits[31:24]: rm / vm
/// - bits[39:32]: subop / cond / imm8
/// - bits[47:40]: ra (for FMADD/FMSUB)
/// - bits[55:48]: flags
pub unsafe extern "sysv64" fn exec_scalar_fp(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let kind = (packed & 0xFF) as u8;
    let rd = ((packed >> 8) & 0x1F) as usize;
    let rn = ((packed >> 16) & 0x1F) as usize;
    let rm = ((packed >> 24) & 0x1F) as usize;
    let sub = ((packed >> 32) & 0xFF) as u8;
    let ra = ((packed >> 40) & 0x1F) as usize;
    let flags = ((packed >> 48) & 0xFF) as u8;
    let is_64_gpr = (flags & 1) != 0;
    let is_64_fp = (flags & 2) != 0;
    let unsigned = (flags & 4) != 0;
    let is_f16 = (flags & 8) != 0;

    match kind {
        0 => {
            // GPR -> FP (SCVTF / UCVTF, integer or fixed-point when sub > 0)
            let raw = get_gpr(cpu, rn);
            let mut val: f64 = match (is_64_gpr, unsigned) {
                (true, true) => raw as f64,
                (true, false) => (raw as i64) as f64,
                (false, true) => (raw as u32) as f64,
                (false, false) => (raw as i32) as f64,
            };
            if sub > 0 && sub <= 64 {
                val *= f64::from_bits((1023u64 - sub as u64) << 52);
            }
            if is_f16 {
                set_f16(cpu, rd, val as f32);
            } else if is_64_fp {
                set_f64(cpu, rd, val);
            } else {
                set_f32(cpu, rd, val as f32);
            }
        }
        1 => {
            // FP -> GPR (FCVT{N,P,M,Z,A}{S,U}, integer or fixed-point when sub > 0)
            let mut val: f64 = if is_f16 {
                get_f16(cpu, rn) as f64
            } else if is_64_fp {
                get_f64(cpu, rn)
            } else {
                get_f32(cpu, rn) as f64
            };
            if rm == 5 {
                // FJCVTZS Wd, Dn
                let in_range = val.is_finite() && val >= -2147483648.0 && val <= 2147483647.0;
                let trunc = frint_f64(val, 3);
                let exact = in_range && trunc == val && !(val == 0.0 && val.is_sign_negative());
                let res = if !val.is_finite() { 0u32 } else { (trunc as i64 as i32) as u32 };
                set_gpr(cpu, rd, res as u64, false);
                cpu.nzcv = if exact { 0x4000_0000 } else { 0 };
                return;
            }
            if sub > 0 && sub <= 64 {
                val *= f64::from_bits((1023u64 + sub as u64) << 52);
            } else {
                // Apply rounding mode (rm = 0:N, 1:P, 2:M, 3:Z, 4:A)
                val = frint_f64(val, rm as u8);
            }
            let res: u64 = match (is_64_gpr, unsigned) {
                (true, true) => f64_to_u64_sat(val),
                (true, false) => f64_to_i64_sat(val) as u64,
                (false, true) => f64_to_u32_sat(val) as u64,
                (false, false) => (f64_to_i32_sat(val) as u32) as u64,
            };
            set_gpr(cpu, rd, res, is_64_gpr);
        }
        2 => {
            // Scalar SIMD SCVTF/UCVTF (Vreg int -> Vreg FP)
            let raw = cpu.v[rn][0];
            if is_64_fp {
                let val = if unsigned { raw as f64 } else { (raw as i64) as f64 };
                set_f64(cpu, rd, val);
            } else {
                let val = if unsigned { (raw as u32) as f32 } else { (raw as i32) as f32 };
                set_f32(cpu, rd, val);
            }
        }
        3 => {
            // Binary FP op
            if is_64_fp {
                let a = get_f64(cpu, rn);
                let b = get_f64(cpu, rm);
                let r = match sub {
                    0 => a * b,
                    1 => a / b,
                    2 => a + b,
                    3 => a - b,
                    4 => arm_fmax_f64(a, b),
                    5 => arm_fmin_f64(a, b),
                    6 => arm_fmaxnm_f64(a, b),
                    7 => arm_fminnm_f64(a, b),
                    8 => -(a * b),
                    _ => a,
                };
                set_f64(cpu, rd, r);
            } else {
                let a = if is_f16 { get_f16(cpu, rn) } else { get_f32(cpu, rn) };
                let b = if is_f16 { get_f16(cpu, rm) } else { get_f32(cpu, rm) };
                let r = match sub {
                    0 => a * b,
                    1 => a / b,
                    2 => a + b,
                    3 => a - b,
                    4 => arm_fmax_f64(a as f64, b as f64) as f32,
                    5 => arm_fmin_f64(a as f64, b as f64) as f32,
                    6 => arm_fmaxnm_f64(a as f64, b as f64) as f32,
                    7 => arm_fminnm_f64(a as f64, b as f64) as f32,
                    8 => -(a * b),
                    _ => a,
                };
                if is_f16 { set_f16(cpu, rd, r); } else { set_f32(cpu, rd, r); }
            }
        }
        4 => {
            // Unary FP op
            match sub {
                0 => set_f16_bits(cpu, rd, cpu.v[rn][0] as u16), // FMOV Hd, Hn
                1 => {
                    if is_f16 {
                        set_f16_bits(cpu, rd, (cpu.v[rn][0] as u16) & 0x7FFF);
                    } else if is_64_fp {
                        set_f64(cpu, rd, f64::from_bits(cpu.v[rn][0] & 0x7FFF_FFFF_FFFF_FFFF));
                    } else {
                        set_f32(cpu, rd, f32::from_bits((cpu.v[rn][0] as u32) & 0x7FFF_FFFF));
                    }
                }
                2 => {
                    if is_f16 {
                        set_f16_bits(cpu, rd, (cpu.v[rn][0] as u16) ^ 0x8000);
                    } else if is_64_fp {
                        set_f64(cpu, rd, -get_f64(cpu, rn));
                    } else {
                        set_f32(cpu, rd, -get_f32(cpu, rn));
                    }
                }
                3 => {
                    // FSQRT: portable IEEE-754 Newton-Raphson (works on soft-float UEFI target)
                    let x = if is_f16 { get_f16(cpu, rn) as f64 } else if is_64_fp { get_f64(cpu, rn) } else { get_f32(cpu, rn) as f64 };
                    let r = if x < 0.0 || x.is_nan() {
                        f64::NAN
                    } else if x == 0.0 || x.is_infinite() {
                        x
                    } else {
                        let mut y = f64::from_bits((x.to_bits() >> 1) + (0x3FF0_0000_0000_0000u64 >> 1));
                        for _ in 0..6 {
                            y = 0.5 * (y + x / y);
                        }
                        y
                    };
                    if is_f16 {
                        set_f16(cpu, rd, r as f32);
                    } else if is_64_fp {
                        set_f64(cpu, rd, r);
                    } else {
                        set_f32(cpu, rd, r as f32);
                    }
                }
                4 => set_f64(cpu, rd, get_f32(cpu, rn) as f64), // FCVT Dd, Sn
                5 => set_f32(cpu, rd, get_f64(cpu, rn) as f32), // FCVT Sd, Dn
                15 => set_f16(cpu, rd, get_f32(cpu, rn)),       // FCVT Hd, Sn
                16 => set_f16(cpu, rd, get_f64(cpu, rn) as f32), // FCVT Hd, Dn
                17 => set_f32(cpu, rd, get_f16(cpu, rn)),       // FCVT Sd, Hn
                18 => set_f64(cpu, rd, get_f16(cpu, rn) as f64), // FCVT Dd, Hn
                6..=10 => {
                    // FRINTN(6), FRINTP(7), FRINTM(8), FRINTZ(9), FRINTX/FRINTI(10)
                    let x = if is_f16 { get_f16(cpu, rn) as f64 } else if is_64_fp { get_f64(cpu, rn) } else { get_f32(cpu, rn) as f64 };
                    let r = if !x.is_finite() || x == 0.0 || x >= 4503599627370496.0 || x <= -4503599627370496.0 {
                        x
                    } else {
                        let t = (x as i64) as f64; // trunc toward zero
                        match sub {
                            9 => t, // FRINTZ
                            7 => if x > t { t + 1.0 } else { t }, // FRINTP (ceil)
                            8 => if x < t { t - 1.0 } else { t }, // FRINTM (floor)
                            _ => {
                                // FRINTN / FRINTX / FRINTI (nearest, ties to even)
                                let diff = x - t;
                                if diff > 0.5 {
                                    t + 1.0
                                } else if diff < -0.5 {
                                    t - 1.0
                                } else if diff == 0.5 {
                                    if ((x as i64) & 1) != 0 { t + 1.0 } else { t }
                                } else if diff == -0.5 {
                                    if ((x as i64) & 1) != 0 { t - 1.0 } else { t }
                                } else {
                                    t
                                }
                            }
                        }
                    };
                    if is_f16 {
                        set_f16(cpu, rd, r as f32);
                    } else if is_64_fp {
                        set_f64(cpu, rd, r);
                    } else {
                        set_f32(cpu, rd, r as f32);
                    }
                }
                11..=14 => {
                    // FRINT32Z(11), FRINT32X(12), FRINT64Z(13), FRINT64X(14)
                    let x = if is_f16 { get_f16(cpu, rn) as f64 } else if is_64_fp { get_f64(cpu, rn) } else { get_f32(cpu, rn) as f64 };
                    let (lo, hi) = if sub <= 12 { (-2147483648.0, 2147483647.0) } else { (-9223372036854775808.0, 9223372036854775807.0) };
                    let r = if !x.is_finite() || x < lo || x > hi {
                        if x.is_nan() { x } else { lo }
                    } else {
                        frint_f64(x, if (sub & 1) == 1 { 3 } else { 0 })
                    };
                    if is_f16 { set_f16(cpu, rd, r as f32); } else if is_64_fp { set_f64(cpu, rd, r); } else { set_f32(cpu, rd, r as f32); }
                }
                19 => {
                    // FRINTA (nearest, ties away from zero)
                    let x = if is_f16 { get_f16(cpu, rn) as f64 } else if is_64_fp { get_f64(cpu, rn) } else { get_f32(cpu, rn) as f64 };
                    let r = frint_f64(x, 4);
                    if is_f16 { set_f16(cpu, rd, r as f32); } else if is_64_fp { set_f64(cpu, rd, r); } else { set_f32(cpu, rd, r as f32); }
                }
                _ => {}
            }
        }
        5 => {
            // FMADD / FMSUB / FNMADD / FNMSUB
            if is_64_fp {
                let a = get_f64(cpu, ra);
                let n = get_f64(cpu, rn);
                let m = get_f64(cpu, rm);
                let r = match sub {
                    0 => a + n * m,
                    1 => a - n * m,
                    2 => -(a + n * m),
                    _ => -a + n * m,
                };
                set_f64(cpu, rd, r);
            } else {
                let a = if is_f16 { get_f16(cpu, ra) } else { get_f32(cpu, ra) };
                let n = if is_f16 { get_f16(cpu, rn) } else { get_f32(cpu, rn) };
                let m = if is_f16 { get_f16(cpu, rm) } else { get_f32(cpu, rm) };
                let r = match sub {
                    0 => a + n * m,
                    1 => a - n * m,
                    2 => -(a + n * m),
                    _ => -a + n * m,
                };
                if is_f16 { set_f16(cpu, rd, r); } else { set_f32(cpu, rd, r); }
            }
        }
        6 => {
            // FCMP / FCMPE -> sets NZCV
            let a = if is_f16 { get_f16(cpu, rn) as f64 } else if is_64_fp { get_f64(cpu, rn) } else { get_f32(cpu, rn) as f64 };
            let b = if (flags & 1) != 0 {
                0.0
            } else if is_f16 {
                get_f16(cpu, rm) as f64
            } else if is_64_fp {
                get_f64(cpu, rm)
            } else {
                get_f32(cpu, rm) as f64
            };
            cpu.nzcv = if a.is_nan() || b.is_nan() {
                0b0011u64 << 28 // C=1, V=1 (unordered)
            } else if a == b {
                0b0110u64 << 28 // Z=1, C=1
            } else if a < b {
                0b1000u64 << 28 // N=1
            } else {
                0b0010u64 << 28 // C=1
            };
        }
        7 => {
            // FCSEL
            let src = if cond_holds(cpu.nzcv, sub) { rn } else { rm };
            if is_f16 {
                set_f16_bits(cpu, rd, cpu.v[src][0] as u16);
            } else if is_64_fp {
                set_f64(cpu, rd, get_f64(cpu, src));
            } else {
                set_f32(cpu, rd, get_f32(cpu, src));
            }
        }
        8 => {
            // FMOV #imm8
            let val = decode_fp_imm8(sub);
            if is_f16 {
                set_f16(cpu, rd, val as f32);
            } else if is_64_fp {
                set_f64(cpu, rd, val);
            } else {
                set_f32(cpu, rd, val as f32);
            }
        }
        9 => {
            // FCCMP / FCCMPE
            if cond_holds(cpu.nzcv, sub) {
                let a = if is_f16 { get_f16(cpu, rn) as f64 } else if is_64_fp { get_f64(cpu, rn) } else { get_f32(cpu, rn) as f64 };
                let b = if is_f16 { get_f16(cpu, rm) as f64 } else if is_64_fp { get_f64(cpu, rm) } else { get_f32(cpu, rm) as f64 };
                cpu.nzcv = if a.is_nan() || b.is_nan() {
                    0b0011u64 << 28
                } else if a == b {
                    0b0110u64 << 28
                } else if a < b {
                    0b1000u64 << 28
                } else {
                    0b0010u64 << 28
                };
            } else {
                cpu.nzcv = ((ra as u64) & 0xF) << 28;
            }
        }
        10 => {
            // FMOV Hd, Wn/Xn
            set_f16_bits(cpu, rd, get_gpr(cpu, rn) as u16);
        }
        _ => {}
    }
}

/// Execute ARMv8.2-A `SDOT` / `UDOT Vd.{2S,4S}, Vn.{8B,16B}, Vm.{8B,16B}`.
pub unsafe extern "sysv64" fn exec_vec_dot(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let vd = (packed & 0x1F) as usize;
    let vn = ((packed >> 8) & 0x1F) as usize;
    let vm = ((packed >> 16) & 0x1F) as usize;
    let is_128 = ((packed >> 24) & 1) != 0;
    let unsigned = ((packed >> 25) & 1) != 0;

    let mut dst_bytes = [0u8; 16];
    dst_bytes[..8].copy_from_slice(&cpu.v[vd][0].to_le_bytes());
    dst_bytes[8..].copy_from_slice(&cpu.v[vd][1].to_le_bytes());
    let mut n_bytes = [0u8; 16];
    n_bytes[..8].copy_from_slice(&cpu.v[vn][0].to_le_bytes());
    n_bytes[8..].copy_from_slice(&cpu.v[vn][1].to_le_bytes());
    let mut m_bytes = [0u8; 16];
    m_bytes[..8].copy_from_slice(&cpu.v[vm][0].to_le_bytes());
    m_bytes[8..].copy_from_slice(&cpu.v[vm][1].to_le_bytes());

    let lanes = if is_128 { 4 } else { 2 };
    let mut out = [0u8; 16];
    for i in 0..lanes {
        let mut acc = u32::from_le_bytes(dst_bytes[i * 4..i * 4 + 4].try_into().unwrap());
        for j in 0..4 {
            let a = n_bytes[i * 4 + j];
            let b = m_bytes[i * 4 + j];
            let prod = if unsigned {
                (a as u32).wrapping_mul(b as u32)
            } else {
                ((a as i8) as i32).wrapping_mul((b as i8) as i32) as u32
            };
            acc = acc.wrapping_add(prod);
        }
        out[i * 4..i * 4 + 4].copy_from_slice(&acc.to_le_bytes());
    }
    cpu.v[vd][0] = u64::from_le_bytes(out[..8].try_into().unwrap());
    cpu.v[vd][1] = if is_128 { u64::from_le_bytes(out[8..].try_into().unwrap()) } else { 0 };
}

/// Execute Advanced SIMD across-lanes ops:
/// 0=ADDV, 1=SADDLV, 2=UADDLV, 3=SMAXV, 4=UMAXV, 5=SMINV, 6=UMINV.
pub unsafe extern "sysv64" fn exec_vec_across(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let vd = (packed & 0x1F) as usize;
    let vn = ((packed >> 8) & 0x1F) as usize;
    let elem_bytes = ((packed >> 16) & 0xF) as usize;
    let is_128 = ((packed >> 24) & 1) != 0;
    let op = ((packed >> 28) & 0xF) as u8;

    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&cpu.v[vn][0].to_le_bytes());
    bytes[8..].copy_from_slice(&cpu.v[vn][1].to_le_bytes());
    let total = if is_128 { 16 } else { 8 };
    let lanes = total / elem_bytes;

    let read_u = |i: usize| -> u64 {
        let o = i * elem_bytes;
        match elem_bytes {
            1 => bytes[o] as u64,
            2 => u16::from_le_bytes([bytes[o], bytes[o + 1]]) as u64,
            _ => u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as u64,
        }
    };
    let read_s = |i: usize| -> i64 {
        let o = i * elem_bytes;
        match elem_bytes {
            1 => (bytes[o] as i8) as i64,
            2 => i16::from_le_bytes([bytes[o], bytes[o + 1]]) as i64,
            _ => i32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as i64,
        }
    };

    let mask = if elem_bytes == 1 { 0xFF } else if elem_bytes == 2 { 0xFFFF } else { 0xFFFF_FFFF };
    let long_mask = if elem_bytes == 1 { 0xFFFF } else if elem_bytes == 2 { 0xFFFF_FFFF } else { u64::MAX };

    let res: u64 = match op {
        0 => {
            let mut sum = 0u64;
            for i in 0..lanes { sum = sum.wrapping_add(read_u(i)); }
            sum & mask
        }
        1 => {
            let mut sum = 0i64;
            for i in 0..lanes { sum = sum.wrapping_add(read_s(i)); }
            (sum as u64) & long_mask
        }
        2 => {
            let mut sum = 0u64;
            for i in 0..lanes { sum = sum.wrapping_add(read_u(i)); }
            sum & long_mask
        }
        3 => {
            let mut best = read_s(0);
            for i in 1..lanes { let v = read_s(i); if v > best { best = v; } }
            (best as u64) & mask
        }
        4 => {
            let mut best = read_u(0);
            for i in 1..lanes { let v = read_u(i); if v > best { best = v; } }
            best & mask
        }
        5 => {
            let mut best = read_s(0);
            for i in 1..lanes { let v = read_s(i); if v < best { best = v; } }
            (best as u64) & mask
        }
        _ => {
            let mut best = read_u(0);
            for i in 1..lanes { let v = read_u(i); if v < best { best = v; } }
            best & mask
        }
    };
    cpu.v[vd][0] = res;
    cpu.v[vd][1] = 0;
}

/// Execute ARM64 NEON vector FP by-element ops: `FMUL` (0), `FMLA` (1), `FMLS` (2), `FMULX` (3).
pub unsafe extern "sysv64" fn exec_vec_fp_elem(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let vd = (packed & 0x1F) as usize;
    let vn = ((packed >> 8) & 0x1F) as usize;
    let vm = ((packed >> 16) & 0x1F) as usize;
    let index = ((packed >> 24) & 0x7) as usize;
    let raw_op = ((packed >> 32) & 0xF) as u8;
    let is_f16 = (raw_op & 0x8) != 0;
    let op = raw_op & 0x7;
    let is_64 = ((packed >> 40) & 1) != 0;
    let is_128 = ((packed >> 41) & 1) != 0;
    let scalar = ((packed >> 42) & 1) != 0;

    if is_f16 {
        let lanes = if scalar { 1 } else if is_128 { 8 } else { 4 };
        let elem_h = ((cpu.v[vm][index >> 2] >> ((index & 3) * 16)) & 0xFFFF) as u16;
        let elem = f16_bits_to_f32(elem_h);
        let mut out = [0u64; 2];
        for i in 0..lanes {
            let a_h = ((cpu.v[vn][i >> 2] >> ((i & 3) * 16)) & 0xFFFF) as u16;
            let d_h = ((cpu.v[vd][i >> 2] >> ((i & 3) * 16)) & 0xFFFF) as u16;
            let a = f16_bits_to_f32(a_h);
            let d = f16_bits_to_f32(d_h);
            let r = match op {
                0 => a * elem,
                1 => d + a * elem,
                2 => d - a * elem,
                _ => {
                    if (a == 0.0 && elem.is_infinite()) || (a.is_infinite() && elem == 0.0) {
                        f32::from_bits(((a.to_bits() ^ elem.to_bits()) & (1u32 << 31)) | 2.0f32.to_bits())
                    } else {
                        a * elem
                    }
                }
            };
            out[i >> 2] |= (f32_to_f16_bits(r) as u64) << ((i & 3) * 16);
        }
        cpu.v[vd] = out;
        return;
    }

    if is_64 {
        let elem = f64::from_bits(cpu.v[vm][index & 1]);
        let lanes = if scalar { 1 } else { 2 };
        let mut out = [0u64; 2];
        for i in 0..lanes {
            let a = f64::from_bits(cpu.v[vn][i]);
            let d = f64::from_bits(cpu.v[vd][i]);
            let r = match op {
                0 => a * elem,
                1 => d + a * elem,
                2 => d - a * elem,
                _ => {
                    if (a == 0.0 && elem.is_infinite()) || (a.is_infinite() && elem == 0.0) {
                        f64::from_bits(((a.to_bits() ^ elem.to_bits()) & (1u64 << 63)) | 2.0f64.to_bits())
                    } else {
                        a * elem
                    }
                }
            };
            out[i] = r.to_bits();
        }
        cpu.v[vd] = out;
    } else {
        let lanes = if scalar { 1 } else if is_128 { 4 } else { 2 };
        let elem_bits = ((cpu.v[vm][index >> 1] >> ((index & 1) * 32)) & 0xFFFF_FFFF) as u32;
        let elem = f32::from_bits(elem_bits);
        let mut out = [0u64; 2];
        for i in 0..lanes {
            let a_bits = ((cpu.v[vn][i >> 1] >> ((i & 1) * 32)) & 0xFFFF_FFFF) as u32;
            let d_bits = ((cpu.v[vd][i >> 1] >> ((i & 1) * 32)) & 0xFFFF_FFFF) as u32;
            let a = f32::from_bits(a_bits);
            let d = f32::from_bits(d_bits);
            let r = match op {
                0 => a * elem,
                1 => d + a * elem,
                2 => d - a * elem,
                _ => {
                    if (a == 0.0 && elem.is_infinite()) || (a.is_infinite() && elem == 0.0) {
                        f32::from_bits(((a.to_bits() ^ elem.to_bits()) & (1u32 << 31)) | 2.0f32.to_bits())
                    } else {
                        a * elem
                    }
                }
            };
            out[i >> 1] |= (r.to_bits() as u64) << ((i & 1) * 32);
        }
        cpu.v[vd] = out;
    }
}

/// Execute ARM64 NEON vector/scalar `FCVTZS` / `FCVTZU` / `SCVTF` / `UCVTF` (integer & fixed-point).
pub unsafe extern "sysv64" fn exec_vec_fp_cvt(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let vd = (packed & 0x1F) as usize;
    let vn = ((packed >> 8) & 0x1F) as usize;
    let is_64 = ((packed >> 16) & 1) != 0;
    let is_128 = ((packed >> 17) & 1) != 0;
    let to_int = ((packed >> 18) & 1) != 0;
    let unsigned = ((packed >> 19) & 1) != 0;
    let scalar = ((packed >> 20) & 1) != 0;
    let is_f16 = ((packed >> 21) & 1) != 0;
    let fbits = ((packed >> 24) & 0xFF) as u64;
    let scale_to_int = if fbits > 0 && fbits <= 64 { f64::from_bits((1023u64 + fbits) << 52) } else { 1.0 };
    let scale_to_fp = if fbits > 0 && fbits <= 64 { f64::from_bits((1023u64 - fbits) << 52) } else { 1.0 };

    if is_f16 {
        let lanes = if scalar { 1 } else if is_128 { 8 } else { 4 };
        let mut out = [0u64; 2];
        for i in 0..lanes {
            let bits = ((cpu.v[vn][i >> 2] >> ((i & 3) * 16)) & 0xFFFF) as u16;
            let res: u16 = if to_int {
                let v = (f16_bits_to_f32(bits) as f64) * scale_to_int;
                if unsigned {
                    if v.is_nan() || v <= 0.0 { 0 } else if v >= 65535.0 { 65535 } else { v as u16 }
                } else {
                    if v.is_nan() { 0 } else if v <= -32768.0 { (-32768i16) as u16 } else if v >= 32767.0 { 32767u16 } else { (v as i16) as u16 }
                }
            } else {
                let v = if unsigned { bits as f64 } else { (bits as i16) as f64 } * scale_to_fp;
                f32_to_f16_bits(v as f32)
            };
            out[i >> 2] |= (res as u64) << ((i & 3) * 16);
        }
        cpu.v[vd] = out;
    } else if is_64 {
        let lanes = if scalar { 1 } else { 2 };
        let mut out = [0u64; 2];
        for i in 0..lanes {
            let bits = cpu.v[vn][i];
            out[i] = if to_int {
                let v = f64::from_bits(bits) * scale_to_int;
                if unsigned { f64_to_u64_sat(v) } else { f64_to_i64_sat(v) as u64 }
            } else {
                let v = (if unsigned { bits as f64 } else { (bits as i64) as f64 }) * scale_to_fp;
                v.to_bits()
            };
        }
        cpu.v[vd] = out;
    } else {
        let lanes = if scalar { 1 } else if is_128 { 4 } else { 2 };
        let mut out = [0u64; 2];
        for i in 0..lanes {
            let bits = ((cpu.v[vn][i >> 1] >> ((i & 1) * 32)) & 0xFFFF_FFFF) as u32;
            let res: u32 = if to_int {
                let v = (f32::from_bits(bits) as f64) * scale_to_int;
                if unsigned { f64_to_u32_sat(v) } else { f64_to_i32_sat(v) as u32 }
            } else {
                let v = ((if unsigned { bits as f64 } else { (bits as i32) as f64 }) * scale_to_fp) as f32;
                v.to_bits()
            };
            out[i >> 1] |= (res as u64) << ((i & 1) * 32);
        }
        cpu.v[vd] = out;
    }
}

#[inline]
fn sqrt_f64(mut x: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        // Use hardware SSE2 `sqrtsd` via memory operand while preserving `xmm0` so it works
        // cleanly on both hard-float hosts and soft-float `x86_64-unknown-uefi` with 0 ABI warnings.
        unsafe {
            core::arch::asm!(
                "sub rsp, 16",
                "movdqu [rsp], xmm0",
                "movsd xmm0, [{p}]",
                "sqrtsd xmm0, xmm0",
                "movsd [{p}], xmm0",
                "movdqu xmm0, [rsp]",
                "add rsp, 16",
                p = in(reg) &mut x,
                options(preserves_flags)
            );
        }
        x
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        if x < 0.0 || x.is_nan() {
            f64::NAN
        } else if x == 0.0 || x.is_infinite() {
            x
        } else {
            let mut y = f64::from_bits((x.to_bits() >> 1) + (0x3FF0_0000_0000_0000u64 >> 1));
            for _ in 0..6 {
                y = 0.5 * (y + x / y);
            }
            y
        }
    }
}

#[inline]
fn frint_f64(x: f64, mode: u8) -> f64 {
    // mode: 0=nearest-even(N/X/I), 1=ceil(P), 2=floor(M), 3=trunc(Z), 4=ties-away(A)
    if !x.is_finite() || x == 0.0 || x >= 4503599627370496.0 || x <= -4503599627370496.0 {
        return x;
    }
    let t = (x as i64) as f64;
    match mode {
        3 => t,
        1 => if x > t { t + 1.0 } else { t },
        2 => if x < t { t - 1.0 } else { t },
        4 => {
            let diff = x - t;
            if diff >= 0.5 { t + 1.0 } else if diff <= -0.5 { t - 1.0 } else { t }
        }
        _ => {
            let diff = x - t;
            if diff > 0.5 {
                t + 1.0
            } else if diff < -0.5 {
                t - 1.0
            } else if diff == 0.5 {
                if ((x as i64) & 1) != 0 { t + 1.0 } else { t }
            } else if diff == -0.5 {
                if ((x as i64) & 1) != 0 { t - 1.0 } else { t }
            } else {
                t
            }
        }
    }
}

#[inline]
pub fn f32_to_f16_bits_sw(val: f32) -> u16 {
    let b = val.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let frac = b & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (frac | 0x80_0000) >> (14 - new_exp);
        return sign | (m as u16);
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

#[inline]
pub fn f32_to_f16_bits_with_isa(val: f32, isa: crate::host_isa::HostIsa) -> u16 {
    if isa.f16c {
        let bits = val.to_bits();
        let out: u32;
        unsafe {
            core::arch::asm!(
                "movd xmm0, {inp:e}",
                // vcvtps2ph xmm0, xmm0, 0 (VEX.128.66.0F3A.W0 1D C0 00)
                ".byte 0xC4, 0xE3, 0x79, 0x1D, 0xC0, 0x00",
                "movd {out:e}, xmm0",
                inp = in(reg) bits,
                out = lateout(reg) out,
                out("xmm0") _,
                options(nomem, nostack, preserves_flags)
            );
        }
        out as u16
    } else {
        f32_to_f16_bits_sw(val)
    }
}

#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    f32_to_f16_bits_with_isa(val, crate::host_isa())
}

#[inline]
pub fn f16_bits_to_f32_sw(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((f & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn f16_bits_to_f32_with_isa(h: u16, isa: crate::host_isa::HostIsa) -> f32 {
    if isa.f16c {
        let inp = h as u32;
        let out: u32;
        unsafe {
            core::arch::asm!(
                "movd xmm0, {inp:e}",
                // vcvtph2ps xmm0, xmm0 (VEX.128.66.0F38.W0 13 C0)
                ".byte 0xC4, 0xE2, 0x79, 0x13, 0xC0",
                "movd {out:e}, xmm0",
                inp = in(reg) inp,
                out = lateout(reg) out,
                out("xmm0") _,
                options(nomem, nostack, preserves_flags)
            );
        }
        f32::from_bits(out)
    } else {
        f16_bits_to_f32_sw(h)
    }
}

#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    f16_bits_to_f32_with_isa(h, crate::host_isa())
}

#[inline]
fn f64_to_int_bits(val: f64, is_64: bool, unsigned: bool) -> u64 {
    match (is_64, unsigned) {
        (true, true) => f64_to_u64_sat(val),
        (true, false) => f64_to_i64_sat(val) as u64,
        (false, true) => f64_to_u32_sat(val) as u64,
        (false, false) => (f64_to_i32_sat(val) as u32) as u64,
    }
}

/// Execute ARM64 NEON vector/scalar FP three-same ops (`FADD`/`FSUB`/`FMUL`/`FDIV`/`FMLA`/`FMLS`/`FMAX*`/`FMIN*`/`FADDP`/`FMAXP`/`FMINP`/`FMAXNMP`/`FMINNMP`/`FABD`/`FMULX`/`FCM*`/`FAC*`/`FRECPS`/`FRSQRTS`) for F16/F32/F64.
pub unsafe extern "sysv64" fn exec_vec_fp_three_same(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let vd = (packed & 0x1F) as usize;
    let vn = ((packed >> 8) & 0x1F) as usize;
    let vm = ((packed >> 16) & 0x1F) as usize;
    let raw_op = ((packed >> 24) & 0xFF) as u8;
    let is_scalar = (raw_op & 0x80) != 0;
    let is_f16 = (raw_op & 0x40) != 0;
    let op = raw_op & 0x3F;
    let is_64 = ((packed >> 32) & 1) != 0;
    let is_128 = ((packed >> 33) & 1) != 0;

    let lanes = if is_scalar {
        1
    } else if is_f16 {
        if is_128 { 8 } else { 4 }
    } else if is_64 {
        2
    } else if is_128 {
        4
    } else {
        2
    };
    let read_f = |reg: usize, idx: usize| -> f64 {
        if is_f16 {
            let word = cpu.v[reg][idx >> 2];
            let h = ((word >> ((idx & 3) * 16)) & 0xFFFF) as u16;
            f16_bits_to_f32(h) as f64
        } else if is_64 {
            f64::from_bits(cpu.v[reg][idx])
        } else {
            f32::from_bits(((cpu.v[reg][idx >> 1] >> ((idx & 1) * 32)) & 0xFFFF_FFFF) as u32) as f64
        }
    };
    let is_pairwise = matches!(op, 12 | 20 | 21 | 22 | 23);
    let mut out = [0u64; 2];
    for i in 0..lanes {
        let (a, b) = if is_pairwise {
            let half = lanes / 2;
            if i < half {
                (read_f(vn, 2 * i), read_f(vn, 2 * i + 1))
            } else {
                let j = i - half;
                (read_f(vm, 2 * j), read_f(vm, 2 * j + 1))
            }
        } else {
            (read_f(vn, i), read_f(vm, i))
        };
        let d = read_f(vd, i);
        let bits: u64 = match op {
            0 | 12 => (a + b).to_bits(),
            1 => (a - b).to_bits(),
            2 => (a * b).to_bits(),
            3 => (a / b).to_bits(),
            4 => (d + a * b).to_bits(),
            5 => (d - a * b).to_bits(),
            6 | 20 => arm_fmax_f64(a, b).to_bits(),
            7 | 21 => arm_fmin_f64(a, b).to_bits(),
            8 | 22 => arm_fmaxnm_f64(a, b).to_bits(),
            9 | 23 => arm_fminnm_f64(a, b).to_bits(),
            10 => {
                let diff = a - b;
                (if diff < 0.0 { -diff } else { diff }).to_bits()
            }
            11 => {
                if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                    ((a.to_bits() ^ b.to_bits()) & (1u64 << 63)) | 2.0f64.to_bits()
                } else {
                    (a * b).to_bits()
                }
            }
            13 => if a == b { !0u64 } else { 0 },
            14 => if a >= b { !0u64 } else { 0 },
            15 => if a > b { !0u64 } else { 0 },
            16 => if a.abs() >= b.abs() { !0u64 } else { 0 },
            18 => (2.0 - a * b).to_bits(),         // FRECPS
            19 => ((3.0 - a * b) * 0.5).to_bits(), // FRSQRTS
            _ => if a.abs() > b.abs() { !0u64 } else { 0 },
        };
        let is_cmp = (13..=17).contains(&op);
        if is_f16 {
            let lane_bits = if is_cmp {
                (bits & 0xFFFF) as u16
            } else {
                f32_to_f16_bits(f64::from_bits(bits) as f32)
            };
            out[i >> 2] |= (lane_bits as u64) << ((i & 3) * 16);
        } else if is_64 {
            out[i] = bits;
        } else {
            let lane_bits = if is_cmp {
                (bits & 0xFFFF_FFFF) as u32
            } else {
                (f64::from_bits(bits) as f32).to_bits()
            };
            out[i >> 1] |= (lane_bits as u64) << ((i & 1) * 32);
        }
    }
    cpu.v[vd] = out;
}

/// Execute ARM64 NEON vector FP two-register misc ops (`FABS`/`FSQRT`/`FCM* #0`/`FRINT*`/`FCVT*S`/`FCVT*U`).
pub unsafe extern "sysv64" fn exec_vec_fp_two_reg(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let vd = (packed & 0x1F) as usize;
    let vn = ((packed >> 8) & 0x1F) as usize;
    let raw_op = ((packed >> 16) & 0xFF) as u8;
    let is_scalar = (raw_op & 0x80) != 0;
    let is_f16 = (raw_op & 0x40) != 0;
    let op = raw_op & 0x3F;
    let is_64 = ((packed >> 24) & 1) != 0;
    let is_128 = ((packed >> 25) & 1) != 0;

    if is_f16 {
        let lanes = if is_scalar { 1 } else if is_128 { 8 } else { 4 };
        let mut out = [0u64; 2];
        for i in 0..lanes {
            let raw_h = ((cpu.v[vn][i >> 2] >> ((i & 3) * 16)) & 0xFFFF) as u16;
            let a = f16_bits_to_f32(raw_h) as f64;
            let lane_h: u16 = match op {
                0 => raw_h & 0x7FFF,                                     // FABS
                32 => raw_h ^ 0x8000,                                    // FNEG
                1 => f32_to_f16_bits(sqrt_f64(a) as f32),                // FSQRT
                2 => if a == 0.0 { 0xFFFF } else { 0 },                  // FCMEQ #0
                3 => if a > 0.0 { 0xFFFF } else { 0 },                   // FCMGT #0
                4 => if a >= 0.0 { 0xFFFF } else { 0 },                  // FCMGE #0
                5 => if a < 0.0 { 0xFFFF } else { 0 },                   // FCMLT #0
                6 => if a <= 0.0 { 0xFFFF } else { 0 },                  // FCMLE #0
                7 | 12 => f32_to_f16_bits(frint_f64(a, 0) as f32),       // FRINTN/X/I
                8 => f32_to_f16_bits(frint_f64(a, 1) as f32),            // FRINTP
                9 => f32_to_f16_bits(frint_f64(a, 2) as f32),            // FRINTM
                10 => f32_to_f16_bits(frint_f64(a, 3) as f32),           // FRINTZ
                11 => f32_to_f16_bits(frint_f64(a, 4) as f32),           // FRINTA
                13 => (f64_to_i32_sat(frint_f64(a, 0)).clamp(-32768, 32767) as i16) as u16,
                14 => f64_to_u32_sat(frint_f64(a, 0)).min(65535) as u16,
                15 => (f64_to_i32_sat(frint_f64(a, 1)).clamp(-32768, 32767) as i16) as u16,
                16 => f64_to_u32_sat(frint_f64(a, 1)).min(65535) as u16,
                17 => (f64_to_i32_sat(frint_f64(a, 2)).clamp(-32768, 32767) as i16) as u16,
                18 => f64_to_u32_sat(frint_f64(a, 2)).min(65535) as u16,
                19 => (f64_to_i32_sat(frint_f64(a, 4)).clamp(-32768, 32767) as i16) as u16,
                20 => f64_to_u32_sat(frint_f64(a, 4)).min(65535) as u16,
                24 => f32_to_f16_bits((1.0 / a) as f32),                 // FRECPE
                25 => f32_to_f16_bits((1.0 / sqrt_f64(a)) as f32),       // FRSQRTE
                26 => (f64_to_i32_sat(a).clamp(-32768, 32767) as i16) as u16, // FCVTZS
                27 => f64_to_u32_sat(a).min(65535) as u16,               // FCVTZU
                33 => f32_to_f16_bits((raw_h as i16) as f32),            // SCVTF
                34 => f32_to_f16_bits(raw_h as f32),                     // UCVTF
                _ => raw_h,
            };
            out[i >> 2] |= (lane_h as u64) << ((i & 3) * 16);
        }
        cpu.v[vd] = out;
        return;
    }

    if op == 21 || op == 22 {
        // FCVTN / FCVTN2 / FCVTXN / FCVTXN2: is_64=true => 2D->2S(lo/hi), is_64=false => 4S->4H(lo/hi)
        let mut out = if is_128 { cpu.v[vd] } else { [0u64; 2] };
        let half_off = if is_128 { 1 } else { 0 };
        if is_64 {
            let lo = (f64::from_bits(cpu.v[vn][0]) as f32).to_bits() as u64;
            let hi = (f64::from_bits(cpu.v[vn][1]) as f32).to_bits() as u64;
            out[half_off] = lo | (hi << 32);
            if !is_128 {
                out[1] = 0;
            }
        } else {
            let mut h = 0u64;
            for i in 0..4 {
                let f = f32::from_bits(((cpu.v[vn][i >> 1] >> ((i & 1) * 32)) & 0xFFFF_FFFF) as u32);
                h |= (f32_to_f16_bits(f) as u64) << (i * 16);
            }
            out[half_off] = h;
            if !is_128 {
                out[1] = 0;
            }
        }
        cpu.v[vd] = out;
        return;
    }
    if op == 23 {
        // FCVTL / FCVTL2: is_64=true => 2S->2D, is_64=false => 4H->4S
        let half_off = if is_128 { 1 } else { 0 };
        let mut out = [0u64; 2];
        if is_64 {
            let src = cpu.v[vn][half_off];
            out[0] = (f32::from_bits((src & 0xFFFF_FFFF) as u32) as f64).to_bits();
            out[1] = (f32::from_bits((src >> 32) as u32) as f64).to_bits();
        } else {
            let src = cpu.v[vn][half_off];
            for i in 0..4 {
                let h = ((src >> (i * 16)) & 0xFFFF) as u16;
                let f = f16_bits_to_f32(h);
                out[i >> 1] |= (f.to_bits() as u64) << ((i & 1) * 32);
            }
        }
        cpu.v[vd] = out;
        return;
    }

    let lanes = if is_scalar { 1 } else if is_64 { 2 } else if is_128 { 4 } else { 2 };
    let mut out = [0u64; 2];
    for i in 0..lanes {
        let a = if is_64 {
            f64::from_bits(cpu.v[vn][i])
        } else {
            f32::from_bits(((cpu.v[vn][i >> 1] >> ((i & 1) * 32)) & 0xFFFF_FFFF) as u32) as f64
        };
        let bits: u64 = match op {
            0 => a.abs().to_bits(),
            1 => sqrt_f64(a).to_bits(),
            2 => if a == 0.0 { !0u64 } else { 0 },
            3 => if a > 0.0 { !0u64 } else { 0 },
            4 => if a >= 0.0 { !0u64 } else { 0 },
            5 => if a < 0.0 { !0u64 } else { 0 },
            6 => if a <= 0.0 { !0u64 } else { 0 },
            7 | 12 => frint_f64(a, 0).to_bits(),
            8 => frint_f64(a, 1).to_bits(),
            9 => frint_f64(a, 2).to_bits(),
            10 => frint_f64(a, 3).to_bits(),
            11 => frint_f64(a, 4).to_bits(),
            13 => f64_to_int_bits(frint_f64(a, 0), is_64, false),
            14 => f64_to_int_bits(frint_f64(a, 0), is_64, true),
            15 => f64_to_int_bits(frint_f64(a, 1), is_64, false),
            16 => f64_to_int_bits(frint_f64(a, 1), is_64, true),
            17 => f64_to_int_bits(frint_f64(a, 2), is_64, false),
            18 => f64_to_int_bits(frint_f64(a, 2), is_64, true),
            19 => f64_to_int_bits(frint_f64(a, 4), is_64, false),
            20 => f64_to_int_bits(frint_f64(a, 4), is_64, true),
            24 => (1.0 / a).to_bits(),
            26 => f64_to_int_bits(a, is_64, false), // FCVTZS
            27 => f64_to_int_bits(a, is_64, true),  // FCVTZU
            28..=31 => {
                let (lo, hi) = if op <= 29 { (-2147483648.0, 2147483647.0) } else { (-9223372036854775808.0, 9223372036854775807.0) };
                if !a.is_finite() || a < lo || a > hi {
                    (if a.is_nan() { a } else { lo }).to_bits()
                } else {
                    frint_f64(a, if (op & 1) == 0 { 3 } else { 0 }).to_bits()
                }
            }
            _ => (1.0 / sqrt_f64(a)).to_bits(),
        };
        if is_64 {
            out[i] = bits;
        } else {
            let lane_bits = if (2..=6).contains(&op)
                || (13..=20).contains(&op)
                || op == 26
                || op == 27
            {
                (bits & 0xFFFF_FFFF) as u32
            } else {
                (f64::from_bits(bits) as f32).to_bits()
            };
            out[i >> 1] |= (lane_bits as u64) << ((i & 1) * 32);
        }
    }
    cpu.v[vd] = out;
}

/// Execute ARM64 NEON scalar `FADDP` (`Sd/Dd`) and vector `FMAXV`/`FMINV`/`FMAXNMV`/`FMINNMV`.
pub unsafe extern "sysv64" fn exec_vec_fp_across(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let vd = (packed & 0x1F) as usize;
    let vn = ((packed >> 8) & 0x1F) as usize;
    let raw_op = ((packed >> 16) & 0xFF) as u8;
    let is_f16 = (raw_op & 0x40) != 0;
    let op = raw_op & 0x3F;
    let is_64 = ((packed >> 24) & 1) != 0;
    let is_128 = ((packed >> 25) & 1) != 0;

    if op == 0 || (5..=8).contains(&op) {
        // Scalar pairwise FADDP (0), FMAXP (5), FMINP (6), FMAXNMP (7), FMINNMP (8)
        let comb = |a: f64, b: f64| -> f64 {
            match op {
                0 => a + b,
                5 => arm_fmax_f64(a, b),
                6 => arm_fmin_f64(a, b),
                7 => arm_fmaxnm_f64(a, b),
                _ => arm_fminnm_f64(a, b),
            }
        };
        if is_64 {
            let res = comb(f64::from_bits(cpu.v[vn][0]), f64::from_bits(cpu.v[vn][1]));
            set_f64(cpu, vd, res);
        } else {
            let a = f32::from_bits((cpu.v[vn][0] & 0xFFFF_FFFF) as u32) as f64;
            let b = f32::from_bits((cpu.v[vn][0] >> 32) as u32) as f64;
            set_f32(cpu, vd, comb(a, b) as f32);
        }
        return;
    }

    if is_f16 {
        let lanes = if is_128 { 8 } else { 4 };
        let mut best = f16_bits_to_f32((cpu.v[vn][0] & 0xFFFF) as u16) as f64;
        for i in 1..lanes {
            let bits = ((cpu.v[vn][i >> 2] >> ((i & 3) * 16)) & 0xFFFF) as u16;
            let v = f16_bits_to_f32(bits) as f64;
            best = match op {
                1 => arm_fmax_f64(best, v),
                2 => arm_fmin_f64(best, v),
                3 => arm_fmaxnm_f64(best, v),
                _ => arm_fminnm_f64(best, v),
            };
        }
        set_f16(cpu, vd, best as f32);
        return;
    }

    let lanes = if is_128 { 4 } else { 2 };
    let mut best = f32::from_bits((cpu.v[vn][0] & 0xFFFF_FFFF) as u32);
    for i in 1..lanes {
        let v = f32::from_bits(((cpu.v[vn][i >> 1] >> ((i & 1) * 32)) & 0xFFFF_FFFF) as u32);
        best = match op {
            1 => arm_fmax_f64(best as f64, v as f64) as f32,
            2 => arm_fmin_f64(best as f64, v as f64) as f32,
            3 => arm_fmaxnm_f64(best as f64, v as f64) as f32,
            _ => arm_fminnm_f64(best as f64, v as f64) as f32,
        };
    }
    set_f32(cpu, vd, best);
}

/// Execute ARM64 NEON integer misc three-same ops (`SABD`/`UABD`, `SABA`/`UABA`, `SQADD`/`UQADD`/`SQSUB`/`UQSUB`, `SQDMULH`/`SQRDMULH`, `PMUL`, `SMAXP`/`UMAXP`/`SMINP`/`UMINP`).
pub unsafe extern "sysv64" fn exec_vec_int_misc(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let vd = (packed & 0x1F) as usize;
    let vn = ((packed >> 8) & 0x1F) as usize;
    let vm = ((packed >> 16) & 0x1F) as usize;
    let op = ((packed >> 24) & 0xFF) as u8;
    let elem_bytes = ((packed >> 32) & 0xFF) as usize;
    let is_128 = ((packed >> 40) & 1) != 0;

    let total_bytes = if is_128 { 16 } else { 8 };
    let lanes = total_bytes / elem_bytes;
    let bits = elem_bytes * 8;
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let sign_bit = 1u64 << (bits - 1);
    let smax = sign_bit - 1;
    let smin = sign_bit; // in two's complement u64, sign-extended later

    let read_u = |reg: usize, idx: usize| -> u64 {
        let byte_off = idx * elem_bytes;
        let word = cpu.v[reg][byte_off >> 3];
        (word >> ((byte_off & 7) * 8)) & mask
    };
    let read_s = |reg: usize, idx: usize| -> i64 {
        let u = read_u(reg, idx);
        let shift = 64 - bits;
        ((u << shift) as i64) >> shift
    };

    let mut out = [0u64; 2];
    for i in 0..lanes {
        let res: u64 = if (11..=14).contains(&op) {
            // Pairwise SMAXP(11)/UMAXP(12)/SMINP(13)/UMINP(14)
            let half = lanes / 2;
            let (src, idx) = if i < half { (vn, 2 * i) } else { (vm, 2 * (i - half)) };
            match op {
                11 => {
                    let a = read_s(src, idx);
                    let b = read_s(src, idx + 1);
                    (if a > b { a } else { b }) as u64
                }
                12 => {
                    let a = read_u(src, idx);
                    let b = read_u(src, idx + 1);
                    if a > b { a } else { b }
                }
                13 => {
                    let a = read_s(src, idx);
                    let b = read_s(src, idx + 1);
                    (if a < b { a } else { b }) as u64
                }
                _ => {
                    let a = read_u(src, idx);
                    let b = read_u(src, idx + 1);
                    if a < b { a } else { b }
                }
            }
        } else {
            match op {
                0 => (read_s(vn, i).abs_diff(read_s(vm, i))) as u64, // SABD
                1 => read_u(vn, i).abs_diff(read_u(vm, i)),          // UABD
                2 => read_u(vd, i).wrapping_add(read_s(vn, i).abs_diff(read_s(vm, i)) as u64), // SABA
                3 => read_u(vd, i).wrapping_add(read_u(vn, i).abs_diff(read_u(vm, i))),        // UABA
                4 | 6 => {
                    // SQADD(4) / SQSUB(6)
                    let a = read_s(vn, i) as i128;
                    let b = read_s(vm, i) as i128;
                    let sum = if op == 4 { a + b } else { a - b };
                    let min_v = -((1i128) << (bits - 1));
                    let max_v = ((1i128) << (bits - 1)) - 1;
                    sum.clamp(min_v, max_v) as u64
                }
                5 | 7 => {
                    // UQADD(5) / UQSUB(7)
                    let a = read_u(vn, i) as u128;
                    let b = read_u(vm, i) as u128;
                    if op == 5 {
                        (a + b).min(mask as u128) as u64
                    } else {
                        a.saturating_sub(b) as u64
                    }
                }
                8 | 9 => {
                    // SQDMULH(8) / SQRDMULH(9) for 16-bit / 32-bit (use i128 to avoid 2*MIN*MIN overflow)
                    let a = read_s(vn, i) as i128;
                    let b = read_s(vm, i) as i128;
                    let mut prod = 2i128 * a * b;
                    if op == 9 {
                        prod += 1i128 << (bits - 1);
                    }
                    let shifted = prod >> bits;
                    let min_v = -((1i128) << (bits - 1));
                    let max_v = ((1i128) << (bits - 1)) - 1;
                    shifted.clamp(min_v, max_v) as i64 as u64
                }
                15 => ((read_s(vn, i) + read_s(vm, i)) >> 1) as u64,                 // SHADD
                16 => (read_u(vn, i) + read_u(vm, i)) >> 1,                          // UHADD
                17 => ((read_s(vn, i) + read_s(vm, i) + 1) >> 1) as u64,             // SRHADD
                18 => (read_u(vn, i) + read_u(vm, i) + 1) >> 1,                      // URHADD
                19 => ((read_s(vn, i) - read_s(vm, i)) >> 1) as u64,                 // SHSUB
                20 => ((read_u(vn, i) as i64 - read_u(vm, i) as i64) >> 1) as u64,     // UHSUB
                21 => read_s(vn, i).max(read_s(vm, i)) as u64,                       // SMAX
                22 => read_u(vn, i).max(read_u(vm, i)),                              // UMAX
                23 => read_s(vn, i).min(read_s(vm, i)) as u64,                       // SMIN
                24 => read_u(vn, i).min(read_u(vm, i)),                              // UMIN
                25 => read_s(vn, i).wrapping_abs() as u64,                           // ABS
                26 => read_s(vn, i).wrapping_neg() as u64,                           // NEG
                27..=32 => {
                    // SRSHL(27)/URSHL(28)/SQSHL(29)/UQSHL(30)/SQRSHL(31)/UQRSHL(32)
                    let sh = (read_s(vm, i) as i8) as i32;
                    let signed = (op & 1) == 1;
                    let round = op == 27 || op == 28 || op == 31 || op == 32;
                    let sat = op >= 29;
                    let min_s = -((1i128) << (bits - 1));
                    let max_s = ((1i128) << (bits - 1)) - 1;
                    if signed {
                        let v = read_s(vn, i) as i128;
                        let out_v: i128 = if sh >= bits as i32 {
                            if sat && v != 0 { if v > 0 { max_s } else { min_s } } else { 0 }
                        } else if sh >= 0 {
                            let s = v << sh;
                            if sat { s.clamp(min_s, max_s) } else { s }
                        } else {
                            let rsh = (-sh) as u32;
                            if rsh >= 127 {
                                if v < 0 && !round { -1 } else { 0 }
                            } else {
                                let base = if round { v + (1i128 << (rsh - 1)) } else { v };
                                let q = base >> rsh;
                                if sat { q.clamp(min_s, max_s) } else { q }
                            }
                        };
                        out_v as u64
                    } else {
                        let v = read_u(vn, i) as u128;
                        let out_v: u128 = if sh >= bits as i32 {
                            if sat && v != 0 { mask as u128 } else { 0 }
                        } else if sh >= 0 {
                            let s = v << sh;
                            if sat { s.min(mask as u128) } else { s }
                        } else {
                            let rsh = (-sh) as u32;
                            if rsh > 127 {
                                0
                            } else if rsh == 127 {
                                0
                            } else {
                                let base = if round { v + (1u128 << (rsh - 1)) } else { v };
                                let q = base >> rsh;
                                if sat { q.min(mask as u128) } else { q }
                            }
                        };
                        out_v as u64
                    }
                }
                33 => {
                    // CLS: count leading sign bits - 1
                    let v = read_s(vn, i);
                    let x = if v < 0 { !read_u(vn, i) } else { read_u(vn, i) } & mask;
                    let lead = (x << (64 - bits)).leading_zeros() as usize;
                    (lead.saturating_sub(1)).min(bits - 1) as u64
                }
                34 => {
                    // CLZ
                    let x = read_u(vn, i) & mask;
                    ((x << (64 - bits)).leading_zeros() as usize).min(bits) as u64
                }
                35 => {
                    // RBIT (8-bit lanes)
                    (read_u(vn, i) as u8).reverse_bits() as u64
                }
                36 => {
                    // SQABS (saturating signed absolute value)
                    let lo = -(sign_bit as i128);
                    let hi = smax as i128;
                    (read_s(vn, i) as i128).abs().clamp(lo, hi) as u64
                }
                37 => {
                    // SQNEG (saturating signed negate)
                    let lo = -(sign_bit as i128);
                    let hi = smax as i128;
                    (-(read_s(vn, i) as i128)).clamp(lo, hi) as u64
                }
                38 => {
                    // SUQADD (signed saturating accumulate of unsigned value: Vd += Vn)
                    let lo = -(sign_bit as i128);
                    let hi = smax as i128;
                    ((read_s(vd, i) as i128) + (read_u(vn, i) as i128)).clamp(lo, hi) as u64
                }
                39 => {
                    // USQADD (unsigned saturating accumulate of signed value: Vd += Vn)
                    ((read_u(vd, i) as i128) + (read_s(vn, i) as i128)).clamp(0, mask as i128) as u64
                }
                _ => {
                    // PMUL (8-bit GF(2) polynomial multiply)
                    let a = read_u(vn, i) as u8;
                    let b = read_u(vm, i) as u8;
                    let mut acc = 0u8;
                    for bit in 0..8 {
                        if ((b >> bit) & 1) != 0 {
                            acc ^= a << bit;
                        }
                    }
                    acc as u64
                }
            }
        };
        let byte_off = i * elem_bytes;
        out[byte_off >> 3] |= (res & mask) << ((byte_off & 7) * 8);
    }
    let _ = (smax, smin);
    cpu.v[vd] = out;
}

/// Execute ARM64 NEON narrowing/widening three-different ops (`ADDHN`/`RADDHN`, `SUBHN`/`RSUBHN`,
/// `SABAL`/`UABAL`, `SABDL`/`UABDL`, `SQDMLAL`, `SQDMLSL`, `SQDMULL`, 8-bit `PMULL`).
pub unsafe extern "sysv64" fn exec_vec_three_diff(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let vd = (packed & 0x1F) as usize;
    let vn = ((packed >> 8) & 0x1F) as usize;
    let vm = ((packed >> 16) & 0x1F) as usize;
    let src_bytes = ((packed >> 24) & 0xFF) as usize;
    let op = ((packed >> 32) & 0xFF) as u8;
    let high = ((packed >> 40) & 1) != 0;
    let signed = ((packed >> 41) & 1) != 0;

    if op == 7 || op == 9 {
        // ADDHN/RADDHN (7) and SUBHN/RSUBHN (9):
        // Inputs are 2*src_bytes wide (16/32/64-bit), outputs are src_bytes wide (8/16/32-bit).
        let dst_bits = src_bytes * 8;
        let in_bytes = src_bytes * 2;
        let in_bits = in_bytes * 8;
        let lanes = 8 / src_bytes;
        let in_mask: u64 = if in_bits == 64 { u64::MAX } else { (1u64 << in_bits) - 1 };
        let out_mask: u64 = (1u64 << dst_bits) - 1;
        let round: u64 = if !signed { 1u64 << (dst_bits - 1) } else { 0 };
        let mut half_val = 0u64;
        for i in 0..lanes {
            let off = i * in_bytes;
            let a = (cpu.v[vn][off >> 3] >> ((off & 7) * 8)) & in_mask;
            let b = (cpu.v[vm][off >> 3] >> ((off & 7) * 8)) & in_mask;
            let sum = if op == 7 {
                a.wrapping_add(b).wrapping_add(round)
            } else {
                a.wrapping_sub(b).wrapping_add(round)
            };
            let res = (sum >> dst_bits) & out_mask;
            half_val |= res << (i * dst_bits);
        }
        if high {
            cpu.v[vd][1] = half_val;
        } else {
            cpu.v[vd] = [half_val, 0];
        }
        return;
    }

    // Widening ops: inputs are src_bytes (1/2/4), outputs are dst_bytes = 2*src_bytes (2/4/8)
    let dst_bytes = src_bytes * 2;
    let src_bits = src_bytes * 8;
    let dst_bits = dst_bytes * 8;
    let lanes = 8 / src_bytes;
    let src_mask = (1u64 << src_bits) - 1;
    let dst_mask = if dst_bits == 64 { u64::MAX } else { (1u64 << dst_bits) - 1 };
    let src_word_n = cpu.v[vn][usize::from(high)];
    let src_word_m = cpu.v[vm][usize::from(high)];
    let smin = -(1i128 << (dst_bits - 1));
    let smax = (1i128 << (dst_bits - 1)) - 1;

    let mut out = [0u64; 2];
    for i in 0..lanes {
        let an_u = (src_word_n >> (i * src_bits)) & src_mask;
        let am_u = (src_word_m >> (i * src_bits)) & src_mask;
        let sh = 64 - src_bits;
        let an_s = (((an_u << sh) as i64) >> sh) as i128;
        let am_s = (((am_u << sh) as i64) >> sh) as i128;
        let dst_off = i * dst_bytes;
        let acc_u = (cpu.v[vd][dst_off >> 3] >> ((dst_off & 7) * 8)) & dst_mask;
        let dsh = 64 - dst_bits;
        let acc_s = (((acc_u << dsh) as i64) >> dsh) as i128;

        let res: u64 = match op {
            8 | 10 => {
                let diff = if signed {
                    (an_s - am_s).unsigned_abs() as u64
                } else {
                    an_u.abs_diff(am_u)
                };
                if op == 8 { acc_u.wrapping_add(diff) } else { diff }
            }
            11 => (acc_s + 2 * an_s * am_s).clamp(smin, smax) as u64, // SQDMLAL
            12 => (acc_s - 2 * an_s * am_s).clamp(smin, smax) as u64, // SQDMLSL
            13 => (2 * an_s * am_s).clamp(smin, smax) as u64,         // SQDMULL
            _ => {
                // 8-bit PMULL -> 16-bit GF(2) product
                let mut prod = 0u16;
                for bit in 0..8 {
                    if ((am_u >> bit) & 1) != 0 {
                        prod ^= (an_u as u16) << bit;
                    }
                }
                prod as u64
            }
        };
        out[dst_off >> 3] |= (res & dst_mask) << ((dst_off & 7) * 8);
    }
    cpu.v[vd] = out;
}

/// Execute ARM64 NEON narrowing right shift (`SHRN`/`RSHRN`/`SQSHRN`/`UQSHRN`/`SQRSHRN`/`UQRSHRN`/`SQSHRUN`/`SQRSHRUN`).
pub unsafe extern "sysv64" fn exec_vec_shrn(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let vd = (packed & 0x1F) as usize;
    let vn = ((packed >> 8) & 0x1F) as usize;
    let dst_bytes = ((packed >> 16) & 0xFF) as usize;
    let shift = ((packed >> 24) & 0xFF) as u32;
    let high = ((packed >> 32) & 1) != 0;
    let round = ((packed >> 33) & 1) != 0;
    let sat_mode = ((packed >> 34) & 0x3) as u8;

    let src_bytes = dst_bytes * 2;
    let lanes = 8 / dst_bytes;
    let src_bits = src_bytes * 8;
    let dst_bits = dst_bytes * 8;
    let src_mask = if src_bits == 64 { u64::MAX } else { (1u64 << src_bits) - 1 };
    let dst_mask = (1u64 << dst_bits) - 1;
    let round_const = if round && shift > 0 { 1i128 << (shift - 1) } else { 0 };

    let mut out_lo = 0u64;
    for i in 0..lanes {
        let byte_off = i * src_bytes;
        let raw = (cpu.v[vn][byte_off >> 3] >> ((byte_off & 7) * 8)) & src_mask;
        let val: u64 = if sat_mode == 2 {
            // unsigned -> unsigned
            let shifted = ((raw as u128) + (round_const as u128)) >> shift;
            shifted.min(dst_mask as u128) as u64
        } else {
            let s = if sat_mode == 0 {
                // SHRN / RSHRN: non-saturating narrowing right shift
                (((raw as u128) + (round_const as u128)) >> shift) as i128
            } else {
                let sh = 64 - src_bits;
                let signed = (((raw << sh) as i64) >> sh) as i128;
                (signed + round_const) >> shift
            };
            match sat_mode {
                0 => (s as u64) & dst_mask,
                1 => {
                    let min_v = -((1i128) << (dst_bits - 1));
                    let max_v = ((1i128) << (dst_bits - 1)) - 1;
                    (s.clamp(min_v, max_v) as u64) & dst_mask
                }
                _ => s.clamp(0, dst_mask as i128) as u64,
            }
        };
        out_lo |= (val & dst_mask) << (i * dst_bits);
    }
    if high {
        cpu.v[vd][1] = out_lo;
    } else {
        cpu.v[vd][0] = out_lo;
        cpu.v[vd][1] = 0;
    }
}

/// Execute ARM64 NEON widening left shift (`SSHLL`/`USHLL`/`SSHLL2`/`USHLL2`).
pub unsafe extern "sysv64" fn exec_vec_shll(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let vd = (packed & 0x1F) as usize;
    let vn = ((packed >> 8) & 0x1F) as usize;
    let src_bytes = ((packed >> 16) & 0xFF) as usize;
    let shift = ((packed >> 24) & 0xFF) as u32;
    let high = ((packed >> 32) & 1) != 0;
    let unsigned = ((packed >> 33) & 1) != 0;

    let dst_bytes = src_bytes * 2;
    let lanes = 8 / src_bytes;
    let src_bits = src_bytes * 8;
    let dst_bits = dst_bytes * 8;
    let src_mask = (1u64 << src_bits) - 1;
    let dst_mask = if dst_bits == 64 { u64::MAX } else { (1u64 << dst_bits) - 1 };
    let src_word = cpu.v[vn][usize::from(high)];

    let mut out = [0u64; 2];
    for i in 0..lanes {
        let raw = (src_word >> (i * src_bits)) & src_mask;
        let ext = if unsigned {
            raw
        } else {
            let sh = 64 - src_bits;
            (((raw << sh) as i64) >> sh) as u64
        };
        let shifted = ext.wrapping_shl(shift) & dst_mask;
        let byte_off = i * dst_bytes;
        out[byte_off >> 3] |= shifted << ((byte_off & 7) * 8);
    }
    cpu.v[vd] = out;
}

/// Execute ARM64 NEON `SSRA`/`USRA`/`SRSHR`/`URSHR`/`SRSRA`/`URSRA`/`SRI`/`SLI`.
pub unsafe extern "sysv64" fn exec_vec_shift_acc(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let vd = (packed & 0x1F) as usize;
    let vn = ((packed >> 8) & 0x1F) as usize;
    let elem_bytes = ((packed >> 16) & 0xFF) as usize;
    let shift = ((packed >> 24) & 0xFF) as u32;
    let op = ((packed >> 32) & 0xFF) as u8;
    let is_128 = ((packed >> 40) & 1) != 0;

    let lanes = (if is_128 { 16 } else { 8 }) / elem_bytes;
    let bits = elem_bytes * 8;
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };

    let read_u = |reg: usize, idx: usize| -> u64 {
        let byte_off = idx * elem_bytes;
        (cpu.v[reg][byte_off >> 3] >> ((byte_off & 7) * 8)) & mask
    };

    let mut out = [0u64; 2];
    for i in 0..lanes {
        let u = read_u(vn, i);
        let d = read_u(vd, i);
        let res: u64 = match op {
            6 => {
                // SRI: insert top (bits - shift) of u into bottom of d
                let keep_mask = if shift >= bits as u32 {
                    mask
                } else {
                    mask << (bits as u32 - shift)
                };
                let ins = if shift >= 64 { 0 } else { u >> shift };
                (d & (keep_mask & mask)) | ins
            }
            7 => {
                // SLI: insert bottom (bits - shift) of u shifted left into d
                let keep_mask = (1u64 << shift) - 1;
                (d & keep_mask) | ((u << shift) & mask)
            }
            _ => {
                let is_unsigned = (op & 1) != 0;
                let is_round = op >= 2 && op <= 5;
                let is_acc = op == 0 || op == 1 || op == 4 || op == 5;
                let shifted: u64 = if is_unsigned {
                    let round_c = if is_round && shift > 0 { 1u128 << (shift - 1) } else { 0 };
                    if shift >= 64 {
                        if is_round && shift == 64 && (u >> 63) != 0 { 1 } else { 0 }
                    } else {
                        (((u as u128) + round_c) >> shift) as u64
                    }
                } else {
                    let sh = 64 - bits;
                    let s = (((u << sh) as i64) >> sh) as i128;
                    let round_c = if is_round && shift > 0 { 1i128 << (shift - 1) } else { 0 };
                    ((s + round_c) >> shift) as u64
                };
                if is_acc { d.wrapping_add(shifted) } else { shifted }
            }
        };
        let byte_off = i * elem_bytes;
        out[byte_off >> 3] |= (res & mask) << ((byte_off & 7) * 8);
    }
    cpu.v[vd] = out;
}

/// Saturating extract narrow: SQXTUN(1) / SQXTN(2) / UQXTN(3), vector and scalar.
pub unsafe extern "sysv64" fn exec_vec_sat_xtn(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let vd = (packed & 0x1F) as usize;
    let vn = ((packed >> 8) & 0x1F) as usize;
    let dst_bytes = ((packed >> 16) & 0xFF) as usize;
    let high = ((packed >> 24) & 1) != 0;
    let mode = ((packed >> 32) & 0xFF) as u8;
    let scalar = ((packed >> 40) & 1) != 0;

    let src_bytes = dst_bytes * 2;
    let src_bits = src_bytes * 8;
    let dst_bits = dst_bytes * 8;
    let src_mask = if src_bits == 64 { u64::MAX } else { (1u64 << src_bits) - 1 };
    let dst_mask = (1u64 << dst_bits) - 1;
    let lanes = if scalar { 1 } else { 8 / dst_bytes };
    let mut out = if high && !scalar { [cpu.v[vd][0], 0] } else { [0u64; 2] };

    for i in 0..lanes {
        let byte_off = i * src_bytes;
        let u = (cpu.v[vn][byte_off >> 3] >> ((byte_off & 7) * 8)) & src_mask;
        let res: u64 = match mode {
            1 => {
                // SQXTUN: signed src -> unsigned saturating dst
                let sh = 64 - src_bits;
                let s = ((u << sh) as i64) >> sh;
                if s < 0 { 0 } else if (s as u64) > dst_mask { dst_mask } else { s as u64 }
            }
            2 => {
                // SQXTN: signed src -> signed saturating dst
                let sh = 64 - src_bits;
                let s = ((u << sh) as i64) >> sh;
                let min_v = -((1i64) << (dst_bits - 1));
                let max_v = ((1i64) << (dst_bits - 1)) - 1;
                (s.clamp(min_v, max_v) as u64) & dst_mask
            }
            _ => {
                // UQXTN: unsigned src -> unsigned saturating dst
                u.min(dst_mask)
            }
        };
        let d_off = if high && !scalar { 8 + i * dst_bytes } else { i * dst_bytes };
        out[d_off >> 3] |= (res & dst_mask) << ((d_off & 7) * 8);
    }
    cpu.v[vd] = out;
}

/// Execute ARM64 NEON integer by-element (`MUL`/`MLA`/`MLS`/`SMULL`/`UMULL`/`SMLAL`/`UMLAL`/`SMLSL`/`UMLSL`/`SQDMULL`/`SQDMLAL`/`SQDMLSL`/`SQDMULH`/`SQRDMULH`/`SQRDMLAH`/`SQRDMLSH`/`SDOT`/`UDOT`).
pub unsafe extern "sysv64" fn exec_vec_int_elem(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let vd = (packed & 0x1F) as usize;
    let vn = ((packed >> 8) & 0x1F) as usize;
    let vm = ((packed >> 16) & 0x1F) as usize;
    let index = ((packed >> 24) & 0x1F) as usize;
    let op = ((packed >> 32) & 0xFF) as u8;
    let elem_bytes = ((packed >> 40) & 0xFF) as usize;
    let is_128 = ((packed >> 48) & 1) != 0;
    let scalar = ((packed >> 49) & 1) != 0;
    let high = ((packed >> 50) & 1) != 0;

    let bits = elem_bytes * 8;
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let read_u = |reg: usize, eb: usize, idx: usize| -> u64 {
        let m = if eb == 8 { u64::MAX } else { (1u64 << (eb * 8)) - 1 };
        let byte_off = idx * eb;
        (cpu.v[reg][byte_off >> 3] >> ((byte_off & 7) * 8)) & m
    };
    let read_s = |reg: usize, eb: usize, idx: usize| -> i64 {
        let u = read_u(reg, eb, idx);
        let sh = 64 - eb * 8;
        ((u << sh) as i64) >> sh
    };

    let mut out = [0u64; 2];
    if op >= 16 {
        let lanes = if is_128 { 4 } else { 2 };
        let unsigned = op == 17;
        for i in 0..lanes {
            let mut acc = read_u(vd, 4, i) as u32 as i64;
            for k in 0..4 {
                let b_idx = index * 4 + k;
                let prod = if unsigned {
                    (read_u(vn, 1, i * 4 + k) as i64) * (read_u(vm, 1, b_idx) as i64)
                } else {
                    (read_s(vn, 1, i * 4 + k)) * (read_s(vm, 1, b_idx))
                };
                acc = acc.wrapping_add(prod);
            }
            out[i >> 1] |= ((acc as u32) as u64) << ((i & 1) * 32);
        }
        cpu.v[vd] = out;
        return;
    }

    if (3..=11).contains(&op) {
        let dst_bytes = elem_bytes * 2;
        let dst_bits = dst_bytes * 8;
        let dst_mask = if dst_bits == 64 { u64::MAX } else { (1u64 << dst_bits) - 1 };
        let lanes = if scalar { 1 } else { 8 / elem_bytes };
        let src_base = if !scalar && high { lanes } else { 0 };
        let b_u = read_u(vm, elem_bytes, index);
        let b_s = read_s(vm, elem_bytes, index);
        let min_s = -((1i128) << (dst_bits - 1));
        let max_s = ((1i128) << (dst_bits - 1)) - 1;
        for i in 0..lanes {
            let a_u = read_u(vn, elem_bytes, src_base + i);
            let a_s = read_s(vn, elem_bytes, src_base + i);
            let d_u = read_u(vd, dst_bytes, i);
            let d_s = read_s(vd, dst_bytes, i);
            let res: u64 = match op {
                3 => (a_s as i128 * b_s as i128) as u64,
                4 => (a_u as u128 * b_u as u128) as u64,
                5 => (d_s as i128 + a_s as i128 * b_s as i128) as u64,
                6 => (d_u as u128 + a_u as u128 * b_u as u128) as u64,
                7 => (d_s as i128 - a_s as i128 * b_s as i128) as u64,
                8 => (d_u as u128).wrapping_sub(a_u as u128 * b_u as u128) as u64,
                9 => (2i128 * a_s as i128 * b_s as i128).clamp(min_s, max_s) as u64,
                10 => (d_s as i128 + 2i128 * a_s as i128 * b_s as i128).clamp(min_s, max_s) as u64,
                _ => (d_s as i128 - 2i128 * a_s as i128 * b_s as i128).clamp(min_s, max_s) as u64,
            };
            let byte_off = i * dst_bytes;
            out[byte_off >> 3] |= (res & dst_mask) << ((byte_off & 7) * 8);
        }
        cpu.v[vd] = out;
        return;
    }

    let lanes = if scalar { 1 } else if is_128 { 16 / elem_bytes } else { 8 / elem_bytes };
    let b_s = read_s(vm, elem_bytes, index);
    let min_s = -((1i64) << (bits - 1));
    let max_s = ((1i64) << (bits - 1)) - 1;
    for i in 0..lanes {
        let a_s = read_s(vn, elem_bytes, i);
        let d_s = read_s(vd, elem_bytes, i);
        let res: u64 = match op {
            0 => a_s.wrapping_mul(b_s) as u64,
            1 => d_s.wrapping_add(a_s.wrapping_mul(b_s)) as u64,
            2 => d_s.wrapping_sub(a_s.wrapping_mul(b_s)) as u64,
            12 | 13 => {
                let mut prod = 2i128 * (a_s as i128) * (b_s as i128);
                if op == 13 { prod += 1i128 << (bits - 1); }
                let sh = prod >> bits;
                sh.clamp(min_s as i128, max_s as i128) as i64 as u64
            }
            14 | 15 => {
                let prod = 2i128 * (a_s as i128) * (b_s as i128) + (1i128 << (bits - 1));
                let mul_res = (prod >> bits).clamp(min_s as i128, max_s as i128) as i64;
                let acc = if op == 14 { d_s + mul_res } else { d_s - mul_res };
                acc.clamp(min_s, max_s) as u64
            }
            _ => 0,
        };
        let byte_off = i * elem_bytes;
        out[byte_off >> 3] |= (res & mask) << ((byte_off & 7) * 8);
    }
    cpu.v[vd] = out;
}
