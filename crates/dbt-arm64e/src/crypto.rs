//! ARMv8-A Crypto Extension helpers (`SHA1*` and `SHA256*`) invoked directly from JIT code.

use crate::cpu::CpuState;

#[inline]
fn to_u32x4(v: [u64; 2]) -> [u32; 4] {
    [
        v[0] as u32,
        (v[0] >> 32) as u32,
        v[1] as u32,
        (v[1] >> 32) as u32,
    ]
}

#[inline]
fn from_u32x4(a: [u32; 4]) -> [u64; 2] {
    [
        (a[0] as u64) | ((a[1] as u64) << 32),
        (a[2] as u64) | ((a[3] as u64) << 32),
    ]
}

#[inline]
fn sha256_sigma0(x: u32) -> u32 {
    x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
}

#[inline]
fn sha256_sigma1(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}

/// Packed argument layout:
/// - bits[7:0]: op (0=SHA1C, 1=SHA1P, 2=SHA1M, 3=SHA1SU0, 4=SHA1H, 5=SHA1SU1,
///                  6=SHA256H, 7=SHA256H2, 8=SHA256SU0, 9=SHA256SU1)
/// - bits[15:8]: vd
/// - bits[23:16]: vn
/// - bits[31:24]: vm
pub unsafe extern "sysv64" fn exec_crypto_sha(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let op = (packed & 0xFF) as u8;
    let vd = ((packed >> 8) & 0x1F) as usize;
    let vn = ((packed >> 16) & 0x1F) as usize;
    let vm = ((packed >> 24) & 0x1F) as usize;

    let d = to_u32x4(cpu.v[vd]);
    let n = to_u32x4(cpu.v[vn]);
    let m = to_u32x4(cpu.v[vm]);

    let res = match op {
        0 | 1 | 2 => {
            // SHA1C (0), SHA1P (1), SHA1M (2)
            let mut x = d;
            let mut y = n[0];
            for e in 0..4 {
                let t = match op {
                    0 => (x[1] & x[2]) | ((!x[1]) & x[3]),
                    1 => x[1] ^ x[2] ^ x[3],
                    _ => (x[1] & x[2]) | (x[1] & x[3]) | (x[2] & x[3]),
                };
                y = y
                    .wrapping_add(x[0].rotate_left(5))
                    .wrapping_add(t)
                    .wrapping_add(m[e]);
                x[1] = x[1].rotate_left(30);
                let next_y = x[3];
                x = [y, x[0], x[1], x[2]];
                y = next_y;
            }
            x
        }
        3 => {
            // SHA1SU0
            [
                d[0] ^ d[2] ^ m[0],
                d[1] ^ d[3] ^ m[1],
                d[2] ^ n[0] ^ m[2],
                d[3] ^ n[1] ^ m[3],
            ]
        }
        4 => {
            // SHA1H (scalar S: zeroes upper 96 bits)
            [n[0].rotate_left(30), 0, 0, 0]
        }
        5 => {
            // SHA1SU1
            let t0 = d[0] ^ n[1];
            let t1 = d[1] ^ n[2];
            let t2 = d[2] ^ n[3];
            let t3 = d[3];
            let r0 = t0.rotate_left(1);
            let r1 = t1.rotate_left(1);
            let r2 = t2.rotate_left(1);
            let r3 = (t3 ^ r0).rotate_left(1);
            [r0, r1, r2, r3]
        }
        6 | 7 => {
            // SHA256H (6):  x = d (a..d), y = n (e..h) -> returns x
            // SHA256H2 (7): x = n (a..d), y = d (e..h) -> returns y
            let (mut x, mut y) = if op == 6 { (d, n) } else { (n, d) };
            for e in 0..4 {
                let ch = (y[0] & y[1]) ^ ((!y[0]) & y[2]);
                let maj = (x[0] & x[1]) ^ (x[0] & x[2]) ^ (x[1] & x[2]);
                let s1 = y[0].rotate_right(6) ^ y[0].rotate_right(11) ^ y[0].rotate_right(25);
                let s0 = x[0].rotate_right(2) ^ x[0].rotate_right(13) ^ x[0].rotate_right(22);
                let t1 = y[3].wrapping_add(s1).wrapping_add(ch).wrapping_add(m[e]);
                let t2 = s0.wrapping_add(maj);
                let next_y = [x[3].wrapping_add(t1), y[0], y[1], y[2]];
                let next_x = [t1.wrapping_add(t2), x[0], x[1], x[2]];
                x = next_x;
                y = next_y;
            }
            if op == 6 { x } else { y }
        }
        8 => {
            // SHA256SU0
            let t = [d[1], d[2], d[3], n[0]];
            [
                d[0].wrapping_add(sha256_sigma0(t[0])),
                d[1].wrapping_add(sha256_sigma0(t[1])),
                d[2].wrapping_add(sha256_sigma0(t[2])),
                d[3].wrapping_add(sha256_sigma0(t[3])),
            ]
        }
        _ => {
            // SHA256SU1 (9)
            let r0 = d[0].wrapping_add(n[1]).wrapping_add(sha256_sigma1(m[2]));
            let r1 = d[1].wrapping_add(n[2]).wrapping_add(sha256_sigma1(m[3]));
            let r2 = d[2].wrapping_add(n[3]).wrapping_add(sha256_sigma1(r0));
            let r3 = d[3].wrapping_add(m[0]).wrapping_add(sha256_sigma1(r1));
            [r0, r1, r2, r3]
        }
    };

    cpu.v[vd] = from_u32x4(res);
}

const AES_SBOX: [u8; 256] = [
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
];

const AES_INV_SBOX: [u8; 256] = [
    0x52,0x09,0x6a,0xd5,0x30,0x36,0xa5,0x38,0xbf,0x40,0xa3,0x9e,0x81,0xf3,0xd7,0xfb,
    0x7c,0xe3,0x39,0x82,0x9b,0x2f,0xff,0x87,0x34,0x8e,0x43,0x44,0xc4,0xde,0xe9,0xcb,
    0x54,0x7b,0x94,0x32,0xa6,0xc2,0x23,0x3d,0xee,0x4c,0x95,0x0b,0x42,0xfa,0xc3,0x4e,
    0x08,0x2e,0xa1,0x66,0x28,0xd9,0x24,0xb2,0x76,0x5b,0xa2,0x49,0x6d,0x8b,0xd1,0x25,
    0x72,0xf8,0xf6,0x64,0x86,0x68,0x98,0x16,0xd4,0xa4,0x5c,0xcc,0x5d,0x65,0xb6,0x92,
    0x6c,0x70,0x48,0x50,0xfd,0xed,0xb9,0xda,0x5e,0x15,0x46,0x57,0xa7,0x8d,0x9d,0x84,
    0x90,0xd8,0xab,0x00,0x8c,0xbc,0xd3,0x0a,0xf7,0xe4,0x58,0x05,0xb8,0xb3,0x45,0x06,
    0xd0,0x2c,0x1e,0x8f,0xca,0x3f,0x0f,0x02,0xc1,0xaf,0xbd,0x03,0x01,0x13,0x8a,0x6b,
    0x3a,0x91,0x11,0x41,0x4f,0x67,0xdc,0xea,0x97,0xf2,0xcf,0xce,0xf0,0xb4,0xe6,0x73,
    0x96,0xac,0x74,0x22,0xe7,0xad,0x35,0x85,0xe2,0xf9,0x37,0xe8,0x1c,0x75,0xdf,0x6e,
    0x47,0xf1,0x1a,0x71,0x1d,0x29,0xc5,0x89,0x6f,0xb7,0x62,0x0e,0xaa,0x18,0xbe,0x1b,
    0xfc,0x56,0x3e,0x4b,0xc6,0xd2,0x79,0x20,0x9a,0xdb,0xc0,0xfe,0x78,0xcd,0x5a,0xf4,
    0x1f,0xdd,0xa8,0x33,0x88,0x07,0xc7,0x31,0xb1,0x12,0x10,0x59,0x27,0x80,0xec,0x5f,
    0x60,0x51,0x7f,0xa9,0x19,0xb5,0x4a,0x0d,0x2d,0xe5,0x7a,0x9f,0x93,0xc9,0x9c,0xef,
    0xa0,0xe0,0x3b,0x4d,0xae,0x2a,0xf5,0xb0,0xc8,0xeb,0xbb,0x3c,0x83,0x53,0x99,0x61,
    0x17,0x2b,0x04,0x7e,0xba,0x77,0xd6,0x26,0xe1,0x69,0x14,0x63,0x55,0x21,0x0c,0x7d,
];

#[inline]
fn to_u8x16(v: [u64; 2]) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&v[0].to_le_bytes());
    out[8..].copy_from_slice(&v[1].to_le_bytes());
    out
}

#[inline]
fn from_u8x16(b: [u8; 16]) -> [u64; 2] {
    [
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
    ]
}

#[inline]
fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        if (b & 1) != 0 {
            p ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= 0x1B;
        }
        b >>= 1;
    }
    p
}

/// ARMv8 AES (`AESE`=0, `AESD`=1, `AESMC`=2, `AESIMC`=3) and `PMULL`/`PMULL2` (4/5).
pub unsafe extern "sysv64" fn exec_crypto_aes(cpu: *mut CpuState, packed: u64) {
    let cpu = unsafe { &mut *cpu };
    let op = (packed & 0xFF) as u8;
    let vd = ((packed >> 8) & 0x1F) as usize;
    let vn = ((packed >> 16) & 0x1F) as usize;
    let vm = ((packed >> 24) & 0x1F) as usize;

    match op {
        0 => {
            // AESE: AddRoundKey(Vd ^ Vn) -> ShiftRows -> SubBytes
            let d = to_u8x16(cpu.v[vd]);
            let n = to_u8x16(cpu.v[vn]);
            let mut s = [0u8; 16];
            for i in 0..16 {
                s[i] = d[i] ^ n[i];
            }
            const SR: [usize; 16] = [0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11];
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = AES_SBOX[s[SR[i]] as usize];
            }
            cpu.v[vd] = from_u8x16(out);
        }
        1 => {
            // AESD: AddRoundKey(Vd ^ Vn) -> InvShiftRows -> InvSubBytes
            let d = to_u8x16(cpu.v[vd]);
            let n = to_u8x16(cpu.v[vn]);
            let mut s = [0u8; 16];
            for i in 0..16 {
                s[i] = d[i] ^ n[i];
            }
            const ISR: [usize; 16] = [0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3];
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = AES_INV_SBOX[s[ISR[i]] as usize];
            }
            cpu.v[vd] = from_u8x16(out);
        }
        2 => {
            // AESMC: MixColumns(Vn) -> Vd
            let s = to_u8x16(cpu.v[vn]);
            let mut out = [0u8; 16];
            for c in 0..4 {
                let i = c * 4;
                let (s0, s1, s2, s3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                out[i] = gf_mul(2, s0) ^ gf_mul(3, s1) ^ s2 ^ s3;
                out[i + 1] = s0 ^ gf_mul(2, s1) ^ gf_mul(3, s2) ^ s3;
                out[i + 2] = s0 ^ s1 ^ gf_mul(2, s2) ^ gf_mul(3, s3);
                out[i + 3] = gf_mul(3, s0) ^ s1 ^ s2 ^ gf_mul(2, s3);
            }
            cpu.v[vd] = from_u8x16(out);
        }
        3 => {
            // AESIMC: InvMixColumns(Vn) -> Vd
            let s = to_u8x16(cpu.v[vn]);
            let mut out = [0u8; 16];
            for c in 0..4 {
                let i = c * 4;
                let (s0, s1, s2, s3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                out[i] = gf_mul(0x0E, s0) ^ gf_mul(0x0B, s1) ^ gf_mul(0x0D, s2) ^ gf_mul(0x09, s3);
                out[i + 1] = gf_mul(0x09, s0) ^ gf_mul(0x0E, s1) ^ gf_mul(0x0B, s2) ^ gf_mul(0x0D, s3);
                out[i + 2] = gf_mul(0x0D, s0) ^ gf_mul(0x09, s1) ^ gf_mul(0x0E, s2) ^ gf_mul(0x0B, s3);
                out[i + 3] = gf_mul(0x0B, s0) ^ gf_mul(0x0D, s1) ^ gf_mul(0x09, s2) ^ gf_mul(0x0E, s3);
            }
            cpu.v[vd] = from_u8x16(out);
        }
        _ => {
            // PMULL (4, low 64-bit) / PMULL2 (5, high 64-bit): 64x64 -> 128-bit carry-less multiply
            let idx = if op == 5 { 1 } else { 0 };
            let a = cpu.v[vn][idx] as u128;
            let b = cpu.v[vm][idx];
            let mut res: u128 = 0;
            for bit in 0..64 {
                if ((b >> bit) & 1) != 0 {
                    res ^= a << bit;
                }
            }
            cpu.v[vd] = [res as u64, (res >> 64) as u64];
        }
    }
}
