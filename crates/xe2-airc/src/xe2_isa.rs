//! Native (uncompacted) Xe2. GRFs are 64 bytes. Golden instruction words
//! checked with Intel Graphics Assembler 1.1, -p=XE2, no auto-dependencies.
use core::fmt;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inst(pub [u32; 4]);
#[derive(Clone, Copy)]
pub enum Width {
    Simd8 = 3,
    Simd16 = 4,
}
#[derive(Clone, Copy)]
pub enum Type {
    Ub = 0,
    Uw = 1,
    Ud = 2,
    F = 10,
}
#[derive(Clone, Copy)]
pub enum Alu {
    Add = 0x40,
    Mul = 0x41,
    Sel = 0x62,
    And = 0x65,
    Or = 0x66,
    Shr = 0x68,
    Shl = 0x69,
    Cmp = 0x70,
}
pub const DEP: u32 = 9 << 8; // A@1
fn reg(r: u8) -> u32 {
    (r as u32) << 8
}
impl Inst {
    pub fn swsb(mut self, bits: u8) -> Self {
        self.0[0] = (self.0[0] & !0xff00) | reg(bits);
        self
    }
    pub fn mov(d: u8, a: u8, t: Type, w: Width) -> Self {
        Self([
            ((w as u32) << 18) | 0x61,
            (reg(d) << 16) | 0x50000 | (t as u32) * 0x110,
            0x100004 | reg(a),
            0,
        ])
    }
    pub fn imm(d: u8, bits: u32, t: Type, w: Width) -> Self {
        let mut i = Self::mov(d, 0, t, w);
        i.0[1] |= 1 << 14;
        i.0[2] = 0;
        i.0[3] = bits;
        i
    }
    pub fn binary(op: Alu, d: u8, a: u8, b: u8, t: Type, w: Width) -> Self {
        let mut i = Self::mov(d, a, t, w);
        i.0[0] = ((w as u32) << 18) | op as u32;
        i.0[2] |= (t as u32) << 24;
        i.0[3] = 0x100004 | reg(b);
        i
    }
    pub fn mad(d: u8, a: u8, b: u8, c: u8) -> Self {
        Self([
            0x10005b,
            0x402a8 | (reg(d) << 16),
            0x020a0004 | reg(a),
            0x050004 | reg(b) | (reg(c) << 16),
        ])
    }
    pub const NOP: Self = Self([0x60, 0, 0, 0]);
    pub const SYNC: Self = Self([1 | DEP, 0x10000, 0, 0]);
    pub const RT: Self = Self([0x0010c131, 4, 0x50007024, 0x00c40000]); // desc 08031000, r112:4, last RT
    pub const URB: Self = Self([0x0010c131, 4, 0x6a08700c, 0x00146084]); // store.urb.d32x16.a32
    pub fn sample(d: u8, uv: u8, slot: u8, load: bool) -> Self {
        Self([
            0x10c031,
            (reg(d) << 16) | 0x240000,
            0x20000014 | reg(uv) | ((slot as u32 + 1) << 17),
            if load { 0x9c0000 } else { 0x800000 },
        ])
    }
    pub fn eot(self) -> bool {
        self.0[0] & 127 == 0x31 && self.0[1] & 4 != 0
    }
}
impl fmt::Display for Inst {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [a, b, c, d] = self.0;
        let name = match a & 127 {
            0x60 => "nop",
            1 => "sync.nop",
            0x61 => "mov",
            0x40 => "add",
            0x41 => "mul",
            0x5b => "mad",
            0x62 => "sel",
            0x70 => "cmp",
            0x65 => "and",
            0x66 => "or",
            0x68 => "shr",
            0x69 => "shl",
            0x38 => "math.inv",
            0x31 => match c >> 28 {
                5 => "send.rc",
                6 => "send.urb",
                2 => "send.smpl",
                _ => "send",
            },
            _ => "unknown",
        };
        write!(f, "{} ({}) r{} ", name, 1 << ((a >> 18) & 7), b >> 24)?;
        if b & 0x4000 != 0 {
            write!(f, "{d:#x}")?
        } else {
            write!(f, "r{}", (c >> 8) & 255)?;
            if !matches!(a & 127, 1 | 0x60 | 0x61 | 0x31 | 0x38) {
                write!(f, " r{}", (d >> 8) & 255)?;
                if a & 127 == 0x5b {
                    write!(f, " r{}", d >> 24)?
                }
            }
        }
        write!(
            f,
            " swsb={:#x}{}",
            (a >> 8) & 255,
            if self.eot() { " EOT" } else { "" }
        )
    }
}

#[cfg(test)]
mod payload_tests {
    use super::*;
    #[test]
    fn simd16_send_payloads() {
        // Native Xe2 send source base and length are encoded together.
        // A SIMD16 dword vector occupies one full 64-byte GRF.
        let src = |dw: u32| ((dw >> 8) & 255, (dw >> 3) & 31);
        assert_eq!(src(Inst::RT.0[2]), (112, 4));
        assert_eq!(src(Inst::URB.0[2]), (112, 1));
        assert_eq!(src(Inst::URB.0[3]), (96, 16));
        for i in [Inst::RT, Inst::URB] {
            assert!(i.eot());
            assert_eq!((i.0[0] >> 18) & 7, 4)
        }
        let vs = crate::builtin_passthrough_vs().unwrap();
        assert_eq!(&vs.bytes[4..8], &0x70050220u32.to_le_bytes());
        let ps = crate::builtin_solid_ps([1., 0., 1., 1.]).unwrap();
        for c in 0..4 {
            assert_eq!(ps.bytes[16 * (4 + c) + 7], 112 + c as u8)
        }
        assert_eq!(
            &ps.bytes[ps.len - 32..ps.len - 28],
            &Inst::SYNC.0[0].to_le_bytes()
        );
    }
}
