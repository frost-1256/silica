//! SIMD16, structure-of-arrays payload. r16..95 are SSA temporaries.
//! r96..111 are reserved for VUE writes, r112..115 for fragment output.
use crate::{
    Error::{self, *},
    ir::*,
    xe2_isa::{Type::F, Width::Simd16, *},
};
#[repr(C, align(64))]
pub struct KernelBlob {
    pub bytes: [u8; 4096],
    pub len: usize,
    pub grfs: u8,
    pub simd: u8,
    pub textures: u16,
    pub stage: Stage,
    pub uniforms: u16,
}
impl KernelBlob {
    fn emit(&mut self, i: Inst) -> Result<(), Error> {
        let dst = self
            .bytes
            .get_mut(self.len..self.len + 16)
            .ok_or(Capacity)?;
        for (d, w) in dst.chunks_exact_mut(4).zip(i.0) {
            d.copy_from_slice(&w.to_le_bytes())
        }
        self.len += 16;
        Ok(())
    }
    pub fn valid_eot(&self) -> bool {
        let expected = match self.stage {
            Stage::Vertex => Inst::URB,
            Stage::Fragment => Inst::RT,
        };
        self.simd == 16
            && self.grfs >= 116
            && self.len >= 16
            && self.len <= 4096
            && self.len % 16 == 0
            && self.bytes[self.len - 16..self.len]
                .chunks_exact(4)
                .zip(expected.0)
                .all(|(a, b)| a == b.to_le_bytes())
    }
}
pub fn compile_ir(ir: &ShaderIr) -> Result<KernelBlob, Error> {
    use Op::*;
    let out = ir.output.ok_or(Invalid)? as usize;
    if out >= ir.ops().len() {
        return Err(Invalid);
    }
    if ir.ops().len() > 20 {
        return Err(Capacity);
    }
    let mut k = KernelBlob {
        bytes: [0; 4096],
        len: 0,
        simd: 16,
        grfs: 128,
        stage: ir.stage,
        textures: ir.textures,
        uniforms: ir.uniforms,
    };
    let mov = |d, s| Inst::mov(d, s, F, Simd16).swsb(9);
    let base = |i: u8| 16 + i * 4;
    if ir.stage == Stage::Vertex {
        if ir.ops() != [Input(0)] {
            return Err(Unsupported);
        }
        // r1 handles, r2..5 XYZW, r6..9 color, r10..13 UV. VUE header then position and varyings.
        // Preserve the entire integer address, including bit patterns that
        // floating-point moves could treat as denormals or NaNs.
        k.emit(Inst::mov(112, 1, Type::Ud, Simd16).swsb(9))?;
        for i in 0..16 {
            k.emit(if i < 4 {
                Inst::imm(96 + i, 0, F, Simd16)
            } else {
                mov(96 + i, i - 2)
            })?
        }
        k.emit(Inst::SYNC)?;
        k.emit(Inst::URB)?;
        return Ok(k);
    }
    for (i, &op) in ir.ops().iter().enumerate() {
        let dst = base(i as u8);
        if let Sample(s, u) | Read(s, u) = op {
            k.emit(Inst::SYNC)?;
            k.emit(Inst::sample(dst, base(u), s, matches!(op, Read(..))))?;
            k.emit(Inst::SYNC.swsb(0x80))?;
            continue;
        }
        for j in 0..4u8 {
            let d = dst + j;
            let src = |i| base(i) + j;
            let alu = |op, a, b| Inst::binary(op, d, a, b, F, Simd16).swsb(9);
            let inst = match op {
                Constant(c) => Inst::imm(d, c[j as usize], F, Simd16),
                Uniform(s) if s < 2 => mov(d, 8 + s * 4 + j),
                Input(s) if s < 2 => {
                    // Xe2 normal dispatch packs five (base, delta1, delta2)
                    // triples per 64-byte GRF. U shares r3 with the color,
                    // V starts r4. The last dword of each GRF is padding.
                    let channel = 4 * s + j;
                    let coeff = 3 + channel / 5;
                    let base = u32::from(channel % 5) * 3;
                    let mut first = Inst::mad(d, coeff, 1, coeff).swsb(9);
                    first.0[1] &= !8;
                    first.0[2] |= base << 4;
                    first.0[3] = (first.0[3] & !0x10000) | ((base + 1) << 20);
                    k.emit(first)?;
                    let mut second = Inst::mad(d, d, 2, coeff).swsb(9);
                    second.0[3] = (second.0[3] & !0x10000) | ((base + 2) << 20);
                    second
                }
                Add(a, b) => alu(Alu::Add, src(a), src(b)),
                Sub(a, b) => {
                    let mut i = alu(Alu::Add, src(a), src(b));
                    i.0[3] |= 1 << 25;
                    i
                }
                Mul(a, b) => alu(Alu::Mul, src(a), src(b)),
                Div(a, b) => {
                    k.emit(Inst::SYNC)?;
                    let mut inv = mov(d, src(b));
                    inv.0[0] = 0x10c238;
                    inv.0[2] |= 1 << 28;
                    k.emit(inv)?;
                    k.emit(Inst::SYNC.swsb(0x82))?;
                    alu(Alu::Mul, src(a), d)
                }
                Fma(a, b, c) => Inst::mad(d, src(c), src(a), src(b)).swsb(9),
                Compare(a, b, p) => {
                    let mut i = alu(Alu::Cmp, src(a), src(b));
                    i.0[2] |= match p {
                        1 => 1,
                        2 => 3,
                        3 => 4,
                        4 => 5,
                        5 => 6,
                        14 => 2,
                        _ => return Err(Unsupported),
                    } << 28;
                    i
                }
                Select(c, a, b) => {
                    let mut test =
                        Inst::binary(Alu::Cmp, d, src(c), src(c), Type::Ud, Simd16).swsb(9);
                    test.0[2] |= 2 << 28;
                    test.0[1] |= 1 << 15;
                    test.0[3] = 0;
                    k.emit(test)?;
                    let mut i = alu(Alu::Sel, src(a), src(b));
                    i.0[0] |= 1 << 26;
                    i
                }
                Saturate(a) => {
                    let mut i = mov(d, src(a));
                    i.0[1] |= 4;
                    i
                }
                Clamp(a, b, c) => {
                    let mut lo = alu(Alu::Sel, src(a), src(b));
                    lo.0[2] |= 4 << 28;
                    k.emit(lo)?;
                    let mut hi = alu(Alu::Sel, d, src(c));
                    hi.0[2] |= 5 << 28;
                    hi
                }
                Extract(a, x) => mov(d, base(a) + x),
                Insert(a, b, x) => mov(d, if j == x { base(b) } else { src(a) }),
                Shuffle(a, b, m) => {
                    let x = m[j as usize];
                    mov(d, base(if x < 4 { a } else { b }) + x % 4)
                }
                _ => return Err(Unsupported),
            };
            k.emit(inst)?;
        }
    }
    for j in 0..4 {
        k.emit(mov(112 + j, base(out as u8) + j))?
    }
    k.emit(Inst::SYNC)?;
    k.emit(Inst::RT)?;
    Ok(k)
}
