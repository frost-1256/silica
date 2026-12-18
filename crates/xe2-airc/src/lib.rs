#![no_std]
pub mod bitcode;
pub mod codegen;
pub mod ir;
pub mod mtlb;
pub mod xe2_isa;
pub use codegen::{KernelBlob, compile_ir};
pub use ir::{ShaderIr, Stage};
#[derive(Debug, PartialEq, Eq, Copy, Clone)]
pub enum Error {
    Truncated,
    Invalid,
    Unsupported,
    Capacity,
}
pub fn compile_mtlb(bytes: &[u8]) -> Result<KernelBlob, Error> {
    let f = mtlb::Library::parse(bytes)?.function(0)?;
    compile_air_bitcode(f.bitcode, f.stage)
}
pub fn compile_air_bitcode(bytes: &[u8], stage: Stage) -> Result<KernelBlob, Error> {
    compile_ir(&bitcode::lower(bytes, stage)?)
}
pub fn builtin_solid_ps(color: [f32; 4]) -> Result<KernelBlob, Error> {
    compile_ir(&ShaderIr::solid(color))
}
pub fn builtin_textured_ps() -> Result<KernelBlob, Error> {
    compile_ir(&ShaderIr::textured())
}
/// VUE slots 2 and 3 are RGBA and normalized UV. The monitor repeats
/// the same premultiplied color at every vertex for a uniform solid.
pub fn builtin_solid_color_ps() -> Result<KernelBlob, Error> {
    compile_ir(&ShaderIr::gradient())
}
/// The original texture kernel already multiplies the sample by Input(0).
pub fn builtin_textured_tinted_ps() -> Result<KernelBlob, Error> {
    builtin_textured_ps()
}
/// Replicate A8 coverage across all components before applying the
/// premultiplied text color. Zero coverage leaves the destination intact.
pub fn builtin_a8_glyph_ps() -> Result<KernelBlob, Error> {
    use ir::Op;
    let mut ir = ShaderIr::gradient();
    let uv = ir.push(Op::Input(1))?;
    let sample = ir.push(Op::Sample(0, uv))?;
    let mask = ir.push(Op::Extract(sample, 3))?;
    ir.output = Some(ir.push(Op::Mul(mask, 0))?);
    compile_ir(&ir)
}
/// Diagnostic BTI 1 read, bypassing tint. Fixed UV also bypasses SBE.
pub fn diagnostic_sample_ps(fixed: bool) -> Result<KernelBlob, Error> {
    use ir::Op;
    let mut ir = ShaderIr::new(Stage::Fragment);
    let uv = ir.push(if fixed {
        Op::Constant([1.5f32 / 61., 2.5 / 59., 0., 1.].map(f32::to_bits))
    } else {
        Op::Input(1)
    })?;
    ir.output = Some(ir.push(Op::Sample(0, uv))?);
    compile_ir(&ir)
}
pub fn builtin_passthrough_vs() -> Result<KernelBlob, Error> {
    compile_ir(&ShaderIr::vertex())
}
/// LLVM fixture regenerated with llvm-as 23.1.6 fixtures/solid.ll -o fixtures/solid.bc.
pub fn self_test() -> Result<KernelBlob, Error> {
    let bc = include_bytes!("../fixtures/solid.bc");
    let mut b = [0u8; 160 + include_bytes!("../fixtures/solid.bc").len()];
    let len = b.len();
    b[..4].copy_from_slice(b"MTLB");
    for (i, v) in [
        (4, 0x28001),
        (16, len),
        (24, 88),
        (32, 57),
        (40, 149),
        (48, 0),
        (56, 149),
        (64, 0),
        (72, 160),
        (80, bc.len()),
        (88, 1),
        (92, 57),
    ] {
        b[i..i + 4].copy_from_slice(&(v as u32).to_le_bytes())
    }
    b[96..115].copy_from_slice(b"NAME\x06\0solid\0TYPE\x01\0\x01");
    b[115..121].copy_from_slice(b"OFFT\x18\0");
    b[145..149].copy_from_slice(b"ENDT");
    b[160..].copy_from_slice(bc);
    compile_mtlb(&b)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn e2e() {
        let k = self_test().unwrap();
        assert!(k.valid_eot());
        assert_eq!(k.bytes[..4], 0x100061u32.to_le_bytes());
    }
}
#[cfg(test)]
extern crate std;
#[cfg(test)]
mod coverage {
    use super::*;
    use ir::Op;
    use std::format;
    use xe2_isa::*;
    #[test]
    fn wrapper_and_raw() {
        let wrapper = include_bytes!("../fixtures/solid.bc");
        let raw = mtlb::unwrap_bc(wrapper).unwrap();
        assert!(raw.starts_with(b"BC\xc0\xde"));
        assert_eq!(
            bitcode::lower(raw, Stage::Fragment).unwrap().ops(),
            &[Op::Constant([0x3f800000, 0, 0x3f800000, 0x3f800000])]
        );
        for len in 0..raw.len() {
            assert!(bitcode::lower(&raw[..len], Stage::Fragment).is_err() || len >= raw.len() - 64);
        }
    }
    #[test]
    fn real_ssa_and_intrinsic() {
        let ir = bitcode::lower(include_bytes!("../fixtures/mix.bc"), Stage::Fragment).unwrap();
        assert_eq!(
            ir.ops(),
            &[
                Op::Input(0),
                Op::Input(1),
                Op::Add(0, 1),
                Op::Mul(0, 1),
                Op::Fma(2, 3, 0)
            ]
        );
        assert_eq!(ir.output, Some(4));
        assert!(compile_ir(&ir).unwrap().valid_eot());
    }
    #[test]
    fn malformed_containers() {
        for len in 0..88 {
            assert!(mtlb::Library::parse(&[0; 88][..len]).is_err())
        }
        let mut b = [0xffu8; 88];
        b[..4].copy_from_slice(b"MTLB");
        b[16..24].copy_from_slice(&88u64.to_le_bytes());
        assert!(mtlb::Library::parse(&b).is_err());
        assert!(
            mtlb::unwrap_bc(&[
                0xde, 0xc0, 0x17, 0x0b, 0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 1, 0, 0, 0
            ])
            .is_err()
        );
    }
    #[test]
    fn reject_bad_ssa() {
        let mut ir = ShaderIr::new(Stage::Fragment);
        assert_eq!(ir.push(Op::Add(0, 0)), Err(Error::Invalid));
        for _ in 0..64 {
            ir.push(Op::Constant([0; 4])).unwrap();
        }
        assert_eq!(ir.push(Op::Input(0)), Err(Error::Capacity));
        ir.output = Some(63);
        assert!(matches!(compile_ir(&ir), Err(Error::Capacity)))
    }
    #[test]
    fn iga_golden_words() {
        use Type::*;
        use Width::*;
        assert_eq!(
            Inst::imm(12, 1f32.to_bits(), F, Simd16).0,
            [0x100061, 0x0c054aa0, 0, 0x3f800000]
        );
        assert_eq!(
            Inst::mov(13, 4, Ud, Simd8).0,
            [0xc0061, 0x0d050220, 0x00100404, 0]
        );
        assert_eq!(
            Inst::binary(Alu::Mul, 12, 4, 6, F, Simd16).0,
            [0x100041, 0xc050aa0, 0xa100404, 0x100604]
        );
        assert_eq!(
            Inst::mad(12, 4, 6, 8).0,
            [0x10005b, 0xc0402a8, 0x020a0404, 0x08050604]
        );
        assert_eq!(
            Inst::sample(16, 8, 0, false).0,
            [0x10c031, 0x10240000, 0x20020814, 0x800000]
        );
        assert!(format!("{}", Inst::RT).contains("send.rc"));
        assert!(format!("{}", Inst::RT).ends_with("EOT"));
        assert!(!Inst::SYNC.eot());
        assert!(Inst::URB.eot())
    }
    #[test]
    fn kernels() {
        for k in [
            builtin_solid_ps([1.; 4]),
            builtin_passthrough_vs(),
            builtin_textured_ps(),
            compile_ir(&ShaderIr::gradient()),
        ] {
            let mut k = k.unwrap();
            assert!(k.valid_eot());
            assert_eq!(k.len % 16, 0);
            assert_eq!(k.bytes.as_ptr() as usize % 64, 0);
            k.bytes[k.len - 1] ^= 1;
            assert!(!k.valid_eot());
        }
    }
    #[test]
    fn vector_ops() {
        let mut ir = ShaderIr::solid([0.5; 4]);
        for op in [
            Op::Uniform(0),
            Op::Sub(0, 1),
            Op::Div(2, 1),
            Op::Saturate(3),
            Op::Clamp(0, 1, 2),
            Op::Compare(0, 1, 4),
            Op::Select(6, 0, 1),
            Op::Extract(7, 3),
            Op::Insert(7, 8, 0),
            Op::Shuffle(8, 9, [7, 6, 1, 0]),
        ] {
            ir.output = Some(ir.push(op).unwrap())
        }
        assert!(compile_ir(&ir).unwrap().valid_eot())
    }
}

#[cfg(test)]
#[test]
fn compositor_iga_goldens() {
    // Intel iga64 -p=XE2 -d followed by -a, byte-identical round trips.
    for (kernel, golden) in [
        (
            builtin_solid_color_ps(),
            &include_bytes!("../fixtures/color.bin")[..],
        ),
        (
            builtin_textured_tinted_ps(),
            &include_bytes!("../fixtures/tint.bin")[..],
        ),
        (
            builtin_a8_glyph_ps(),
            &include_bytes!("../fixtures/glyph.bin")[..],
        ),
    ] {
        let k = kernel.unwrap();
        assert!(k.valid_eot());
        assert_eq!(&k.bytes[..k.len], golden);
    }
}

#[cfg(test)]
#[test]
fn xe2_setup_triples() {
    let k = builtin_textured_tinted_ps().unwrap();
    let word = |inst: usize, dw: usize| {
        let i = 16 * inst + 4 * dw;
        u32::from_le_bytes(k.bytes[i..i + 4].try_into().unwrap())
    };
    for (i, (grf, start)) in [
        (3, 0),
        (3, 3),
        (3, 6),
        (3, 9),
        (3, 12),
        (4, 0),
        (4, 3),
        (4, 6),
    ]
    .into_iter()
    .enumerate()
    {
        let a = 2 * i;
        assert_eq!(word(a, 2) >> 8 & 255, grf);
        assert_eq!(word(a, 2) >> 4 & 15, start);
        for j in 0..2 {
            assert_eq!(word(a + j, 3) >> 24, grf);
            assert_eq!(word(a + j, 3) >> 20 & 15, start + j as u32 + 1);
            assert_eq!(word(a + j, 3) >> 8 & 255, j as u32 + 1);
        }
    }
    for fixed in [true, false] {
        let raw = diagnostic_sample_ps(fixed).unwrap();
        assert!(raw.valid_eot());
        assert_eq!(raw.textures, 1);
    }
}
