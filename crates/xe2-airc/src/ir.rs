//! One SSA value is up to four f32 components. Indices always point backwards.
use crate::Error;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Vertex,
    Fragment,
}
pub type Id = u8;
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op {
    Constant([u32; 4]),
    Input(u8),
    Uniform(u8),
    Add(Id, Id),
    Sub(Id, Id),
    Mul(Id, Id),
    Div(Id, Id),
    Fma(Id, Id, Id),
    Compare(Id, Id, u8),
    Select(Id, Id, Id),
    Extract(Id, u8),
    Insert(Id, Id, u8),
    Shuffle(Id, Id, [u8; 4]),
    Sample(u8, Id),
    Read(u8, Id),
    Saturate(Id),
    Clamp(Id, Id, Id),
}
pub struct ShaderIr {
    pub stage: Stage,
    ops: [Op; 64],
    len: u8,
    pub output: Option<Id>,
    pub textures: u16,
    pub inputs: u16,
    pub uniforms: u16,
}
impl ShaderIr {
    pub const fn new(stage: Stage) -> Self {
        Self {
            stage,
            ops: [Op::Input(0); 64],
            len: 0,
            output: None,
            textures: 0,
            inputs: 0,
            uniforms: 0,
        }
    }
    pub fn ops(&self) -> &[Op] {
        &self.ops[..self.len as usize]
    }
    pub fn push(&mut self, op: Op) -> Result<Id, Error> {
        use Op::*;
        let n = self.len;
        if n as usize >= self.ops.len() {
            return Err(Error::Capacity);
        }
        let bit = |s: u8| 1u16.checked_shl(s.into()).ok_or(Error::Unsupported);
        match op {
            Input(i) => self.inputs |= bit(i)?,
            Uniform(i) => self.uniforms |= bit(i)?,
            Sample(s, a) | Read(s, a) if a < n => self.textures |= bit(s)?,
            Add(a, b) | Sub(a, b) | Mul(a, b) | Div(a, b) | Compare(a, b, _) if a < n && b < n => {}
            Fma(a, b, c) | Select(a, b, c) | Clamp(a, b, c) if a < n && b < n && c < n => {}
            Extract(a, i) if a < n && i < 4 => {}
            Insert(a, b, i) if a < n && b < n && i < 4 => {}
            Shuffle(a, b, m) if a < n && b < n && m.iter().all(|&v| v < 8) => {}
            Saturate(a) if a < n => {}
            Constant(_) => {}
            _ => return Err(Error::Invalid),
        }
        self.ops[n as usize] = op;
        self.len += 1;
        Ok(n)
    }
    pub fn solid(color: [f32; 4]) -> Self {
        let mut ir = Self::new(Stage::Fragment);
        ir.output = ir.push(Op::Constant(color.map(f32::to_bits))).ok();
        ir
    }
    pub fn gradient() -> Self {
        let mut ir = Self::new(Stage::Fragment);
        ir.output = ir.push(Op::Input(0)).ok();
        ir
    }
    pub fn textured() -> Self {
        let mut ir = Self::gradient();
        let uv = ir.push(Op::Input(1)).unwrap();
        let tex = ir.push(Op::Sample(0, uv)).unwrap();
        ir.output = ir.push(Op::Mul(tex, 0)).ok();
        ir
    }
    pub fn vertex() -> Self {
        let mut ir = Self::new(Stage::Vertex);
        ir.output = ir.push(Op::Input(0)).ok();
        ir
    }
}
