//! Bounded LLVM bitstream decoder. Abbreviations are offsets into the input,
//! including inherited BLOCKINFO definitions. Unknown blocks are skipped by size.
use crate::{
    Error::{self, *},
    ir::*,
    mtlb::unwrap_bc,
};
#[derive(Clone, Copy)]
struct Bits<'a> {
    b: &'a [u8],
    p: usize,
    end: usize,
}
impl<'a> Bits<'a> {
    fn fixed(&mut self, n: usize) -> Result<u64, Error> {
        if n > 64 || self.p + n > self.end {
            return Err(Truncated);
        }
        let mut x = 0;
        let mut k = 0;
        while k < n {
            let m = (8 - self.p % 8).min(n - k);
            x |= (((self.b[self.p / 8] >> (self.p % 8)) as u64) & ((1 << m) - 1)) << k;
            self.p += m;
            k += m
        }
        Ok(x)
    }
    fn vbr(&mut self, w: usize) -> Result<u64, Error> {
        if !(2..=32).contains(&w) {
            return Err(Invalid);
        }
        let mut x = 0;
        let flag = 1 << (w - 1);
        for i in (0..64).step_by(w - 1) {
            let v = self.fixed(w)?;
            let part = v & (flag - 1);
            if part > u64::MAX >> i {
                return Err(Invalid);
            }
            x |= part << i;
            if v < flag {
                return Ok(x);
            }
        }
        Err(Invalid)
    }
    fn align(&mut self) -> Result<(), Error> {
        self.p = self.p.next_multiple_of(32);
        if self.p > self.end {
            return Err(Truncated);
        }
        Ok(())
    }
    fn field(&mut self) -> Result<(u8, u64), Error> {
        if self.fixed(1)? != 0 {
            return Ok((0, self.vbr(8)?));
        }
        let k = self.fixed(3)? as u8;
        match k {
            1 | 2 => Ok((k, self.vbr(5)?)),
            3..=5 => Ok((k, 0)),
            _ => Err(Invalid),
        }
    }
    fn scalar(&mut self, (k, v): (u8, u64)) -> Result<u64, Error> {
        match k {
            0 => Ok(v),
            1 => self.fixed(v as usize),
            2 => self.vbr(v as usize),
            4 => Ok(
                b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._"
                    [self.fixed(6)? as usize] as u64,
            ),
            _ => Err(Invalid),
        }
    }
}
#[derive(Clone, Copy)]
struct Frame {
    id: u32,
    width: usize,
    end: usize,
    base: usize,
}
fn walk<'a>(
    b: &'a [u8],
    mut record: impl FnMut(u32, u64, &[u64], &'a [u8]) -> Result<(), Error>,
) -> Result<(), Error> {
    let mut r = Bits {
        b,
        p: 32,
        end: b.len() * 8,
    };
    let mut frame = Frame {
        id: u32::MAX,
        width: 2,
        end: r.end,
        base: 0,
    };
    let mut stack = [frame; 8];
    let mut depth = 0;
    let mut defs = [0usize; 128];
    let mut used = 0;
    let mut global = [(0u32, 0usize); 96];
    let mut count = 0;
    let mut target = 0;
    let mut a = [0u64; 257];
    while r.p < r.end {
        let code = r.fixed(frame.width)?;
        match code {
            0 => {
                r.align()?;
                if depth == 0 || r.p != frame.end {
                    return Err(Invalid);
                }
                used = frame.base;
                depth -= 1;
                frame = stack[depth];
                r.end = frame.end;
            }
            1 => {
                let id = u32::try_from(r.vbr(8)?).map_err(|_| Invalid)?;
                let width = r.vbr(4)? as usize;
                r.align()?;
                let end = r.fixed(32)? as usize * 32 + r.p;
                if end > frame.end || !(2..=32).contains(&width) {
                    return Err(Invalid);
                }
                if !matches!(id, 0 | 8 | 11 | 12 | 14 | 17 | 23) {
                    r.p = end;
                    continue;
                }
                *stack.get_mut(depth).ok_or(Capacity)? = frame;
                depth += 1;
                frame = Frame {
                    id,
                    width,
                    end,
                    base: used,
                };
                r.end = end;
                for &(key, pos) in &global[..count] {
                    if key == id {
                        *defs.get_mut(used).ok_or(Capacity)? = pos;
                        used += 1
                    }
                }
            }
            2 => {
                let pos = r.p;
                let n = r.vbr(5)?;
                if !(1..=64).contains(&n) {
                    return Err(Capacity);
                }
                for _ in 0..n {
                    r.field()?;
                }
                if frame.id == 0 {
                    *global.get_mut(count).ok_or(Capacity)? = (target, pos);
                    count += 1
                } else {
                    *defs.get_mut(used).ok_or(Capacity)? = pos;
                    used += 1
                }
            }
            _ => {
                let mut blob = &b[0..0];
                let mut len = 0;
                if code == 3 {
                    a[0] = r.vbr(6)?;
                    let n = r.vbr(6)?;
                    if n > 256 {
                        return Err(Capacity);
                    }
                    len = n as usize + 1;
                    for v in &mut a[1..len] {
                        *v = r.vbr(6)?
                    }
                } else {
                    let mut d = Bits {
                        p: *defs[frame.base..used]
                            .get((code - 4) as usize)
                            .ok_or(Invalid)?,
                        end: b.len() * 8,
                        b,
                    };
                    let n = d.vbr(5)?;
                    for i in 0..n {
                        let f = d.field()?;
                        match f.0 {
                            3 if i + 2 == n => {
                                let elem = d.field()?;
                                let m = r.vbr(6)?;
                                if m > (a.len() - len) as u64 {
                                    return Err(Capacity);
                                }
                                for _ in 0..m {
                                    a[len] = r.scalar(elem)?;
                                    len += 1
                                }
                                break;
                            }
                            5 if i + 1 == n => {
                                let m = usize::try_from(r.vbr(6)?).map_err(|_| Invalid)?;
                                r.align()?;
                                if m > (r.end - r.p) / 8 {
                                    return Err(Truncated);
                                }
                                blob = &b[r.p / 8..r.p / 8 + m];
                                r.p += 8 * m;
                                r.align()?;
                            }
                            _ => {
                                *a.get_mut(len).ok_or(Capacity)? = r.scalar(f)?;
                                len += 1
                            }
                        }
                    }
                }
                if len == 0 {
                    return Err(Invalid);
                }
                if frame.id == 0 && a[0] == 1 && len == 2 {
                    target = a[1] as u32
                }
                record(frame.id, a[0], &a[1..len], blob)?;
            }
        }
    }
    if depth != 0 {
        return Err(Truncated);
    }
    Ok(())
}
fn intrinsic(s: &[u8]) -> u8 {
    for (i, pat) in [
        b"air.fma".as_slice(),
        b"llvm.fma",
        b"air.fclamp",
        b"air.saturate",
        b"air.sample_texture_2d",
        b"air.read_texture_2d",
    ]
    .iter()
    .enumerate()
    {
        if s.starts_with(pat) {
            return i as u8 + 1;
        }
    }
    0
}
pub fn lower(bytes: &[u8], stage: Stage) -> Result<ShaderIr, Error> {
    let b = unwrap_bc(bytes)?;
    if b.len() > 1 << 20 {
        return Err(Capacity);
    }
    let mut strings = &b[..0];
    let mut names = [0u8; 128];
    walk(b, |block, code, v, blob| {
        match (block, code) {
            (23, 1) => strings = blob,
            (14, 1) if !v.is_empty() => {
                let mut name = [0; 64];
                for (d, s) in name.iter_mut().zip(&v[1..]) {
                    *d = *s as u8
                }
                *names.get_mut(v[0] as usize).ok_or(Capacity)? = intrinsic(&name)
            }
            _ => {}
        }
        Ok(())
    })?;
    let mut ir = ShaderIr::new(stage);
    let mut version = 0;
    let mut types = [0usize; 128];
    let mut ty = 0;
    let mut ids = [None; 128];
    let mut next = 0usize;
    let mut args = None;
    let mut body = false;
    walk(b, |block, code, v, _| {
        let at = |i: usize| v.get(i).copied().ok_or(Invalid);
        let index = |i| {
            let x = usize::try_from(at(i)?).map_err(|_| Invalid)?;
            if version == 0 {
                Ok(x)
            } else {
                next.checked_sub(x).ok_or(Unsupported)
            }
        };
        let id = |i| ids.get(index(i)?).copied().flatten().ok_or(Unsupported);
        let op = match (block, code) {
            (8, 1) => {
                version = at(0)?;
                if version > 2 {
                    return Err(Unsupported);
                }
                return Ok(());
            }
            (17, 1 | 19) => return Ok(()),
            (17, _) => {
                *types.get_mut(ty).ok_or(Capacity)? = if code == 21 {
                    v.len().checked_sub(2).ok_or(Invalid)?
                } else {
                    usize::MAX
                };
                ty += 1;
                return Ok(());
            }
            (8, 8) => {
                let k = if version == 2 {
                    let off = at(0)? as usize;
                    let n = at(1)? as usize;
                    *names.get_mut(next).ok_or(Capacity)? = intrinsic(
                        strings
                            .get(off..off.checked_add(n).ok_or(Invalid)?)
                            .ok_or(Invalid)?,
                    );
                    2
                } else {
                    0
                };
                if at(k + 2)? == 0 {
                    if args.is_some() {
                        return Err(Unsupported);
                    }
                    args = Some(*types.get(at(k)? as usize).ok_or(Invalid)?)
                }
                next += 1;
                return Ok(());
            }
            (8, 7 | 9 | 14 | 18) => return Err(Unsupported),
            (12, 1) => {
                if body || at(0)? != 1 {
                    return Err(Unsupported);
                }
                body = true;
                let n = args.ok_or(Invalid)?;
                if n > 16 {
                    return Err(Unsupported);
                }
                for i in 0..n {
                    *ids.get_mut(next).ok_or(Capacity)? = Some(ir.push(Op::Input(i as u8))?);
                    next += 1
                }
                return Ok(());
            }
            (11, 1) => return Ok(()),
            (11, 2) => Op::Constant([0; 4]),
            (11, 6) => Op::Constant([at(0)? as u32; 4]),
            (11, 22) if v.len() == 4 => {
                Op::Constant([v[0] as u32, v[1] as u32, v[2] as u32, v[3] as u32])
            }
            (11, 4) => {
                let x = at(0)?;
                if x & 1 != 0 {
                    return Err(Unsupported);
                }
                Op::Constant([(x >> 1) as u32; 4])
            }
            (11, 7) if v.len() == 4 => {
                let mut c = [0; 4];
                for i in 0..4 {
                    let j = ids
                        .get(v[i] as usize)
                        .copied()
                        .flatten()
                        .ok_or(Unsupported)?;
                    let Op::Constant(x) = ir.ops()[j as usize] else {
                        return Err(Unsupported);
                    };
                    c[i] = x[0]
                }
                Op::Constant(c)
            }
            (12, 2) => match at(2)? {
                0 => Op::Add(id(0)?, id(1)?),
                1 => Op::Sub(id(0)?, id(1)?),
                2 => Op::Mul(id(0)?, id(1)?),
                4 => Op::Div(id(0)?, id(1)?),
                _ => return Err(Unsupported),
            },
            (12, 9 | 28) => Op::Compare(id(0)?, id(1)?, at(2)?.try_into().map_err(|_| Invalid)?),
            (12, 5 | 29) => Op::Select(id(2)?, id(0)?, id(1)?),
            (12, 26) if v.len() == 2 => {
                Op::Extract(id(0)?, at(1)?.try_into().map_err(|_| Invalid)?)
            }
            (12, 27) if v.len() == 3 => {
                Op::Insert(id(0)?, id(1)?, at(2)?.try_into().map_err(|_| Invalid)?)
            }
            (12, 8) => {
                let Op::Constant(m) = ir.ops()[id(2)? as usize] else {
                    return Err(Unsupported);
                };
                if m.iter().any(|&i| i > 7) {
                    return Err(Unsupported);
                }
                Op::Shuffle(id(0)?, id(1)?, m.map(|x| x as u8))
            }
            (12, 20) => {
                let Op::Input(i) = ir.ops()[id(0)? as usize] else {
                    return Err(Unsupported);
                };
                Op::Uniform(i)
            }
            (12, 34) => {
                let flags = at(1)?;
                let k = 2 + ((flags >> 15) & 1) as usize + ((flags >> 17) & 1) as usize;
                match *names.get(index(k)?).ok_or(Invalid)? {
                    1 | 2 => Op::Fma(id(k + 1)?, id(k + 2)?, id(k + 3)?),
                    3 => Op::Clamp(id(k + 1)?, id(k + 2)?, id(k + 3)?),
                    4 => Op::Saturate(id(k + 1)?),
                    5 | 6 => {
                        let Op::Input(slot) = ir.ops()[id(k + 1)? as usize] else {
                            return Err(Unsupported);
                        };
                        if names[index(k)?] == 5 {
                            Op::Sample(slot, id(k + 3)?)
                        } else {
                            Op::Read(slot, id(k + 2)?)
                        }
                    }
                    _ => return Err(Unsupported),
                }
            }
            (12, 10) if body && v.len() == 1 && ir.output.is_none() => {
                ir.output = Some(id(0)?);
                return Ok(());
            }
            (12, 33 | 35) => return Ok(()),
            (11 | 12, _) => return Err(Unsupported),
            _ => return Ok(()),
        };
        *ids.get_mut(next).ok_or(Capacity)? = Some(ir.push(op)?);
        next += 1;
        Ok(())
    })?;
    ir.output.ok_or(Invalid)?;
    Ok(ir)
}
