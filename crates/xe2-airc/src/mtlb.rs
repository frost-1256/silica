//! Little-endian Metal library header and length-prefixed tag groups.
use crate::{Error, ir::Stage};
use Error::*;
fn take(b: &[u8], i: usize, n: usize) -> Result<&[u8], Error> {
    b.get(i..i.checked_add(n).ok_or(Invalid)?).ok_or(Truncated)
}
fn word(b: &[u8], i: usize) -> Result<usize, Error> {
    Ok(u32::from_le_bytes(take(b, i, 4)?.try_into().unwrap()) as usize)
}
fn long(b: &[u8], i: usize) -> Result<usize, Error> {
    usize::try_from(u64::from_le_bytes(take(b, i, 8)?.try_into().unwrap())).map_err(|_| Invalid)
}
pub fn unwrap_bc(b: &[u8]) -> Result<&[u8], Error> {
    let bc = if b.starts_with(&[0xde, 0xc0, 0x17, 0x0b]) {
        let off = word(b, 8)?;
        if off < 20 {
            return Err(Invalid);
        }
        take(b, off, word(b, 12)?)?
    } else {
        b
    };
    if !bc.starts_with(b"BC\xc0\xde") {
        return Err(Invalid);
    }
    Ok(bc)
}
pub struct Library<'a> {
    pub version: u32,
    pub flags: u32,
    pub public: &'a [u8],
    pub private: &'a [u8],
    pub count: usize,
    groups: &'a [u8],
    code: &'a [u8],
}
pub struct Function<'a> {
    pub name: &'a str,
    pub stage: Stage,
    pub bitcode: &'a [u8],
}
impl<'a> Library<'a> {
    pub fn parse(b: &'a [u8]) -> Result<Self, Error> {
        if take(b, 0, 4)? != b"MTLB" || long(b, 16)? != b.len() {
            return Err(Invalid);
        }
        let section = |i| take(b, long(b, i)?, long(b, i + 8)?);
        let start = long(b, 24)?;
        let count = word(b, start)?;
        if start < 88 || count == 0 || count > 4096 {
            return Err(Invalid);
        }
        let end = long(b, 40)?;
        let limit = if end > start { end } else { long(b, 72)? };
        let groups = take(b, start + 4, limit.checked_sub(start + 4).ok_or(Invalid)?)?;
        section(24)?;
        Ok(Self {
            version: word(b, 4)? as u32,
            flags: word(b, 8)? as u32,
            public: section(40)?,
            private: section(56)?,
            code: section(72)?,
            count,
            groups,
        })
    }
    pub fn function(&self, index: usize) -> Result<Function<'a>, Error> {
        if index >= self.count {
            return Err(Invalid);
        }
        let mut g = self.groups;
        for _ in 0..index {
            let size = word(g, 0)?;
            if size < 8 {
                return Err(Invalid);
            }
            g = g.get(size..).ok_or(Truncated)?;
        }
        let mut tags = take(g, 4, word(g, 0)?.checked_sub(4).ok_or(Invalid)?)?;
        let (mut name, mut stage, mut offset, mut size) = (None, None, None, None);
        loop {
            let tag = take(tags, 0, 4)?;
            if tag == b"ENDT" {
                break;
            }
            let n = u16::from_le_bytes(take(tags, 4, 2)?.try_into().unwrap()) as usize;
            let v = take(tags, 6, n)?;
            tags = &tags[6 + n..];
            match tag {
                b"NAME" => {
                    name = Some(
                        core::str::from_utf8(v.strip_suffix(&[0]).ok_or(Invalid)?)
                            .map_err(|_| Invalid)?,
                    )
                }
                b"TYPE" => {
                    stage = Some(match v {
                        [0] => Stage::Vertex,
                        [1] => Stage::Fragment,
                        _ => return Err(Unsupported),
                    })
                }
                b"OFFT" => offset = Some(long(v, 16)?),
                b"MDSZ" => size = Some(long(v, 0)?),
                _ => {}
            }
        }
        let payload = self.code.get(offset.ok_or(Invalid)?..).ok_or(Truncated)?;
        Ok(Function {
            name: name.ok_or(Invalid)?,
            stage: stage.ok_or(Invalid)?,
            bitcode: unwrap_bc(take(payload, 0, size.unwrap_or(payload.len()))?)?,
        })
    }
}
