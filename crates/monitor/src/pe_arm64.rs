//! Clean-room `#![no_std]` ARM64 PE32+ (UEFI application / Windows loader) parser & relocator.
//!
//! Loads AArch64 PE32+ binaries (`bootaa64.efi`, `bootmgfw.efi`, `winload.efi`) into guest RAM,
//! maps sections at their virtual offsets, zeroes BSS, and applies `.reloc` base relocations.

use core::ptr::write_bytes;

pub const IMAGE_FILE_MACHINE_ARM64: u16 = 0xAA64;
const PE32_PLUS_MAGIC: u16 = 0x020B;
const DIR_BASERELOC: usize = 5;

const IMAGE_REL_BASED_ABSOLUTE: u16 = 0;
const IMAGE_REL_BASED_HIGHLOW: u16 = 3;
const IMAGE_REL_BASED_DIR64: u16 = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeImageInfo {
    pub image_base: u64,
    pub entry_point: u64,
    pub size_of_image: u32,
    pub size_of_headers: u32,
    pub subsystem: u16,
    pub num_sections: u16,
    pub relocs_applied: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeError {
    TooSmall,
    BadDosMagic,
    BadPeMagic,
    UnsupportedMachine(u16),
    NotPe32Plus,
    SectionOutOfBounds,
    DstTooSmall,
}

#[inline]
fn rd_u16(buf: &[u8], off: usize) -> Option<u16> {
    let b = buf.get(off..off + 2)?;
    Some(u16::from_le_bytes([b[0], b[1]]))
}

#[inline]
fn rd_u32(buf: &[u8], off: usize) -> Option<u32> {
    let b = buf.get(off..off + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
fn rd_u64(buf: &[u8], off: usize) -> Option<u64> {
    let b = buf.get(off..off + 8)?;
    Some(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

/// Inspect a PE32+ ARM64 image header without loading it.
pub fn parse_pe_header(pe: &[u8]) -> Result<PeImageInfo, PeError> {
    if pe.len() < 0x80 {
        return Err(PeError::TooSmall);
    }
    if rd_u16(pe, 0) != Some(0x5A4D) {
        return Err(PeError::BadDosMagic);
    }
    let pe_off = rd_u32(pe, 0x3C).ok_or(PeError::TooSmall)? as usize;
    if rd_u32(pe, pe_off) != Some(0x0000_4550) {
        return Err(PeError::BadPeMagic);
    }
    let coff = pe_off + 4;
    let machine = rd_u16(pe, coff).ok_or(PeError::TooSmall)?;
    if machine != IMAGE_FILE_MACHINE_ARM64 {
        return Err(PeError::UnsupportedMachine(machine));
    }
    let num_sections = rd_u16(pe, coff + 2).ok_or(PeError::TooSmall)?;
    let opt_size = rd_u16(pe, coff + 16).ok_or(PeError::TooSmall)? as usize;
    let opt = coff + 20;
    if opt + opt_size > pe.len() || opt_size < 112 {
        return Err(PeError::TooSmall);
    }
    if rd_u16(pe, opt) != Some(PE32_PLUS_MAGIC) {
        return Err(PeError::NotPe32Plus);
    }
    let entry_rva = rd_u32(pe, opt + 16).ok_or(PeError::TooSmall)?;
    let image_base = rd_u64(pe, opt + 24).ok_or(PeError::TooSmall)?;
    let size_of_image = rd_u32(pe, opt + 56).ok_or(PeError::TooSmall)?;
    let size_of_headers = rd_u32(pe, opt + 60).ok_or(PeError::TooSmall)?;
    let subsystem = rd_u16(pe, opt + 68).ok_or(PeError::TooSmall)?;

    Ok(PeImageInfo {
        image_base,
        entry_point: image_base.wrapping_add(entry_rva as u64),
        size_of_image,
        size_of_headers,
        subsystem,
        num_sections,
        relocs_applied: 0,
    })
}

/// Load a PE32+ ARM64 image into `dst` (at guest physical/virtual address `load_base`)
/// and apply base relocations.
pub fn load_pe_image(pe: &[u8], dst: &mut [u8], load_base: u64) -> Result<PeImageInfo, PeError> {
    let mut info = parse_pe_header(pe)?;
    let img_sz = info.size_of_image as usize;
    if img_sz == 0 || img_sz > dst.len() {
        return Err(PeError::DstTooSmall);
    }

    // Zero entire image span (covers BSS and padding)
    unsafe { write_bytes(dst.as_mut_ptr(), 0, img_sz) };

    // Copy headers
    let hdr_sz = (info.size_of_headers as usize).min(pe.len()).min(img_sz);
    dst[..hdr_sz].copy_from_slice(&pe[..hdr_sz]);

    let pe_off = rd_u32(pe, 0x3C).unwrap() as usize;
    let coff = pe_off + 4;
    let opt_size = rd_u16(pe, coff + 16).unwrap() as usize;
    let opt = coff + 20;
    let entry_rva = rd_u32(pe, opt + 16).unwrap();
    let preferred_base = info.image_base;
    let num_rva_and_sizes = rd_u32(pe, opt + 108).unwrap_or(0) as usize;
    let sec_table = opt + opt_size;

    // Copy sections
    for i in 0..info.num_sections as usize {
        let sh = sec_table + i * 40;
        if sh + 40 > pe.len() {
            return Err(PeError::SectionOutOfBounds);
        }
        let vsize = rd_u32(pe, sh + 8).unwrap() as usize;
        let vaddr = rd_u32(pe, sh + 12).unwrap() as usize;
        let raw_size = rd_u32(pe, sh + 16).unwrap() as usize;
        let raw_ptr = rd_u32(pe, sh + 20).unwrap() as usize;
        if raw_size == 0 {
            continue;
        }
        let copy_len = raw_size.min(if vsize > 0 { vsize } else { raw_size });
        if raw_ptr.saturating_add(copy_len) > pe.len() || vaddr.saturating_add(copy_len) > img_sz {
            return Err(PeError::SectionOutOfBounds);
        }
        dst[vaddr..vaddr + copy_len].copy_from_slice(&pe[raw_ptr..raw_ptr + copy_len]);
    }

    // Apply base relocations if loaded at a different base than preferred_base
    let delta = load_base.wrapping_sub(preferred_base);
    let mut relocs_applied = 0u32;
    if delta != 0 && num_rva_and_sizes > DIR_BASERELOC {
        let dd = opt + 112 + DIR_BASERELOC * 8;
        let reloc_rva = rd_u32(pe, dd).unwrap_or(0) as usize;
        let reloc_size = rd_u32(pe, dd + 4).unwrap_or(0) as usize;
        if reloc_rva != 0 && reloc_size >= 8 && reloc_rva.saturating_add(reloc_size) <= img_sz {
            let mut pos = reloc_rva;
            let end = reloc_rva + reloc_size;
            while pos + 8 <= end {
                let page_rva = u32::from_le_bytes(dst[pos..pos + 4].try_into().unwrap()) as usize;
                let block_size = u32::from_le_bytes(dst[pos + 4..pos + 8].try_into().unwrap()) as usize;
                if block_size < 8 || pos + block_size > end {
                    break;
                }
                let mut epos = pos + 8;
                let eend = pos + block_size;
                while epos + 2 <= eend {
                    let entry = u16::from_le_bytes([dst[epos], dst[epos + 1]]);
                    epos += 2;
                    let rtype = entry >> 12;
                    let roff = (entry & 0x0FFF) as usize;
                    let target = page_rva + roff;
                    match rtype {
                        IMAGE_REL_BASED_ABSOLUTE => {}
                        IMAGE_REL_BASED_DIR64 => {
                            if target + 8 <= img_sz {
                                let cur = u64::from_le_bytes(dst[target..target + 8].try_into().unwrap());
                                let patched = cur.wrapping_add(delta);
                                dst[target..target + 8].copy_from_slice(&patched.to_le_bytes());
                                relocs_applied += 1;
                            }
                        }
                        IMAGE_REL_BASED_HIGHLOW => {
                            if target + 4 <= img_sz {
                                let cur = u32::from_le_bytes(dst[target..target + 4].try_into().unwrap());
                                let patched = cur.wrapping_add(delta as u32);
                                dst[target..target + 4].copy_from_slice(&patched.to_le_bytes());
                                relocs_applied += 1;
                            }
                        }
                        _ => {}
                    }
                }
                pos += block_size;
            }
        }
    }

    info.image_base = load_base;
    info.entry_point = load_base.wrapping_add(entry_rva as u64);
    info.relocs_applied = relocs_applied;
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_and_relocates_synthetic_arm64_pe32_plus() {
        let mut pe = [0u8; 0x600];
        // DOS header
        pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
        pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        // PE signature + COFF
        pe[0x80..0x84].copy_from_slice(&0x0000_4550u32.to_le_bytes());
        pe[0x84..0x86].copy_from_slice(&IMAGE_FILE_MACHINE_ARM64.to_le_bytes());
        pe[0x86..0x88].copy_from_slice(&2u16.to_le_bytes()); // 2 sections (.text, .reloc)
        pe[0x94..0x96].copy_from_slice(&0xF0u16.to_le_bytes()); // opt header size
        // Optional header PE32+ at 0x98
        let opt = 0x98;
        pe[opt..opt + 2].copy_from_slice(&PE32_PLUS_MAGIC.to_le_bytes());
        pe[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // entry RVA
        pe[opt + 24..opt + 32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes()); // preferred base
        pe[opt + 56..opt + 60].copy_from_slice(&0x3000u32.to_le_bytes()); // SizeOfImage
        pe[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfHeaders
        pe[opt + 68..opt + 70].copy_from_slice(&10u16.to_le_bytes()); // EFI_APPLICATION
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
        // DataDirectory[5] = BaseReloc at RVA 0x2000, size 12
        let dd5 = opt + 112 + DIR_BASERELOC * 8;
        pe[dd5..dd5 + 4].copy_from_slice(&0x2000u32.to_le_bytes());
        pe[dd5 + 4..dd5 + 8].copy_from_slice(&12u32.to_le_bytes());
        // Section 0: .text at RVA 0x1000, raw 0x200
        let s0 = opt + 0xF0;
        pe[s0 + 8..s0 + 12].copy_from_slice(&0x200u32.to_le_bytes());
        pe[s0 + 12..s0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[s0 + 16..s0 + 20].copy_from_slice(&0x200u32.to_le_bytes());
        pe[s0 + 20..s0 + 24].copy_from_slice(&0x200u32.to_le_bytes());
        // Put a 64-bit pointer at RVA 0x1008 pointing to preferred_base + 0x1020
        pe[0x208..0x210].copy_from_slice(&0x1_0000_1020u64.to_le_bytes());
        // Section 1: .reloc at RVA 0x2000, raw 0x400
        let s1 = s0 + 40;
        pe[s1 + 8..s1 + 12].copy_from_slice(&0x200u32.to_le_bytes());
        pe[s1 + 12..s1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
        pe[s1 + 16..s1 + 20].copy_from_slice(&0x200u32.to_le_bytes());
        pe[s1 + 20..s1 + 24].copy_from_slice(&0x400u32.to_le_bytes());
        // Base relocation block: page RVA 0x1000, block size 12, DIR64 @ +8
        pe[0x400..0x404].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[0x404..0x408].copy_from_slice(&12u32.to_le_bytes());
        let rel = (IMAGE_REL_BASED_DIR64 << 12) | 0x008;
        pe[0x408..0x40A].copy_from_slice(&rel.to_le_bytes());

        let mut dst = [0u8; 0x3000];
        let info = load_pe_image(&pe, &mut dst, 0x1_0800_0000).expect("load_pe_image");
        assert_eq!(info.entry_point, 0x1_0800_1000);
        assert_eq!(info.relocs_applied, 1);
        let relocated = u64::from_le_bytes(dst[0x1008..0x1010].try_into().unwrap());
        assert_eq!(relocated, 0x1_0800_1020);
    }
}
