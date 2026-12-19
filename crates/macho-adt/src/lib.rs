#![no_std]

//! Mach-O (64-bit arm64/arm64e) parser, XNU `boot_args` structures,
//! Apple DeviceTree (ADT) builder, and OpenCore-style `config.toml` patcher.

pub mod adt_read;
pub mod config;
pub use adt_read::{
    AdtSummary, inspect_adt, prepare_adt_for_boot, prepare_adt_for_boot_with_maps,
    prepare_adt_for_boot_with_maps_smp, sanitize_adt_in_place,
};
pub use config::{
    BootConfig, KernelPatch, KextEntry, apply_kernel_patches, patch_avp_xart_no_ean,
};

pub const MH_MAGIC_64: u32 = 0xFEED_FACF;
pub const CPU_TYPE_ARM64: u32 = 0x0100_000C;
pub const CPU_SUBTYPE_ARM64_ALL: u32 = 0;
pub const CPU_SUBTYPE_ARM64E: u32 = 2;

pub const LC_SEGMENT_64: u32 = 0x19;
pub const LC_UNIXTHREAD: u32 = 0x05;
pub const ARM_THREAD_STATE64: u32 = 6;
pub const MH_FILESET: u32 = 0xC;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MachOSpan {
    pub min_vmaddr: u64,
    pub max_vmaddr: u64,
    pub segment_count: usize,
}

impl MachOSpan {
    pub const fn size(&self) -> u64 {
        self.max_vmaddr.saturating_sub(self.min_vmaddr)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MachHeader64 {
    pub magic: u32,
    pub cputype: u32,
    pub cpusubtype: u32,
    pub filetype: u32,
    pub ncmds: u32,
    pub sizeofcmds: u32,
    pub flags: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LoadCommand {
    pub cmd: u32,
    pub cmdsize: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SegmentCommand64 {
    pub cmd: u32,
    pub cmdsize: u32,
    pub segname: [u8; 16],
    pub vmaddr: u64,
    pub vmsize: u64,
    pub fileoff: u64,
    pub filesize: u64,
    pub maxprot: u32,
    pub initprot: u32,
    pub nsects: u32,
    pub flags: u32,
}

/// ARM64 `LC_UNIXTHREAD` state header + `arm_thread_state64_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ArmThreadState64 {
    pub x: [u64; 29],
    pub fp: u64,
    pub lr: u64,
    pub sp: u64,
    pub pc: u64,
    pub cpsr: u32,
    pub pad: u32,
}

/// XNU ARM64 `Boot_Video` structure (compatible with `xnu/pexpert/pexpert/arm64/boot.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BootVideo {
    pub v_base_addr: u64,
    pub v_display: u64,
    pub v_row_bytes: u64,
    pub v_width: u64,
    pub v_height: u64,
    pub v_depth: u64,
}

/// XNU ARM64 `boot_args` structure passed in `X0` at kernel entry
/// (matches `xnu-11417.121.6/pexpert/pexpert/arm64/boot.h`: `BOOT_LINE_LENGTH = 1024`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Arm64BootArgs {
    pub revision: u16,
    pub version: u16,
    pub virt_base: u64,
    pub phys_base: u64,
    pub mem_size: u64,
    pub top_of_kernel_data: u64,
    pub video: BootVideo,
    pub machine_type: u32,
    pub device_tree_p: u64,
    pub device_tree_length: u32,
    pub command_line: [u8; 1024],
    pub boot_flags: u64,
    pub mem_size_actual: u64,
}

impl Arm64BootArgs {
    pub const REVISION_2: u16 = 2;
    pub const VERSION_2: u16 = 2;

    pub const fn new() -> Self {
        Self {
            revision: Self::REVISION_2,
            version: Self::VERSION_2,
            virt_base: 0,
            phys_base: 0,
            mem_size: 0,
            top_of_kernel_data: 0,
            video: BootVideo {
                v_base_addr: 0,
                v_display: 0,
                v_row_bytes: 0,
                v_width: 0,
                v_height: 0,
                v_depth: 0,
            },
            machine_type: 0,
            device_tree_p: 0,
            device_tree_length: 0,
            command_line: [0; 1024],
            boot_flags: 0,
            mem_size_actual: 0,
        }
    }

    pub fn set_command_line(&mut self, cmdline: &str) {
        self.command_line.fill(0);
        let bytes = cmdline.as_bytes();
        let len = bytes.len().min(self.command_line.len() - 1);
        self.command_line[..len].copy_from_slice(&bytes[..len]);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MachOError {
    TooSmall,
    InvalidMagic,
    UnsupportedArch,
    TruncatedCommand,
}

/// Parsed summary of a 64-bit ARM64/ARM64E Mach-O image.
#[derive(Debug, Clone, Copy)]
pub struct MachOImage<'a> {
    data: &'a [u8],
    pub header: MachHeader64,
}

impl<'a> MachOImage<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, MachOError> {
        if data.len() < core::mem::size_of::<MachHeader64>() {
            return Err(MachOError::TooSmall);
        }
        let header = unsafe { core::ptr::read_unaligned(data.as_ptr() as *const MachHeader64) };
        if header.magic != MH_MAGIC_64 {
            return Err(MachOError::InvalidMagic);
        }
        if header.cputype != CPU_TYPE_ARM64 {
            return Err(MachOError::UnsupportedArch);
        }
        Ok(Self { data, header })
    }

    pub fn raw_bytes(&self) -> &'a [u8] {
        self.data
    }

    pub fn is_arm64e(&self) -> bool {
        (self.header.cpusubtype & 0x00FF_FFFF) == CPU_SUBTYPE_ARM64E
    }

    pub fn is_fileset(&self) -> bool {
        self.header.filetype == MH_FILESET
    }

    /// Compute the virtual address span `(min_vmaddr, max_vmaddr)` across all loadable
    /// `LC_SEGMENT_64` segments (required for `MH_FILESET` macOS kernelcaches).
    pub fn compute_span(&self) -> Result<MachOSpan, MachOError> {
        let mut min_vm = u64::MAX;
        let mut max_vm = 0u64;
        let mut count = 0usize;
        self.for_each_segment(|seg| {
            if seg.vmsize == 0 {
                return;
            }
            count += 1;
            if seg.vmaddr < min_vm {
                min_vm = seg.vmaddr;
            }
            let end = seg.vmaddr.saturating_add(seg.vmsize);
            if end > max_vm {
                max_vm = end;
            }
        })?;
        if count == 0 {
            min_vm = 0;
        }
        Ok(MachOSpan {
            min_vmaddr: min_vm,
            max_vmaddr: max_vm,
            segment_count: count,
        })
    }

    /// Load all `LC_SEGMENT_64` segments into `dst` at `(seg.vmaddr - span.min_vmaddr)`,
    /// zero-filling BSS regions (`vmsize > filesize`) and rejecting truncated segments.
    pub fn load_segments_into(&self, span: MachOSpan, dst: &mut [u8]) -> Result<(), MachOError> {
        let total = span.size() as usize;
        if total > dst.len() {
            return Err(MachOError::TooSmall);
        }
        dst[..total].fill(0);
        let mut load_err: Option<MachOError> = None;
        self.for_each_segment(|seg| {
            if load_err.is_some() || seg.vmsize == 0 || seg.filesize == 0 {
                return;
            }
            let dst_off = seg.vmaddr.saturating_sub(span.min_vmaddr) as usize;
            let src_off = seg.fileoff as usize;
            let copy_len = (seg.filesize as usize).min(seg.vmsize as usize);
            if src_off.saturating_add(copy_len) > self.data.len()
                || dst_off.saturating_add(copy_len) > dst.len()
            {
                load_err = Some(MachOError::TruncatedCommand);
                return;
            }
            dst[dst_off..dst_off + copy_len]
                .copy_from_slice(&self.data[src_off..src_off + copy_len]);
        })?;
        if let Some(e) = load_err {
            return Err(e);
        }
        Ok(())
    }

    /// Iterate over `LC_SEGMENT_64` load commands in the Mach-O header.
    pub fn for_each_segment<F: FnMut(SegmentCommand64)>(&self, mut f: F) -> Result<(), MachOError> {
        let mut offset = core::mem::size_of::<MachHeader64>();
        for _ in 0..self.header.ncmds {
            if offset + core::mem::size_of::<LoadCommand>() > self.data.len() {
                return Err(MachOError::TruncatedCommand);
            }
            let lc = unsafe {
                core::ptr::read_unaligned(self.data.as_ptr().add(offset) as *const LoadCommand)
            };
            if lc.cmdsize == 0 || offset + lc.cmdsize as usize > self.data.len() {
                return Err(MachOError::TruncatedCommand);
            }
            if lc.cmd == LC_SEGMENT_64
                && (lc.cmdsize as usize) >= core::mem::size_of::<SegmentCommand64>()
            {
                let seg = unsafe {
                    core::ptr::read_unaligned(
                        self.data.as_ptr().add(offset) as *const SegmentCommand64,
                    )
                };
                f(seg);
            }
            offset += lc.cmdsize as usize;
        }
        Ok(())
    }

    /// Extract the initial entry PC from `LC_UNIXTHREAD` (`ARM_THREAD_STATE64`).
    pub fn entry_pc(&self) -> Result<Option<u64>, MachOError> {
        let mut offset = core::mem::size_of::<MachHeader64>();
        for _ in 0..self.header.ncmds {
            if offset + core::mem::size_of::<LoadCommand>() > self.data.len() {
                return Err(MachOError::TruncatedCommand);
            }
            let lc = unsafe {
                core::ptr::read_unaligned(self.data.as_ptr().add(offset) as *const LoadCommand)
            };
            if lc.cmdsize == 0 || offset + lc.cmdsize as usize > self.data.len() {
                return Err(MachOError::TruncatedCommand);
            }
            if lc.cmd == LC_UNIXTHREAD {
                // Layout: LoadCommand (8) + flavor (4) + count (4) + ArmThreadState64
                let state_off = offset + 16;
                if state_off + core::mem::size_of::<ArmThreadState64>() <= self.data.len() {
                    let flavor = unsafe {
                        core::ptr::read_unaligned(self.data.as_ptr().add(offset + 8) as *const u32)
                    };
                    if flavor == ARM_THREAD_STATE64 {
                        let st = unsafe {
                            core::ptr::read_unaligned(
                                self.data.as_ptr().add(state_off) as *const ArmThreadState64
                            )
                        };
                        return Ok(Some(st.pc));
                    }
                }
            }
            offset += lc.cmdsize as usize;
        }
        Ok(None)
    }
}

/// Binary Apple DeviceTree (ADT) serializer for constructing synthetic `vma2`/PC device trees.
pub struct AdtBuilder<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> AdtBuilder<'a> {
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub fn len(&self) -> usize {
        self.pos
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.pos]
    }

    fn write_u32(&mut self, v: u32) -> Result<(), ()> {
        if self.pos + 4 > self.buf.len() {
            return Err(());
        }
        self.buf[self.pos..self.pos + 4].copy_from_slice(&v.to_le_bytes());
        self.pos += 4;
        Ok(())
    }

    fn write_bytes_aligned4(&mut self, data: &[u8]) -> Result<(), ()> {
        let aligned = (data.len() + 3) & !3;
        if self.pos + aligned > self.buf.len() {
            return Err(());
        }
        self.buf[self.pos..self.pos + data.len()].copy_from_slice(data);
        for b in &mut self.buf[self.pos + data.len()..self.pos + aligned] {
            *b = 0;
        }
        self.pos += aligned;
        Ok(())
    }

    pub fn begin_node(&mut self, n_props: u32, n_children: u32) -> Result<(), ()> {
        self.write_u32(n_props)?;
        self.write_u32(n_children)
    }

    pub fn prop_bytes(&mut self, name: &str, value: &[u8]) -> Result<(), ()> {
        if self.pos + 36 > self.buf.len() {
            return Err(());
        }
        let mut name_buf = [0u8; 32];
        let nlen = name.len().min(31);
        name_buf[..nlen].copy_from_slice(&name.as_bytes()[..nlen]);
        self.buf[self.pos..self.pos + 32].copy_from_slice(&name_buf);
        self.pos += 32;
        self.write_u32(value.len() as u32)?;
        self.write_bytes_aligned4(value)
    }

    pub fn prop_str(&mut self, name: &str, s: &str) -> Result<(), ()> {
        let mut tmp = [0u8; 64];
        let len = s.len().min(63);
        tmp[..len].copy_from_slice(&s.as_bytes()[..len]);
        tmp[len] = 0;
        self.prop_bytes(name, &tmp[..len + 1])
    }

    pub fn prop_u32(&mut self, name: &str, v: u32) -> Result<(), ()> {
        self.prop_bytes(name, &v.to_le_bytes())
    }

    pub fn prop_u64(&mut self, name: &str, v: u64) -> Result<(), ()> {
        self.prop_bytes(name, &v.to_le_bytes())
    }

    /// Build a minimal `vma2`-style synthetic Apple DeviceTree for Phase 1 XNU bringup.
    pub fn build_minimal_vma2(buf: &'a mut [u8], mem_size: u64) -> Result<usize, ()> {
        let mut b = Self::new(buf);
        // Root node: 4 props, 3 children (cpus, chosen, arm-io)
        b.begin_node(4, 3)?;
        b.prop_str("name", "device-tree")?;
        b.prop_str("compatible", "VirtualMac2,1\0AppleARM")?;
        b.prop_str("model", "Silica-x86_64")?;
        b.prop_u32("clock-frequency", 24_000_000)?;

        // Child 1: cpus (1 prop, 1 child: cpu0)
        b.begin_node(1, 1)?;
        b.prop_str("name", "cpus")?;
        b.begin_node(4, 0)?;
        b.prop_str("name", "cpu0")?;
        b.prop_str("device_type", "cpu")?;
        b.prop_u32("reg", 0)?;
        b.prop_u32("timebase-frequency", 24_000_000)?;

        // Child 2: chosen (3 props, 0 children)
        b.begin_node(3, 0)?;
        b.prop_str("name", "chosen")?;
        b.prop_u64("dram-base", 0x0000_0000)?;
        b.prop_u64("dram-size", mem_size)?;

        // Child 3: arm-io (2 props, 1 child: uart0)
        b.begin_node(2, 1)?;
        b.prop_str("name", "arm-io")?;
        b.prop_str("compatible", "arm-io,vma2")?;
        b.begin_node(2, 0)?;
        b.prop_str("name", "uart0")?;
        b.prop_str("compatible", "arm,pl011")?;

        Ok(b.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_arm64e_macho_header_segment_and_unixthread() {
        let mut buf = [0u8; 512];
        let seg_size = core::mem::size_of::<SegmentCommand64>() as u32;
        let thread_cmd_size = (16 + core::mem::size_of::<ArmThreadState64>()) as u32;

        let hdr = MachHeader64 {
            magic: MH_MAGIC_64,
            cputype: CPU_TYPE_ARM64,
            cpusubtype: CPU_SUBTYPE_ARM64E | 0x8000_0000,
            filetype: 2,
            ncmds: 2,
            sizeofcmds: seg_size + thread_cmd_size,
            flags: 0,
            reserved: 0,
        };
        let mut segname = [0u8; 16];
        segname[..6].copy_from_slice(b"__TEXT");
        let seg = SegmentCommand64 {
            cmd: LC_SEGMENT_64,
            cmdsize: seg_size,
            segname,
            vmaddr: 0xFFFF_FE00_0700_4000,
            vmsize: 0x4000,
            fileoff: 0,
            filesize: 0x4000,
            maxprot: 5,
            initprot: 5,
            nsects: 0,
            flags: 0,
        };
        let lc_thread = LoadCommand {
            cmd: LC_UNIXTHREAD,
            cmdsize: thread_cmd_size,
        };
        let mut thread_state = ArmThreadState64 {
            x: [0; 29],
            fp: 0,
            lr: 0,
            sp: 0,
            pc: 0xFFFF_FE00_0700_4100,
            cpsr: 0,
            pad: 0,
        };
        thread_state.pc = 0xFFFF_FE00_0700_4100;

        let off_seg = core::mem::size_of::<MachHeader64>();
        let off_thread = off_seg + seg_size as usize;
        unsafe {
            core::ptr::write_unaligned(buf.as_mut_ptr() as *mut MachHeader64, hdr);
            core::ptr::write_unaligned(buf.as_mut_ptr().add(off_seg) as *mut SegmentCommand64, seg);
            core::ptr::write_unaligned(buf.as_mut_ptr().add(off_thread) as *mut LoadCommand, lc_thread);
            core::ptr::write_unaligned(buf.as_mut_ptr().add(off_thread + 8) as *mut u32, ARM_THREAD_STATE64);
            core::ptr::write_unaligned(buf.as_mut_ptr().add(off_thread + 12) as *mut u32, 68);
            core::ptr::write_unaligned(buf.as_mut_ptr().add(off_thread + 16) as *mut ArmThreadState64, thread_state);
        }

        let img = MachOImage::parse(&buf).unwrap();
        assert!(img.is_arm64e());
        assert_eq!(img.entry_pc().unwrap(), Some(0xFFFF_FE00_0700_4100));
        let mut count = 0;
        img.for_each_segment(|s| {
            assert_eq!(s.vmaddr, 0xFFFF_FE00_0700_4000);
            count += 1;
        })
        .unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn builds_minimal_vma2_adt() {
        let mut adt = [0u8; 2048];
        let len = AdtBuilder::build_minimal_vma2(&mut adt, 512 * 1024 * 1024).unwrap();
        assert!(len > 256);
        // Root node starts with n_props=4, n_children=3
        assert_eq!(u32::from_le_bytes(adt[0..4].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(adt[4..8].try_into().unwrap()), 3);
    }

    #[test]
    fn builds_boot_args_cmdline() {
        let mut args = Arm64BootArgs::new();
        args.set_command_line("-v serial=3 debug=0x8");
        assert_eq!(&args.command_line[..21], b"-v serial=3 debug=0x8");
        assert_eq!(args.command_line[21], 0);
        // Verify exact macOS 15.5 xnu-11417.121.6 boot_args field offsets (1024-byte command_line)
        assert_eq!(core::mem::offset_of!(Arm64BootArgs, boot_flags), 1136);
        assert_eq!(core::mem::offset_of!(Arm64BootArgs, mem_size_actual), 1144);
    }
}
