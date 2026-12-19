//! Clean-room `#![no_std]` ARM64 UEFI Boot & Runtime Services Shim for Windows on ARM (WoA).
//!
//! Constructs UEFI 2.10 tables (`EFI_SYSTEM_TABLE`, `EFI_BOOT_SERVICES`, `EFI_RUNTIME_SERVICES`,
//! `EFI_LOADED_IMAGE_PROTOCOL`, `EFI_SIMPLE_FILE_SYSTEM_PROTOCOL`, `EFI_GRAPHICS_OUTPUT_PROTOCOL`,
//! `EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL`, `EFI_SIMPLE_TEXT_INPUT_PROTOCOL`, `EFI_DEVICE_PATH_PROTOCOL`)
//! inside guest RAM where every function pointer targets a 2-instruction ARM64 trampoline:
//!   `hvc #(0x5500 + svc_id); ret`
//!
//! When `bootaa64.efi` / `winload.efi` invokes a UEFI service, the DBT traps on `ExitReason::Hvc`,
//! calls `handle_hvc(imm16, cpu)`, and returns `EFI_STATUS` in `X0`.

use core::fmt::Write;
use core::ptr::{copy_nonoverlapping, read_unaligned, write_bytes, write_unaligned};
use dbt_arm64e::CpuState;

use crate::serial::SerialPort;

pub const HVC_UEFI_BASE: u16 = 0x5500;
pub const HVC_UEFI_COUNT: u16 = 96;

// UEFI status codes (64-bit)
const EFI_SUCCESS: u64 = 0;
const EFI_ERR: u64 = 1u64 << 63;
const EFI_INVALID_PARAMETER: u64 = EFI_ERR | 2;
const EFI_UNSUPPORTED: u64 = EFI_ERR | 3;
const EFI_BUFFER_TOO_SMALL: u64 = EFI_ERR | 5;
const EFI_NOT_READY: u64 = EFI_ERR | 6;
const EFI_OUT_OF_RESOURCES: u64 = EFI_ERR | 9;
const EFI_NOT_FOUND: u64 = EFI_ERR | 14;

// Well-known synthetic handles
pub const HANDLE_IMAGE: u64 = 0x0000_0000_5349_0001;
pub const HANDLE_ESP: u64 = 0x0000_0000_5349_0002;
pub const HANDLE_GOP: u64 = 0x0000_0000_5349_0003;
pub const HANDLE_CON_OUT: u64 = 0x0000_0000_5349_0004;
pub const HANDLE_CON_IN: u64 = 0x0000_0000_5349_0005;
pub const HANDLE_DISK: u64 = 0x0000_0000_5349_0006;

// UEFI GUIDs (little-endian raw 16 bytes)
const GUID_ACPI_20: [u8; 16] = [
    0x71, 0xE8, 0x68, 0x88, 0xF1, 0xE4, 0xD3, 0x11, 0xBC, 0x22, 0x00, 0x80, 0xC7, 0x3C, 0x88, 0x81,
];
const GUID_LOADED_IMAGE: [u8; 16] = [
    0xA1, 0x31, 0x1B, 0x5B, 0x62, 0x95, 0xD2, 0x11, 0x8E, 0x3F, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B,
];
const GUID_SIMPLE_FS: [u8; 16] = [
    0x22, 0x5B, 0x4E, 0x96, 0x59, 0x64, 0xD2, 0x11, 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B,
];
const GUID_BLOCK_IO: [u8; 16] = [
    0x21, 0x5B, 0x4E, 0x96, 0x59, 0x64, 0xD2, 0x11, 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B,
];
const GUID_DISK_IO: [u8; 16] = [
    0x71, 0x51, 0x34, 0xCE, 0x0B, 0xBA, 0xD2, 0x11, 0x8E, 0x4F, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B,
];
const GUID_GOP: [u8; 16] = [
    0xDE, 0xA9, 0x42, 0x90, 0xDC, 0x23, 0x38, 0x4A, 0x96, 0xFB, 0x7A, 0xDE, 0xD0, 0x80, 0x51, 0x6A,
];
const GUID_DEVICE_PATH: [u8; 16] = [
    0x91, 0x6E, 0x57, 0x09, 0x3F, 0x6D, 0xD2, 0x11, 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B,
];
const GUID_FILE_INFO: [u8; 16] = [
    0x92, 0x6E, 0x57, 0x09, 0x3F, 0x6D, 0xD2, 0x11, 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B,
];
const GUID_FILE_SYSTEM_INFO: [u8; 16] = [
    0x93, 0x6E, 0x57, 0x09, 0x3F, 0x6D, 0xD2, 0x11, 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B,
];

// HVC service IDs (offset from HVC_UEFI_BASE = 0x5500)
const SVC_UNSUPPORTED: u16 = 0;
// Boot Services
const SVC_BS_RAISE_TPL: u16 = 1;
const SVC_BS_RESTORE_TPL: u16 = 2;
const SVC_BS_ALLOC_PAGES: u16 = 3;
const SVC_BS_FREE_PAGES: u16 = 4;
const SVC_BS_GET_MEM_MAP: u16 = 5;
const SVC_BS_ALLOC_POOL: u16 = 6;
const SVC_BS_FREE_POOL: u16 = 7;
const SVC_BS_CREATE_EVENT: u16 = 8;
const SVC_BS_SET_TIMER: u16 = 9;
const SVC_BS_WAIT_FOR_EVENT: u16 = 10;
const SVC_BS_SIGNAL_EVENT: u16 = 11;
const SVC_BS_CLOSE_EVENT: u16 = 12;
const SVC_BS_CHECK_EVENT: u16 = 13;
const SVC_BS_HANDLE_PROTOCOL: u16 = 14;
const SVC_BS_LOCATE_HANDLE: u16 = 15;
const SVC_BS_LOCATE_DEV_PATH: u16 = 16;
const SVC_BS_EXIT_BOOT_SERVICES: u16 = 17;
const SVC_BS_GET_MONOTONIC: u16 = 18;
const SVC_BS_STALL: u16 = 19;
const SVC_BS_SET_WATCHDOG: u16 = 20;
const SVC_BS_OPEN_PROTOCOL: u16 = 21;
const SVC_BS_CLOSE_PROTOCOL: u16 = 22;
const SVC_BS_LOCATE_HANDLE_BUF: u16 = 23;
const SVC_BS_LOCATE_PROTOCOL: u16 = 24;
const SVC_BS_COPY_MEM: u16 = 25;
const SVC_BS_SET_MEM: u16 = 26;
const SVC_BS_CALC_CRC32: u16 = 27;
const SVC_BS_PROTOCOLS_PER_HANDLE: u16 = 28;
const SVC_BS_EXIT: u16 = 29;
// Runtime Services
const SVC_RT_GET_TIME: u16 = 32;
const SVC_RT_SET_VIRTUAL_ADDR_MAP: u16 = 33;
const SVC_RT_GET_VARIABLE: u16 = 34;
const SVC_RT_GET_NEXT_VAR_NAME: u16 = 35;
const SVC_RT_SET_VARIABLE: u16 = 36;
const SVC_RT_RESET_SYSTEM: u16 = 37;
// ConOut / ConIn
const SVC_CON_OUT_RESET: u16 = 40;
const SVC_CON_OUT_STRING: u16 = 41;
const SVC_CON_OUT_QUERY_MODE: u16 = 42;
const SVC_CON_OUT_SET_MODE: u16 = 43;
const SVC_CON_OUT_SET_ATTR: u16 = 44;
const SVC_CON_OUT_CLEAR: u16 = 45;
const SVC_CON_OUT_SET_CURSOR: u16 = 46;
const SVC_CON_OUT_ENABLE_CURSOR: u16 = 47;
const SVC_CON_IN_RESET: u16 = 48;
const SVC_CON_IN_READ_KEY: u16 = 49;
// GOP
const SVC_GOP_QUERY_MODE: u16 = 52;
const SVC_GOP_SET_MODE: u16 = 53;
const SVC_GOP_BLT: u16 = 54;
// SimpleFileSystem & FileProtocol
const SVC_SFS_OPEN_VOLUME: u16 = 56;
const SVC_FILE_OPEN: u16 = 57;
const SVC_FILE_CLOSE: u16 = 58;
const SVC_FILE_READ: u16 = 59;
const SVC_FILE_GET_POS: u16 = 60;
const SVC_FILE_SET_POS: u16 = 61;
const SVC_FILE_GET_INFO: u16 = 62;
const SVC_FILE_FLUSH: u16 = 63;
// BlockIo & DiskIo
const SVC_BLOCK_IO_RESET: u16 = 64;
const SVC_BLOCK_IO_READ: u16 = 65;
const SVC_BLOCK_IO_WRITE: u16 = 66;
const SVC_BLOCK_IO_FLUSH: u16 = 67;
const SVC_DISK_IO_READ: u16 = 68;
const SVC_DISK_IO_WRITE: u16 = 69;

#[derive(Clone, Copy)]
pub struct VirtualFile {
    pub path: &'static str,
    pub ptr: u64,
    pub len: usize,
}

#[derive(Clone, Copy)]
struct OpenFile {
    active: bool,
    is_root: bool,
    vfile_idx: usize,
    pos: usize,
    proto_addr: u64,
}

impl OpenFile {
    const fn empty() -> Self {
        Self { active: false, is_root: false, vfile_idx: 0, pos: 0, proto_addr: 0 }
    }
}

pub struct UefiShimState {
    pub active: bool,
    pub boot_services_exited: bool,
    pub fw_base: u64,
    pub system_table_addr: u64,
    pub boot_services_addr: u64,
    pub runtime_services_addr: u64,
    pub loaded_image_addr: u64,
    pub sfs_addr: u64,
    pub gop_addr: u64,
    pub gop_mode_addr: u64,
    pub gop_info_addr: u64,
    pub con_out_addr: u64,
    pub con_in_addr: u64,
    pub esp_devpath_addr: u64,
    pub disk_devpath_addr: u64,
    pub img_devpath_addr: u64,
    pub disk_block_io_addr: u64,
    pub part_block_io_addr: u64,
    pub disk_io_addr: u64,
    pub part_disk_io_addr: u64,
    // Backing GPT+FAT32 disk image in guest RAM (or bare-metal NVMe when use_nvme=true)
    pub disk_ptr: u64,
    pub disk_len: usize,
    pub use_nvme: bool,
    pub nvme_lbas: u64,
    pub part_start_lba: u64,
    pub part_blocks: u64,
    pub part_guid: [u8; 16],
    pub block_reads: u64,
    pub block_bytes: u64,
    // Guest RAM allocator for AllocatePages / AllocatePool
    pub ram_base: u64,
    pub ram_end: u64,
    pub alloc_next_page: u64,
    pub pool_next: u64,
    pub pool_end: u64,
    pub map_key: u64,
    pub tpl: u64,
    pub monotonic: u64,
    pub call_count: u64,
    // Framebuffer
    pub fb_base: u64,
    pub fb_w: u32,
    pub fb_h: u32,
    pub fb_pitch: u32,
    // Virtual ESP files
    pub files: [Option<VirtualFile>; 16],
    pub num_files: usize,
    open_files: [OpenFile; 16],
    next_file_proto_addr: u64,
}

impl UefiShimState {
    const fn new() -> Self {
        Self {
            active: false,
            boot_services_exited: false,
            fw_base: 0,
            system_table_addr: 0,
            boot_services_addr: 0,
            runtime_services_addr: 0,
            loaded_image_addr: 0,
            sfs_addr: 0,
            gop_addr: 0,
            gop_mode_addr: 0,
            gop_info_addr: 0,
            con_out_addr: 0,
            con_in_addr: 0,
            esp_devpath_addr: 0,
            disk_devpath_addr: 0,
            img_devpath_addr: 0,
            disk_block_io_addr: 0,
            part_block_io_addr: 0,
            disk_io_addr: 0,
            part_disk_io_addr: 0,
            disk_ptr: 0,
            disk_len: 0,
            use_nvme: false,
            nvme_lbas: 0,
            part_start_lba: 2048,
            part_blocks: 16384,
            part_guid: [0x01, 0x00, 0x53, 0x49, 0x4C, 0x49, 0x43, 0x41, 0x01, 0x00, 0x00, 0x00, 0x57, 0x4F, 0x41, 0x31],
            block_reads: 0,
            block_bytes: 0,
            ram_base: 0,
            ram_end: 0,
            alloc_next_page: 0,
            pool_next: 0,
            pool_end: 0,
            map_key: 1,
            tpl: 4, // TPL_APPLICATION
            monotonic: 1,
            call_count: 0,
            fb_base: 0,
            fb_w: 0,
            fb_h: 0,
            fb_pitch: 0,
            files: [None; 16],
            num_files: 0,
            open_files: [OpenFile::empty(); 16],
            next_file_proto_addr: 0,
        }
    }
}

static mut SHIM: UefiShimState = UefiShimState::new();

#[inline]
fn stub_addr(fw_base: u64, svc: u16) -> u64 {
    fw_base + (svc as u64) * 8
}

#[inline]
unsafe fn wr64(addr: u64, val: u64) {
    unsafe { write_unaligned(addr as *mut u64, val) };
}

#[inline]
unsafe fn wr32(addr: u64, val: u32) {
    unsafe { write_unaligned(addr as *mut u32, val) };
}

#[inline]
unsafe fn wr16(addr: u64, val: u16) {
    unsafe { write_unaligned(addr as *mut u16, val) };
}

#[inline]
unsafe fn wr8(addr: u64, val: u8) {
    unsafe { write_unaligned(addr as *mut u8, val) };
}

#[inline]
unsafe fn wr_hdr(addr: u64, sig: u64, rev: u32, hdr_size: u32) {
    unsafe {
        wr64(addr, sig);
        wr32(addr + 8, rev);
        wr32(addr + 12, hdr_size);
        wr32(addr + 16, 0);
        wr32(addr + 20, 0);
    }
}

/// Register a virtual file accessible via `EFI_SIMPLE_FILE_SYSTEM_PROTOCOL`.
pub fn register_file(path: &'static str, ptr: u64, len: usize) {
    unsafe {
        let s = &mut *core::ptr::addr_of_mut!(SHIM);
        if s.num_files < s.files.len() {
            s.files[s.num_files] = Some(VirtualFile { path, ptr, len });
            s.num_files += 1;
        }
    }
}

/// Clear registered virtual files before a fresh WoA boot.
pub fn reset_files() {
    unsafe {
        let s = &mut *core::ptr::addr_of_mut!(SHIM);
        s.files = [None; 16];
        s.num_files = 0;
        s.disk_ptr = 0;
        s.disk_len = 0;
        s.use_nvme = false;
        s.nvme_lbas = 0;
    }
}

/// Attach bare-metal NVMe (`crate::nvme`) as the backing block device for `HANDLE_DISK`/`HANDLE_ESP`.
pub fn set_nvme_disk() {
    if !crate::nvme::is_ready() {
        return;
    }
    unsafe {
        let s = &mut *core::ptr::addr_of_mut!(SHIM);
        let total_lbas = crate::nvme::capacity_sectors_512();
        s.disk_ptr = 0;
        s.disk_len = 0;
        s.use_nvme = true;
        s.nvme_lbas = total_lbas;
        s.part_start_lba = 0;
        s.part_blocks = total_lbas.max(1);
        let mut sec = [0u8; 512];
        if crate::nvme::read_sectors(1, &mut sec) && &sec[0..8] == b"EFI PART" {
            let part_lba = u64::from_le_bytes(sec[72..80].try_into().unwrap());
            if crate::nvme::read_sectors(part_lba, &mut sec) {
                let first_lba = u64::from_le_bytes(sec[32..40].try_into().unwrap());
                let last_lba = u64::from_le_bytes(sec[40..48].try_into().unwrap());
                if first_lba > 0 && last_lba >= first_lba && (last_lba + 1) <= total_lbas {
                    s.part_start_lba = first_lba;
                    s.part_blocks = last_lba - first_lba + 1;
                    s.part_guid.copy_from_slice(&sec[16..32]);
                }
            }
        }
    }
}

/// Attach a GPT+FAT32 raw disk image in guest RAM to `HANDLE_DISK` and `HANDLE_ESP`.
/// Automatically parses GPT partition entry 0 if a valid `"EFI PART"` header exists at LBA 1.
pub fn set_disk_image(ptr: u64, len: usize) {
    unsafe {
        let s = &mut *core::ptr::addr_of_mut!(SHIM);
        s.disk_ptr = ptr;
        s.disk_len = len;
        let total_lbas = (len as u64) / 512;
        s.part_start_lba = 0;
        s.part_blocks = total_lbas.max(1);
        // Check GPT header at LBA 1 (offset 512)
        if len >= 2048 {
            let hdr = core::slice::from_raw_parts((ptr + 512) as *const u8, 92);
            if &hdr[0..8] == b"EFI PART" {
                let part_lba = u64::from_le_bytes(hdr[72..80].try_into().unwrap());
                let entry_off = (part_lba as usize).saturating_mul(512);
                if entry_off + 128 <= len {
                    let ent = core::slice::from_raw_parts((ptr + entry_off as u64) as *const u8, 128);
                    let first_lba = u64::from_le_bytes(ent[32..40].try_into().unwrap());
                    let last_lba = u64::from_le_bytes(ent[40..48].try_into().unwrap());
                    if first_lba > 0 && last_lba >= first_lba && (last_lba + 1) <= total_lbas {
                        s.part_start_lba = first_lba;
                        s.part_blocks = last_lba - first_lba + 1;
                        s.part_guid.copy_from_slice(&ent[16..32]);
                    }
                }
            }
        }
    }
}

/// Initialize the ARM64 UEFI tables and HVC trampoline block at `fw_base` (needs 256 KiB).
/// Returns `(image_handle, system_table_addr)`.
pub unsafe fn init(
    fw_base: u64,
    ram_base: u64,
    ram_end: u64,
    alloc_start: u64,
    image_base: u64,
    image_size: u64,
    rsdp_phys: u64,
    fb_base: u64,
    fb_w: u32,
    fb_h: u32,
    fb_pitch: u32,
) -> (u64, u64) {
    let s = unsafe { &mut *core::ptr::addr_of_mut!(SHIM) };
    let saved_files = s.files;
    let saved_num = s.num_files;
    let saved_disk_ptr = s.disk_ptr;
    let saved_disk_len = s.disk_len;
    let saved_use_nvme = s.use_nvme;
    let saved_nvme_lbas = s.nvme_lbas;
    let saved_part_start = s.part_start_lba;
    let saved_part_blocks = s.part_blocks;
    let saved_part_guid = s.part_guid;
    *s = UefiShimState::new();
    s.files = saved_files;
    s.num_files = saved_num;
    s.disk_ptr = saved_disk_ptr;
    s.disk_len = saved_disk_len;
    s.use_nvme = saved_use_nvme;
    s.nvme_lbas = saved_nvme_lbas;
    s.part_start_lba = saved_part_start;
    s.part_blocks = saved_part_blocks;
    s.part_guid = saved_part_guid;
    s.active = true;
    s.fw_base = fw_base;
    s.ram_base = ram_base;
    s.ram_end = ram_end;
    // Reserve 16 MiB for pool allocations and the rest up to ram_end for AllocatePages
    s.pool_next = (alloc_start + 0xFFF) & !0xFFF;
    s.pool_end = (s.pool_next + 16 * 1024 * 1024).min(ram_end);
    s.alloc_next_page = (s.pool_end + 0xFFF) & !0xFFF;
    s.fb_base = fb_base;
    s.fb_w = fb_w;
    s.fb_h = fb_h;
    s.fb_pitch = fb_pitch;

    // Zero 256 KiB firmware table area
    unsafe { write_bytes(fw_base as *mut u8, 0, 256 * 1024) };

    // 1. Emit ARM64 HVC trampolines at fw_base + 0x0000..0x0300
    //    `hvc #(0x5500 + id)` = 0xD400_0002 | ((imm16 as u32) << 5)
    //    `ret`                = 0xD65F_03C0
    for id in 0..HVC_UEFI_COUNT {
        let imm16 = HVC_UEFI_BASE + id;
        let hvc_insn = 0xD400_0002u32 | ((imm16 as u32) << 5);
        let a = stub_addr(fw_base, id);
        unsafe {
            wr32(a, hvc_insn);
            wr32(a + 4, 0xD65F_03C0);
        }
    }

    let mut cur = fw_base + 0x1000;
    let mut alloc_fw = |size: u64| -> u64 {
        let out = (cur + 15) & !15;
        cur = out + size;
        out
    };

    // Vendor string "Silica\0" (UTF-16LE)
    let vendor_addr = alloc_fw(32);
    for (i, &c) in b"Silica\0".iter().enumerate() {
        unsafe { wr16(vendor_addr + (i as u64) * 2, c as u16) };
    }

    // Disk DevicePath: ACPI(PNP0A03, 0) [12B] + PCI(0, 1) [6B] + End [4B]
    let disk_dp = alloc_fw(32);
    unsafe {
        // ACPI HID PNP0A03 = 0x0A0341D0
        wr8(disk_dp, 0x02);
        wr8(disk_dp + 1, 0x01);
        wr16(disk_dp + 2, 12);
        wr32(disk_dp + 4, 0x0A03_41D0);
        wr32(disk_dp + 8, 0);
        // PCI(Function=0, Device=1)
        wr8(disk_dp + 12, 0x01);
        wr8(disk_dp + 13, 0x01);
        wr16(disk_dp + 14, 6);
        wr8(disk_dp + 16, 0);
        wr8(disk_dp + 17, 1);
        // End
        wr8(disk_dp + 18, 0x7F);
        wr8(disk_dp + 19, 0xFF);
        wr16(disk_dp + 20, 4);
    }
    s.disk_devpath_addr = disk_dp;

    // ESP DevicePath: ACPI(PNP0A03, 0) [12B] + PCI(0, 1) [6B] + HD(1, GPT, ...) [42B] + End [4B]
    let esp_dp = alloc_fw(80);
    unsafe {
        copy_nonoverlapping(disk_dp as *const u8, esp_dp as *mut u8, 18);
        let hd = esp_dp + 18;
        wr8(hd, 0x04); // Media Device Path
        wr8(hd + 1, 0x01); // Hard Drive
        wr16(hd + 2, 42); // Length = 42 bytes
        wr32(hd + 4, 1); // PartitionNumber = 1
        wr64(hd + 8, s.part_start_lba);
        wr64(hd + 16, s.part_blocks);
        copy_nonoverlapping(s.part_guid.as_ptr(), (hd + 24) as *mut u8, 16);
        wr8(hd + 40, 0x02); // MBRType = GPT
        wr8(hd + 41, 0x02); // SignatureType = GUID
        // End of Hardware Device Path at +60
        wr8(hd + 42, 0x7F);
        wr8(hd + 43, 0xFF);
        wr16(hd + 44, 4);
    }
    s.esp_devpath_addr = esp_dp;

    // FilePath DevicePath for `\EFI\Boot\bootaa64.efi`
    let img_dp = alloc_fw(96);
    let dp_str = b"\\EFI\\Boot\\bootaa64.efi\0";
    let dp_len = 4 + dp_str.len() * 2;
    unsafe {
        wr8(img_dp, 0x04); // Media Device Path
        wr8(img_dp + 1, 0x04); // File Path
        wr16(img_dp + 2, dp_len as u16);
        for (i, &b) in dp_str.iter().enumerate() {
            wr16(img_dp + 4 + (i as u64) * 2, b as u16);
        }
        let end_off = img_dp + dp_len as u64;
        wr8(end_off, 0x7F);
        wr8(end_off + 1, 0xFF);
        wr16(end_off + 2, 4);
    }
    s.img_devpath_addr = img_dp;

    // 2. EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL (80 bytes) + Mode (24 bytes)
    let con_out_mode = alloc_fw(32);
    unsafe {
        wr32(con_out_mode, 1); // MaxMode = 1
        wr32(con_out_mode + 4, 0); // Mode = 0
        wr32(con_out_mode + 8, 0x07); // Attribute
    }
    let con_out = alloc_fw(80);
    unsafe {
        wr64(con_out, stub_addr(fw_base, SVC_CON_OUT_RESET));
        wr64(con_out + 8, stub_addr(fw_base, SVC_CON_OUT_STRING));
        wr64(con_out + 16, stub_addr(fw_base, SVC_CON_OUT_RESET)); // TestString
        wr64(con_out + 24, stub_addr(fw_base, SVC_CON_OUT_QUERY_MODE));
        wr64(con_out + 32, stub_addr(fw_base, SVC_CON_OUT_SET_MODE));
        wr64(con_out + 40, stub_addr(fw_base, SVC_CON_OUT_SET_ATTR));
        wr64(con_out + 48, stub_addr(fw_base, SVC_CON_OUT_CLEAR));
        wr64(con_out + 56, stub_addr(fw_base, SVC_CON_OUT_SET_CURSOR));
        wr64(con_out + 64, stub_addr(fw_base, SVC_CON_OUT_ENABLE_CURSOR));
        wr64(con_out + 72, con_out_mode);
    }
    s.con_out_addr = con_out;

    // 3. EFI_SIMPLE_TEXT_INPUT_PROTOCOL (24 bytes)
    let con_in = alloc_fw(24);
    unsafe {
        wr64(con_in, stub_addr(fw_base, SVC_CON_IN_RESET));
        wr64(con_in + 8, stub_addr(fw_base, SVC_CON_IN_READ_KEY));
        wr64(con_in + 16, 0x5349_E001); // WaitForKey event
    }
    s.con_in_addr = con_in;

    // 4. EFI_GRAPHICS_OUTPUT_PROTOCOL
    let gop_info = alloc_fw(40);
    let pixels_per_line = if fb_pitch >= 4 { fb_pitch / 4 } else { fb_w };
    unsafe {
        wr32(gop_info, 0); // Version
        wr32(gop_info + 4, fb_w);
        wr32(gop_info + 8, fb_h);
        wr32(gop_info + 12, 1); // PixelBlueGreenRedReserved8BitPerColor
        wr32(gop_info + 32, pixels_per_line);
    }
    let gop_mode = alloc_fw(40);
    let fb_size = (fb_pitch as u64).saturating_mul(fb_h as u64);
    unsafe {
        wr32(gop_mode, 1); // MaxMode
        wr32(gop_mode + 4, 0); // Mode
        wr64(gop_mode + 8, gop_info);
        wr64(gop_mode + 16, 36); // SizeOfInfo
        wr64(gop_mode + 24, fb_base);
        wr64(gop_mode + 32, fb_size);
    }
    let gop = alloc_fw(32);
    unsafe {
        wr64(gop, stub_addr(fw_base, SVC_GOP_QUERY_MODE));
        wr64(gop + 8, stub_addr(fw_base, SVC_GOP_SET_MODE));
        wr64(gop + 16, stub_addr(fw_base, SVC_GOP_BLT));
        wr64(gop + 24, gop_mode);
    }
    s.gop_info_addr = gop_info;
    s.gop_mode_addr = gop_mode;
    s.gop_addr = gop;

    // 5. EFI_SIMPLE_FILE_SYSTEM_PROTOCOL (16 bytes)
    let sfs = alloc_fw(16);
    unsafe {
        wr64(sfs, 0x0001_0000); // Revision
        wr64(sfs + 8, stub_addr(fw_base, SVC_SFS_OPEN_VOLUME));
    }
    s.sfs_addr = sfs;

    // 5b. EFI_BLOCK_IO_PROTOCOL + EFI_BLOCK_IO_MEDIA (whole disk + partition 1) & EFI_DISK_IO_PROTOCOL
    let total_disk_lbas = if s.use_nvme {
        s.nvme_lbas
    } else {
        (s.disk_len as u64) / 512
    }
    .max(s.part_start_lba + s.part_blocks);
    let disk_media = alloc_fw(32);
    unsafe {
        wr32(disk_media, 1); // MediaId = 1
        wr8(disk_media + 4, 0); // RemovableMedia = false
        wr8(disk_media + 5, 1); // MediaPresent = true
        wr8(disk_media + 6, 0); // LogicalPartition = false (whole disk)
        wr8(disk_media + 7, 1); // ReadOnly = true
        wr32(disk_media + 12, 512); // BlockSize
        wr32(disk_media + 16, 1); // IoAlign
        wr64(disk_media + 24, total_disk_lbas.saturating_sub(1)); // LastBlock
    }
    let disk_bio = alloc_fw(48);
    unsafe {
        wr64(disk_bio, 0x0001_0000); // EFI_BLOCK_IO_PROTOCOL_REVISION
        wr64(disk_bio + 8, disk_media);
        wr64(disk_bio + 16, stub_addr(fw_base, SVC_BLOCK_IO_RESET));
        wr64(disk_bio + 24, stub_addr(fw_base, SVC_BLOCK_IO_READ));
        wr64(disk_bio + 32, stub_addr(fw_base, SVC_BLOCK_IO_WRITE));
        wr64(disk_bio + 40, stub_addr(fw_base, SVC_BLOCK_IO_FLUSH));
    }
    s.disk_block_io_addr = disk_bio;

    let part_media = alloc_fw(32);
    unsafe {
        wr32(part_media, 1); // MediaId = 1
        wr8(part_media + 4, 0); // RemovableMedia = false
        wr8(part_media + 5, 1); // MediaPresent = true
        wr8(part_media + 6, 1); // LogicalPartition = true
        wr8(part_media + 7, 1); // ReadOnly = true
        wr32(part_media + 12, 512); // BlockSize
        wr32(part_media + 16, 1); // IoAlign
        wr64(part_media + 24, s.part_blocks.saturating_sub(1)); // LastBlock
    }
    let part_bio = alloc_fw(48);
    unsafe {
        wr64(part_bio, 0x0001_0000);
        wr64(part_bio + 8, part_media);
        wr64(part_bio + 16, stub_addr(fw_base, SVC_BLOCK_IO_RESET));
        wr64(part_bio + 24, stub_addr(fw_base, SVC_BLOCK_IO_READ));
        wr64(part_bio + 32, stub_addr(fw_base, SVC_BLOCK_IO_WRITE));
        wr64(part_bio + 40, stub_addr(fw_base, SVC_BLOCK_IO_FLUSH));
    }
    s.part_block_io_addr = part_bio;

    let disk_dio = alloc_fw(24);
    unsafe {
        wr64(disk_dio, 0x0001_0000);
        wr64(disk_dio + 8, stub_addr(fw_base, SVC_DISK_IO_READ));
        wr64(disk_dio + 16, stub_addr(fw_base, SVC_DISK_IO_WRITE));
    }
    s.disk_io_addr = disk_dio;

    let part_dio = alloc_fw(24);
    unsafe {
        wr64(part_dio, 0x0001_0000);
        wr64(part_dio + 8, stub_addr(fw_base, SVC_DISK_IO_READ));
        wr64(part_dio + 16, stub_addr(fw_base, SVC_DISK_IO_WRITE));
    }
    s.part_disk_io_addr = part_dio;

    // 6. EFI_BOOT_SERVICES (376 bytes = 24 hdr + 44 fn ptrs)
    let bs = alloc_fw(384);
    unsafe {
        wr_hdr(bs, 0x5652_4553_544F_4F42, 0x0002_0064, 376); // "BOOTSERV"
        let unsup = stub_addr(fw_base, SVC_UNSUPPORTED);
        for i in 0..44u64 {
            wr64(bs + 24 + i * 8, unsup);
        }
        let set_bs = |idx: u64, svc: u16| wr64(bs + 24 + idx * 8, stub_addr(fw_base, svc));
        set_bs(0, SVC_BS_RAISE_TPL);
        set_bs(1, SVC_BS_RESTORE_TPL);
        set_bs(2, SVC_BS_ALLOC_PAGES);
        set_bs(3, SVC_BS_FREE_PAGES);
        set_bs(4, SVC_BS_GET_MEM_MAP);
        set_bs(5, SVC_BS_ALLOC_POOL);
        set_bs(6, SVC_BS_FREE_POOL);
        set_bs(7, SVC_BS_CREATE_EVENT);
        set_bs(8, SVC_BS_SET_TIMER);
        set_bs(9, SVC_BS_WAIT_FOR_EVENT);
        set_bs(10, SVC_BS_SIGNAL_EVENT);
        set_bs(11, SVC_BS_CLOSE_EVENT);
        set_bs(12, SVC_BS_CHECK_EVENT);
        set_bs(16, SVC_BS_HANDLE_PROTOCOL);
        set_bs(19, SVC_BS_LOCATE_HANDLE);
        set_bs(20, SVC_BS_LOCATE_DEV_PATH);
        set_bs(24, SVC_BS_EXIT);
        set_bs(26, SVC_BS_EXIT_BOOT_SERVICES);
        set_bs(27, SVC_BS_GET_MONOTONIC);
        set_bs(28, SVC_BS_STALL);
        set_bs(29, SVC_BS_SET_WATCHDOG);
        set_bs(32, SVC_BS_OPEN_PROTOCOL);
        set_bs(33, SVC_BS_CLOSE_PROTOCOL);
        set_bs(35, SVC_BS_PROTOCOLS_PER_HANDLE);
        set_bs(36, SVC_BS_LOCATE_HANDLE_BUF);
        set_bs(37, SVC_BS_LOCATE_PROTOCOL);
        set_bs(40, SVC_BS_CALC_CRC32);
        set_bs(41, SVC_BS_COPY_MEM);
        set_bs(42, SVC_BS_SET_MEM);
    }
    s.boot_services_addr = bs;

    // 7. EFI_RUNTIME_SERVICES (136 bytes = 24 hdr + 14 fn ptrs)
    let rt = alloc_fw(144);
    unsafe {
        wr_hdr(rt, 0x5652_4553_544E_5552, 0x0002_0064, 136); // "RUNTSERV"
        let unsup = stub_addr(fw_base, SVC_UNSUPPORTED);
        for i in 0..14u64 {
            wr64(rt + 24 + i * 8, unsup);
        }
        let set_rt = |idx: u64, svc: u16| wr64(rt + 24 + idx * 8, stub_addr(fw_base, svc));
        set_rt(0, SVC_RT_GET_TIME);
        set_rt(4, SVC_RT_SET_VIRTUAL_ADDR_MAP);
        set_rt(6, SVC_RT_GET_VARIABLE);
        set_rt(7, SVC_RT_GET_NEXT_VAR_NAME);
        set_rt(8, SVC_RT_SET_VARIABLE);
        set_rt(10, SVC_RT_RESET_SYSTEM);
    }
    s.runtime_services_addr = rt;

    // 8. Configuration Table (1 entry: ACPI 2.0 RSDP)
    let cfg_tbl = alloc_fw(32);
    unsafe {
        copy_nonoverlapping(GUID_ACPI_20.as_ptr(), cfg_tbl as *mut u8, 16);
        wr64(cfg_tbl + 16, rsdp_phys);
    }

    // 9. EFI_SYSTEM_TABLE (120 bytes)
    let st = alloc_fw(128);
    unsafe {
        wr_hdr(st, 0x5453_5953_2049_4249, 0x0002_0064, 120); // "IBI SYST"
        wr64(st + 24, vendor_addr);
        wr32(st + 32, 0x0001_0000);
        wr64(st + 40, HANDLE_CON_IN);
        wr64(st + 48, con_in);
        wr64(st + 56, HANDLE_CON_OUT);
        wr64(st + 64, con_out);
        wr64(st + 72, HANDLE_CON_OUT);
        wr64(st + 80, con_out);
        wr64(st + 88, rt);
        wr64(st + 96, bs);
        wr64(st + 104, 1); // NumberOfTableEntries
        wr64(st + 112, cfg_tbl);
    }
    s.system_table_addr = st;

    // 10. EFI_LOADED_IMAGE_PROTOCOL (96 bytes)
    let li = alloc_fw(96);
    unsafe {
        wr32(li, 0x1000); // Revision
        wr64(li + 8, 0); // ParentHandle
        wr64(li + 16, st);
        wr64(li + 24, HANDLE_ESP); // DeviceHandle
        wr64(li + 32, img_dp); // FilePath
        wr64(li + 64, image_base);
        wr64(li + 72, image_size);
        wr32(li + 80, 1); // EfiLoaderCode
        wr32(li + 84, 2); // EfiLoaderData
    }
    s.loaded_image_addr = li;

    // Reserve space for dynamically opened EFI_FILE_PROTOCOL structs (16 * 128 bytes)
    s.next_file_proto_addr = alloc_fw(16 * 128);

    (HANDLE_IMAGE, st)
}

#[inline]
pub fn is_active() -> bool {
    unsafe { (*core::ptr::addr_of!(SHIM)).active }
}

#[inline]
pub fn boot_services_exited() -> bool {
    unsafe { (*core::ptr::addr_of!(SHIM)).boot_services_exited }
}

unsafe fn read_guid(addr: u64) -> Option<[u8; 16]> {
    if addr == 0 {
        return None;
    }
    let mut g = [0u8; 16];
    unsafe { copy_nonoverlapping(addr as *const u8, g.as_mut_ptr(), 16) };
    Some(g)
}

fn read_utf16_ascii(addr: u64, out: &mut [u8]) -> usize {
    if addr == 0 {
        return 0;
    }
    let mut n = 0usize;
    while n < out.len() {
        let ch = unsafe { read_unaligned((addr + (n as u64) * 2) as *const u16) };
        if ch == 0 {
            break;
        }
        out[n] = if ch < 0x80 { ch as u8 } else { b'?' };
        n += 1;
    }
    n
}

fn eq_path_ignore_case(a: &str, b: &[u8]) -> bool {
    let norm = |c: u8| -> u8 {
        if c == b'/' {
            b'\\'
        } else if c.is_ascii_uppercase() {
            c + 32
        } else {
            c
        }
    };
    let a = a.as_bytes();
    let a = if a.first() == Some(&b'\\') || a.first() == Some(&b'/') { &a[1..] } else { a };
    let b = if b.first() == Some(&b'\\') || b.first() == Some(&b'/') { &b[1..] } else { b };
    if a.len() != b.len() {
        return false;
    }
    for i in 0..a.len() {
        if norm(a[i]) != norm(b[i]) {
            return false;
        }
    }
    true
}

unsafe fn alloc_file_proto(s: &mut UefiShimState, is_root: bool, vfile_idx: usize) -> Option<u64> {
    let slot = s.open_files.iter().position(|f| !f.active)?;
    let addr = s.next_file_proto_addr + (slot as u64) * 128;
    let fw = s.fw_base;
    unsafe {
        write_bytes(addr as *mut u8, 0, 128);
        wr64(addr, 0x0001_0000); // Revision
        wr64(addr + 8, stub_addr(fw, SVC_FILE_OPEN));
        wr64(addr + 16, stub_addr(fw, SVC_FILE_CLOSE));
        wr64(addr + 24, stub_addr(fw, SVC_UNSUPPORTED)); // Delete
        wr64(addr + 32, stub_addr(fw, SVC_FILE_READ));
        wr64(addr + 40, stub_addr(fw, SVC_UNSUPPORTED)); // Write
        wr64(addr + 48, stub_addr(fw, SVC_FILE_GET_POS));
        wr64(addr + 56, stub_addr(fw, SVC_FILE_SET_POS));
        wr64(addr + 64, stub_addr(fw, SVC_FILE_GET_INFO));
        wr64(addr + 72, stub_addr(fw, SVC_UNSUPPORTED)); // SetInfo
        wr64(addr + 80, stub_addr(fw, SVC_FILE_FLUSH));
    }
    s.open_files[slot] = OpenFile { active: true, is_root, vfile_idx, pos: 0, proto_addr: addr };
    Some(addr)
}

fn find_protocol(s: &UefiShimState, handle: u64, guid: &[u8; 16]) -> Option<u64> {
    if guid == &GUID_LOADED_IMAGE && handle == HANDLE_IMAGE {
        return Some(s.loaded_image_addr);
    }
    if guid == &GUID_SIMPLE_FS && handle == HANDLE_ESP {
        return Some(s.sfs_addr);
    }
    if guid == &GUID_BLOCK_IO {
        if handle == HANDLE_DISK {
            return Some(s.disk_block_io_addr);
        }
        if handle == HANDLE_ESP {
            return Some(s.part_block_io_addr);
        }
    }
    if guid == &GUID_DISK_IO {
        if handle == HANDLE_DISK {
            return Some(s.disk_io_addr);
        }
        if handle == HANDLE_ESP {
            return Some(s.part_disk_io_addr);
        }
    }
    if guid == &GUID_GOP && handle == HANDLE_GOP {
        return Some(s.gop_addr);
    }
    if guid == &GUID_DEVICE_PATH {
        if handle == HANDLE_DISK {
            return Some(s.disk_devpath_addr);
        }
        if handle == HANDLE_ESP || handle == HANDLE_GOP {
            return Some(s.esp_devpath_addr);
        }
        if handle == HANDLE_IMAGE {
            return Some(s.img_devpath_addr);
        }
    }
    None
}

fn matching_handles(guid: Option<&[u8; 16]>, out: &mut [u64; 6]) -> usize {
    match guid {
        None => {
            out[0] = HANDLE_DISK;
            out[1] = HANDLE_ESP;
            out[2] = HANDLE_GOP;
            out[3] = HANDLE_IMAGE;
            4
        }
        Some(g) if g == &GUID_SIMPLE_FS => {
            out[0] = HANDLE_ESP;
            1
        }
        Some(g) if g == &GUID_GOP => {
            out[0] = HANDLE_GOP;
            1
        }
        Some(g) if g == &GUID_BLOCK_IO || g == &GUID_DISK_IO => {
            out[0] = HANDLE_DISK;
            out[1] = HANDLE_ESP;
            2
        }
        Some(g) if g == &GUID_DEVICE_PATH => {
            out[0] = HANDLE_DISK;
            out[1] = HANDLE_ESP;
            out[2] = HANDLE_GOP;
            3
        }
        _ => 0,
    }
}

fn alloc_pool_mem(s: &mut UefiShimState, size: usize) -> Option<u64> {
    let aligned = (size as u64 + 15) & !15;
    let sz = aligned.max(16);
    if s.pool_next.saturating_add(sz) > s.pool_end {
        return None;
    }
    let ptr = s.pool_next;
    s.pool_next += sz;
    unsafe { write_bytes(ptr as *mut u8, 0, sz as usize) };
    Some(ptr)
}

/// Dispatch an ARM64 UEFI HVC trampoline call (`HVC #(0x5500 + id)`).
/// Returns `true` if the HVC belonged to the UEFI shim (and `cpu.x[0]` was updated).
pub fn handle_hvc(imm16: u16, cpu: &mut CpuState) -> bool {
    if imm16 < HVC_UEFI_BASE || imm16 >= HVC_UEFI_BASE + HVC_UEFI_COUNT {
        return false;
    }
    let svc = imm16 - HVC_UEFI_BASE;
    let s = unsafe { &mut *core::ptr::addr_of_mut!(SHIM) };
    if !s.active {
        return false;
    }
    s.call_count += 1;
    let mut com = SerialPort;

    let status: u64 = unsafe {
        match svc {
            SVC_BS_RAISE_TPL => {
                let old = s.tpl;
                s.tpl = cpu.x[0];
                old
            }
            SVC_BS_RESTORE_TPL => {
                s.tpl = cpu.x[0];
                EFI_SUCCESS
            }
            SVC_BS_ALLOC_PAGES => {
                // AllocatePages(Type, MemoryType, Pages, *mut Memory)
                let alloc_type = cpu.x[0] as u32;
                let pages = cpu.x[2];
                let mem_ptr = cpu.x[3];
                let bytes = pages.saturating_mul(4096);
                if mem_ptr == 0 || bytes == 0 {
                    EFI_INVALID_PARAMETER
                } else if alloc_type == 2 {
                    // AllocateAddress: honor requested address if inside guest RAM
                    let req = read_unaligned(mem_ptr as *const u64);
                    if req >= s.ram_base && req.saturating_add(bytes) <= s.ram_end {
                        s.map_key += 1;
                        EFI_SUCCESS
                    } else {
                        EFI_OUT_OF_RESOURCES
                    }
                } else {
                    let addr = (s.alloc_next_page + 0xFFF) & !0xFFF;
                    if addr.saturating_add(bytes) > s.ram_end {
                        let _ = writeln!(
                            com,
                            "[uefi-arm64] AllocatePages OOM: req={}KB avail={}KB",
                            bytes / 1024,
                            s.ram_end.saturating_sub(addr) / 1024
                        );
                        EFI_OUT_OF_RESOURCES
                    } else {
                        s.alloc_next_page = addr + bytes;
                        s.map_key += 1;
                        wr64(mem_ptr, addr);
                        EFI_SUCCESS
                    }
                }
            }
            SVC_BS_FREE_PAGES => {
                s.map_key += 1;
                EFI_SUCCESS
            }
            SVC_BS_GET_MEM_MAP => {
                // GetMemoryMap(*mut Size, *mut Map, *mut MapKey, *mut DescSize, *mut DescVer)
                let sz_ptr = cpu.x[0];
                let map_ptr = cpu.x[1];
                let key_ptr = cpu.x[2];
                let dsz_ptr = cpu.x[3];
                let dver_ptr = cpu.x[4];
                const DESC_SZ: u64 = 48;
                // 5 descriptors:
                // 0: ram_base..ram_base+1MB           -> EfiLoaderData (2)
                // 1: ram_base+1MB..ram_base+2MB       -> EfiRuntimeServicesCode (5) + EFI_MEMORY_RUNTIME
                // 2: ram_base+2MB..ram_base+2MB+64KB  -> EfiACPIReclaimMemory (9)
                // 3: ram_base+2MB+64KB..alloc_next    -> EfiLoaderData (2)
                // 4: alloc_next..ram_end              -> EfiConventionalMemory (7)
                let total_sz = DESC_SZ * 5;
                if sz_ptr == 0 {
                    EFI_INVALID_PARAMETER
                } else {
                    let cap = read_unaligned(sz_ptr as *const u64);
                    wr64(sz_ptr, total_sz);
                    if dsz_ptr != 0 {
                        wr64(dsz_ptr, DESC_SZ);
                    }
                    if dver_ptr != 0 {
                        wr32(dver_ptr, 1);
                    }
                    if key_ptr != 0 {
                        wr64(key_ptr, s.map_key);
                    }
                    if cap < total_sz || map_ptr == 0 {
                        EFI_BUFFER_TOO_SMALL
                    } else {
                        write_bytes(map_ptr as *mut u8, 0, total_sz as usize);
                        let write_desc = |idx: u64, ty: u32, start: u64, end: u64, attr: u64| {
                            let d = map_ptr + idx * DESC_SZ;
                            let pages = end.saturating_sub(start) / 4096;
                            wr32(d, ty);
                            wr64(d + 8, start);
                            wr64(d + 16, start);
                            wr64(d + 24, pages);
                            wr64(d + 32, attr);
                        };
                        let fw_start = s.ram_base + 0x0010_0000;
                        let acpi_start = s.ram_base + 0x0020_0000;
                        let acpi_end = s.ram_base + 0x0021_0000;
                        let used_end = s.alloc_next_page.max(acpi_end);
                        write_desc(0, 2, s.ram_base, fw_start, 0x0F);
                        write_desc(1, 5, fw_start, acpi_start, 0x8000_0000_0000_000F);
                        write_desc(2, 9, acpi_start, acpi_end, 0x0F);
                        write_desc(3, 2, acpi_end, used_end, 0x0F);
                        write_desc(4, 7, used_end, s.ram_end, 0x0F);
                        EFI_SUCCESS
                    }
                }
            }
            SVC_BS_ALLOC_POOL => {
                // AllocatePool(PoolType, Size, *mut Buffer)
                let size = cpu.x[1] as usize;
                let out_ptr = cpu.x[2];
                if out_ptr == 0 {
                    EFI_INVALID_PARAMETER
                } else if let Some(ptr) = alloc_pool_mem(s, size) {
                    wr64(out_ptr, ptr);
                    EFI_SUCCESS
                } else {
                    EFI_OUT_OF_RESOURCES
                }
            }
            SVC_BS_FREE_POOL => EFI_SUCCESS,
            SVC_BS_CREATE_EVENT => {
                let ev_ptr = cpu.x[4];
                if ev_ptr != 0 {
                    wr64(ev_ptr, 0x5349_E100 + s.call_count);
                }
                EFI_SUCCESS
            }
            SVC_BS_SET_TIMER | SVC_BS_SIGNAL_EVENT | SVC_BS_CLOSE_EVENT | SVC_BS_SET_WATCHDOG => {
                EFI_SUCCESS
            }
            SVC_BS_CHECK_EVENT => EFI_NOT_READY,
            SVC_BS_WAIT_FOR_EVENT => {
                if s.block_bytes >= 500 * 1024 * 1024 {
                    static WFE_LOG: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
                    if WFE_LOG.fetch_add(1, core::sync::atomic::Ordering::Relaxed) < 5 {
                        let _ = writeln!(com, "[uefi-arm64] WaitForEvent(n={}) after boot.wim", cpu.x[0]);
                    }
                }
                let idx_ptr = cpu.x[2];
                if idx_ptr != 0 {
                    wr64(idx_ptr, 0);
                }
                EFI_SUCCESS
            }
            SVC_BS_HANDLE_PROTOCOL | SVC_BS_OPEN_PROTOCOL => {
                // HandleProtocol(Handle, *Guid, *mut Interface)
                // OpenProtocol(Handle, *Guid, *mut Interface, ...)
                let handle = cpu.x[0];
                let guid_ptr = cpu.x[1];
                let out_ptr = cpu.x[2];
                if let Some(g) = read_guid(guid_ptr) {
                    if let Some(iface) = find_protocol(s, handle, &g) {
                        if out_ptr != 0 {
                            wr64(out_ptr, iface);
                        }
                        EFI_SUCCESS
                    } else {
                        if s.call_count <= 40 {
                            let _ = writeln!(
                                com,
                                "[uefi-arm64] HandleProtocol({:#x}, {:02x}{:02x}{:02x}{:02x}...) -> UNSUPPORTED",
                                handle, g[3], g[2], g[1], g[0]
                            );
                        }
                        EFI_UNSUPPORTED
                    }
                } else {
                    EFI_INVALID_PARAMETER
                }
            }
            SVC_BS_CLOSE_PROTOCOL => EFI_SUCCESS,
            SVC_BS_LOCATE_PROTOCOL => {
                let guid_ptr = cpu.x[0];
                let out_ptr = cpu.x[2];
                if let Some(g) = read_guid(guid_ptr) {
                    let iface = if g == GUID_GOP {
                        Some(s.gop_addr)
                    } else if g == GUID_SIMPLE_FS {
                        Some(s.sfs_addr)
                    } else if g == GUID_BLOCK_IO {
                        Some(s.part_block_io_addr)
                    } else if g == GUID_DISK_IO {
                        Some(s.part_disk_io_addr)
                    } else {
                        None
                    };
                    if let Some(p) = iface {
                        if out_ptr != 0 {
                            wr64(out_ptr, p);
                        }
                        EFI_SUCCESS
                    } else {
                        EFI_NOT_FOUND
                    }
                } else {
                    EFI_INVALID_PARAMETER
                }
            }
            SVC_BS_LOCATE_HANDLE_BUF => {
                // LocateHandleBuffer(SearchType, *Protocol, SearchKey, *mut NoHandles, *mut *mut Buffer)
                let search_type = cpu.x[0];
                let guid_ptr = cpu.x[1];
                let count_ptr = cpu.x[3];
                let buf_ptr_out = cpu.x[4];
                let g = if search_type == 0 { None } else { read_guid(guid_ptr) };
                let mut handles = [0u64; 6];
                let n = matching_handles(g.as_ref(), &mut handles);
                if n > 0 {
                    if let Some(arr) = alloc_pool_mem(s, n * 8) {
                        for i in 0..n {
                            wr64(arr + (i as u64) * 8, handles[i]);
                        }
                        if count_ptr != 0 {
                            wr64(count_ptr, n as u64);
                        }
                        if buf_ptr_out != 0 {
                            wr64(buf_ptr_out, arr);
                        }
                        EFI_SUCCESS
                    } else {
                        EFI_OUT_OF_RESOURCES
                    }
                } else {
                    EFI_NOT_FOUND
                }
            }
            SVC_BS_LOCATE_HANDLE => {
                // LocateHandle(SearchType, *Protocol, SearchKey, *mut BufferSize, *mut Buffer)
                let search_type = cpu.x[0];
                let guid_ptr = cpu.x[1];
                let sz_ptr = cpu.x[3];
                let buf_ptr = cpu.x[4];
                let g = if search_type == 0 { None } else { read_guid(guid_ptr) };
                let mut handles = [0u64; 6];
                let n = matching_handles(g.as_ref(), &mut handles);
                if n > 0 {
                    if sz_ptr == 0 {
                        EFI_INVALID_PARAMETER
                    } else {
                        let need = (n as u64) * 8;
                        let cap = read_unaligned(sz_ptr as *const u64);
                        wr64(sz_ptr, need);
                        if cap < need || buf_ptr == 0 {
                            EFI_BUFFER_TOO_SMALL
                        } else {
                            for i in 0..n {
                                wr64(buf_ptr + (i as u64) * 8, handles[i]);
                            }
                            EFI_SUCCESS
                        }
                    }
                } else {
                    EFI_NOT_FOUND
                }
            }
            SVC_BS_LOCATE_DEV_PATH => EFI_NOT_FOUND,
            SVC_BS_PROTOCOLS_PER_HANDLE => EFI_UNSUPPORTED,
            SVC_BS_EXIT_BOOT_SERVICES => {
                s.boot_services_exited = true;
                let _ = writeln!(com, "[uefi-arm64] ExitBootServices() succeeded (calls={})", s.call_count);
                EFI_SUCCESS
            }
            SVC_BS_EXIT => {
                let _ = writeln!(
                    com,
                    "[uefi-arm64] Image returned/exited (x0={:#x} x1={:#x} calls={})",
                    cpu.x[0], cpu.x[1], s.call_count
                );
                crate::halt_forever();
            }
            SVC_BS_GET_MONOTONIC => {
                let out = cpu.x[0];
                s.monotonic += 1;
                if out != 0 {
                    wr64(out, s.monotonic);
                }
                EFI_SUCCESS
            }
            SVC_BS_STALL => {
                // Real microsecond delay via RDTSC (capped at 50ms) so Windows PMCCNTR_EL0 calibration succeeds
                let us = cpu.x[0].min(50_000);
                if us > 0 {
                    let hz = crate::cpuid::tsc_hz();
                    let ticks = (hz / 1_000_000).max(1000).saturating_mul(us);
                    let rdtsc = || -> u64 {
                        let lo: u32;
                        let hi: u32;
                        core::arch::asm!("rdtsc", out("eax") lo, out("edx") hi, options(nomem, nostack, preserves_flags));
                        ((hi as u64) << 32) | (lo as u64)
                    };
                    let start = rdtsc();
                    while rdtsc().wrapping_sub(start) < ticks {
                        core::hint::spin_loop();
                    }
                }
                EFI_SUCCESS
            }
            SVC_BS_COPY_MEM => {
                let dst = cpu.x[0];
                let src = cpu.x[1];
                let len = cpu.x[2] as usize;
                if dst != 0 && src != 0 && len > 0 {
                    core::ptr::copy(src as *const u8, dst as *mut u8, len);
                }
                EFI_SUCCESS
            }
            SVC_BS_SET_MEM => {
                let dst = cpu.x[0];
                let len = cpu.x[1] as usize;
                let val = cpu.x[2] as u8;
                if dst != 0 && len > 0 {
                    write_bytes(dst as *mut u8, val, len);
                }
                EFI_SUCCESS
            }
            SVC_BS_CALC_CRC32 => {
                let data = cpu.x[0];
                let len = cpu.x[1] as usize;
                let out = cpu.x[2];
                let mut crc = 0xFFFF_FFFFu32;
                if data != 0 && out != 0 {
                    for i in 0..len {
                        let b = read_unaligned((data + i as u64) as *const u8);
                        crc ^= b as u32;
                        for _ in 0..8 {
                            crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
                        }
                    }
                    wr32(out, !crc);
                    EFI_SUCCESS
                } else {
                    EFI_INVALID_PARAMETER
                }
            }
            // Runtime Services
            SVC_RT_GET_TIME => {
                let t = cpu.x[0];
                if t != 0 {
                    write_bytes(t as *mut u8, 0, 16);
                    wr16(t, 2026); // Year
                    wr8(t + 2, 12); // Month
                    wr8(t + 3, 19); // Day
                }
                EFI_SUCCESS
            }
            SVC_RT_SET_VIRTUAL_ADDR_MAP => {
                // SetVirtualAddressMap(MemoryMapSize, DescriptorSize, DescriptorVersion, VirtualMap)
                let map_sz = cpu.x[0];
                let desc_sz = cpu.x[1].max(48);
                let vmap = cpu.x[3];
                let fw_phys = s.ram_base + 0x0010_0000;
                let fw_end = s.ram_base + 0x0020_0000;
                if vmap != 0 && map_sz >= desc_sz {
                    let mut off = 0u64;
                    while off + desc_sz <= map_sz {
                        let d = vmap + off;
                        let phys = read_unaligned((d + 8) as *const u64);
                        let virt = read_unaligned((d + 16) as *const u64);
                        let pages = read_unaligned((d + 24) as *const u64);
                        let pend = phys.saturating_add(pages.saturating_mul(4096));
                        if s.runtime_services_addr >= phys && s.runtime_services_addr < pend && virt != 0 {
                            let delta = virt.wrapping_sub(phys);
                            // Relocate all 14 function pointers in EFI_RUNTIME_SERVICES
                            let rt = s.runtime_services_addr;
                            for i in 0..14u64 {
                                let fp = read_unaligned((rt + 24 + i * 8) as *const u64);
                                if fp >= fw_phys && fp < fw_end {
                                    wr64(rt + 24 + i * 8, fp.wrapping_add(delta));
                                }
                            }
                            // Also relocate SystemTable->RuntimeServices pointer
                            if s.system_table_addr != 0 {
                                let st_rt = read_unaligned((s.system_table_addr + 88) as *const u64);
                                if st_rt >= fw_phys && st_rt < fw_end {
                                    wr64(s.system_table_addr + 88, st_rt.wrapping_add(delta));
                                }
                            }
                            let _ = writeln!(
                                com,
                                "[uefi-arm64] SetVirtualAddressMap: {:#x} -> {:#x} (delta={:#x})",
                                phys, virt, delta
                            );
                            break;
                        }
                        off += desc_sz;
                    }
                }
                EFI_SUCCESS
            }
            SVC_RT_GET_VARIABLE | SVC_RT_GET_NEXT_VAR_NAME => EFI_NOT_FOUND,
            SVC_RT_SET_VARIABLE => EFI_SUCCESS,
            SVC_RT_RESET_SYSTEM => {
                let _ = writeln!(com, "[uefi-arm64] RT->ResetSystem(type={})", cpu.x[0]);
                crate::dump_el0_svc_ring(&mut com);
                EFI_SUCCESS
            }
            // ConOut / ConIn
            SVC_CON_OUT_RESET | SVC_CON_OUT_SET_MODE | SVC_CON_OUT_SET_ATTR | SVC_CON_OUT_CLEAR
            | SVC_CON_OUT_SET_CURSOR | SVC_CON_OUT_ENABLE_CURSOR | SVC_CON_IN_RESET => EFI_SUCCESS,
            SVC_CON_OUT_QUERY_MODE => {
                let cols = cpu.x[2];
                let rows = cpu.x[3];
                if cols != 0 {
                    wr64(cols, 80);
                }
                if rows != 0 {
                    wr64(rows, 25);
                }
                EFI_SUCCESS
            }
            SVC_CON_OUT_STRING => {
                let str_ptr = cpu.x[1];
                let mut buf = [0u8; 256];
                let n = read_utf16_ascii(str_ptr, &mut buf);
                if let Ok(txt) = core::str::from_utf8(&buf[..n]) {
                    let _ = write!(com, "{}", txt);
                }
                EFI_SUCCESS
            }
            SVC_CON_IN_READ_KEY => {
                if s.block_bytes >= 500 * 1024 * 1024 {
                    static KEY_LOG: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
                    if KEY_LOG.fetch_add(1, core::sync::atomic::Ordering::Relaxed) < 5 {
                        let _ = writeln!(com, "[uefi-arm64] ConIn::ReadKeyStroke after boot.wim");
                    }
                }
                EFI_NOT_READY
            }
            // GOP
            SVC_GOP_QUERY_MODE => {
                let sz_ptr = cpu.x[2];
                let info_out = cpu.x[3];
                if sz_ptr != 0 {
                    wr64(sz_ptr, 36);
                }
                if info_out != 0 {
                    wr64(info_out, s.gop_info_addr);
                }
                EFI_SUCCESS
            }
            SVC_GOP_SET_MODE | SVC_GOP_BLT => EFI_SUCCESS,
            // SimpleFileSystem & FileProtocol
            SVC_SFS_OPEN_VOLUME => {
                let root_out = cpu.x[1];
                if root_out == 0 {
                    EFI_INVALID_PARAMETER
                } else if let Some(addr) = alloc_file_proto(s, true, 0) {
                    wr64(root_out, addr);
                    EFI_SUCCESS
                } else {
                    EFI_OUT_OF_RESOURCES
                }
            }
            SVC_FILE_OPEN => {
                // Open(This, *mut NewHandle, *FileName, OpenMode, Attributes)
                let new_out = cpu.x[1];
                let name_ptr = cpu.x[2];
                let mut name_buf = [0u8; 160];
                let n = read_utf16_ascii(name_ptr, &mut name_buf);
                let name_str = core::str::from_utf8(&name_buf[..n]).unwrap_or("");
                let mut found = None;
                for i in 0..s.num_files {
                    if let Some(vf) = s.files[i] {
                        if eq_path_ignore_case(vf.path, &name_buf[..n]) {
                            found = Some(i);
                            break;
                        }
                    }
                }
                if let Some(idx) = found {
                    if let Some(addr) = alloc_file_proto(s, false, idx) {
                        let _ = writeln!(com, "[uefi-arm64] File::Open('{}') -> OK", name_str);
                        if new_out != 0 {
                            wr64(new_out, addr);
                        }
                        EFI_SUCCESS
                    } else {
                        EFI_OUT_OF_RESOURCES
                    }
                } else {
                    let _ = writeln!(com, "[uefi-arm64] File::Open('{}') -> NOT_FOUND", name_str);
                    EFI_NOT_FOUND
                }
            }
            SVC_FILE_CLOSE => {
                let this = cpu.x[0];
                for of in s.open_files.iter_mut() {
                    if of.active && of.proto_addr == this {
                        of.active = false;
                        break;
                    }
                }
                EFI_SUCCESS
            }
            SVC_FILE_READ => {
                let this = cpu.x[0];
                let sz_ptr = cpu.x[1];
                let buf_ptr = cpu.x[2];
                if sz_ptr == 0 || buf_ptr == 0 {
                    EFI_INVALID_PARAMETER
                } else if let Some(of) = s.open_files.iter_mut().find(|f| f.active && f.proto_addr == this && !f.is_root) {
                    if let Some(vf) = s.files[of.vfile_idx] {
                        let req = read_unaligned(sz_ptr as *const u64) as usize;
                        let rem = vf.len.saturating_sub(of.pos);
                        let n = req.min(rem);
                        if n > 0 {
                            copy_nonoverlapping((vf.ptr + of.pos as u64) as *const u8, buf_ptr as *mut u8, n);
                            of.pos += n;
                        }
                        wr64(sz_ptr, n as u64);
                        EFI_SUCCESS
                    } else {
                        EFI_NOT_FOUND
                    }
                } else {
                    EFI_INVALID_PARAMETER
                }
            }
            SVC_FILE_GET_POS => {
                let this = cpu.x[0];
                let pos_ptr = cpu.x[1];
                if let Some(of) = s.open_files.iter().find(|f| f.active && f.proto_addr == this) {
                    if pos_ptr != 0 {
                        wr64(pos_ptr, of.pos as u64);
                    }
                    EFI_SUCCESS
                } else {
                    EFI_INVALID_PARAMETER
                }
            }
            SVC_FILE_SET_POS => {
                let this = cpu.x[0];
                let pos = cpu.x[1];
                if let Some(of) = s.open_files.iter_mut().find(|f| f.active && f.proto_addr == this && !f.is_root) {
                    if let Some(vf) = s.files[of.vfile_idx] {
                        of.pos = if pos == u64::MAX { vf.len } else { (pos as usize).min(vf.len) };
                        EFI_SUCCESS
                    } else {
                        EFI_NOT_FOUND
                    }
                } else {
                    EFI_INVALID_PARAMETER
                }
            }
            SVC_FILE_GET_INFO => {
                let this = cpu.x[0];
                let guid_ptr = cpu.x[1];
                let sz_ptr = cpu.x[2];
                let buf_ptr = cpu.x[3];
                if sz_ptr == 0 {
                    EFI_INVALID_PARAMETER
                } else if let Some(g) = read_guid(guid_ptr) {
                    if g == GUID_FILE_INFO {
                        if let Some(of) = s.open_files.iter().find(|f| f.active && f.proto_addr == this && !f.is_root) {
                            if let Some(vf) = s.files[of.vfile_idx] {
                                let need = 80 + (vf.path.len() + 1) * 2;
                                let cap = read_unaligned(sz_ptr as *const u64) as usize;
                                wr64(sz_ptr, need as u64);
                                if cap < need || buf_ptr == 0 {
                                    EFI_BUFFER_TOO_SMALL
                                } else {
                                    write_bytes(buf_ptr as *mut u8, 0, need);
                                    wr64(buf_ptr, need as u64); // Size
                                    wr64(buf_ptr + 8, vf.len as u64); // FileSize
                                    wr64(buf_ptr + 16, vf.len as u64); // PhysicalSize
                                    for (i, &b) in vf.path.as_bytes().iter().enumerate() {
                                        wr16(buf_ptr + 80 + (i as u64) * 2, b as u16);
                                    }
                                    EFI_SUCCESS
                                }
                            } else {
                                EFI_NOT_FOUND
                            }
                        } else {
                            EFI_UNSUPPORTED
                        }
                    } else if g == GUID_FILE_SYSTEM_INFO {
                        let need = 48usize;
                        let cap = read_unaligned(sz_ptr as *const u64) as usize;
                        wr64(sz_ptr, need as u64);
                        if cap < need || buf_ptr == 0 {
                            EFI_BUFFER_TOO_SMALL
                        } else {
                            write_bytes(buf_ptr as *mut u8, 0, need);
                            wr64(buf_ptr, need as u64);
                            wr64(buf_ptr + 16, 1024 * 1024 * 1024); // VolumeSize 1 GiB
                            wr64(buf_ptr + 24, 512 * 1024 * 1024); // FreeSpace
                            wr32(buf_ptr + 32, 4096); // BlockSize
                            EFI_SUCCESS
                        }
                    } else {
                        EFI_UNSUPPORTED
                    }
                } else {
                    EFI_INVALID_PARAMETER
                }
            }
            SVC_FILE_FLUSH => EFI_SUCCESS,
            // EFI_BLOCK_IO_PROTOCOL
            SVC_BLOCK_IO_RESET | SVC_BLOCK_IO_FLUSH => EFI_SUCCESS,
            SVC_BLOCK_IO_WRITE | SVC_DISK_IO_WRITE => EFI_UNSUPPORTED,
            SVC_BLOCK_IO_READ => {
                // ReadBlocks(This, MediaId, LBA, BufferSize, Buffer)
                let this = cpu.x[0];
                let lba = cpu.x[2];
                let len = cpu.x[3] as usize;
                let dst = cpu.x[4];
                let is_part = this == s.part_block_io_addr;
                let abs_lba = if is_part { lba.saturating_add(s.part_start_lba) } else { lba };
                let byte_off = (abs_lba as usize).saturating_mul(512);
                s.block_reads += 1;
                let prev_mb = s.block_bytes / (64 * 1024 * 1024);
                s.block_bytes += len as u64;
                let cur_mb = s.block_bytes / (64 * 1024 * 1024);
                if s.block_reads <= 6 || cur_mb > prev_mb {
                    let _ = writeln!(
                        com,
                        "[uefi-arm64] BlockIo::ReadBlocks(part={}, lba={}, len={}, total={}MiB, reads={})",
                        u8::from(is_part), lba, len, s.block_bytes / (1024 * 1024), s.block_reads
                    );
                }
                if dst == 0 {
                    EFI_INVALID_PARAMETER
                } else if s.disk_ptr != 0 && byte_off.saturating_add(len) <= s.disk_len {
                    copy_nonoverlapping((s.disk_ptr + byte_off as u64) as *const u8, dst as *mut u8, len);
                    EFI_SUCCESS
                } else if s.use_nvme && crate::nvme::is_ready() {
                    let out = core::slice::from_raw_parts_mut(dst as *mut u8, len);
                    let mut done = 0usize;
                    let mut ok = true;
                    while done < len {
                        let chunk = (len - done).min(64 * 1024);
                        if !crate::nvme::read_sectors(abs_lba + (done / 512) as u64, &mut out[done..done + chunk]) {
                            ok = false;
                            break;
                        }
                        done += chunk;
                    }
                    if len >= 1024 * 1024 {
                        let _ = writeln!(com, "[uefi-arm64] ReadBlocks({}MiB) DONE ok={} dst={:#x}", len / (1024 * 1024), ok, dst);
                    }
                    if ok { EFI_SUCCESS } else { EFI_UNSUPPORTED }
                } else {
                    write_bytes(dst as *mut u8, 0, len);
                    EFI_SUCCESS
                }
            }
            SVC_DISK_IO_READ => {
                // ReadDisk(This, MediaId, Offset, BufferSize, Buffer)
                let this = cpu.x[0];
                let off = cpu.x[2] as usize;
                let len = cpu.x[3] as usize;
                let dst = cpu.x[4];
                let is_part = this == s.part_disk_io_addr;
                let base_off = if is_part { (s.part_start_lba as usize).saturating_mul(512) } else { 0 };
                let abs_off = base_off.saturating_add(off);
                if dst == 0 {
                    EFI_INVALID_PARAMETER
                } else if s.disk_ptr != 0 && abs_off.saturating_add(len) <= s.disk_len {
                    copy_nonoverlapping((s.disk_ptr + abs_off as u64) as *const u8, dst as *mut u8, len);
                    EFI_SUCCESS
                } else if s.use_nvme && crate::nvme::is_ready() {
                    let mut done = 0usize;
                    let mut sec = [0u8; 512];
                    while done < len {
                        let cur = abs_off + done;
                        let lba = (cur / 512) as u64;
                        let in_sec = cur % 512;
                        let take = (512 - in_sec).min(len - done);
                        let _ = crate::nvme::read_sectors(lba, &mut sec);
                        copy_nonoverlapping(sec.as_ptr().add(in_sec), (dst as *mut u8).add(done), take);
                        done += take;
                    }
                    EFI_SUCCESS
                } else {
                    write_bytes(dst as *mut u8, 0, len);
                    EFI_SUCCESS
                }
            }
            _ => {
                if s.call_count <= 40 {
                    let _ = writeln!(com, "[uefi-arm64] Unsupported UEFI call svc={} x0={:#x} x1={:#x}", svc, cpu.x[0], cpu.x[1]);
                }
                EFI_UNSUPPORTED
            }
        }
    };

    cpu.x[0] = status;
    true
}
