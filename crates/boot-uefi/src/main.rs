#![no_std]
#![no_main]

//! Silica.efi — Standalone UEFI bootloader & Ring 0 bare-metal monitor launcher.
//!
//! Boot flow:
//! 1. Discovers UEFI GOP framebuffer -> populates `Arm64BootArgs.video`.
//! 2. Opens ESP via `LoadedImageProtocol` -> `SimpleFileSystemProtocol` and loads
//!    `\EFI\Silica\kernelcache` (with fallback to `\EFI\HackedSilicon\`).
//! 3. Allocates executable `EfiLoaderCode` for the Ring 0 JIT `BlockCache`.
//! 4. Exits UEFI Boot Services (`ExitBootServices`) and hands off to `monitor::boot_macho_kernel`.

#[allow(unsafe_op_in_unsafe_fn)]
mod menu;

use core::ffi::c_void;
use core::fmt::Write;
use core::panic::PanicInfo;
use macho_adt::{Arm64BootArgs, BootConfig, apply_kernel_patches};
use menu::{BootAction, BootSettings, SaveStatus, SimpleTextInputProtocol, SimpleTextOutputProtocol};

type EfiHandle = *mut c_void;
type EfiStatus = usize;
type EfiPhysicalAddress = u64;

const EFI_SUCCESS: EfiStatus = 0;
const EFI_INVALID_PARAMETER: EfiStatus = (1usize << 63) | 2;
const EFI_ALLOCATE_ANY_PAGES: u32 = 0;
const EFI_ALLOCATE_MAX_ADDRESS: u32 = 1;
const EFI_ALLOCATE_ADDRESS: u32 = 2;
const EFI_LOADER_CODE: u32 = 1;
const EFI_LOADER_DATA: u32 = 2;
const EFI_CONVENTIONAL_MEMORY: u32 = 7;
const EFI_FILE_MODE_READ: u64 = 1;
const EFI_FILE_MODE_WRITE: u64 = 2;
const EFI_FILE_MODE_CREATE: u64 = 0x8000_0000_0000_0000;
const EFI_VARIABLE_NV_BS_RT: u32 = 0x0000_0001 | 0x0000_0002 | 0x0000_0004;

// Silica UEFI Vendor GUID: {53494C49-4341-5545-4649-534554555031} ("SILICAUEFISETUP1")
const SILICA_VENDOR_GUID: EfiGuid = EfiGuid {
    data1: 0x5349_4C49,
    data2: 0x4341,
    data3: 0x5545,
    data4: [0x46, 0x49, 0x53, 0x45, 0x54, 0x55, 0x50, 0x31],
};

// "SilicaSetup\0" in UTF-16LE
const SILICA_SETUP_VAR: [u16; 12] = [
    b'S' as u16, b'i' as u16, b'l' as u16, b'i' as u16, b'c' as u16, b'a' as u16,
    b'S' as u16, b'e' as u16, b't' as u16, b'u' as u16, b'p' as u16, 0,
];

#[repr(C)]
struct EfiMemoryDescriptor {
    typ: u32,
    _pad: u32,
    phys_start: u64,
    virt_start: u64,
    num_pages: u64,
    attribute: u64,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct EfiGuid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

const ACPI_20_TABLE_GUID: EfiGuid = EfiGuid {
    data1: 0x8868_E871,
    data2: 0xE4F1,
    data3: 0x11D3,
    data4: [0xBC, 0x22, 0x00, 0x80, 0xC7, 0x3C, 0x88, 0x81],
};

const ACPI_10_TABLE_GUID: EfiGuid = EfiGuid {
    data1: 0xEB9D_2D30,
    data2: 0x2D88,
    data3: 0x11D3,
    data4: [0x9A, 0x16, 0x00, 0x90, 0x27, 0x3F, 0xC1, 0x4D],
};

#[repr(C)]
struct EfiConfigurationTable {
    vendor_guid: EfiGuid,
    vendor_table: *const c_void,
}

const LOADED_IMAGE_PROTOCOL_GUID: EfiGuid = EfiGuid {
    data1: 0x5B1B_31A1,
    data2: 0x9562,
    data3: 0x11D2,
    data4: [0x8E, 0x3F, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B],
};

const SIMPLE_FILE_SYSTEM_GUID: EfiGuid = EfiGuid {
    data1: 0x964E_5B22,
    data2: 0x6459,
    data3: 0x11D2,
    data4: [0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B],
};

const GRAPHICS_OUTPUT_PROTOCOL_GUID: EfiGuid = EfiGuid {
    data1: 0x9042_A9DE,
    data2: 0x23DC,
    data3: 0x4A38,
    data4: [0x96, 0xFB, 0x7A, 0xDE, 0xD0, 0x80, 0x51, 0x6A],
};

#[repr(C)]
struct EfiTableHeader {
    signature: u64,
    revision: u32,
    header_size: u32,
    crc32: u32,
    reserved: u32,
}

// EfiInputKey / SimpleTextInputProtocol / SimpleTextOutputProtocol are defined in `mod menu`.

#[repr(C)]
struct LoadedImageProtocol {
    revision: u32,
    parent_handle: EfiHandle,
    system_table: *mut EfiSystemTable,
    device_handle: EfiHandle,
    file_path: *const core::ffi::c_void,
    reserved: *const core::ffi::c_void,
    load_options_size: u32,
    load_options: *const core::ffi::c_void,
    image_base: *const core::ffi::c_void,
    image_size: u64,
}

#[repr(C)]
struct SimpleFileSystemProtocol {
    revision: u64,
    open_volume: extern "efiapi" fn(*mut Self, *mut *mut FileProtocol) -> EfiStatus,
}

#[repr(C)]
struct FileProtocol {
    revision: u64,
    open: extern "efiapi" fn(*mut Self, *mut *mut FileProtocol, *const u16, u64, u64) -> EfiStatus,
    close: extern "efiapi" fn(*mut Self) -> EfiStatus,
    delete: extern "efiapi" fn(*mut Self) -> EfiStatus,
    read: extern "efiapi" fn(*mut Self, *mut usize, *mut c_void) -> EfiStatus,
    write: extern "efiapi" fn(*mut Self, *mut usize, *const c_void) -> EfiStatus,
    get_position: extern "efiapi" fn(*mut Self, *mut u64) -> EfiStatus,
    set_position: extern "efiapi" fn(*mut Self, u64) -> EfiStatus,
    get_info: *const c_void,
    set_info: *const c_void,
    flush: extern "efiapi" fn(*mut Self) -> EfiStatus,
}

#[repr(C)]
struct EfiRuntimeServices {
    hdr: EfiTableHeader,
    _time: [*const c_void; 4],
    _vm: [*const c_void; 2],
    get_variable: extern "efiapi" fn(
        *const u16,
        *const EfiGuid,
        *mut u32,
        *mut usize,
        *mut c_void,
    ) -> EfiStatus,
    _get_next_variable_name: *const c_void,
    set_variable: extern "efiapi" fn(
        *const u16,
        *const EfiGuid,
        u32,
        usize,
        *const c_void,
    ) -> EfiStatus,
}

#[repr(C)]
struct GopModeInfo {
    version: u32,
    horizontal_resolution: u32,
    vertical_resolution: u32,
    pixel_format: u32,
    pixel_bitmask: [u32; 4],
    pixels_per_scan_line: u32,
}

#[repr(C)]
struct GopMode {
    max_mode: u32,
    mode: u32,
    info: *mut GopModeInfo,
    size_of_info: usize,
    frame_buffer_base: EfiPhysicalAddress,
    frame_buffer_size: usize,
}

#[repr(C)]
struct GraphicsOutputProtocol {
    query_mode: *const c_void,
    set_mode: *const c_void,
    blt: *const c_void,
    mode: *mut GopMode,
}

#[repr(C)]
struct EfiBootServices {
    hdr: EfiTableHeader,
    // Task Priority Services (2)
    raise_tpl: *const c_void,
    restore_tpl: *const c_void,
    // Memory Services (5)
    allocate_pages: extern "efiapi" fn(
        alloc_type: u32,
        memory_type: u32,
        pages: usize,
        memory: *mut EfiPhysicalAddress,
    ) -> EfiStatus,
    free_pages: *const c_void,
    get_memory_map: extern "efiapi" fn(
        memory_map_size: *mut usize,
        memory_map: *mut u8,
        map_key: *mut usize,
        descriptor_size: *mut usize,
        descriptor_version: *mut u32,
    ) -> EfiStatus,
    allocate_pool: *const c_void,
    free_pool: *const c_void,
    // Event & Timer Services (6)
    _events: [*const c_void; 6],
    // Protocol Handler Services (9)
    _proto0: [*const c_void; 3],
    handle_protocol: extern "efiapi" fn(EfiHandle, *const EfiGuid, *mut *mut c_void) -> EfiStatus,
    _proto4: [*const c_void; 5],
    // Image Services (5)
    _img0: [*const c_void; 4],
    exit_boot_services: extern "efiapi" fn(image_handle: EfiHandle, map_key: usize) -> EfiStatus,
    // Misc Services (5): GetNextMonotonicCount, Stall, SetWatchdogTimer, Connect, Disconnect
    _get_next_monotonic_count: *const c_void,
    stall: extern "efiapi" fn(microseconds: usize) -> EfiStatus,
    _misc2: [*const c_void; 3],
    // Open/Close Protocol (3)
    _open_close: [*const c_void; 3],
    // Library Services
    _protocols_per_handle: *const c_void,
    _locate_handle_buffer: *const c_void,
    locate_protocol: extern "efiapi" fn(*const EfiGuid, *mut c_void, *mut *mut c_void) -> EfiStatus,
}

#[repr(C)]
struct EfiSystemTable {
    hdr: EfiTableHeader,
    firmware_vendor: *const u16,
    firmware_revision: u32,
    console_in_handle: EfiHandle,
    con_in: *mut SimpleTextInputProtocol,
    console_out_handle: EfiHandle,
    con_out: *mut SimpleTextOutputProtocol,
    standard_error_handle: EfiHandle,
    std_err: *mut SimpleTextOutputProtocol,
    runtime_services: *mut EfiRuntimeServices,
    boot_services: *mut EfiBootServices,
    number_of_table_entries: usize,
    configuration_table: *const EfiConfigurationTable,
}

static mut MEM_MAP_BUF: [u8; 64 * 1024] = [0; 64 * 1024];
static mut CONFIG_BUF: [u8; 8 * 1024] = [0; 8 * 1024];
static mut ADT_FILE_BUF: [u8; 512 * 1024] = [0; 512 * 1024];
static mut TRUSTCACHE_BUF: [u8; 64 * 1024] = [0; 64 * 1024];

/// Build a NUL-terminated UTF-16LE ESP path `prefix + rel` inside `buf`.
fn build_utf16_path<'a>(buf: &'a mut [u16; 96], prefix: &str, rel: &str) -> &'a [u16] {
    let mut n = 0usize;
    for b in prefix.bytes().chain(rel.bytes()) {
        if n + 1 >= buf.len() {
            break;
        }
        buf[n] = b as u16;
        n += 1;
    }
    buf[n] = 0;
    &buf[..=n]
}

/// Open the root directory of the boot ESP volume (`SimpleFileSystemProtocol`).
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn open_esp_root(image_handle: EfiHandle, bs: *mut EfiBootServices) -> *mut FileProtocol {
    let mut loaded_img_ptr: *mut c_void = core::ptr::null_mut();
    if ((*bs).handle_protocol)(image_handle, &LOADED_IMAGE_PROTOCOL_GUID, &mut loaded_img_ptr) != EFI_SUCCESS
        || loaded_img_ptr.is_null()
    {
        return core::ptr::null_mut();
    }
    let dev_handle = (*(loaded_img_ptr as *mut LoadedImageProtocol)).device_handle;
    let mut sfs_ptr: *mut c_void = core::ptr::null_mut();
    if ((*bs).handle_protocol)(dev_handle, &SIMPLE_FILE_SYSTEM_GUID, &mut sfs_ptr) != EFI_SUCCESS
        || sfs_ptr.is_null()
    {
        return core::ptr::null_mut();
    }
    let sfs = sfs_ptr as *mut SimpleFileSystemProtocol;
    let mut root: *mut FileProtocol = core::ptr::null_mut();
    if ((*sfs).open_volume)(sfs, &mut root) != EFI_SUCCESS || root.is_null() {
        return core::ptr::null_mut();
    }
    root
}

/// Load persisted UEFI Setup settings from ESP `\EFI\Silica\setup.cfg` or UEFI NVRAM `SilicaSetup`.
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn load_boot_settings(
    image_handle: EfiHandle,
    bs: *mut EfiBootServices,
    rt: *mut EfiRuntimeServices,
    com: &mut monitor::serial::SerialPort,
) -> (BootSettings, &'static str) {
    let mut buf = [0u8; 384];
    // 1. Try ESP \EFI\Silica\setup.cfg first (portable across USB sticks)
    let root = open_esp_root(image_handle, bs);
    if !root.is_null() {
        let f = open_esp_rel(root, "setup.cfg");
        if !f.is_null() {
            let mut n = buf.len();
            let st = ((*f).read)(f, &mut n, buf.as_mut_ptr() as *mut c_void);
            let _ = ((*f).close)(f);
            let _ = ((*root).close)(root);
            if st == EFI_SUCCESS && n > 0 {
                if let Some(s) = BootSettings::parse(&buf[..n]) {
                    let _ = writeln!(
                        com,
                        "[setup] Loaded from ESP \\EFI\\Silica\\setup.cfg ({}B, default={}, ram={}MiB, smp={}, hud={}, xe2={})",
                        n, s.default_os.label(), s.linux_ram_mb, s.smp_cores, s.show_hud, s.xe2_hw
                    );
                    return (s, "Loaded from ESP");
                }
            }
        } else {
            let _ = ((*root).close)(root);
        }
    }
    // 2. Fallback to UEFI NVRAM variable `SilicaSetup` (persists in OVMF_VARS & ThinkPad NVRAM)
    if !rt.is_null() {
        let mut attrs = 0u32;
        let mut n = buf.len();
        let st = ((*rt).get_variable)(
            SILICA_SETUP_VAR.as_ptr(),
            &SILICA_VENDOR_GUID,
            &mut attrs,
            &mut n,
            buf.as_mut_ptr() as *mut c_void,
        );
        if st == EFI_SUCCESS && n > 0 {
            if let Some(s) = BootSettings::parse(&buf[..n]) {
                let _ = writeln!(
                    com,
                    "[setup] Loaded from UEFI NVRAM ({}B, default={}, ram={}MiB, smp={}, hud={}, xe2={})",
                    n, s.default_os.label(), s.linux_ram_mb, s.smp_cores, s.show_hud, s.xe2_hw
                );
                return (s, "Loaded from NVRAM");
            }
        }
    }
    (BootSettings::default_settings(), "Default Settings")
}

/// Persist UEFI Setup settings to both UEFI NVRAM (`SilicaSetup`) and ESP `\EFI\Silica\setup.cfg`.
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn save_boot_settings(
    image_handle: EfiHandle,
    bs: *mut EfiBootServices,
    rt: *mut EfiRuntimeServices,
    settings: &BootSettings,
    com: &mut monitor::serial::SerialPort,
) -> SaveStatus {
    let mut buf = [0u8; 384];
    let data = settings.serialize(&mut buf);

    // 1. Save to UEFI NVRAM (works on QEMU OVMF_VARS and bare-metal UEFI firmware)
    let mut nvram_ok = false;
    if !rt.is_null() {
        let st = ((*rt).set_variable)(
            SILICA_SETUP_VAR.as_ptr(),
            &SILICA_VENDOR_GUID,
            EFI_VARIABLE_NV_BS_RT,
            data.len(),
            data.as_ptr() as *const c_void,
        );
        nvram_ok = st == EFI_SUCCESS;
    }

    // 2. Save to ESP \EFI\Silica\setup.cfg (portable on real FAT32 USB sticks)
    let mut esp_ok = false;
    let root = open_esp_root(image_handle, bs);
    if !root.is_null() {
        let mut path_buf = [0u16; 96];
        let path = build_utf16_path(&mut path_buf, "\\EFI\\Silica\\", "setup.cfg");
        // Delete existing file first so shorter configs don't leave trailing garbage
        let mut old: *mut FileProtocol = core::ptr::null_mut();
        if ((*root).open)(root, &mut old, path.as_ptr(), EFI_FILE_MODE_READ | EFI_FILE_MODE_WRITE, 0)
            == EFI_SUCCESS
            && !old.is_null()
        {
            let _ = ((*old).delete)(old);
        }
        let mut f: *mut FileProtocol = core::ptr::null_mut();
        if ((*root).open)(
            root,
            &mut f,
            path.as_ptr(),
            EFI_FILE_MODE_READ | EFI_FILE_MODE_WRITE | EFI_FILE_MODE_CREATE,
            0,
        ) == EFI_SUCCESS
            && !f.is_null()
        {
            let mut n = data.len();
            if ((*f).write)(f, &mut n, data.as_ptr() as *const c_void) == EFI_SUCCESS && n == data.len() {
                let _ = ((*f).flush)(f);
                esp_ok = true;
            }
            let _ = ((*f).close)(f);
        }
        let _ = ((*root).close)(root);
    }

    let _ = writeln!(com, "[setup] Saved settings (esp={}, nvram={})", esp_ok, nvram_ok);
    SaveStatus { esp: esp_ok, nvram: nvram_ok }
}

/// Open `\EFI\Silica\<rel>` on the ESP, falling back to legacy `\EFI\HackedSilicon\<rel>`.
unsafe fn open_esp_rel(root: *mut FileProtocol, rel: &str) -> *mut FileProtocol {
    let mut path_buf = [0u16; 96];
    for prefix in ["\\EFI\\Silica\\", "\\EFI\\HackedSilicon\\"] {
        let path = build_utf16_path(&mut path_buf, prefix, rel);
        let mut file: *mut FileProtocol = core::ptr::null_mut();
        if unsafe { ((*root).open)(root, &mut file, path.as_ptr(), EFI_FILE_MODE_READ, 0) }
            == EFI_SUCCESS
            && !file.is_null()
        {
            return file;
        }
    }
    core::ptr::null_mut()
}

/// Print a short ASCII status line to the UEFI console (`con_out`) for real PC displays without serial.
unsafe fn uefi_print(con_out: *mut SimpleTextOutputProtocol, s: &str) {
    if con_out.is_null() {
        return;
    }
    let mut buf = [0u16; 160];
    let mut n = 0usize;
    for b in s.bytes() {
        if n + 3 >= buf.len() {
            break;
        }
        if b == b'\n' {
            buf[n] = b'\r' as u16;
            n += 1;
        }
        buf[n] = b as u16;
        n += 1;
    }
    buf[n] = 0;
    unsafe {
        let _ = ((*con_out).output_string)(con_out, buf.as_ptr());
    }
}

/// Load optional `\EFI\Silica\disk.img` into contiguous high RAM (`>= 8 GiB`) for
/// zero-SSD-touch USB Live Boot on real x86_64 PCs.
unsafe fn load_esp_disk_img(
    bs: *mut EfiBootServices,
    image_handle: EfiHandle,
    con_out: *mut SimpleTextOutputProtocol,
    com: &mut monitor::serial::SerialPort,
) -> Option<(u64, u64)> {
    unsafe { load_esp_disk_img_rel(bs, image_handle, con_out, com, "disk.img") }
}

/// Load any large disk image `\EFI\Silica\<rel_path>` (e.g. `disk.img` or `woa\woa.img`)
/// into contiguous high RAM (`>= 8 GiB`, or any available RAM) using exact UEFI file size.
unsafe fn load_esp_disk_img_rel(
    bs: *mut EfiBootServices,
    image_handle: EfiHandle,
    con_out: *mut SimpleTextOutputProtocol,
    com: &mut monitor::serial::SerialPort,
    rel_path: &str,
) -> Option<(u64, u64)> {
    let mut loaded_img_ptr: *mut c_void = core::ptr::null_mut();
    if unsafe {
        ((*bs).handle_protocol)(image_handle, &LOADED_IMAGE_PROTOCOL_GUID, &mut loaded_img_ptr)
    } != EFI_SUCCESS
        || loaded_img_ptr.is_null()
    {
        return None;
    }
    let li = unsafe { &*(loaded_img_ptr as *const LoadedImageProtocol) };
    let device_handle = li.device_handle;
    monitor::mmu::set_monitor_image_range(li.image_base as u64, li.image_size);

    let mut sfs_ptr: *mut c_void = core::ptr::null_mut();
    if unsafe {
        ((*bs).handle_protocol)(device_handle, &SIMPLE_FILE_SYSTEM_GUID, &mut sfs_ptr)
    } != EFI_SUCCESS
        || sfs_ptr.is_null()
    {
        return None;
    }
    let sfs = sfs_ptr as *mut SimpleFileSystemProtocol;

    let mut root: *mut FileProtocol = core::ptr::null_mut();
    if unsafe { ((*sfs).open_volume)(sfs, &mut root) } != EFI_SUCCESS || root.is_null() {
        return None;
    }

    let file = unsafe { open_esp_rel(root, rel_path) };
    if file.is_null() {
        unsafe { ((*root).close)(root) };
        return None;
    }

    // Query exact file size via UEFI SetPosition(u64::MAX) + GetPosition
    let mut file_size: u64 = 0;
    let st_end = unsafe { ((*file).set_position)(file, u64::MAX) };
    let st_pos = unsafe { ((*file).get_position)(file, &mut file_size) };
    let st_rew = unsafe { ((*file).set_position)(file, 0) };
    if st_end != EFI_SUCCESS || st_pos != EFI_SUCCESS || st_rew != EFI_SUCCESS || file_size < 512 {
        unsafe {
            ((*file).close)(file);
            ((*root).close)(root);
        }
        return None;
    }

    let pages = ((file_size + 4095) / 4096) as usize;
    let Some(mut disk_addr) = (unsafe {
        find_free_high_ram(bs, 0x3_0000_0000, 0x0020_0000, pages)
            .or_else(|| find_free_high_ram(bs, 0x2_8000_0000, 0x0020_0000, pages))
            .or_else(|| find_free_high_ram(bs, 0x2_0000_0000, 0x0020_0000, pages))
            .or_else(|| find_free_high_ram(bs, 0x1_0000_0000, 0x0020_0000, pages))
    }) else {
        let _ = writeln!(
            com,
            "[uefi] Found {} ({} MiB) but insufficient high RAM; falling back to NVMe",
            rel_path,
            file_size / (1024 * 1024)
        );
        unsafe {
            uefi_print(con_out, "[Silica] Not enough high RAM for USB image; falling back to NVMe\n");
            ((*file).close)(file);
            ((*root).close)(root);
        }
        return None;
    };

    if unsafe {
        ((*bs).allocate_pages)(EFI_ALLOCATE_ADDRESS, EFI_LOADER_DATA, pages, &mut disk_addr)
    } != EFI_SUCCESS
    {
        unsafe {
            ((*file).close)(file);
            ((*root).close)(root);
        }
        return None;
    }

    let _ = write!(
        com,
        "[uefi] Loading \\EFI\\Silica\\{} ({} MiB @ {:#x}) [USB Live] ",
        rel_path,
        file_size / (1024 * 1024),
        disk_addr
    );
    unsafe {
        uefi_print(con_out, "[Silica] Loading USB image \\EFI\\Silica\\");
        uefi_print(con_out, rel_path);
        uefi_print(con_out, " into RAM ");
    }

    let dst = unsafe { core::slice::from_raw_parts_mut(disk_addr as *mut u8, file_size as usize) };
    let mut total_read = 0usize;
    let mut next_dot = 64 * 1024 * 1024usize;
    let mut ok = true;
    while total_read < dst.len() {
        let mut chunk = (dst.len() - total_read).min(16 * 1024 * 1024);
        let st_read = unsafe {
            ((*file).read)(
                file,
                &mut chunk,
                dst.as_mut_ptr().add(total_read) as *mut c_void,
            )
        };
        if st_read != EFI_SUCCESS {
            ok = false;
            break;
        }
        if chunk == 0 {
            break;
        }
        total_read += chunk;
        while total_read >= next_dot {
            let _ = write!(com, ".");
            unsafe { uefi_print(con_out, ".") };
            next_dot += 64 * 1024 * 1024;
        }
    }
    let _ = writeln!(com, " done ({} bytes)", total_read);
    unsafe {
        uefi_print(con_out, " done!\n");
        ((*file).close)(file);
        ((*root).close)(root);
    }
    if ok && total_read >= 512 {
        Some((disk_addr, total_read as u64))
    } else {
        None
    }
}

/// Scan the UEFI memory map for a contiguous free `EfiConventionalMemory` region of `pages`
/// 4 KiB pages starting at `>= min_addr` and aligned to `align` (power of 2).
/// Used on real x86_64 PCs when `0x2_0000_0000` is occupied by firmware/MMIO.
unsafe fn find_free_high_ram(
    bs: *mut EfiBootServices,
    min_addr: u64,
    align: u64,
    pages: usize,
) -> Option<u64> {
    let buf = unsafe { &mut *core::ptr::addr_of_mut!(MEM_MAP_BUF) };
    let mut map_size = buf.len();
    let mut map_key = 0usize;
    let mut desc_size = 0usize;
    let mut desc_ver = 0u32;
    let st = unsafe {
        ((*bs).get_memory_map)(
            &mut map_size,
            buf.as_mut_ptr(),
            &mut map_key,
            &mut desc_size,
            &mut desc_ver,
        )
    };
    if st != EFI_SUCCESS || desc_size < core::mem::size_of::<EfiMemoryDescriptor>() {
        return None;
    }
    let need_bytes = (pages as u64).checked_mul(4096)?;
    let align_mask = align.saturating_sub(1);
    let mut off = 0usize;
    let mut best: Option<u64> = None;
    while off + desc_size <= map_size {
        let desc = unsafe { &*(buf.as_ptr().add(off) as *const EfiMemoryDescriptor) };
        if desc.typ == EFI_CONVENTIONAL_MEMORY && desc.num_pages >= (pages as u64) {
            let reg_start = desc.phys_start;
            let reg_end = reg_start.saturating_add(desc.num_pages.saturating_mul(4096));
            let cand_start = (reg_start.max(min_addr).saturating_add(align_mask)) & !align_mask;
            if let Some(cand_end) = cand_start.checked_add(need_bytes) {
                if cand_end <= reg_end {
                    best = Some(match best {
                        Some(prev) => prev.min(cand_start),
                        None => cand_start,
                    });
                }
            }
        }
        off += desc_size;
    }
    best
}

unsafe fn discover_gop(bs: *mut EfiBootServices, boot_args: &mut Arm64BootArgs) {
    let mut gop_ptr: *mut c_void = core::ptr::null_mut();
    let st = unsafe {
        ((*bs).locate_protocol)(
            &GRAPHICS_OUTPUT_PROTOCOL_GUID,
            core::ptr::null_mut(),
            &mut gop_ptr,
        )
    };
    if st == EFI_SUCCESS && !gop_ptr.is_null() {
        let gop = gop_ptr as *mut GraphicsOutputProtocol;
        let mode = unsafe { (*gop).mode };
        if !mode.is_null() {
            let info = unsafe { (*mode).info };
        if !info.is_null() {
                unsafe {
                    boot_args.video.v_base_addr = (*mode).frame_buffer_base;
                    boot_args.video.v_display = 1;
                    boot_args.video.v_width = (*info).horizontal_resolution as u64;
                    boot_args.video.v_height = (*info).vertical_resolution as u64;
                    boot_args.video.v_row_bytes = ((*info).pixels_per_scan_line as u64) * 4;
                    boot_args.video.v_depth = 32;
                }
            }
        }
    }
}

/// Discover enabled CPU Local APIC / x2APIC IDs from the UEFI ACPI MADT table (`"APIC"`)
/// so bare-metal SMP can wake Intel hybrid cores with non-contiguous APIC IDs.
unsafe fn discover_madt_apic_ids(
    system_table: *const EfiSystemTable,
    com: &mut monitor::serial::SerialPort,
    max_cores: u8,
) {
    #[inline]
    unsafe fn valid_sdt_addr(addr: u64) -> Option<*const u8> {
        if addr >= 0x1000 && addr < 0x0000_8000_0000_0000 {
            Some(addr as *const u8)
        } else {
            None
        }
    }

    #[inline]
    unsafe fn read_u32_le(ptr: *const u8) -> u32 {
        u32::from_le(unsafe { core::ptr::read_unaligned(ptr as *const u32) })
    }

    #[inline]
    unsafe fn read_u64_le(ptr: *const u8) -> u64 {
        u64::from_le(unsafe { core::ptr::read_unaligned(ptr as *const u64) })
    }

    if system_table.is_null() {
        return;
    }
    let st = unsafe { &*system_table };
    let n_entries = st.number_of_table_entries.min(256);
    if n_entries == 0 || st.configuration_table.is_null() {
        return;
    }

    let mut rsdp_20: *const u8 = core::ptr::null();
    let mut rsdp_10: *const u8 = core::ptr::null();
    for i in 0..n_entries {
        let entry = unsafe { core::ptr::read_unaligned(st.configuration_table.add(i)) };
        if entry.vendor_guid == ACPI_20_TABLE_GUID && !entry.vendor_table.is_null() {
            rsdp_20 = entry.vendor_table as *const u8;
            break;
        } else if entry.vendor_guid == ACPI_10_TABLE_GUID && !entry.vendor_table.is_null() {
            rsdp_10 = entry.vendor_table as *const u8;
        }
    }
    let rsdp = if !rsdp_20.is_null() { rsdp_20 } else { rsdp_10 };
    if rsdp.is_null() {
        return;
    }

    let sig = unsafe { core::ptr::read_unaligned(rsdp as *const [u8; 8]) };
    if &sig != b"RSD PTR " {
        return;
    }
    let revision = unsafe { core::ptr::read_unaligned(rsdp.add(15)) };
    let rsdt_addr = unsafe { read_u32_le(rsdp.add(16)) } as u64;
    let rsdp_len = if revision >= 2 {
        unsafe { read_u32_le(rsdp.add(20)) }
    } else {
        20
    };
    let xsdt_addr = if revision >= 2 && rsdp_len >= 36 {
        unsafe { read_u64_le(rsdp.add(24)) }
    } else {
        0
    };

    let mut madt_ptr: *const u8 = core::ptr::null();
    let mut madt_len: usize = 0;

    let try_find_madt = |sdt_addr: u64, is_xsdt: bool| -> Option<(*const u8, usize)> {
        let base = unsafe { valid_sdt_addr(sdt_addr)? };
        let hdr_sig = unsafe { core::ptr::read_unaligned(base as *const [u8; 4]) };
        let expected = if is_xsdt { b"XSDT" } else { b"RSDT" };
        if &hdr_sig != expected {
            return None;
        }
        let len = unsafe { read_u32_le(base.add(4)) } as usize;
        if len < 36 || len > 1024 * 1024 {
            return None;
        }
        let entry_sz = if is_xsdt { 8usize } else { 4usize };
        let num = ((len - 36) / entry_sz).min(128);
        for i in 0..num {
            let entry_addr = if is_xsdt {
                unsafe { read_u64_le(base.add(36 + i * 8)) }
            } else {
                unsafe { read_u32_le(base.add(36 + i * 4)) as u64 }
            };
            let Some(tbl) = (unsafe { valid_sdt_addr(entry_addr) }) else {
                continue;
            };
            let tbl_sig = unsafe { core::ptr::read_unaligned(tbl as *const [u8; 4]) };
            if &tbl_sig == b"APIC" {
                let tbl_len = unsafe { read_u32_le(tbl.add(4)) } as usize;
                if (44..=1024 * 1024).contains(&tbl_len) {
                    return Some((tbl, tbl_len));
                }
            }
        }
        None
    };

    if xsdt_addr != 0 {
        if let Some((ptr, len)) = try_find_madt(xsdt_addr, true) {
            madt_ptr = ptr;
            madt_len = len;
        }
    }
    if madt_ptr.is_null() && rsdt_addr != 0 {
        if let Some((ptr, len)) = try_find_madt(rsdt_addr, false) {
            madt_ptr = ptr;
            madt_len = len;
        }
    }
    if madt_ptr.is_null() {
        return;
    }

    let mut apics = [0u32; 64];
    let mut count = 0usize;
    let push_unique = |apics: &mut [u32; 64], count: &mut usize, id: u32| {
        if *count < apics.len() && !apics[..*count].contains(&id) {
            apics[*count] = id;
            *count += 1;
        }
    };

    let mut off = 44usize;
    while off + 2 <= madt_len {
        let entry_type = unsafe { core::ptr::read_unaligned(madt_ptr.add(off)) };
        let entry_len = unsafe { core::ptr::read_unaligned(madt_ptr.add(off + 1)) } as usize;
        if entry_len < 2 || off + entry_len > madt_len {
            break;
        }
        if entry_type == 0 && entry_len >= 8 {
            let apic_id = unsafe { core::ptr::read_unaligned(madt_ptr.add(off + 3)) } as u32;
            let flags = unsafe { read_u32_le(madt_ptr.add(off + 4)) };
            if (flags & 3) != 0 {
                push_unique(&mut apics, &mut count, apic_id);
            }
        } else if entry_type == 9 && entry_len >= 16 {
            let x2apic_id = unsafe { read_u32_le(madt_ptr.add(off + 4)) };
            let flags = unsafe { read_u32_le(madt_ptr.add(off + 8)) };
            if (flags & 3) != 0 && x2apic_id != u32::MAX {
                push_unique(&mut apics, &mut count, x2apic_id);
            }
        }
        off += entry_len;
    }

    if count > 0 {
        let used = if max_cores > 0 {
            count.min(max_cores as usize)
        } else {
            count
        };
        monitor::smp::set_madt_apic_ids(&apics[..used]);
        let _ = write!(com, "[uefi] ACPI MADT: {}/{} CPU APIC IDs [", used, count);
        let shown = used.min(16);
        for (i, &id) in apics[..shown].iter().enumerate() {
            let _ = write!(com, "{}{}", if i > 0 { ", " } else { "" }, id);
        }
        if used > shown {
            let _ = write!(com, ", ...");
        }
        let _ = writeln!(com, "]");
    }
}

/// Patch `IOHIDEventDriver` personalities inside the in-memory `kernelcache` so macOS 15
/// does not defer matching forever waiting for DriverKit (`AppleUserHIDDrivers.dext`)
/// when booting a Preboot-less BaseSystem image.
fn patch_iohid_match_defer(kernel: &mut [u8]) -> usize {
    const DRIVER_TAG: &[u8] = b"<string>IOHIDEventDriver</string>";
    const DEFER_KEY: &[u8] = b"<key>IOMatchDefer</key>";
    const TRUE_TAG: &[u8] = b"<true/>";
    const DICT_OPEN: &[u8] = b"<dict>";
    const DICT_CLOSE: &[u8] = b"</dict>";
    const PATCHED_NAME: &[u8; 12] = b"IOMatchNoDef";

    let mut count = 0usize;
    let mut i = 0usize;
    while i + DRIVER_TAG.len() <= kernel.len() {
        if &kernel[i..i + DRIVER_TAG.len()] == DRIVER_TAG {
            // Find enclosing <dict> ... </dict> around this IOHIDEventDriver personality
            // so IOMatchDefer is patched whether it appears before or >64B after DRIVER_TAG.
            let back_start = i.saturating_sub(2048);
            let dict_start = kernel[back_start..i]
                .windows(DICT_OPEN.len())
                .rposition(|w| w == DICT_OPEN)
                .map(|rel| back_start + rel)
                .unwrap_or(i);
            let fwd_end = (i + DRIVER_TAG.len() + 2048).min(kernel.len());
            let dict_end = kernel[i + DRIVER_TAG.len()..fwd_end]
                .windows(DICT_CLOSE.len())
                .position(|w| w == DICT_CLOSE)
                .map(|rel| i + DRIVER_TAG.len() + rel)
                .unwrap_or((i + DRIVER_TAG.len() + 64).min(kernel.len()));

            let mut scan = dict_start;
            while scan + DEFER_KEY.len() <= dict_end {
                if let Some(rel_k) = kernel[scan..dict_end]
                    .windows(DEFER_KEY.len())
                    .position(|w| w == DEFER_KEY)
                {
                    let key_pos = scan + rel_k;
                    let after_key = key_pos + DEFER_KEY.len();
                    let true_end = (after_key + 32).min(dict_end);
                    if kernel[after_key..true_end]
                        .windows(TRUE_TAG.len())
                        .any(|w| w == TRUE_TAG)
                    {
                        let name_off = key_pos + 5; // skip `<key>` (len("IOMatchDefer") == 12)
                        kernel[name_off..name_off + PATCHED_NAME.len()].copy_from_slice(PATCHED_NAME);
                        count += 1;
                    }
                    scan = after_key;
                } else {
                    break;
                }
            }
            i = dict_end.max(i + DRIVER_TAG.len());
        } else {
            i += 1;
        }
    }
    count
}

unsafe fn load_esp_file(
    bs: *mut EfiBootServices,
    image_handle: EfiHandle,
    rel_path: &str,
    dst: &mut [u8],
) -> Option<usize> {
    let mut loaded_img_ptr: *mut c_void = core::ptr::null_mut();
    if unsafe {
        ((*bs).handle_protocol)(image_handle, &LOADED_IMAGE_PROTOCOL_GUID, &mut loaded_img_ptr)
    } != EFI_SUCCESS
        || loaded_img_ptr.is_null()
    {
        return None;
    }
    let li = unsafe { &*(loaded_img_ptr as *const LoadedImageProtocol) };
    let device_handle = li.device_handle;
    monitor::mmu::set_monitor_image_range(li.image_base as u64, li.image_size);

    let mut sfs_ptr: *mut c_void = core::ptr::null_mut();
    if unsafe {
        ((*bs).handle_protocol)(device_handle, &SIMPLE_FILE_SYSTEM_GUID, &mut sfs_ptr)
    } != EFI_SUCCESS
        || sfs_ptr.is_null()
    {
        return None;
    }
    let sfs = sfs_ptr as *mut SimpleFileSystemProtocol;

    let mut root: *mut FileProtocol = core::ptr::null_mut();
    if unsafe { ((*sfs).open_volume)(sfs, &mut root) } != EFI_SUCCESS || root.is_null() {
        return None;
    }

    let file = unsafe { open_esp_rel(root, rel_path) };
    if file.is_null() {
        unsafe {
            ((*root).close)(root);
        }
        return None;
    }

    // Loop FileProtocol::read until EOF (chunk == 0) to handle short reads on large kernelcaches
    let mut total_read = 0usize;
    let mut ok = true;
    while total_read < dst.len() {
        let mut chunk = dst.len() - total_read;
        let st_read = unsafe {
            ((*file).read)(
                file,
                &mut chunk,
                dst.as_mut_ptr().add(total_read) as *mut c_void,
            )
        };
        if st_read != EFI_SUCCESS {
            ok = false;
            break;
        }
        if chunk == 0 {
            break;
        }
        total_read += chunk;
    }
    unsafe {
        ((*file).close)(file);
        ((*root).close)(root);
    }

    if ok && total_read > 0 {
        Some(total_read)
    } else {
        None
    }
}

#[unsafe(no_mangle)]
extern "efiapi" fn efi_main(image_handle: EfiHandle, system_table: *mut EfiSystemTable) -> EfiStatus {
    let mut com = monitor::serial::SerialPort;
    com.init();
    let _ = writeln!(com, "[uefi] Silica UEFI Loader");

    unsafe {
        let bs = (*system_table).boot_services;
        let con_in = (*system_table).con_in;
        let con_out = (*system_table).con_out;
        uefi_print(con_out, "Silica - Bare-Metal Ring 0 Multi-ISA Bootloader\n");
        let mut boot_args = Arm64BootArgs::new();

        // 1. Discover GOP framebuffer before UI
        discover_gop(bs, &mut boot_args);

        // 1.5. Load persisted Setup settings & run modern GOP Pixel-Drawn UEFI UI
        let rt = (*system_table).runtime_services;
        let (init_settings, loaded_from) = load_boot_settings(image_handle, bs, rt, &mut com);
        let (action, settings) = menu::run_boot_menu(
            con_in,
            con_out,
            (*bs).stall,
            boot_args.video.v_base_addr,
            boot_args.video.v_width as u32,
            boot_args.video.v_height as u32,
            boot_args.video.v_row_bytes as u32,
            init_settings,
            loaded_from,
            |s| save_boot_settings(image_handle, bs, rt, s, &mut com),
        );
        if action == BootAction::Reboot {
            core::arch::asm!(
                "out dx, al",
                in("dx") 0xCF9u16,
                in("al") 0x06u8,
                options(nomem, nostack, preserves_flags)
            );
            loop {
                core::arch::asm!("hlt", options(nomem, nostack));
            }
        }
        // Apply global runtime settings (HUD visibility, Host/CPU identity & SMP core limit)
        monitor::fb::set_hud_enabled(settings.show_hud);
        monitor::set_guest_cpu_profile(settings.cpu_profile);
        if settings.host_name_len > 0 {
            monitor::set_guest_host_name(settings.host_name_str());
        }
        if settings.cpu_name_len > 0 {
            monitor::set_guest_cpu_name(settings.cpu_name_str());
        }
        discover_madt_apic_ids(system_table, &mut com, settings.smp_cores);
        let gpu_fast_test = action == BootAction::GpuFastTest;
        let boot_linux = action == BootAction::Linux;

        if boot_linux {
            uefi_print(con_out, "[Silica] Booting ARM64 Linux (\\EFI\\Silica\\linux\\Image)...\n");
            // Allocate JIT CodeCache (128 MiB below 4 GiB)
            let mut cc_addr: EfiPhysicalAddress = 0x7FFF_FFFF;
            let cc_pages: usize = 32768; // 128 MiB
            if ((*bs).allocate_pages)(
                EFI_ALLOCATE_MAX_ADDRESS,
                EFI_LOADER_CODE,
                cc_pages,
                &mut cc_addr,
            ) != EFI_SUCCESS
            {
                uefi_print(con_out, "[Silica] Failed to allocate Linux JIT CodeCache\n");
                return EFI_INVALID_PARAMETER;
            }
            let cc_slice = core::slice::from_raw_parts_mut(cc_addr as *mut u8, cc_pages * 4096);

            // Prefer RAM above 4 GiB (e.g. 0x1_0000_0000..0x2_0000_0000) so guest RAM never overlaps
            // Silica's PCIe ECAM (0x4000_0000) or VirtIO BAR0 window (0x7800_0000..0x7900_0000).
            let req_pages: usize = (settings.linux_ram_mb * 1024 * 1024) / 4096;
            let mut ram_addr: EfiPhysicalAddress = 0;
            let mut ram_pages: usize = req_pages;
            let mut ram_ok = false;
            for cand in [0x2_0000_0000u64, 0x1_8000_0000u64, 0x1_0000_0000u64, 0x8000_0000u64] {
                let mut a = cand;
                if ((*bs).allocate_pages)(EFI_ALLOCATE_ADDRESS, EFI_LOADER_DATA, ram_pages, &mut a)
                    == EFI_SUCCESS
                {
                    ram_addr = a;
                    ram_ok = true;
                    break;
                }
            }
            if !ram_ok {
                if ((*bs).allocate_pages)(EFI_ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, ram_pages, &mut ram_addr)
                    == EFI_SUCCESS
                {
                    ram_ok = true;
                } else {
                    ram_pages = 131072; // 512 MiB fallback
                    if ((*bs).allocate_pages)(EFI_ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, ram_pages, &mut ram_addr)
                        == EFI_SUCCESS
                    {
                        ram_ok = true;
                    }
                }
            }
            if !ram_ok {
                uefi_print(con_out, "[Silica] Failed to allocate Linux guest RAM\n");
                return EFI_INVALID_PARAMETER;
            }
            let ram_slice = core::slice::from_raw_parts_mut(ram_addr as *mut u8, ram_pages * 4096);

            // Allocate 16 MiB (4096 pages) below 4 GiB for the Hardware Shadow MMU page-table pool
            let mut mmu_pool_addr: EfiPhysicalAddress = 0x7FFF_FFFF;
            let mmu_pool_pages: usize = 4096;
            if ((*bs).allocate_pages)(
                EFI_ALLOCATE_MAX_ADDRESS,
                EFI_LOADER_DATA,
                mmu_pool_pages,
                &mut mmu_pool_addr,
            ) != EFI_SUCCESS
            {
                uefi_print(con_out, "[Silica] Failed to allocate Linux Shadow MMU pool\n");
                return EFI_INVALID_PARAMETER;
            }
            monitor::mmu::init_shadow_pool(mmu_pool_addr, mmu_pool_pages);

            // Load \EFI\Silica\linux\Image (up to 64 MiB)
            let mut img_addr: EfiPhysicalAddress = 0;
            let img_pages: usize = 16384; // 64 MiB
            if ((*bs).allocate_pages)(EFI_ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, img_pages, &mut img_addr)
                != EFI_SUCCESS
            {
                uefi_print(con_out, "[Silica] Failed to allocate Linux Image buffer\n");
                return EFI_INVALID_PARAMETER;
            }
            let img_buf = core::slice::from_raw_parts_mut(img_addr as *mut u8, img_pages * 4096);
            let Some(img_len) = load_esp_file(bs, image_handle, "linux\\Image", img_buf) else {
                uefi_print(
                    con_out,
                    "[Silica] ERROR: \\EFI\\Silica\\linux\\Image not found on USB!\n",
                );
                return EFI_INVALID_PARAMETER;
            };
            uefi_print(con_out, "[Silica] Loaded \\EFI\\Silica\\linux\\Image\n");

            // Load optional \EFI\Silica\linux\initramfs (up to 128 MiB)
            let mut initrd_opt: Option<&[u8]> = None;
            let mut rd_addr: EfiPhysicalAddress = 0;
            let rd_pages: usize = 32768; // 128 MiB
            if ((*bs).allocate_pages)(EFI_ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, rd_pages, &mut rd_addr)
                == EFI_SUCCESS
            {
                let rd_buf = core::slice::from_raw_parts_mut(rd_addr as *mut u8, rd_pages * 4096);
                if let Some(rd_len) = load_esp_file(bs, image_handle, "linux\\initramfs", rd_buf) {
                    initrd_opt = Some(&rd_buf[..rd_len]);
                    uefi_print(con_out, "[Silica] Loaded \\EFI\\Silica\\linux\\initramfs\n");
                }
            }

            let mut cmdline_buf = [0u8; 256];
            let cmdline = settings.format_linux_cmdline(&mut cmdline_buf);

            let mut map_key: usize = 0;
            let mut desc_size: usize = 0;
            let mut desc_version: u32 = 0;
            for _ in 0..8 {
                let mut map_size: usize = core::mem::size_of_val(&*core::ptr::addr_of!(MEM_MAP_BUF));
                if ((*bs).get_memory_map)(
                    &mut map_size,
                    core::ptr::addr_of_mut!(MEM_MAP_BUF) as *mut u8,
                    &mut map_key,
                    &mut desc_size,
                    &mut desc_version,
                ) != EFI_SUCCESS
                {
                    return 1;
                }
                if ((*bs).exit_boot_services)(image_handle, map_key) == EFI_SUCCESS {
                    core::arch::asm!("cli", options(nomem, nostack));
                    monitor::boot_arm64_linux(
                        &img_buf[..img_len],
                        initrd_opt,
                        cmdline,
                        &boot_args,
                        ram_slice,
                        cc_slice,
                    );
                }
            }
            return EFI_INVALID_PARAMETER;
        }

        if action == BootAction::WindowsArm64 {
            uefi_print(con_out, "[Silica] Booting Windows on ARM (\\EFI\\Silica\\woa\\bootaa64.efi)...\n");
            let mut cc_addr: EfiPhysicalAddress = 0x7FFF_FFFF;
            let cc_pages: usize = 32768; // 128 MiB
            if ((*bs).allocate_pages)(EFI_ALLOCATE_MAX_ADDRESS, EFI_LOADER_CODE, cc_pages, &mut cc_addr)
                != EFI_SUCCESS
            {
                uefi_print(con_out, "[Silica] Failed to allocate WoA JIT CodeCache\n");
                return EFI_INVALID_PARAMETER;
            }
            let cc_slice = core::slice::from_raw_parts_mut(cc_addr as *mut u8, cc_pages * 4096);

            // WinPE boot.wim (593 MiB) + RAM-disk + ntoskrnl needs at least 2048 MiB when available
            let woa_ram_mb = settings.linux_ram_mb.max(2048);
            let mut ram_pages: usize = (woa_ram_mb * 1024 * 1024) / 4096;
            let mut ram_addr: EfiPhysicalAddress = 0;
            let mut ram_ok = false;
            for cand in [0x2_0000_0000u64, 0x1_8000_0000u64, 0x1_0000_0000u64, 0x8000_0000u64] {
                let mut a = cand;
                if ((*bs).allocate_pages)(EFI_ALLOCATE_ADDRESS, EFI_LOADER_DATA, ram_pages, &mut a)
                    == EFI_SUCCESS
                {
                    ram_addr = a;
                    ram_ok = true;
                    break;
                }
            }
            if !ram_ok
                && ((*bs).allocate_pages)(EFI_ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, ram_pages, &mut ram_addr)
                    == EFI_SUCCESS
            {
                ram_ok = true;
            }
            if !ram_ok {
                ram_pages = (1024 * 1024 * 1024) / 4096;
                if ((*bs).allocate_pages)(EFI_ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, ram_pages, &mut ram_addr)
                    == EFI_SUCCESS
                {
                    ram_ok = true;
                }
            }
            if !ram_ok {
                uefi_print(con_out, "[Silica] Failed to allocate WoA guest RAM\n");
                return EFI_INVALID_PARAMETER;
            }
            let ram_slice = core::slice::from_raw_parts_mut(ram_addr as *mut u8, ram_pages * 4096);

            let mut mmu_pool_addr: EfiPhysicalAddress = 0x7FFF_FFFF;
            let mmu_pool_pages: usize = 4096;
            if ((*bs).allocate_pages)(EFI_ALLOCATE_MAX_ADDRESS, EFI_LOADER_DATA, mmu_pool_pages, &mut mmu_pool_addr)
                != EFI_SUCCESS
            {
                uefi_print(con_out, "[Silica] Failed to allocate WoA Shadow MMU pool\n");
                return EFI_INVALID_PARAMETER;
            }
            monitor::mmu::init_shadow_pool(mmu_pool_addr, mmu_pool_pages);

            // Load \EFI\Silica\woa\bootaa64.efi (up to 16 MiB)
            let mut efi_addr: EfiPhysicalAddress = 0;
            let efi_pages: usize = 4096;
            if ((*bs).allocate_pages)(EFI_ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, efi_pages, &mut efi_addr)
                != EFI_SUCCESS
            {
                return EFI_INVALID_PARAMETER;
            }
            let efi_buf = core::slice::from_raw_parts_mut(efi_addr as *mut u8, efi_pages * 4096);
            let Some(efi_len) = load_esp_file(bs, image_handle, "woa\\bootaa64.efi", efi_buf) else {
                uefi_print(con_out, "[Silica] ERROR: \\EFI\\Silica\\woa\\bootaa64.efi not found!\n");
                return EFI_INVALID_PARAMETER;
            };
            uefi_print(con_out, "[Silica] Loaded \\EFI\\Silica\\woa\\bootaa64.efi\n");

            // Load optional companion files (BCD, boot.sdi, bootres.dll) into a 16 MiB staging buffer
            let mut stage_addr: EfiPhysicalAddress = 0;
            let stage_pages: usize = 4096;
            let mut extra_files: [(&'static str, &[u8]); 4] = [("", &[]); 4];
            let mut n_extra = 0usize;
            if ((*bs).allocate_pages)(EFI_ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, stage_pages, &mut stage_addr)
                == EFI_SUCCESS
            {
                let mut cur = stage_addr as usize;
                let end = cur + stage_pages * 4096;
                for &(esp_rel, virt_path) in &[
                    ("woa\\bcd", "\\EFI\\Microsoft\\Boot\\BCD"),
                    ("woa\\boot.sdi", "\\boot\\boot.sdi"),
                    ("woa\\bootres.dll", "\\boot\\resources\\bootres.dll"),
                ] {
                    if cur < end && n_extra < extra_files.len() {
                        let slice = core::slice::from_raw_parts_mut(cur as *mut u8, end - cur);
                        if let Some(len) = load_esp_file(bs, image_handle, esp_rel, slice) {
                            extra_files[n_extra] = (virt_path, core::slice::from_raw_parts(cur as *const u8, len));
                            n_extra += 1;
                            cur = (cur + len + 4095) & !4095;
                        }
                    }
                }
            }

            // Load optional GPT+FAT32 WoA boot disk image (\EFI\Silica\woa\woa.img) dynamically
            // into high RAM so the full 662 MiB WinPE image boots directly off USB without NVMe!
            let disk_opt: Option<&[u8]> = load_esp_disk_img_rel(
                bs,
                image_handle,
                con_out,
                &mut com,
                "woa\\woa.img",
            )
            .map(|(addr, len)| {
                let _ = writeln!(
                    com,
                    "[uefi] Using USB WoA disk image ({} MiB @ {:#x})",
                    len / (1024 * 1024),
                    addr
                );
                core::slice::from_raw_parts(addr as *const u8, len as usize)
            });

            let mut map_key: usize = 0;
            let mut desc_size: usize = 0;
            let mut desc_version: u32 = 0;
            for _ in 0..8 {
                let mut map_size: usize = core::mem::size_of_val(&*core::ptr::addr_of!(MEM_MAP_BUF));
                if ((*bs).get_memory_map)(
                    &mut map_size,
                    core::ptr::addr_of_mut!(MEM_MAP_BUF) as *mut u8,
                    &mut map_key,
                    &mut desc_size,
                    &mut desc_version,
                ) != EFI_SUCCESS
                {
                    return EFI_INVALID_PARAMETER;
                }
                if ((*bs).exit_boot_services)(image_handle, map_key) == EFI_SUCCESS {
                    core::arch::asm!("cli", options(nomem, nostack));
                    monitor::boot_arm64_woa(
                        &efi_buf[..efi_len],
                        &extra_files[..n_extra],
                        disk_opt,
                        &boot_args,
                        ram_slice,
                        cc_slice,
                    );
                }
            }
            return EFI_INVALID_PARAMETER;
        }

        if gpu_fast_test {
            // Load ONLY lnl_guc.bin (345 KB) + 4 MiB DMA arena -> ExitBootServices in <0.2s!
            let mut guc_buf_addr: EfiPhysicalAddress = 0x7FFF_FFFF;
            let guc_buf_pages: usize = 128;
            if ((*bs).allocate_pages)(
                EFI_ALLOCATE_MAX_ADDRESS,
                EFI_LOADER_DATA,
                guc_buf_pages,
                &mut guc_buf_addr,
            ) == EFI_SUCCESS
            {
                let guc_slice =
                    core::slice::from_raw_parts_mut(guc_buf_addr as *mut u8, guc_buf_pages * 4096);
                if let Some(guc_len) = load_esp_file(bs, image_handle, "fw\\lnl_guc.bin", guc_slice) {
                    monitor::intel_xe::set_guc_firmware(guc_buf_addr, guc_len);
                }
            }
            let mut xe_dma_addr: EfiPhysicalAddress = 0x7FFF_FFFF;
            let xe_dma_pages: usize = 1024;
            if ((*bs).allocate_pages)(
                EFI_ALLOCATE_MAX_ADDRESS,
                EFI_LOADER_DATA,
                xe_dma_pages,
                &mut xe_dma_addr,
            ) == EFI_SUCCESS
            {
                core::ptr::write_bytes(xe_dma_addr as *mut u8, 0, xe_dma_pages * 4096);
                monitor::intel_xe::set_dma_arena(xe_dma_addr, (xe_dma_pages * 4096) as u64);
            }

            let mut map_key: usize = 0;
            let mut desc_size: usize = 0;
            let mut desc_version: u32 = 0;
            for _ in 0..8 {
                let mut map_size: usize = core::mem::size_of_val(&*core::ptr::addr_of!(MEM_MAP_BUF));
                if ((*bs).get_memory_map)(
                    &mut map_size,
                    core::ptr::addr_of_mut!(MEM_MAP_BUF) as *mut u8,
                    &mut map_key,
                    &mut desc_size,
                    &mut desc_version,
                ) != EFI_SUCCESS
                {
                    return 1;
                }
                if ((*bs).exit_boot_services)(image_handle, map_key) == EFI_SUCCESS {
                    core::arch::asm!("cli", options(nomem, nostack));
                    monitor::run_gpu_fast_test(&boot_args);
                }
            }
            return EFI_INVALID_PARAMETER;
        }

        // 2. Allocate 256MB (65536 pages) of executable EfiLoaderCode for the Ring 0 JIT BlockCache
        // below 4 GiB (PDPT[0..4]) so user-space ASID switches (clearing PDPT[4..8]) never unmap JIT code!
        let mut code_cache_addr: EfiPhysicalAddress = 0x7FFF_FFFF;
        let mut code_cache_pages: usize = 131072; // 512MB JIT CodeCache
        let mut st_cc = ((*bs).allocate_pages)(
            EFI_ALLOCATE_MAX_ADDRESS,
            EFI_LOADER_CODE,
            code_cache_pages,
            &mut code_cache_addr,
        );
        if st_cc != EFI_SUCCESS {
            code_cache_pages = 65536; // Fallback 256MB
            code_cache_addr = 0x7FFF_FFFF;
            st_cc = ((*bs).allocate_pages)(
                EFI_ALLOCATE_MAX_ADDRESS,
                EFI_LOADER_CODE,
                code_cache_pages,
                &mut code_cache_addr,
            );
        }
        if st_cc != EFI_SUCCESS {
            return st_cc;
        }

        // 2.1. Allocate 256 MiB (65,536 pages) below 4 GiB for the 32-ASID Hardware Shadow MMU pool
        // (~1,600 PT pages/process -> >3 GiB VA space per app with zero user_alloc resets!).
        let mut mmu_pool_addr: EfiPhysicalAddress = 0x7FFF_FFFF;
        let mut mmu_pool_pages: usize = 65_536; // 256 MiB
        let mut st_mp = ((*bs).allocate_pages)(
            EFI_ALLOCATE_MAX_ADDRESS,
            EFI_LOADER_DATA,
            mmu_pool_pages,
            &mut mmu_pool_addr,
        );
        if st_mp != EFI_SUCCESS {
            mmu_pool_pages = 49_152; // Fallback 192 MiB
            mmu_pool_addr = 0x7FFF_FFFF;
            st_mp = ((*bs).allocate_pages)(
                EFI_ALLOCATE_MAX_ADDRESS,
                EFI_LOADER_DATA,
                mmu_pool_pages,
                &mut mmu_pool_addr,
            );
        }
        if st_mp != EFI_SUCCESS {
            mmu_pool_pages = 20_480; // Fallback 80 MiB
            mmu_pool_addr = 0x7FFF_FFFF;
            st_mp = ((*bs).allocate_pages)(
                EFI_ALLOCATE_MAX_ADDRESS,
                EFI_LOADER_DATA,
                mmu_pool_pages,
                &mut mmu_pool_addr,
            );
        }
        if st_mp != EFI_SUCCESS {
            return st_mp;
        }
        monitor::mmu::init_shadow_pool(mmu_pool_addr, mmu_pool_pages);

        // 2.2. Allocate 12 MiB (3,072 pages, fallback 8 MiB) below 4 GiB for the RAM shadow
        // framebuffer so full-screen 1920x1200 GOP SWAP blits only touch dirty VRAM pixels.
        let mut sfb_addr: EfiPhysicalAddress = 0x7FFF_FFFF;
        let mut sfb_pages: usize = 3072; // 12 MiB (covers up to 1920x1200x4 = 9.2 MiB)
        let mut st_sfb = ((*bs).allocate_pages)(
            EFI_ALLOCATE_MAX_ADDRESS,
            EFI_LOADER_DATA,
            sfb_pages,
            &mut sfb_addr,
        );
        if st_sfb != EFI_SUCCESS {
            sfb_pages = 2048; // Fallback 8 MiB
            sfb_addr = 0x7FFF_FFFF;
            st_sfb = ((*bs).allocate_pages)(
                EFI_ALLOCATE_MAX_ADDRESS,
                EFI_LOADER_DATA,
                sfb_pages,
                &mut sfb_addr,
            );
        }
        if st_sfb == EFI_SUCCESS {
            monitor::fb::init_shadow_fb(sfb_addr, sfb_pages * 4096);
        }

        // 2a. Allocate 76MB (19456 pages) for loading retail macOS 15.5 vma2 kernelcache from ESP
        let mut kernel_buf_addr: EfiPhysicalAddress = 0;
        let kernel_pages: usize = 19456;
        let st_k = ((*bs).allocate_pages)(
            EFI_ALLOCATE_ANY_PAGES,
            EFI_LOADER_DATA,
            kernel_pages,
            &mut kernel_buf_addr,
        );
        if st_k != EFI_SUCCESS {
            let _ = writeln!(com, "[uefi] Failed to allocate kernel buffer: {:#x}", st_k);
            return st_k;
        }
        let kernel_buf =
            core::slice::from_raw_parts_mut(kernel_buf_addr as *mut u8, kernel_pages * 4096);

        // 2b. Allocate guest RAM cleanly clear of PCIe ECAM (0x4000_0000..0x4010_0000),
        // 32-bit PCIe MMIO BARs (0x7800_0000..0x7A00_0000), AND EL0 user VA 4..12 GiB (PDPT[4..12],
        // including macOS 15.5 dyld_shared_cache at 0x1_8000_0000..0x2_8000_0000!).
        // 1) Prefer >= 12 GiB (0x3_0000_0000+), then >= 10 GiB (0x2_8000_0000+) on 16/32 GiB PCs.
        // 2) Fall back to >= 8 GiB (0x2_0000_0000) on 8 GiB VMs, or 800 MiB below 4 GiB.
        let arena_pad_pages: usize = 8192; // 32MB alignment padding (fallback)
        let mut arena_pages: usize = 524_288; // 2 GiB usable guest RAM
        let mut arena_raw_addr: EfiPhysicalAddress = 0;
        let mut st_high: EfiStatus = EFI_INVALID_PARAMETER;
        for &(min_base, cand_pages, cand_align) in &[
            (0x3_0000_0000u64, 524_288usize, 0x4000_0000u64), // 2 GiB, 1 GiB-aligned >= 12 GiB (clean of dyld!)
            (0x3_0000_0000u64, 524_288usize, 0x0200_0000u64), // 2 GiB, 32 MiB-aligned >= 12 GiB
            (0x2_8000_0000u64, 524_288usize, 0x0200_0000u64), // 2 GiB, 32 MiB-aligned >= 10 GiB (above dyld!)
            (0x2_0000_0000u64, 524_288usize, 0x4000_0000u64), // 2 GiB >= 8 GiB (8 GiB QEMU fallback)
            (0x2_0000_0000u64, 524_288usize, 0x0200_0000u64),
            (0x2_0000_0000u64, 262_144usize, 0x0200_0000u64),
        ] {
            if let Some(cand_addr) = find_free_high_ram(bs, min_base, cand_align, cand_pages) {
                arena_raw_addr = cand_addr;
                st_high = ((*bs).allocate_pages)(
                    EFI_ALLOCATE_ADDRESS,
                    EFI_LOADER_DATA,
                    cand_pages,
                    &mut arena_raw_addr,
                );
                if st_high == EFI_SUCCESS {
                    arena_pages = cand_pages;
                    break;
                }
            }
        }
        let arena_aligned_addr = if st_high == EFI_SUCCESS {
            arena_raw_addr
        } else {
            arena_pages = 204_800; // 800 MiB fallback
            arena_raw_addr = 0x4200_0000;
            let st_fixed = ((*bs).allocate_pages)(
                EFI_ALLOCATE_ADDRESS,
                EFI_LOADER_DATA,
                arena_pages,
                &mut arena_raw_addr,
            );
            if st_fixed == EFI_SUCCESS {
                arena_raw_addr
            } else {
                arena_raw_addr = 0;
                let st_a = ((*bs).allocate_pages)(
                    EFI_ALLOCATE_ANY_PAGES,
                    EFI_LOADER_DATA,
                    arena_pages + arena_pad_pages,
                    &mut arena_raw_addr,
                );
                if st_a != EFI_SUCCESS {
                    let _ = writeln!(com, "[uefi] Failed to allocate kernel load arena: {:#x}", st_a);
                    return st_a;
                }
                (arena_raw_addr + 0x01FF_FFFF) & !0x01FF_FFFF
            }
        };
        let _ = writeln!(
            com,
            "[uefi] Allocated guest RAM: {} MiB @ {:#x}",
            (arena_pages * 4096) / (1024 * 1024),
            arena_aligned_addr
        );
        let kernel_load_arena =
            core::slice::from_raw_parts_mut(arena_aligned_addr as *mut u8, arena_pages * 4096);

        let kernel_len = match load_esp_file(bs, image_handle, "kernelcache", kernel_buf) {
            Some(len) => {
                let _ = writeln!(
                    com,
                    "[uefi] Loaded \\EFI\\Silica\\kernelcache ({} bytes @ {:#x})",
                    len, kernel_buf_addr
                );
                len
            }
            None => {
                let _ = writeln!(
                    com,
                    "[uefi] ERROR: \\EFI\\Silica\\kernelcache not found on ESP"
                );
                return 1;
            }
        };

        // 2b. Load OpenCore-style `\EFI\Silica\config.toml` and apply kernel patches
        let cfg_buf = &mut *core::ptr::addr_of_mut!(CONFIG_BUF);
        if let Some(cfg_len) = load_esp_file(bs, image_handle, "config.toml", cfg_buf) {
            if let Ok(cfg_text) = core::str::from_utf8(&cfg_buf[..cfg_len]) {
                let cfg = BootConfig::parse(cfg_text);
                if cfg.boot_args_len > 0 {
                    boot_args.set_command_line(cfg.boot_args_str());
                }
                let patched = apply_kernel_patches(&mut kernel_buf[..kernel_len], &cfg);
                let _ = writeln!(
                    com,
                    "[opencore] config.toml loaded: boot_args=\"{}\" patches_applied={} kexts={}",
                    cfg.boot_args_str(),
                    patched,
                    cfg.kext_count
                );
            }
        }
        let hid_patched = patch_iohid_match_defer(&mut kernel_buf[..kernel_len]);
        let _ = writeln!(
            com,
            "[opencore] Patched {} IOHIDEventDriver IOMatchDefer entries",
            hid_patched
        );
        let xart_patched = macho_adt::patch_avp_xart_no_ean(&mut kernel_buf[..kernel_len]);
        let _ = writeln!(
            com,
            "[opencore] Patched {} AppleVirtualPlatformXART EAN load/save sites",
            xart_patched
        );

        // 2c. Load Apple DeviceTree (`\EFI\Silica\devicetree.adt`) if present
        let adt_buf = &mut *core::ptr::addr_of_mut!(ADT_FILE_BUF);
        let external_adt = load_esp_file(bs, image_handle, "devicetree.adt", adt_buf).map(|len| {
            let _ = writeln!(com, "[uefi] Loaded \\EFI\\Silica\\devicetree.adt ({} bytes)", len);
            &adt_buf[..len]
        });

        // 2d. Load optional RestoreTrustCache (`\EFI\Silica\trustcache`)
        let tc_buf = &mut *core::ptr::addr_of_mut!(TRUSTCACHE_BUF);
        let trustcache = load_esp_file(bs, image_handle, "trustcache", tc_buf).map(|len| {
            let _ = writeln!(com, "[uefi] Loaded \\EFI\\Silica\\trustcache ({} bytes)", len);
            &tc_buf[..len]
        });

        // 2d-bis. Load optional Intel Xe2 GuC firmware (`\EFI\Silica\fw\lnl_guc.bin`)
        // and allocate a 4 MiB physically contiguous DMA arena below 4 GiB for bare-metal
        // Intel Arc 130V (Xe2-LPG) GGTT / GuC / BCS / RCS acceleration (unless disabled in Setup).
        if settings.xe2_hw {
            let mut guc_buf_addr: EfiPhysicalAddress = 0x7FFF_FFFF;
            let guc_buf_pages: usize = 128; // 512 KiB (lnl_guc.bin is ~353 KiB)
            if ((*bs).allocate_pages)(
                EFI_ALLOCATE_MAX_ADDRESS,
                EFI_LOADER_DATA,
                guc_buf_pages,
                &mut guc_buf_addr,
            ) == EFI_SUCCESS
            {
                let guc_slice =
                    core::slice::from_raw_parts_mut(guc_buf_addr as *mut u8, guc_buf_pages * 4096);
                if let Some(guc_len) = load_esp_file(bs, image_handle, "fw\\lnl_guc.bin", guc_slice) {
                    monitor::intel_xe::set_guc_firmware(guc_buf_addr, guc_len);
                    let _ = writeln!(
                        com,
                        "[uefi] Loaded \\EFI\\Silica\\fw\\lnl_guc.bin ({} bytes @ {:#x})",
                        guc_len, guc_buf_addr
                    );
                }
            }
            let mut xe_dma_addr: EfiPhysicalAddress = 0x7FFF_FFFF;
            let xe_dma_pages: usize = 1024; // 4 MiB contiguous DMA scratch (RSA/ADS/CTB/LRC/BCS)
            if ((*bs).allocate_pages)(
                EFI_ALLOCATE_MAX_ADDRESS,
                EFI_LOADER_DATA,
                xe_dma_pages,
                &mut xe_dma_addr,
            ) == EFI_SUCCESS
            {
                core::ptr::write_bytes(xe_dma_addr as *mut u8, 0, xe_dma_pages * 4096);
                monitor::intel_xe::set_dma_arena(xe_dma_addr, (xe_dma_pages * 4096) as u64);
            }
        } else {
            let _ = writeln!(com, "[uefi] Intel Xe2 HW acceleration disabled in Setup (SW Metal only)");
        }

        // 2d-ter. Load optional USB Live disk image (`\EFI\Silica\disk.img`) into high RAM.
        // When present, guest OS boots directly from RAM without touching any internal NVMe SSD!
        if let Some((disk_addr, disk_len)) = load_esp_disk_img(bs, image_handle, con_out, &mut com) {
            monitor::virtio_blk::set_ram_disk(disk_addr, disk_len);
        }
        uefi_print(con_out, "[Silica] Starting bare-metal Ring 0 monitor...\n");

        // 2e. Load optional RestoreRamDisk (`\EFI\Silica\ramdisk.dmg`, up to 200 MiB)
        // Only load when boot_args actually requests a RAMDisk (`md0`) — saves ~15s when booting NVMe (`rd=disk0s1`).
        let needs_ramdisk = boot_args.command_line.windows(3).any(|w| w == b"md0");
        let mut ramdisk_buf_addr: EfiPhysicalAddress = 0;
        let ramdisk_pages: usize = 51_200; // 200 MiB
        let ramdisk = if needs_ramdisk
            && ((*bs).allocate_pages)(
                EFI_ALLOCATE_ANY_PAGES,
                EFI_LOADER_DATA,
                ramdisk_pages,
                &mut ramdisk_buf_addr,
            ) == EFI_SUCCESS
        {
            let rd_buf = core::slice::from_raw_parts_mut(ramdisk_buf_addr as *mut u8, ramdisk_pages * 4096);
            load_esp_file(bs, image_handle, "ramdisk.dmg", rd_buf).map(|len| {
                let _ = writeln!(
                    com,
                    "[uefi] Loaded \\EFI\\Silica\\ramdisk.dmg ({} bytes @ {:#x})",
                    len, ramdisk_buf_addr
                );
                &rd_buf[..len]
            })
        } else {
            None
        };

        // 3. Exit UEFI Boot Services -> Bare-Metal Ring 0 (retry only on stale map_key)
        let mut map_key: usize = 0;
        let mut desc_size: usize = 0;
        let mut desc_version: u32 = 0;
        let mut exited = false;
        for _ in 0..8 {
            let mut map_size: usize = core::mem::size_of_val(&*core::ptr::addr_of!(MEM_MAP_BUF));
            let st_map = ((*bs).get_memory_map)(
                &mut map_size,
                core::ptr::addr_of_mut!(MEM_MAP_BUF) as *mut u8,
                &mut map_key,
                &mut desc_size,
                &mut desc_version,
            );
            if st_map != EFI_SUCCESS {
                return st_map;
            }
            let st_exit = ((*bs).exit_boot_services)(image_handle, map_key);
            if st_exit == EFI_SUCCESS {
                exited = true;
                break;
            }
            if st_exit != EFI_INVALID_PARAMETER {
                return st_exit;
            }
        }
        if !exited {
            return EFI_INVALID_PARAMETER;
        }

        core::arch::asm!("cli", options(nomem, nostack));

        let code_cache = core::slice::from_raw_parts_mut(
            code_cache_addr as *mut u8,
            code_cache_pages * 4096,
        );
        monitor::boot_macho_kernel(
            code_cache,
            &kernel_buf[..kernel_len],
            kernel_load_arena,
            external_adt,
            ramdisk,
            trustcache,
            &mut boot_args,
        );
    }
}

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    let mut com = monitor::serial::SerialPort;
    let _ = writeln!(com, "\n[uefi][PANIC] {}", info);
    loop {
        unsafe {
            core::arch::asm!("cli; hlt", options(nomem, nostack));
        }
    }
}
