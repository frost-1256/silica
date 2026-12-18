//! VirtIO 1.0 PCI Block Device (`1af4:1042`) bridge for macOS `AppleVirtIOBlockStorageDevice`.
//! Backed directly by our bare-metal Ring 0 x86_64 NVMe driver (`crate::nvme`) with zero hypervisor.

use core::fmt::Write;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};

use crate::nvme;
use crate::serial::SerialPort;

/// Optional RAM-backed disk image loaded by UEFI from `\EFI\Silica\disk.img`
/// (USB Live Boot mode: never touches the host PC's internal NVMe SSD!).
static RAM_DISK_BASE: AtomicU64 = AtomicU64::new(0);
static RAM_DISK_LEN: AtomicU64 = AtomicU64::new(0);

pub fn set_ram_disk(base: u64, len: u64) {
    RAM_DISK_BASE.store(base, Ordering::Release);
    RAM_DISK_LEN.store(len, Ordering::Release);
}

#[inline]
pub fn ram_disk_range() -> (u64, u64) {
    (RAM_DISK_BASE.load(Ordering::Relaxed), RAM_DISK_LEN.load(Ordering::Relaxed))
}

#[inline]
pub fn has_ram_disk() -> bool {
    RAM_DISK_LEN.load(Ordering::Relaxed) >= 512 && RAM_DISK_BASE.load(Ordering::Relaxed) != 0
}

pub const VIRTIO_BLK_PCI_DEV: u8 = 1;
pub const VIRTIO_BLK_BAR0_SIZE: u64 = 0x4000; // 16 KiB
pub const VIRTIO_BLK_DEFAULT_BAR0: u64 = 0x7800_0000;

const VIRTQ_DESC_F_NEXT: u16 = 1;
const VIRTQ_DESC_F_WRITE: u16 = 2;

const VIRTIO_BLK_T_IN: u32 = 0;
const VIRTIO_BLK_T_OUT: u32 = 1;
const VIRTIO_BLK_T_FLUSH: u32 = 4;
const VIRTIO_BLK_T_GET_ID: u32 = 8;

const VIRTIO_BLK_S_OK: u8 = 0;
const VIRTIO_BLK_S_IOERR: u8 = 1;
const VIRTIO_BLK_S_UNSUPP: u8 = 2;

struct VirtioBlkState {
    bar0: u64,
    bar0_probing: bool,
    pci_cmd: u16,
    dev_feat_sel: u32,
    drv_feat_sel: u32,
    drv_feat: [u32; 2],
    status: u8,
    queue_sel: u16,
    queue_size: u16,
    queue_enable: u16,
    queue_desc: u64,
    queue_avail: u64,
    queue_used: u64,
    last_avail_idx: u16,
    isr_status: u8,
    irq_pending: bool,
    gic_intid: u32,
    io_count: u64,
}

static BLK_LOCK: AtomicBool = AtomicBool::new(false);
static BLK_IO_COUNT: AtomicU64 = AtomicU64::new(0);
static BLK_GIC_INTID: AtomicU32 = AtomicU32::new(97);
static BLK_ISR_STATUS: AtomicU8 = AtomicU8::new(0);

struct BlkGuard;
impl BlkGuard {
    #[inline]
    fn acquire() -> Self {
        while BLK_LOCK
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        Self
    }
}
impl Drop for BlkGuard {
    #[inline]
    fn drop(&mut self) {
        BLK_LOCK.store(false, Ordering::Release);
    }
}

static mut VBLK: VirtioBlkState = VirtioBlkState {
    bar0: VIRTIO_BLK_DEFAULT_BAR0,
    bar0_probing: false,
    pci_cmd: 0x0006, // Memory Space + Bus Master
    dev_feat_sel: 0,
    drv_feat_sel: 0,
    drv_feat: [0; 2],
    status: 0,
    queue_sel: 0,
    queue_size: 128,
    queue_enable: 0,
    queue_desc: 0,
    queue_avail: 0,
    queue_used: 0,
    last_avail_idx: 0,
    isr_status: 0,
    irq_pending: false,
    gic_intid: 97, // Default PCIe SPI 64 + 32 + 1 (slot 1 INTA#)
    io_count: 0,
};

#[inline]
pub fn set_gic_intid(intid: u32) {
    let _g = BlkGuard::acquire();
    BLK_GIC_INTID.store(intid, Ordering::Release);
    unsafe { (*core::ptr::addr_of_mut!(VBLK)).gic_intid = intid; }
}

#[inline]
pub fn gic_intid() -> u32 {
    BLK_GIC_INTID.load(Ordering::Acquire)
}

#[inline]
pub fn io_count() -> u64 {
    BLK_IO_COUNT.load(Ordering::Relaxed)
}

#[inline]
pub fn is_active() -> bool {
    has_ram_disk() || nvme::is_ready()
}

#[inline]
pub fn bar0_range() -> Option<(u64, u64)> {
    if !is_active() {
        return None;
    }
    let _g = BlkGuard::acquire();
    let st = unsafe { &*core::ptr::addr_of!(VBLK) };
    if st.bar0 == 0 {
        None
    } else {
        Some((st.bar0, st.bar0 + VIRTIO_BLK_BAR0_SIZE))
    }
}

#[inline]
pub fn take_irq_pending() -> bool {
    let _g = BlkGuard::acquire();
    let st = unsafe { &mut *core::ptr::addr_of_mut!(VBLK) };
    if st.irq_pending {
        st.irq_pending = false;
        true
    } else {
        false
    }
}

/// Level-triggered PCI INTx assertion state (`isr_status != 0` until guest reads ISR at +0x2000).
#[inline]
pub fn is_irq_asserted() -> bool {
    BLK_ISR_STATUS.load(Ordering::Acquire) != 0
}

/// Build the 32-bit aligned PCI configuration space word at `reg` (0..256) for virtual `00:01.0`.
pub fn pci_read32(reg: u8) -> u32 {
    let _g = BlkGuard::acquire();
    let st = unsafe { &*core::ptr::addr_of!(VBLK) };
    match reg & !3 {
        0x00 => 0x1042_1AF4, // Modern VirtIO Block Device (vendor 0x1AF4, device 0x1042)
        0x04 => 0x0010_0000 | (st.pci_cmd as u32), // Status: Capabilities List (bit 4)
        0x08 => 0x0180_0001, // Class: Mass Storage (0x0180), Rev 1 (VirtIO 1.0)
        0x0C => 0x0000_0000, // Header Type 0
        0x10 => {
            if st.bar0_probing {
                !(VIRTIO_BLK_BAR0_SIZE as u32 - 1) // 16 KiB 32-bit MMIO BAR
            } else {
                (st.bar0 as u32) & !0xF
            }
        }
        0x14..=0x24 => 0,
        0x2C => 0x0002_1AF4, // Subsystem: VirtIO Block (0x0002), Vendor 0x1AF4
        0x34 => 0x0000_0040, // Capabilities Pointer -> 0x40
        0x3C => 0x0000_0140, // Interrupt Pin = INTA# (1), Interrupt Line = 0x40

        // Cap 1 @ 0x40: VIRTIO_PCI_CAP_COMMON_CFG (type 1, bar 0, off 0x0000, len 0x0100)
        0x40 => 0x01_10_50_09, // cap_id=0x09, next=0x50, len=16, cfg_type=1
        0x44 => 0x0000_0000,   // bar=0
        0x48 => 0x0000_0000,   // offset=0x0000
        0x4C => 0x0000_0100,   // length=0x0100

        // Cap 2 @ 0x50: VIRTIO_PCI_CAP_NOTIFY_CFG (type 2, bar 0, off 0x1000, len 0x0100, mult 4)
        0x50 => 0x02_14_64_09, // cap_id=0x09, next=0x64, len=20, cfg_type=2
        0x54 => 0x0000_0000,   // bar=0
        0x58 => 0x0000_1000,   // offset=0x1000
        0x5C => 0x0000_0100,   // length=0x0100
        0x60 => 0x0000_0004,   // notify_off_multiplier=4

        // Cap 3 @ 0x64: VIRTIO_PCI_CAP_ISR_CFG (type 3, bar 0, off 0x2000, len 0x0010)
        0x64 => 0x03_10_74_09, // cap_id=0x09, next=0x74, len=16, cfg_type=3
        0x68 => 0x0000_0000,   // bar=0
        0x6C => 0x0000_2000,   // offset=0x2000
        0x70 => 0x0000_0010,   // length=0x0010

        // Cap 4 @ 0x74: VIRTIO_PCI_CAP_DEVICE_CFG (type 4, bar 0, off 0x3000, len 0x0100)
        0x74 => 0x04_10_00_09, // cap_id=0x09, next=0x00, len=16, cfg_type=4
        0x78 => 0x0000_0000,   // bar=0
        0x7C => 0x0000_3000,   // offset=0x3000
        0x80 => 0x0000_0100,   // length=0x0100

        _ => 0,
    }
}

pub fn pci_write32(reg: u8, val: u32) {
    let _g = BlkGuard::acquire();
    let st = unsafe { &mut *core::ptr::addr_of_mut!(VBLK) };
    match reg & !3 {
        0x04 => {
            st.pci_cmd = (val & 0xFFFF) as u16;
        }
        0x10 => {
            if val == 0xFFFF_FFFF {
                st.bar0_probing = true;
            } else {
                st.bar0_probing = false;
                let base = (val & !(VIRTIO_BLK_BAR0_SIZE as u32 - 1)) as u64;
                if base != 0 {
                    st.bar0 = base;
                    let mut com = SerialPort;
                    let _ = writeln!(com, "[virtio-blk] PCI BAR0 assigned -> {:#x}", base);
                }
            }
        }
        _ => {}
    }
}

fn device_features(sel: u32) -> u32 {
    match sel {
        // SIZE_MAX (1<<1) | SEG_MAX (1<<2) | BLK_SIZE (1<<6) | FLUSH (1<<9)
        0 => (1 << 1) | (1 << 2) | (1 << 6) | (1 << 9),
        // VIRTIO_F_VERSION_1 (bit 32 -> sel 1 bit 0)
        1 => 1 << 0,
        _ => 0,
    }
}

/// Handle a BAR0 MMIO read at `off` (0..0x4000).
pub fn mmio_read(off: u64, size: u8) -> u64 {
    let _g = BlkGuard::acquire();
    let st = unsafe { &mut *core::ptr::addr_of_mut!(VBLK) };
    match off {
        // Common Config (+0x0000..+0x0100)
        0x0000 => st.dev_feat_sel as u64,
        0x0004 => device_features(st.dev_feat_sel) as u64,
        0x0008 => st.drv_feat_sel as u64,
        0x000C => st.drv_feat.get(st.drv_feat_sel as usize).copied().unwrap_or(0) as u64,
        0x0010 => 0xFFFF, // msix_config = NO_VECTOR
        0x0012 => 1,      // num_queues = 1
        0x0014 => st.status as u64,
        0x0015 => 0, // config_generation
        0x0016 => st.queue_sel as u64,
        0x0018 => if st.queue_sel == 0 { st.queue_size as u64 } else { 0 },
        0x001A => 0xFFFF, // queue_msix_vector = NO_VECTOR
        0x001C => if st.queue_sel == 0 { st.queue_enable as u64 } else { 0 },
        0x001E => 0, // queue_notify_off = 0
        0x0020 => if size >= 8 { st.queue_desc } else { (st.queue_desc as u32) as u64 },
        0x0024 => (st.queue_desc >> 32) as u64,
        0x0028 => if size >= 8 { st.queue_avail } else { (st.queue_avail as u32) as u64 },
        0x002C => (st.queue_avail >> 32) as u64,
        0x0030 => if size >= 8 { st.queue_used } else { (st.queue_used as u32) as u64 },
        0x0034 => (st.queue_used >> 32) as u64,

        // ISR Status (+0x2000): read-to-clear
        0x2000 => {
            let v = st.isr_status as u64;
            st.isr_status = 0;
            BLK_ISR_STATUS.store(0, Ordering::Release);
            v
        }

        // Device Config (+0x3000..+0x3100): virtio_blk_config
        0x3000..0x3040 => {
            let mut cfg = [0u8; 64];
            let cap = if has_ram_disk() {
                RAM_DISK_LEN.load(Ordering::Relaxed) / 512
            } else {
                nvme::capacity_sectors_512()
            };
            cfg[0..8].copy_from_slice(&cap.to_le_bytes());
            cfg[8..12].copy_from_slice(&0x0001_0000u32.to_le_bytes()); // size_max = 64 KiB
            cfg[12..16].copy_from_slice(&64u32.to_le_bytes()); // seg_max = 64
            cfg[20..24].copy_from_slice(&512u32.to_le_bytes()); // blk_size = 512
            let rel = (off - 0x3000) as usize;
            let n = (size as usize).min(8).min(64 - rel);
            let mut v = 0u64;
            for i in 0..n {
                v |= (cfg[rel + i] as u64) << (i * 8);
            }
            v
        }
        _ => 0,
    }
}

/// Handle a BAR0 MMIO write at `off` (0..0x4000).
pub fn mmio_write(off: u64, val: u64, size: u8) {
    let _g = BlkGuard::acquire();
    let st = unsafe { &mut *core::ptr::addr_of_mut!(VBLK) };
    match off {
        0x0000 => st.dev_feat_sel = val as u32,
        0x0008 => st.drv_feat_sel = val as u32,
        0x000C => {
            if (st.drv_feat_sel as usize) < 2 {
                st.drv_feat[st.drv_feat_sel as usize] = val as u32;
            }
        }
        0x0014 => {
            let s = val as u8;
            if s == 0 {
                // Device reset
                st.status = 0;
                st.queue_sel = 0;
                st.queue_size = 128;
                st.queue_enable = 0;
                st.queue_desc = 0;
                st.queue_avail = 0;
                st.queue_used = 0;
                st.last_avail_idx = 0;
                st.isr_status = 0;
                BLK_ISR_STATUS.store(0, Ordering::Release);
                st.irq_pending = false;
            } else {
                st.status = s;
                if (s & 0x04) != 0 {
                    let mut com = SerialPort;
                    let _ = writeln!(
                        com,
                        "[virtio-blk] DRIVER_OK! queue_size={} desc={:#x} avail={:#x} used={:#x}",
                        st.queue_size, st.queue_desc, st.queue_avail, st.queue_used
                    );
                }
            }
        }
        0x0016 => st.queue_sel = val as u16,
        0x0018 => {
            if st.queue_sel == 0 {
                let q = (val as u16).min(128);
                if q > 0 {
                    st.queue_size = q;
                }
            }
        }
        0x001C => {
            if st.queue_sel == 0 {
                st.queue_enable = val as u16;
                st.last_avail_idx = 0;
            }
        }
        0x0020 => {
            if st.queue_sel == 0 {
                if size >= 8 {
                    st.queue_desc = val;
                } else {
                    st.queue_desc = (st.queue_desc & 0xFFFF_FFFF_0000_0000) | (val & 0xFFFF_FFFF);
                }
            }
        }
        0x0024 => {
            if st.queue_sel == 0 {
                st.queue_desc = (st.queue_desc & 0x0000_0000_FFFF_FFFF) | ((val & 0xFFFF_FFFF) << 32);
            }
        }
        0x0028 => {
            if st.queue_sel == 0 {
                if size >= 8 {
                    st.queue_avail = val;
                } else {
                    st.queue_avail = (st.queue_avail & 0xFFFF_FFFF_0000_0000) | (val & 0xFFFF_FFFF);
                }
            }
        }
        0x002C => {
            if st.queue_sel == 0 {
                st.queue_avail = (st.queue_avail & 0x0000_0000_FFFF_FFFF) | ((val & 0xFFFF_FFFF) << 32);
            }
        }
        0x0030 => {
            if st.queue_sel == 0 {
                if size >= 8 {
                    st.queue_used = val;
                } else {
                    st.queue_used = (st.queue_used & 0xFFFF_FFFF_0000_0000) | (val & 0xFFFF_FFFF);
                }
            }
        }
        0x0034 => {
            if st.queue_sel == 0 {
                st.queue_used = (st.queue_used & 0x0000_0000_FFFF_FFFF) | ((val & 0xFFFF_FFFF) << 32);
            }
        }
        // Notify (+0x1000..+0x1100)
        0x1000..0x1100 => {
            process_virtqueue(st);
        }
        _ => {}
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
struct VirtqDesc {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
}

fn process_virtqueue(st: &mut VirtioBlkState) {
    if st.queue_enable == 0 || st.queue_desc == 0 || st.queue_avail == 0 || st.queue_used == 0 {
        return;
    }
    let qsize = st.queue_size as usize;
    if qsize == 0 || !qsize.is_power_of_two() {
        return;
    }

    fence(Ordering::SeqCst);
    let avail_idx = unsafe { read_volatile((st.queue_avail + 2) as *const u16) };
    let mut processed = false;

    while st.last_avail_idx != avail_idx {
        let ring_slot = (st.last_avail_idx as usize) & (qsize - 1);
        let head = unsafe { read_volatile((st.queue_avail + 4 + (ring_slot as u64) * 2) as *const u16) };
        st.last_avail_idx = st.last_avail_idx.wrapping_add(1);

        let written = execute_request(st.queue_desc, qsize, head);

        let used_idx = unsafe { read_volatile((st.queue_used + 2) as *const u16) };
        let used_slot = (used_idx as usize) & (qsize - 1);
        let elem_ptr = (st.queue_used + 4 + (used_slot as u64) * 8) as *mut u32;
        unsafe {
            write_volatile(elem_ptr, head as u32);
            write_volatile(elem_ptr.add(1), written);
            fence(Ordering::SeqCst);
            write_volatile((st.queue_used + 2) as *mut u16, used_idx.wrapping_add(1));
        }
        processed = true;
        st.io_count += 1;
        BLK_IO_COUNT.store(st.io_count, Ordering::Relaxed);
        if st.io_count == 1 || (st.io_count % 2500) == 0 {
            let mut com = SerialPort;
            let _ = writeln!(com, "[virtio-blk] Completed I/O #{} (written={}B)", st.io_count, written);
        }
    }

    if processed {
        st.isr_status |= 1;
        BLK_ISR_STATUS.store(st.isr_status, Ordering::Release);
        st.irq_pending = true;
        crate::idt::schedule_delayed_irq(st.gic_intid, 16);
    }
}

#[inline]
fn valid_guest_range(addr: u64, len: u64) -> bool {
    crate::valid_guest_range(addr, len)
}

fn execute_request(desc_base: u64, qsize: usize, head: u16) -> u32 {
    let mut idx = head as usize;
    if idx >= qsize {
        return 0;
    }
    let hdr_desc = unsafe { read_volatile((desc_base + (idx as u64) * 16) as *const VirtqDesc) };
    if hdr_desc.len < 16 || !valid_guest_range(hdr_desc.addr, 16) {
        return 0;
    }
    let req_type = unsafe { read_volatile(hdr_desc.addr as *const u32) };
    let sector = unsafe { read_volatile((hdr_desc.addr + 8) as *const u64) };

    // Collect remaining descriptors in the chain (data buffers + final 1-byte status)
    let mut chain = [VirtqDesc { addr: 0, len: 0, flags: 0, next: 0 }; 65];
    let mut count = 0usize;
    let mut cur = hdr_desc;
    let mut chain_ok = true;
    while (cur.flags & VIRTQ_DESC_F_NEXT) != 0 {
        if count >= chain.len() {
            chain_ok = false;
            break;
        }
        idx = cur.next as usize;
        if idx >= qsize {
            chain_ok = false;
            break;
        }
        cur = unsafe { read_volatile((desc_base + (idx as u64) * 16) as *const VirtqDesc) };
        chain[count] = cur;
        count += 1;
    }
    if count == 0 || !chain_ok {
        if count > 0 {
            let last = chain[count - 1];
            if (last.flags & VIRTQ_DESC_F_WRITE) != 0 && last.len >= 1 && valid_guest_range(last.addr, 1) {
                unsafe { write_volatile(last.addr as *mut u8, VIRTIO_BLK_S_IOERR) };
                return 1;
            }
        }
        return 0;
    }

    let status_desc = chain[count - 1];
    if (status_desc.flags & VIRTQ_DESC_F_WRITE) == 0 {
        return 0;
    }
    let data_descs = &chain[..count - 1];
    let mut written: u32 = 0;

fn ram_disk_read_sg(lba_512: u64, segs: &[(u64, usize)]) -> bool {
    let (base, len) = ram_disk_range();
    if base == 0 || len < 512 {
        return false;
    }
    let mut off = match lba_512.checked_mul(512) {
        Some(o) => o,
        None => return false,
    };
    for &(dst_pa, n) in segs {
        let Some(end) = off.checked_add(n as u64) else {
            return false;
        };
        if end > len {
            return false;
        }
        unsafe {
            let src = core::slice::from_raw_parts((base + off) as *const u8, n);
            let dst = core::slice::from_raw_parts_mut(dst_pa as *mut u8, n);
            dst.copy_from_slice(src);
        }
        off = end;
    }
    true
}

fn ram_disk_write_sg(lba_512: u64, segs: &[(u64, usize)]) -> bool {
    let (base, len) = ram_disk_range();
    if base == 0 || len < 512 {
        return false;
    }
    let mut off = match lba_512.checked_mul(512) {
        Some(o) => o,
        None => return false,
    };
    for &(src_pa, n) in segs {
        let Some(end) = off.checked_add(n as u64) else {
            return false;
        };
        if end > len {
            return false;
        }
        unsafe {
            let src = core::slice::from_raw_parts(src_pa as *const u8, n);
            let dst = core::slice::from_raw_parts_mut((base + off) as *mut u8, n);
            dst.copy_from_slice(src);
        }
        off = end;
    }
    true
}

    let status_byte = if !chain_ok {
        VIRTIO_BLK_S_IOERR
    } else {
        match req_type {
            VIRTIO_BLK_T_IN => {
                let mut segs = [(0u64, 0usize); 64];
                let mut n_segs = 0usize;
                let mut ok = !data_descs.is_empty();
                let mut total: u32 = 0;
                for d in data_descs {
                    if (d.flags & VIRTQ_DESC_F_WRITE) == 0 || !valid_guest_range(d.addr, d.len as u64) {
                        ok = false;
                        break;
                    }
                    if d.len > 0 {
                        if n_segs >= segs.len() {
                            ok = false;
                            break;
                        }
                        segs[n_segs] = (d.addr, d.len as usize);
                        n_segs += 1;
                        total = total.saturating_add(d.len);
                    }
                }
                if ok && n_segs > 0 {
                    let io_ok = if has_ram_disk() {
                        ram_disk_read_sg(sector, &segs[..n_segs])
                    } else {
                        nvme::read_sectors_sg(sector, &segs[..n_segs])
                    };
                    if io_ok {
                        written += total;
                        VIRTIO_BLK_S_OK
                    } else {
                        VIRTIO_BLK_S_IOERR
                    }
                } else {
                    VIRTIO_BLK_S_IOERR
                }
            }
            VIRTIO_BLK_T_OUT => {
                let mut segs = [(0u64, 0usize); 64];
                let mut n_segs = 0usize;
                let mut ok = !data_descs.is_empty();
                for d in data_descs {
                    if !valid_guest_range(d.addr, d.len as u64) {
                        ok = false;
                        break;
                    }
                    if d.len > 0 {
                        if n_segs >= segs.len() {
                            ok = false;
                            break;
                        }
                        segs[n_segs] = (d.addr, d.len as usize);
                        n_segs += 1;
                    }
                }
                if ok && n_segs > 0 {
                    let io_ok = if has_ram_disk() {
                        ram_disk_write_sg(sector, &segs[..n_segs])
                    } else {
                        nvme::write_sectors_sg(sector, &segs[..n_segs])
                    };
                    if io_ok {
                        VIRTIO_BLK_S_OK
                    } else {
                        VIRTIO_BLK_S_IOERR
                    }
                } else {
                    VIRTIO_BLK_S_IOERR
                }
            }
            VIRTIO_BLK_T_FLUSH => {
                if has_ram_disk() || nvme::flush() { VIRTIO_BLK_S_OK } else { VIRTIO_BLK_S_IOERR }
            }
            VIRTIO_BLK_T_GET_ID => {
                if let Some(d) = data_descs.first() {
                    if d.len > 0 && valid_guest_range(d.addr, d.len as u64) {
                        let id = b"SILICA01\0";
                        let n = id.len().min(d.len as usize);
                        let dst = unsafe { core::slice::from_raw_parts_mut(d.addr as *mut u8, n) };
                        dst.copy_from_slice(&id[..n]);
                        written += n as u32;
                    }
                }
                VIRTIO_BLK_S_OK
            }
            _ => VIRTIO_BLK_S_UNSUPP,
        }
    };

    if (status_desc.flags & VIRTQ_DESC_F_WRITE) != 0
        && status_desc.len >= 1
        && valid_guest_range(status_desc.addr, 1)
    {
        unsafe { write_volatile(status_desc.addr as *mut u8, status_byte) };
        written += 1;
    }
    written
}
