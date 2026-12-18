//! Bare-metal x86_64 PCIe Configuration Space (0xCF8/0xCFC) bridge for ARM64 `pcie,vmapple1` ECAM.
//! Exposes real host PCIe storage/VirtIO devices (NVMe class 0x0108, VirtIO vendor 0x1AF4)
//! directly to XNU `IOPCIFamily` with zero hypervisor.

use core::arch::asm;
use core::sync::atomic::{AtomicBool, Ordering};

const PCI_CFG_ADDR: u16 = 0x0CF8;
const PCI_CFG_DATA: u16 = 0x0CFC;

// Lock order: PCI_LOCK -> PCI_CFG_LOCK -> device locks (never acquire PCI_* from a device lock).
static PCI_LOCK: AtomicBool = AtomicBool::new(false);
static PCI_CFG_LOCK: AtomicBool = AtomicBool::new(false);

struct PciGuard;
impl PciGuard {
    #[inline]
    fn acquire() -> Self {
        while PCI_LOCK
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        Self
    }
}
impl Drop for PciGuard {
    #[inline]
    fn drop(&mut self) {
        PCI_LOCK.store(false, Ordering::Release);
    }
}

struct PciCfgGuard;
impl PciCfgGuard {
    #[inline]
    fn acquire() -> Self {
        while PCI_CFG_LOCK
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        Self
    }
}
impl Drop for PciCfgGuard {
    #[inline]
    fn drop(&mut self) {
        PCI_CFG_LOCK.store(false, Ordering::Release);
    }
}

#[inline]
unsafe fn outl(port: u16, val: u32) {
    unsafe {
        asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags));
    }
}

#[inline]
unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    unsafe {
        asm!("in eax, dx", in("dx") port, out("eax") val, options(nomem, nostack, preserves_flags));
    }
    val
}

#[inline]
fn cfg_addr(bus: u8, dev: u8, func: u8, reg: u8) -> u32 {
    0x8000_0000u32
        | ((bus as u32) << 16)
        | (((dev as u32) & 0x1F) << 11)
        | (((func as u32) & 0x07) << 8)
        | ((reg as u32) & 0xFC)
}

pub fn read_config32(bus: u8, dev: u8, func: u8, reg: u8) -> u32 {
    let _g = PciCfgGuard::acquire();
    unsafe {
        outl(PCI_CFG_ADDR, cfg_addr(bus, dev, func, reg));
        inl(PCI_CFG_DATA)
    }
}

pub fn write_config32(bus: u8, dev: u8, func: u8, reg: u8, val: u32) {
    let _g = PciCfgGuard::acquire();
    unsafe {
        outl(PCI_CFG_ADDR, cfg_addr(bus, dev, func, reg));
        outl(PCI_CFG_DATA, val);
    }
}

#[derive(Copy, Clone)]
struct DevBarState {
    initialized: bool,
    exposed: bool,
    bar_val: [u32; 6],
    bar_mask: [u32; 6],
    bar_probing: [bool; 6],
}

impl DevBarState {
    const fn empty() -> Self {
        Self {
            initialized: false,
            exposed: false,
            bar_val: [0; 6],
            bar_mask: [0; 6],
            bar_probing: [false; 6],
        }
    }
}

static mut BUS0_DEVS: [DevBarState; 32] = [DevBarState::empty(); 32];

fn ensure_dev_probed(dev: u8) -> &'static mut DevBarState {
    let idx = (dev & 0x1F) as usize;
    let slot = unsafe { &mut (*core::ptr::addr_of_mut!(BUS0_DEVS))[idx] };
    if slot.initialized {
        return slot;
    }
    slot.initialized = true;
    if dev == 0 {
        return slot;
    }
    let id = read_config32(0, dev, 0, 0x00);
    let vendor = (id & 0xFFFF) as u16;
    if vendor == 0xFFFF || vendor == 0x0000 {
        return slot;
    }
    let class_reg = read_config32(0, dev, 0, 0x08);
    let base_class = ((class_reg >> 24) & 0xFF) as u8;
    let sub_class = ((class_reg >> 16) & 0xFF) as u8;
    let is_nvme = base_class == 0x01 && sub_class == 0x08 && !crate::virtio_blk::is_active();
    let is_virtio = vendor == 0x1AF4;
    if !is_nvme && !is_virtio {
        return slot;
    }
    slot.exposed = true;
    // Probe real BAR size masks once while preserving OVMF's assigned BAR addresses.
    let orig_cmd = read_config32(0, dev, 0, 0x04);
    write_config32(0, dev, 0, 0x04, orig_cmd & !0x3); // temporarily disable IO/MEM decode during BAR sizing
    for i in 0..6 {
        let reg = (0x10 + i * 4) as u8;
        let orig = read_config32(0, dev, 0, reg);
        write_config32(0, dev, 0, reg, 0xFFFF_FFFF);
        let mask = read_config32(0, dev, 0, reg);
        write_config32(0, dev, 0, reg, orig);
        slot.bar_val[i] = orig;
        slot.bar_mask[i] = mask;
    }
    write_config32(0, dev, 0, 0x04, orig_cmd);
    use core::fmt::Write;
    let mut com = crate::serial::SerialPort;
    let _ = writeln!(
        com,
        "[pci] Exposed host PCIe 00:{:02x}.0 id={:#010x} class={:#06x} bar0={:#010x} mask0={:#010x}",
        dev,
        id,
        (class_reg >> 16) & 0xFFFF,
        slot.bar_val[0],
        slot.bar_mask[0]
    );
    slot
}

/// Handle an ECAM read at offset `ecam_off` from `0x4000_0000` (Bus 0: `dev<<15 | func<<12 | reg`).
pub fn ecam_read(ecam_off: u64) -> u64 {
    let _g = PciGuard::acquire();
    let bus = ((ecam_off >> 20) & 0xFF) as u8;
    let dev = ((ecam_off >> 15) & 0x1F) as u8;
    let func = ((ecam_off >> 12) & 0x07) as u8;
    let reg = (ecam_off & 0xFFF) as u16;

    if bus != 0 || func != 0 || reg >= 256 {
        return 0xFFFF_FFFF_FFFF_FFFF;
    }
    if dev == crate::virtio_blk::VIRTIO_BLK_PCI_DEV && crate::virtio_blk::is_active() {
        let aligned_reg = (reg & !3) as u8;
        let shift = ((reg & 3) * 8) as u32;
        let val32 = crate::virtio_blk::pci_read32(aligned_reg);
        return (val32 >> shift) as u64;
    }
    if dev == crate::virtio_net::VIRTIO_NET_PCI_DEV && crate::virtio_net::is_active() {
        let aligned_reg = (reg & !3) as u8;
        let shift = ((reg & 3) * 8) as u32;
        let val32 = crate::virtio_net::pci_read32(aligned_reg);
        return (val32 >> shift) as u64;
    }
    if dev == crate::virtio_input::VIRTIO_INPUT_PCI_DEV && crate::virtio_input::is_active() {
        let aligned_reg = (reg & !3) as u8;
        let shift = ((reg & 3) * 8) as u32;
        let val32 = crate::virtio_input::pci_read32(aligned_reg);
        return (val32 >> shift) as u64;
    }
    if dev == crate::virtio_input::VIRTIO_MOUSE_PCI_DEV && crate::virtio_input::is_mouse_active() {
        let aligned_reg = (reg & !3) as u8;
        let shift = ((reg & 3) * 8) as u32;
        let val32 = crate::virtio_input::mouse_pci_read32(aligned_reg);
        return (val32 >> shift) as u64;
    }
    let slot = ensure_dev_probed(dev);
    if !slot.exposed {
        return 0xFFFF_FFFF_FFFF_FFFF;
    }
    let aligned_reg = (reg & !3) as u8;
    let shift = ((reg & 3) * 8) as u32;
    let val32 = if (0x10..0x28).contains(&aligned_reg) {
        let bar_idx = ((aligned_reg - 0x10) / 4) as usize;
        if slot.bar_probing[bar_idx] {
            slot.bar_mask[bar_idx]
        } else {
            slot.bar_val[bar_idx]
        }
    } else if aligned_reg == 0x30 {
        0 // No expansion ROM
    } else {
        read_config32(0, dev, 0, aligned_reg)
    };
    (val32 >> shift) as u64
}

/// Handle an ECAM write at offset `ecam_off` from `0x4000_0000`.
pub fn ecam_write(ecam_off: u64, val: u64) {
    let _g = PciGuard::acquire();
    let bus = ((ecam_off >> 20) & 0xFF) as u8;
    let dev = ((ecam_off >> 15) & 0x1F) as u8;
    let func = ((ecam_off >> 12) & 0x07) as u8;
    let reg = (ecam_off & 0xFFF) as u16;

    if bus != 0 || func != 0 || reg >= 256 {
        return;
    }
    if dev == crate::virtio_blk::VIRTIO_BLK_PCI_DEV && crate::virtio_blk::is_active() {
        let aligned_reg = (reg & !3) as u8;
        crate::virtio_blk::pci_write32(aligned_reg, val as u32);
        return;
    }
    if dev == crate::virtio_net::VIRTIO_NET_PCI_DEV && crate::virtio_net::is_active() {
        let aligned_reg = (reg & !3) as u8;
        crate::virtio_net::pci_write32(aligned_reg, val as u32);
        return;
    }
    if dev == crate::virtio_input::VIRTIO_INPUT_PCI_DEV && crate::virtio_input::is_active() {
        let aligned_reg = (reg & !3) as u8;
        crate::virtio_input::pci_write32(aligned_reg, val as u32);
        return;
    }
    if dev == crate::virtio_input::VIRTIO_MOUSE_PCI_DEV && crate::virtio_input::is_mouse_active() {
        let aligned_reg = (reg & !3) as u8;
        crate::virtio_input::mouse_pci_write32(aligned_reg, val as u32);
        return;
    }
    let slot = ensure_dev_probed(dev);
    if !slot.exposed {
        return;
    }
    let aligned_reg = (reg & !3) as u8;
    if (0x10..0x28).contains(&aligned_reg) {
        let bar_idx = ((aligned_reg - 0x10) / 4) as usize;
        let w = val as u32;
        if w == 0xFFFF_FFFF {
            slot.bar_probing[bar_idx] = true;
        } else {
            slot.bar_probing[bar_idx] = false;
            // Record guest-assigned BAR value in virtual shadow while keeping OVMF's live BAR intact
            let flags = slot.bar_val[bar_idx] & 0xF;
            slot.bar_val[bar_idx] = (w & !0xF) | flags;
        }
        return;
    }
    if aligned_reg == 0x30 {
        return;
    }
    if aligned_reg == 0x04 && (reg & 3) == 0 {
        // Preserve upper 16-bit Status register when XNU writes 16-bit Command register
        let cur = read_config32(0, dev, 0, 0x04);
        let next = (cur & 0xFFFF_0000) | ((val as u32) & 0xFFFF);
        write_config32(0, dev, 0, 0x04, next);
    } else if (reg & 3) == 0 {
        write_config32(0, dev, 0, aligned_reg, val as u32);
    }
}
