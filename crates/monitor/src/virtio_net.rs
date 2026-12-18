//! VirtIO 1.0 PCI Network Device (`1af4:1041`) bridge for macOS `AppleVirtIONetwork` (`en0`).
//! Backed directly by our bare-metal Ring 0 Intel e1000 driver (`crate::e1000`) with zero hypervisor.

use core::fmt::Write;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU8, Ordering};

use crate::e1000;
use crate::serial::SerialPort;

pub const VIRTIO_NET_PCI_DEV: u8 = 2;
pub const VIRTIO_NET_BAR0_SIZE: u64 = 0x4000; // 16 KiB
pub const VIRTIO_NET_DEFAULT_BAR0: u64 = 0x7801_0000;

const VIRTQ_DESC_F_NEXT: u16 = 1;
const VIRTQ_DESC_F_WRITE: u16 = 2;
const VIRTIO_NET_HDR_LEN: usize = 12; // VirtIO 1.0 `virtio_net_hdr_v1`

#[derive(Copy, Clone)]
struct QueueState {
    size: u16,
    enable: u16,
    desc: u64,
    avail: u64,
    used: u64,
    last_avail_idx: u16,
}

impl QueueState {
    const fn new() -> Self {
        Self {
            size: 128,
            enable: 0,
            desc: 0,
            avail: 0,
            used: 0,
            last_avail_idx: 0,
        }
    }
}

struct VirtioNetState {
    bar0: u64,
    bar0_probing: bool,
    pci_cmd: u16,
    dev_feat_sel: u32,
    drv_feat_sel: u32,
    drv_feat: [u32; 2],
    status: u8,
    queue_sel: u16,
    queues: [QueueState; 2], // 0 = RX, 1 = TX
    isr_status: u8,
    irq_pending: bool,
    gic_intid: u32,
    tx_count: u64,
    rx_count: u64,
}

static NET_LOCK: AtomicBool = AtomicBool::new(false);
static NET_GIC_INTID: AtomicU32 = AtomicU32::new(66);
static NET_ISR_STATUS: AtomicU8 = AtomicU8::new(0);

struct NetGuard;
impl NetGuard {
    #[inline]
    fn acquire() -> Self {
        while NET_LOCK
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        Self
    }
}
impl Drop for NetGuard {
    #[inline]
    fn drop(&mut self) {
        NET_LOCK.store(false, Ordering::Release);
    }
}

static mut VNET: VirtioNetState = VirtioNetState {
    bar0: VIRTIO_NET_DEFAULT_BAR0,
    bar0_probing: false,
    pci_cmd: 0x0006,
    dev_feat_sel: 0,
    drv_feat_sel: 0,
    drv_feat: [0; 2],
    status: 0,
    queue_sel: 0,
    queues: [QueueState::new(), QueueState::new()],
    isr_status: 0,
    irq_pending: false,
    gic_intid: 66, // PCIe slot 2 INTA# -> interrupt-base (64) + 2 = 66
    tx_count: 0,
    rx_count: 0,
};

static mut FRAME_SCRATCH: [u8; 2048] = [0; 2048];

#[inline]
pub fn is_active() -> bool {
    e1000::is_ready()
}

#[inline]
pub fn bar0_range() -> Option<(u64, u64)> {
    if !is_active() {
        return None;
    }
    let _g = NetGuard::acquire();
    let st = unsafe { &*core::ptr::addr_of!(VNET) };
    if st.bar0 == 0 {
        None
    } else {
        Some((st.bar0, st.bar0 + VIRTIO_NET_BAR0_SIZE))
    }
}

#[inline]
pub fn set_gic_intid(intid: u32) {
    let _g = NetGuard::acquire();
    NET_GIC_INTID.store(intid, Ordering::Release);
    unsafe { (*core::ptr::addr_of_mut!(VNET)).gic_intid = intid; }
}

#[inline]
pub fn gic_intid() -> u32 {
    NET_GIC_INTID.load(Ordering::Acquire)
}

#[inline]
pub fn is_irq_asserted() -> bool {
    NET_ISR_STATUS.load(Ordering::Acquire) != 0
}

#[inline]
pub fn take_irq_pending() -> bool {
    let _g = NetGuard::acquire();
    let st = unsafe { &mut *core::ptr::addr_of_mut!(VNET) };
    if st.irq_pending {
        st.irq_pending = false;
        true
    } else {
        false
    }
}

pub fn pci_read32(reg: u8) -> u32 {
    let _g = NetGuard::acquire();
    let st = unsafe { &*core::ptr::addr_of!(VNET) };
    match reg & !3 {
        0x00 => 0x1041_1AF4, // Modern VirtIO Network Device (vendor 0x1AF4, device 0x1041)
        0x04 => 0x0010_0000 | (st.pci_cmd as u32), // Status: Capabilities List (bit 4)
        0x08 => 0x0200_0001, // Class: Ethernet Controller (0x0200), Rev 1 (VirtIO 1.0)
        0x0C => 0x0000_0000,
        0x10 => {
            if st.bar0_probing {
                !(VIRTIO_NET_BAR0_SIZE as u32 - 1)
            } else {
                (st.bar0 as u32) & !0xF
            }
        }
        0x14..=0x24 => 0,
        0x2C => 0x0001_1AF4, // Subsystem: VirtIO Net (0x0001), Vendor 0x1AF4
        0x34 => 0x0000_0040, // Capabilities Pointer -> 0x40
        0x3C => 0x0000_0142, // Interrupt Pin = INTA# (1), Line = 0x42

        // Cap 1 @ 0x40: COMMON_CFG (type 1, bar 0, off 0x0000, len 0x0100)
        0x40 => 0x01_10_50_09,
        0x44 => 0x0000_0000,
        0x48 => 0x0000_0000,
        0x4C => 0x0000_0100,

        // Cap 2 @ 0x50: NOTIFY_CFG (type 2, bar 0, off 0x1000, len 0x0100, mult 4)
        0x50 => 0x02_14_64_09,
        0x54 => 0x0000_0000,
        0x58 => 0x0000_1000,
        0x5C => 0x0000_0100,
        0x60 => 0x0000_0004,

        // Cap 3 @ 0x64: ISR_CFG (type 3, bar 0, off 0x2000, len 0x0010)
        0x64 => 0x03_10_74_09,
        0x68 => 0x0000_0000,
        0x6C => 0x0000_2000,
        0x70 => 0x0000_0010,

        // Cap 4 @ 0x74: DEVICE_CFG (type 4, bar 0, off 0x3000, len 0x0100)
        0x74 => 0x04_10_00_09,
        0x78 => 0x0000_0000,
        0x7C => 0x0000_3000,
        0x80 => 0x0000_0100,

        _ => 0,
    }
}

pub fn pci_write32(reg: u8, val: u32) {
    let _g = NetGuard::acquire();
    let st = unsafe { &mut *core::ptr::addr_of_mut!(VNET) };
    match reg & !3 {
        0x04 => st.pci_cmd = (val & 0xFFFF) as u16,
        0x10 => {
            if val == 0xFFFF_FFFF {
                st.bar0_probing = true;
            } else {
                st.bar0_probing = false;
                let base = (val & !(VIRTIO_NET_BAR0_SIZE as u32 - 1)) as u64;
                if base != 0 {
                    st.bar0 = base;
                    let mut com = SerialPort;
                    let _ = writeln!(com, "[virtio-net] PCI BAR0 assigned -> {:#x}", base);
                }
            }
        }
        _ => {}
    }
}

fn device_features(sel: u32) -> u32 {
    match sel {
        // VIRTIO_NET_F_MAC (1<<5) | VIRTIO_NET_F_STATUS (1<<16) | VIRTIO_NET_F_MRG_RXBUF (0)
        0 => (1 << 5) | (1 << 16),
        // VIRTIO_F_VERSION_1 (bit 32 -> sel 1 bit 0)
        1 => 1 << 0,
        _ => 0,
    }
}

pub fn mmio_read(off: u64, size: u8) -> u64 {
    let _g = NetGuard::acquire();
    let st = unsafe { &mut *core::ptr::addr_of_mut!(VNET) };
    let qidx = st.queue_sel as usize;
    match off {
        0x0000 => st.dev_feat_sel as u64,
        0x0004 => device_features(st.dev_feat_sel) as u64,
        0x0008 => st.drv_feat_sel as u64,
        0x000C => st.drv_feat.get(st.drv_feat_sel as usize).copied().unwrap_or(0) as u64,
        0x0010 => 0xFFFF,
        0x0012 => 2, // num_queues = 2 (RX=0, TX=1)
        0x0014 => st.status as u64,
        0x0015 => 0,
        0x0016 => st.queue_sel as u64,
        0x0018 => st.queues.get(qidx).map(|q| q.size as u64).unwrap_or(0),
        0x001A => 0xFFFF,
        0x001C => st.queues.get(qidx).map(|q| q.enable as u64).unwrap_or(0),
        0x001E => qidx as u64, // queue_notify_off = qidx (0 -> +0x1000, 1 -> +0x1004)
        0x0020 => st.queues.get(qidx).map(|q| if size >= 8 { q.desc } else { (q.desc as u32) as u64 }).unwrap_or(0),
        0x0024 => st.queues.get(qidx).map(|q| q.desc >> 32).unwrap_or(0),
        0x0028 => st.queues.get(qidx).map(|q| if size >= 8 { q.avail } else { (q.avail as u32) as u64 }).unwrap_or(0),
        0x002C => st.queues.get(qidx).map(|q| q.avail >> 32).unwrap_or(0),
        0x0030 => st.queues.get(qidx).map(|q| if size >= 8 { q.used } else { (q.used as u32) as u64 }).unwrap_or(0),
        0x0034 => st.queues.get(qidx).map(|q| q.used >> 32).unwrap_or(0),

        0x2000 => {
            let v = st.isr_status as u64;
            st.isr_status = 0;
            NET_ISR_STATUS.store(0, Ordering::Release);
            v
        }

        // Device Config (+0x3000): mac[6], status(u16)=1 (LINK_UP), max_virtqueue_pairs(u16)=1, mtu(u16)=1500
        0x3000..0x3020 => {
            let mut cfg = [0u8; 32];
            cfg[0..6].copy_from_slice(&e1000::mac());
            cfg[6..8].copy_from_slice(&1u16.to_le_bytes()); // VIRTIO_NET_S_LINK_UP
            cfg[8..10].copy_from_slice(&1u16.to_le_bytes()); // max_virtqueue_pairs
            cfg[10..12].copy_from_slice(&1500u16.to_le_bytes()); // mtu
            let rel = (off - 0x3000) as usize;
            let n = (size as usize).min(8).min(32 - rel);
            let mut v = 0u64;
            for i in 0..n {
                v |= (cfg[rel + i] as u64) << (i * 8);
            }
            v
        }
        _ => 0,
    }
}

pub fn mmio_write(off: u64, val: u64, size: u8) {
    let _g = NetGuard::acquire();
    let st = unsafe { &mut *core::ptr::addr_of_mut!(VNET) };
    let qidx = st.queue_sel as usize;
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
                st.status = 0;
                st.queue_sel = 0;
                st.queues = [QueueState::new(), QueueState::new()];
                st.isr_status = 0;
                NET_ISR_STATUS.store(0, Ordering::Release);
                st.irq_pending = false;
            } else {
                st.status = s;
                if (s & 0x04) != 0 {
                    let mut com = SerialPort;
                    let _ = writeln!(
                        com,
                        "[virtio-net] DRIVER_OK! rx_q(en={},sz={}) tx_q(en={},sz={})",
                        st.queues[0].enable, st.queues[0].size, st.queues[1].enable, st.queues[1].size
                    );
                }
            }
        }
        0x0016 => st.queue_sel = val as u16,
        0x0018 => {
            if let Some(q) = st.queues.get_mut(qidx) {
                let sz = (val as u16).min(128);
                if sz > 0 {
                    q.size = sz;
                }
            }
        }
        0x001C => {
            if let Some(q) = st.queues.get_mut(qidx) {
                q.enable = val as u16;
                q.last_avail_idx = 0;
            }
        }
        0x0020 => {
            if let Some(q) = st.queues.get_mut(qidx) {
                if size >= 8 {
                    q.desc = val;
                } else {
                    q.desc = (q.desc & 0xFFFF_FFFF_0000_0000) | (val & 0xFFFF_FFFF);
                }
            }
        }
        0x0024 => {
            if let Some(q) = st.queues.get_mut(qidx) {
                q.desc = (q.desc & 0x0000_0000_FFFF_FFFF) | ((val & 0xFFFF_FFFF) << 32);
            }
        }
        0x0028 => {
            if let Some(q) = st.queues.get_mut(qidx) {
                if size >= 8 {
                    q.avail = val;
                } else {
                    q.avail = (q.avail & 0xFFFF_FFFF_0000_0000) | (val & 0xFFFF_FFFF);
                }
            }
        }
        0x002C => {
            if let Some(q) = st.queues.get_mut(qidx) {
                q.avail = (q.avail & 0x0000_0000_FFFF_FFFF) | ((val & 0xFFFF_FFFF) << 32);
            }
        }
        0x0030 => {
            if let Some(q) = st.queues.get_mut(qidx) {
                if size >= 8 {
                    q.used = val;
                } else {
                    q.used = (q.used & 0xFFFF_FFFF_0000_0000) | (val & 0xFFFF_FFFF);
                }
            }
        }
        0x0034 => {
            if let Some(q) = st.queues.get_mut(qidx) {
                q.used = (q.used & 0x0000_0000_FFFF_FFFF) | ((val & 0xFFFF_FFFF) << 32);
            }
        }
        0x1000..0x1100 => {
            let notified_q = if off == 0x1004 { 1 } else { (val & 0xFFFF) as usize };
            if notified_q == 1 {
                process_tx_queue(st);
            } else {
                let _ = poll_rx_inner(st);
            }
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

fn process_tx_queue(st: &mut VirtioNetState) {
    let q = &mut st.queues[1];
    if q.enable == 0 || q.desc == 0 || q.avail == 0 || q.used == 0 {
        return;
    }
    let qsize = q.size as usize;
    if qsize == 0 || !qsize.is_power_of_two() {
        return;
    }

    fence(Ordering::SeqCst);
    let avail_idx = unsafe { read_volatile((q.avail + 2) as *const u16) };
    let mut processed = false;
    let scratch = unsafe { &mut *core::ptr::addr_of_mut!(FRAME_SCRATCH) };

    while q.last_avail_idx != avail_idx {
        let slot = (q.last_avail_idx as usize) & (qsize - 1);
        let head = unsafe { read_volatile((q.avail + 4 + (slot as u64) * 2) as *const u16) };
        q.last_avail_idx = q.last_avail_idx.wrapping_add(1);

        // Gather descriptor chain into scratch buffer
        let mut total = 0usize;
        let mut idx = head as usize;
        let mut hops = 0usize;
        while idx < qsize && hops < 32 {
            let d = unsafe { read_volatile((q.desc + (idx as u64) * 16) as *const VirtqDesc) };
            if d.len > 0 && crate::valid_guest_range(d.addr, d.len as u64) {
                let n = (d.len as usize).min(scratch.len().saturating_sub(total));
                let src = unsafe { core::slice::from_raw_parts(d.addr as *const u8, n) };
                scratch[total..total + n].copy_from_slice(src);
                total += n;
            }
            if (d.flags & VIRTQ_DESC_F_NEXT) == 0 {
                break;
            }
            idx = d.next as usize;
            hops += 1;
        }

        if total > VIRTIO_NET_HDR_LEN {
            let _ = e1000::send_packet(&scratch[VIRTIO_NET_HDR_LEN..total]);
            st.tx_count += 1;
            if st.tx_count <= 5 || (st.tx_count % 5000) == 0 {
                let mut com = SerialPort;
                let _ = writeln!(com, "[virtio-net] TX #{} ({}B)", st.tx_count, total - VIRTIO_NET_HDR_LEN);
            }
        }

        let used_idx = unsafe { read_volatile((q.used + 2) as *const u16) };
        let used_slot = (used_idx as usize) & (qsize - 1);
        let elem = (q.used + 4 + (used_slot as u64) * 8) as *mut u32;
        unsafe {
            write_volatile(elem, head as u32);
            write_volatile(elem.add(1), 0);
            fence(Ordering::SeqCst);
            write_volatile((q.used + 2) as *mut u16, used_idx.wrapping_add(1));
        }
        processed = true;
    }

    if processed {
        st.isr_status |= 1;
        NET_ISR_STATUS.store(st.isr_status, Ordering::Release);
        st.irq_pending = true;
    }
}

/// Poll bare-metal e1000 RX ring and deliver any received Ethernet frame to VirtIO-Net RX queue 0.
/// Returns `Some(gic_intid)` if a frame was delivered and an interrupt should be raised.
pub fn poll_rx() -> Option<u32> {
    let _g = NetGuard::acquire();
    let st = unsafe { &mut *core::ptr::addr_of_mut!(VNET) };
    poll_rx_inner(st)
}

fn poll_rx_inner(st: &mut VirtioNetState) -> Option<u32> {
    if (st.status & 0x04) == 0 {
        return None;
    }
    let q = &mut st.queues[0];
    if q.enable == 0 || q.desc == 0 || q.avail == 0 || q.used == 0 {
        return None;
    }
    let qsize = q.size as usize;
    if qsize == 0 || !qsize.is_power_of_two() {
        return None;
    }

    let avail_idx = unsafe { read_volatile((q.avail + 2) as *const u16) };
    if q.last_avail_idx == avail_idx {
        return None;
    }

    let scratch = unsafe { &mut *core::ptr::addr_of_mut!(FRAME_SCRATCH) };
    let frame_len = e1000::poll_rx_packet(&mut scratch[VIRTIO_NET_HDR_LEN..])?;
    scratch[..VIRTIO_NET_HDR_LEN].fill(0);
    let total_len = VIRTIO_NET_HDR_LEN + frame_len;

    let slot = (q.last_avail_idx as usize) & (qsize - 1);
    let head = unsafe { read_volatile((q.avail + 4 + (slot as u64) * 2) as *const u16) };
    q.last_avail_idx = q.last_avail_idx.wrapping_add(1);

    // Scatter header + Ethernet frame into guest RX writable descriptor chain
    let mut copied = 0usize;
    let mut idx = head as usize;
    let mut hops = 0usize;
    while idx < qsize && hops < 16 && copied < total_len {
        let d = unsafe { read_volatile((q.desc + (idx as u64) * 16) as *const VirtqDesc) };
        if (d.flags & VIRTQ_DESC_F_WRITE) != 0 && d.len > 0 && crate::valid_guest_range(d.addr, d.len as u64) {
            let n = (d.len as usize).min(total_len - copied);
            let dst = unsafe { core::slice::from_raw_parts_mut(d.addr as *mut u8, n) };
            dst.copy_from_slice(&scratch[copied..copied + n]);
            copied += n;
        }
        if (d.flags & VIRTQ_DESC_F_NEXT) == 0 {
            break;
        }
        idx = d.next as usize;
        hops += 1;
    }

    let used_idx = unsafe { read_volatile((q.used + 2) as *const u16) };
    let used_slot = (used_idx as usize) & (qsize - 1);
    let elem = (q.used + 4 + (used_slot as u64) * 8) as *mut u32;
    unsafe {
        write_volatile(elem, head as u32);
        write_volatile(elem.add(1), copied as u32);
        fence(Ordering::SeqCst);
        write_volatile((q.used + 2) as *mut u16, used_idx.wrapping_add(1));
    }

    st.rx_count += 1;
    if st.rx_count <= 5 || (st.rx_count % 5000) == 0 {
        let mut com = SerialPort;
        let _ = writeln!(com, "[virtio-net] RX #{} ({}B)", st.rx_count, frame_len);
    }
    st.isr_status |= 1;
    NET_ISR_STATUS.store(st.isr_status, Ordering::Release);
    Some(st.gic_intid)
}
