//! Bare-metal Ring 0 x86_64 Intel e1000 / e1000e Ethernet driver (`no_std`, zero hypervisor).
//! Drives real PCIe Intel 8254x / 82574L NICs (vendor 0x8086, class 0x0200) directly via MMIO
//! and TX/RX DMA descriptor rings.

use core::fmt::Write;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{fence, Ordering};

use crate::pci::{read_config32, write_config32};
use crate::serial::SerialPort;

const RING_SIZE: usize = 16;
const BUF_SIZE: usize = 2048;

#[repr(C, align(16))]
#[derive(Copy, Clone)]
struct RxDesc {
    addr: u64,
    length: u16,
    checksum: u16,
    status: u8,
    errors: u8,
    special: u16,
}

#[repr(C, align(16))]
#[derive(Copy, Clone)]
struct TxDesc {
    addr: u64,
    length: u16,
    cso: u8,
    cmd: u8,
    status: u8,
    css: u8,
    special: u16,
}

#[repr(C, align(4096))]
struct RxRing([RxDesc; RING_SIZE]);

#[repr(C, align(4096))]
struct TxRing([TxDesc; RING_SIZE]);

#[repr(C, align(4096))]
struct PacketPool([[u8; BUF_SIZE]; RING_SIZE]);

static mut RX_RING: RxRing = RxRing([RxDesc {
    addr: 0,
    length: 0,
    checksum: 0,
    status: 0,
    errors: 0,
    special: 0,
}; RING_SIZE]);

static mut TX_RING: TxRing = TxRing([TxDesc {
    addr: 0,
    length: 0,
    cso: 0,
    cmd: 0,
    status: 1, // DD=1 initially free
    css: 0,
    special: 0,
}; RING_SIZE]);

static mut RX_BUFS: PacketPool = PacketPool([[0; BUF_SIZE]; RING_SIZE]);
static mut TX_BUFS: PacketPool = PacketPool([[0; BUF_SIZE]; RING_SIZE]);

struct E1000State {
    ready: bool,
    bar0: u64,
    mac: [u8; 6],
    rx_cur: usize,
    tx_cur: usize,
    tx_packets: u64,
    rx_packets: u64,
}

static mut NIC: E1000State = E1000State {
    ready: false,
    bar0: 0,
    mac: [0x52, 0x54, 0x00, 0x12, 0x34, 0x56],
    rx_cur: 0,
    tx_cur: 0,
    tx_packets: 0,
    rx_packets: 0,
};

#[inline]
unsafe fn r32(base: u64, off: u64) -> u32 {
    unsafe { read_volatile((base + off) as *const u32) }
}

#[inline]
unsafe fn w32(base: u64, off: u64, val: u32) {
    unsafe { write_volatile((base + off) as *mut u32, val) }
}

/// Probe host PCIe buses 0..=64 for an Intel e1000/e1000e Ethernet controller (vendor 0x8086, class 0x0200).
pub fn init() -> bool {
    let mut com = SerialPort;
    let nic = unsafe { &mut *core::ptr::addr_of_mut!(NIC) };
    if nic.ready {
        return true;
    }

    let mut found_bdf: Option<(u8, u8, u8)> = None;
    'scan: for bus in 0..=64u8 {
        for dev in 0..32u8 {
            if bus == 0 && dev == 0 {
                continue;
            }
            let id0 = read_config32(bus, dev, 0, 0x00);
            let v0 = (id0 & 0xFFFF) as u16;
            if v0 == 0xFFFF || v0 == 0x0000 {
                continue;
            }
            let hdr = ((read_config32(bus, dev, 0, 0x0C) >> 16) & 0xFF) as u8;
            let max_fn = if (hdr & 0x80) != 0 { 8u8 } else { 1u8 };
            for func in 0..max_fn {
                let id = if func == 0 { id0 } else { read_config32(bus, dev, func, 0x00) };
                let vendor = (id & 0xFFFF) as u16;
                if vendor != 0x8086 {
                    continue;
                }
                let class_reg = read_config32(bus, dev, func, 0x08);
                let base_class = ((class_reg >> 24) & 0xFF) as u8;
                let sub_class = ((class_reg >> 16) & 0xFF) as u8;
                if base_class == 0x02 && sub_class == 0x00 {
                    found_bdf = Some((bus, dev, func));
                    break 'scan;
                }
            }
        }
    }

    let (bus, dev, func) = match found_bdf {
        Some(bdf) => bdf,
        None => return false,
    };

    // Enable Bus Master + Memory Space, mask legacy INTx (polled cleanly from Ring 0)
    let cmd_reg = read_config32(bus, dev, func, 0x04);
    write_config32(bus, dev, func, 0x04, (cmd_reg | 0x0406) & !0x0001);

    let bar0_lo = read_config32(bus, dev, func, 0x10);
    let is_64 = ((bar0_lo >> 1) & 3) == 2;
    let bar0_hi = if is_64 { read_config32(bus, dev, func, 0x14) } else { 0 };
    let bar0 = ((bar0_hi as u64) << 32) | ((bar0_lo & !0xF) as u64);
    if bar0 == 0 || bar0 >= 0xFFFF_F000_0000_0000 {
        let _ = writeln!(com, "[e1000] Invalid BAR0={:#x} on {:02x}:{:02x}.{}", bar0, bus, dev, func);
        return false;
    }

    unsafe {
        // Mask all NIC interrupts
        w32(bar0, 0x00D8, 0xFFFF_FFFF); // IMC
        // Soft reset
        let ctrl = r32(bar0, 0x0000);
        w32(bar0, 0x0000, ctrl | (1 << 26)); // CTRL.RST
        for _ in 0..200_000u32 {
            if (r32(bar0, 0x0000) & (1 << 26)) == 0 {
                break;
            }
            core::hint::spin_loop();
        }
        w32(bar0, 0x00D8, 0xFFFF_FFFF); // IMC again
        // Set Link Up (SLU = bit 6)
        let ctrl2 = r32(bar0, 0x0000);
        w32(bar0, 0x0000, (ctrl2 | (1 << 6)) & !((1 << 3) | (1 << 30) | (1 << 31)));

        // Read MAC address from RAL0 (0x5400) / RAH0 (0x5404)
        let ral = r32(bar0, 0x5400);
        let rah = r32(bar0, 0x5404);
        if ral != 0 || (rah & 0xFFFF) != 0 {
            nic.mac = [
                (ral & 0xFF) as u8,
                ((ral >> 8) & 0xFF) as u8,
                ((ral >> 16) & 0xFF) as u8,
                ((ral >> 24) & 0xFF) as u8,
                (rah & 0xFF) as u8,
                ((rah >> 8) & 0xFF) as u8,
            ];
        } else {
            let m = nic.mac;
            let new_ral = (m[0] as u32)
                | ((m[1] as u32) << 8)
                | ((m[2] as u32) << 16)
                | ((m[3] as u32) << 24);
            let new_rah = (m[4] as u32) | ((m[5] as u32) << 8) | (1 << 31);
            w32(bar0, 0x5400, new_ral);
            w32(bar0, 0x5404, new_rah);
        }

        // Clear multicast table array (MTA: 0x5200..0x5400)
        for i in 0..128u64 {
            w32(bar0, 0x5200 + i * 4, 0);
        }

        // Initialize RX descriptor ring
        let rx_ring = &mut (*core::ptr::addr_of_mut!(RX_RING)).0;
        let rx_bufs = &(*core::ptr::addr_of!(RX_BUFS)).0;
        for i in 0..RING_SIZE {
            rx_ring[i].addr = rx_bufs[i].as_ptr() as u64;
            rx_ring[i].status = 0;
        }
        let rx_pa = rx_ring.as_ptr() as u64;
        w32(bar0, 0x2800, rx_pa as u32); // RDBAL
        w32(bar0, 0x2804, (rx_pa >> 32) as u32); // RDBAH
        w32(bar0, 0x2808, (RING_SIZE * 16) as u32); // RDLEN
        w32(bar0, 0x2810, 0); // RDH
        w32(bar0, 0x2818, (RING_SIZE - 1) as u32); // RDT
        // RCTL: EN(1<<1) | UPE(1<<3) | MPE(1<<4) | BAM(1<<15) | BSIZE_2048(0<<16) | SECRC(1<<26)
        w32(bar0, 0x0100, (1 << 1) | (1 << 3) | (1 << 4) | (1 << 15) | (1 << 26));

        // Initialize TX descriptor ring
        let tx_ring = &mut (*core::ptr::addr_of_mut!(TX_RING)).0;
        let tx_bufs = &(*core::ptr::addr_of!(TX_BUFS)).0;
        for i in 0..RING_SIZE {
            tx_ring[i].addr = tx_bufs[i].as_ptr() as u64;
            tx_ring[i].status = 1; // DD=1
            tx_ring[i].cmd = 0;
        }
        let tx_pa = tx_ring.as_ptr() as u64;
        w32(bar0, 0x3800, tx_pa as u32); // TDBAL
        w32(bar0, 0x3804, (tx_pa >> 32) as u32); // TDBAH
        w32(bar0, 0x3808, (RING_SIZE * 16) as u32); // TDLEN
        w32(bar0, 0x3810, 0); // TDH
        w32(bar0, 0x3818, 0); // TDT
        // TCTL: EN(1<<1) | PSP(1<<3) | CT=0x10 (<<4) | COLD=0x40 (<<12)
        w32(bar0, 0x0400, (1 << 1) | (1 << 3) | (0x10 << 4) | (0x40 << 12));
        w32(bar0, 0x0410, 0x0060_200A); // TIPG
    }

    nic.bar0 = bar0;
    nic.rx_cur = 0;
    nic.tx_cur = 0;
    nic.ready = true;

    let _ = writeln!(
        com,
        "[e1000] Bare-metal Intel NIC {:02x}:{:02x}.{} ready: BAR0={:#x} MAC={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
        bus, dev, func, bar0, nic.mac[0], nic.mac[1], nic.mac[2], nic.mac[3], nic.mac[4], nic.mac[5]
    );
    true
}

pub fn is_ready() -> bool {
    unsafe { (*core::ptr::addr_of!(NIC)).ready }
}

pub fn bar0() -> u64 {
    unsafe { (*core::ptr::addr_of!(NIC)).bar0 }
}

pub fn mac() -> [u8; 6] {
    unsafe { (*core::ptr::addr_of!(NIC)).mac }
}

/// Transmit a raw Ethernet frame via e1000 TX ring.
pub fn send_packet(frame: &[u8]) -> bool {
    let nic = unsafe { &mut *core::ptr::addr_of_mut!(NIC) };
    if !nic.ready || frame.is_empty() || frame.len() > BUF_SIZE {
        return false;
    }
    let idx = nic.tx_cur;
    let tx_buf = unsafe { &mut (*core::ptr::addr_of_mut!(TX_BUFS)).0[idx] };
    tx_buf[..frame.len()].copy_from_slice(frame);

    let tx_desc = unsafe { &mut (*core::ptr::addr_of_mut!(TX_RING)).0[idx] };
    tx_desc.length = frame.len() as u16;
    tx_desc.cmd = (1 << 0) | (1 << 1) | (1 << 3); // EOP | IFCS | RS
    tx_desc.status = 0;
    fence(Ordering::SeqCst);

    nic.tx_cur = (idx + 1) % RING_SIZE;
    unsafe { w32(nic.bar0, 0x3818, nic.tx_cur as u32) }; // TDT
    nic.tx_packets += 1;
    true
}

/// Poll e1000 RX ring for a received Ethernet frame; returns frame length if available.
pub fn poll_rx_packet(dst: &mut [u8]) -> Option<usize> {
    let nic = unsafe { &mut *core::ptr::addr_of_mut!(NIC) };
    if !nic.ready {
        return None;
    }
    let idx = nic.rx_cur;
    fence(Ordering::SeqCst);
    let rx_desc = unsafe { &mut (*core::ptr::addr_of_mut!(RX_RING)).0[idx] };
    let status = unsafe { read_volatile(&rx_desc.status) };
    if (status & 1) == 0 {
        return None;
    }
    let len = (unsafe { read_volatile(&rx_desc.length) } as usize).min(BUF_SIZE);
    let rx_buf = unsafe { &(*core::ptr::addr_of!(RX_BUFS)).0[idx] };
    let copy_len = len.min(dst.len());
    dst[..copy_len].copy_from_slice(&rx_buf[..copy_len]);

    unsafe { write_volatile(&mut rx_desc.status, 0) };
    fence(Ordering::SeqCst);
    nic.rx_cur = (idx + 1) % RING_SIZE;
    unsafe { w32(nic.bar0, 0x2818, idx as u32) }; // RDT = recycled descriptor
    nic.rx_packets += 1;
    Some(copy_len)
}
