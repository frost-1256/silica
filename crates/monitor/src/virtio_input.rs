//! VirtIO 1.0 PCI Input Bridges (`1af4:1052`, subsystem `0x0012`) backed by
//! bare-metal x86_64 Ring 0 PS/2 i8042 Keyboard & AUX Mouse (`0x60`/`0x64`).
//!
//! Exposes two standard VirtIO 1.0 Modern Input devices:
//! - `00:03.0` (`BAR0 = 0x7802_0000`, GIC SPI `INTID=67`): Keyboard (`AppleVirtIOInputKeyboard`)
//! - `00:04.0` (`BAR0 = 0x7803_0000`, GIC SPI `INTID=68`): Mouse (`AppleVirtIOInputMouse`)

use core::arch::asm;
use core::fmt::Write;
use core::ptr::{read_unaligned, read_volatile, write_unaligned, write_volatile};
use crate::serial::SerialPort;

pub const VIRTIO_INPUT_PCI_DEV: u8 = 3;
pub const VIRTIO_MOUSE_PCI_DEV: u8 = 4;
const BAR0_SIZE: u32 = 0x4000; // 16 KiB MMIO window
const QUEUE_SIZE: u16 = 64;

const VIRTIO_STATUS_DRIVER_OK: u8 = 0x04;
const VIRTIO_F_VERSION_1: u64 = 1 << 32;

const VIRTIO_INPUT_CFG_UNSET: u8 = 0x00;
const VIRTIO_INPUT_CFG_ID_NAME: u8 = 0x01;
const VIRTIO_INPUT_CFG_ID_SERIAL: u8 = 0x02;
const VIRTIO_INPUT_CFG_ID_DEVIDS: u8 = 0x03;
const VIRTIO_INPUT_CFG_PROP_BITS: u8 = 0x10;
const VIRTIO_INPUT_CFG_EV_BITS: u8 = 0x11;

const EV_SYN: u16 = 0x00;
const EV_KEY: u16 = 0x01;
const EV_REL: u16 = 0x02;
const EV_LED: u16 = 0x11;
const EV_REP: u16 = 0x14;
const SYN_REPORT: u16 = 0x00;

const REL_X: u16 = 0x00;
const REL_Y: u16 = 0x01;
const BTN_LEFT: u16 = 0x110;   // 272
const BTN_RIGHT: u16 = 0x111;  // 273
const BTN_MIDDLE: u16 = 0x112; // 274

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputKind {
    Keyboard,
    Mouse,
}

#[derive(Clone, Copy)]
struct VirtQueueState {
    desc_addr: u64,
    avail_addr: u64,
    used_addr: u64,
    enabled: bool,
    last_avail_idx: u16,
    used_idx: u16,
}

impl VirtQueueState {
    const fn new() -> Self {
        Self {
            desc_addr: 0,
            avail_addr: 0,
            used_addr: 0,
            enabled: false,
            last_avail_idx: 0,
            used_idx: 0,
        }
    }
}

struct VirtioInputState {
    kind: InputKind,
    active: bool,
    bar0_val: u32,
    bar0_probing: bool,
    pci_cmd: u16,
    device_feature_select: u32,
    driver_feature_select: u32,
    driver_features: u64,
    device_status: u8,
    queue_select: u16,
    queues: [VirtQueueState; 2], // 0 = eventq, 1 = statusq
    isr_status: u8,
    irq_pending: bool,
    gic_intid: u32,
    cfg_select: u8,
    cfg_subsel: u8,
    e0_prefix: bool,
    mouse_pkt: [u8; 3],
    mouse_idx: usize,
    mouse_buttons: u8,
    pending_keys: [(u16, u32); 32],
    pending_key_head: usize,
    pending_key_tail: usize,
    pending_dx: i32,
    pending_dy: i32,
    queued_buttons: u8,
    pending_btns: [u8; 16],
    pending_btn_head: usize,
    pending_btn_tail: usize,
    events_sent: u64,
}

impl VirtioInputState {
    const fn new(kind: InputKind, bar0_val: u32, gic_intid: u32) -> Self {
        Self {
            kind,
            active: false,
            bar0_val,
            bar0_probing: false,
            pci_cmd: 0x0006,
            device_feature_select: 0,
            driver_feature_select: 0,
            driver_features: 0,
            device_status: 0,
            queue_select: 0,
            queues: [VirtQueueState::new(), VirtQueueState::new()],
            isr_status: 0,
            irq_pending: false,
            gic_intid,
            cfg_select: VIRTIO_INPUT_CFG_UNSET,
            cfg_subsel: 0,
            e0_prefix: false,
            mouse_pkt: [0; 3],
            mouse_idx: 0,
            mouse_buttons: 0,
            pending_keys: [(0, 0); 32],
            pending_key_head: 0,
            pending_key_tail: 0,
            pending_dx: 0,
            pending_dy: 0,
            queued_buttons: 0,
            pending_btns: [0; 16],
            pending_btn_head: 0,
            pending_btn_tail: 0,
            events_sent: 0,
        }
    }
}

static mut VINPUT: VirtioInputState = VirtioInputState::new(InputKind::Keyboard, 0x7802_0000, 67);
static mut VMOUSE: VirtioInputState = VirtioInputState::new(InputKind::Mouse, 0x7803_0000, 68);
static mut PS2_PRESENT: bool = false;
static mut PS2_CFG_BYTE: u8 = 0;
static mut PS2_AUX_ACK_DEF: u16 = 0xFFFF;
static mut PS2_AUX_ACK_EN: u16 = 0xFFFF;
static mut PS2_MOUSE_REARMED: bool = false;

#[inline]
unsafe fn inb(port: u16) -> u8 {
    let v: u8;
    unsafe {
        asm!("in al, dx", in("dx") port, out("al") v, options(nomem, nostack, preserves_flags));
    }
    v
}

#[inline]
unsafe fn outb(port: u16, val: u8) {
    unsafe {
        asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags));
    }
}

#[inline]
unsafe fn i8042_wait_write() -> bool {
    for _ in 0..200_000 {
        let st = unsafe { inb(0x64) };
        if st == 0xFF {
            return false;
        }
        if (st & 2) == 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

#[inline]
unsafe fn i8042_wait_read() -> bool {
    for _ in 0..200_000 {
        let st = unsafe { inb(0x64) };
        if st == 0xFF {
            return false;
        }
        if (st & 1) != 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

unsafe fn i8042_flush() {
    for _ in 0..64 {
        let st = unsafe { inb(0x64) };
        if st == 0xFF || (st & 1) == 0 {
            break;
        }
        let _ = unsafe { inb(0x60) };
    }
}

unsafe fn ps2_mouse_write(cmd: u8) -> Option<u8> {
    unsafe { i8042_flush() };
    if !unsafe { i8042_wait_write() } {
        return None;
    }
    unsafe { outb(0x64, 0xD4) }; // Write next byte to AUX (mouse / TrackPoint)
    if !unsafe { i8042_wait_write() } {
        return None;
    }
    unsafe { outb(0x60, cmd) };
    // Wait specifically for an ACK/response byte (skip any stale non-AUX bytes if needed)
    for _ in 0..4 {
        if unsafe { i8042_wait_read() } {
            let b = unsafe { inb(0x60) };
            if b == 0xFA || b == 0xFE || b == 0xFC {
                return Some(b);
            }
        } else {
            break;
        }
    }
    None
}

unsafe fn ps2_mouse_cmd_retry(cmd: u8, tries: usize) -> Option<u8> {
    let mut last = None;
    for _ in 0..tries {
        last = unsafe { ps2_mouse_write(cmd) };
        if last == Some(0xFA) {
            return last;
        }
        for _ in 0..50_000 {
            core::hint::spin_loop();
        }
    }
    last
}

#[inline]
fn valid_guest_phys_range(pa: u64, len: u64) -> bool {
    pa != 0 && len != 0 && crate::valid_guest_range(pa, len)
}

/// Initialize the VirtIO 1.0 PCI Input Keyboard (`00:03.0`) & Mouse (`00:04.0`) bridges.
pub fn init() {
    unsafe {
        let kbd = &mut *core::ptr::addr_of_mut!(VINPUT);
        let mouse = &mut *core::ptr::addr_of_mut!(VMOUSE);
        kbd.active = true;
        mouse.active = true;

        // Probe whether a real i8042 PS/2 controller exists (returns 0xFF on USB-only PCs)
        let init_status = inb(0x64);
        let has_ps2 = init_status != 0xFF;
        PS2_PRESENT = has_ps2;

        let (ack_def, ack_en) = if has_ps2 {
            // 1. Temporarily disable both KBD (0xAD) and AUX (0xA7) ports and flush buffer
            //    so no stray TrackPoint/key byte can corrupt the controller config byte read!
            if i8042_wait_write() {
                outb(0x64, 0xAD);
            }
            if i8042_wait_write() {
                outb(0x64, 0xA7);
            }
            i8042_flush();

            // 2. Read i8042 controller config byte, enable BOTH KBD & AUX clocks (clear bits 4,5)
            //    and keep IRQ1/IRQ12 disabled (clear bits 0,1) for clean Ring 0 polling.
            if i8042_wait_write() {
                outb(0x64, 0x20);
                if i8042_wait_read() {
                    let mut cfg = inb(0x60);
                    cfg &= !0x33;
                    PS2_CFG_BYTE = cfg;
                    if i8042_wait_write() {
                        outb(0x64, 0x60);
                        if i8042_wait_write() {
                            outb(0x60, cfg);
                        }
                    }
                }
            }

            // 3. Re-enable KBD (0xAE) and AUX (0xA8) ports
            if i8042_wait_write() {
                outb(0x64, 0xAE);
            }
            if i8042_wait_write() {
                outb(0x64, 0xA8);
            }
            i8042_flush();

            // 4. Reset TPPS/2 TrackPoint / PS/2 mouse to standard 3-byte mode (0xF6)
            //    and reliably enable data streaming (0xF4) with retries until ACK (0xFA).
            let ack_def = ps2_mouse_cmd_retry(0xF6, 3);
            let ack_en = ps2_mouse_cmd_retry(0xF4, 5);
            i8042_flush();
            PS2_AUX_ACK_DEF = ack_def.map(|b| b as u16).unwrap_or(0xFFFF);
            PS2_AUX_ACK_EN = ack_en.map(|b| b as u16).unwrap_or(0xFFFF);
            (ack_def, ack_en)
        } else {
            (None, None)
        };

        let mut com = SerialPort;
        let _ = writeln!(
            com,
            "[virtio-input] Ready: Keyboard 00:{:02x}.0 (BAR0={:#x}, INTID={}) & Mouse 00:{:02x}.0 (BAR0={:#x}, INTID={}, aux_ack={:?}/{:?})",
            VIRTIO_INPUT_PCI_DEV,
            kbd.bar0_val,
            kbd.gic_intid,
            VIRTIO_MOUSE_PCI_DEV,
            mouse.bar0_val,
            mouse.gic_intid,
            ack_def,
            ack_en
        );
    }
}

#[inline]
pub fn is_active() -> bool {
    unsafe { (*core::ptr::addr_of!(VINPUT)).active }
}

#[inline]
pub fn is_mouse_active() -> bool {
    unsafe { (*core::ptr::addr_of!(VMOUSE)).active }
}

pub fn set_gic_intid(intid: u32) {
    unsafe {
        (*core::ptr::addr_of_mut!(VINPUT)).gic_intid = intid;
    }
}

pub fn gic_intid() -> u32 {
    unsafe { (*core::ptr::addr_of!(VINPUT)).gic_intid }
}

pub fn set_mouse_gic_intid(intid: u32) {
    unsafe {
        (*core::ptr::addr_of_mut!(VMOUSE)).gic_intid = intid;
    }
}

pub fn mouse_gic_intid() -> u32 {
    unsafe { (*core::ptr::addr_of!(VMOUSE)).gic_intid }
}

#[inline]
pub fn is_irq_asserted() -> bool {
    unsafe { (*core::ptr::addr_of!(VINPUT)).isr_status != 0 }
}

#[inline]
pub fn is_mouse_irq_asserted() -> bool {
    unsafe { (*core::ptr::addr_of!(VMOUSE)).isr_status != 0 }
}

/// Snapshot `(mouse_events_sent, avail_eventq_slots)` for live HUD telemetry.
pub fn mouse_stats() -> (u64, u16) {
    unsafe {
        let m = &*core::ptr::addr_of!(VMOUSE);
        (m.events_sent, avail_eventq_slots(m))
    }
}

pub fn take_irq_pending() -> bool {
    unsafe {
        let s = &mut *core::ptr::addr_of_mut!(VINPUT);
        let p = s.irq_pending;
        s.irq_pending = false;
        p
    }
}

pub fn take_mouse_irq_pending() -> bool {
    unsafe {
        let s = &mut *core::ptr::addr_of_mut!(VMOUSE);
        let p = s.irq_pending;
        s.irq_pending = false;
        p
    }
}

fn bar0_range_dev(s: &VirtioInputState) -> Option<(u64, u64)> {
    if !s.active {
        return None;
    }
    let base = (s.bar0_val & !0xF) as u64;
    if base == 0 {
        return None;
    }
    Some((base, base + BAR0_SIZE as u64))
}

pub fn bar0_range() -> Option<(u64, u64)> {
    unsafe { bar0_range_dev(&*core::ptr::addr_of!(VINPUT)) }
}

pub fn mouse_bar0_range() -> Option<(u64, u64)> {
    unsafe { bar0_range_dev(&*core::ptr::addr_of!(VMOUSE)) }
}

fn pci_read32_dev(s: &VirtioInputState, reg: u8) -> u32 {
    match reg {
        0x00 => (0x1052u32 << 16) | 0x1AF4, // Modern VirtIO-Input (0x1040 + 18)
        0x04 => (0x0010u32 << 16) | (s.pci_cmd as u32), // Status: CapList=1
        0x08 => 0x0980_0001,                // Input Controller (0x09/0x80), Rev 1
        0x0C => 0x0000_0000,
        0x10 => {
            if s.bar0_probing {
                !(BAR0_SIZE - 1)
            } else {
                s.bar0_val & !0xF
            }
        }
        0x14..=0x24 => 0,
        0x2C => (0x0012u32 << 16) | 0x1AF4, // Subsystem: VirtIO Input (18 = 0x12)
        0x30 => 0,
        0x34 => 0x40,                       // Capabilities Pointer
        0x3C => 0x0000_0100,                // Interrupt Pin = INTA (1)
        // Cap 1 @ 0x40: COMMON_CFG (type=1), next=0x50, BAR0 + 0x0000, len=0x1000
        0x40 => 0x0110_5009,
        0x44 => 0x0000_0000,
        0x48 => 0x0000_0000,
        0x4C => 0x0000_1000,
        // Cap 2 @ 0x50: NOTIFY_CFG (type=2), next=0x64, BAR0 + 0x1000, len=0x1000
        0x50 => 0x0214_6409,
        0x54 => 0x0000_0000,
        0x58 => 0x0000_1000,
        0x5C => 0x0000_1000,
        0x60 => 4, // notify_off_multiplier
        // Cap 3 @ 0x64: ISR_CFG (type=3), next=0x74, BAR0 + 0x2000, len=0x1000
        0x64 => 0x0310_7409,
        0x68 => 0x0000_0000,
        0x6C => 0x0000_2000,
        0x70 => 0x0000_1000,
        // Cap 4 @ 0x74: DEVICE_CFG (type=4), next=0x00, BAR0 + 0x3000, len=0x1000
        0x74 => 0x0410_0009,
        0x78 => 0x0000_0000,
        0x7C => 0x0000_3000,
        0x80 => 0x0000_1000,
        _ => 0,
    }
}

fn pci_write32_dev(s: &mut VirtioInputState, reg: u8, val: u32) {
    match reg {
        0x04 => s.pci_cmd = val as u16,
        0x10 => {
            if val == 0xFFFF_FFFF {
                s.bar0_probing = true;
            } else {
                s.bar0_probing = false;
                s.bar0_val = val & !(BAR0_SIZE - 1);
                let tag = match s.kind {
                    InputKind::Keyboard => "virtio-input",
                    InputKind::Mouse => "virtio-mouse",
                };
                let mut com = SerialPort;
                let _ = writeln!(com, "[{}] PCI BAR0 assigned -> {:#x}", tag, s.bar0_val);
            }
        }
        _ => {}
    }
}

pub fn pci_read32(reg: u8) -> u32 {
    unsafe { pci_read32_dev(&*core::ptr::addr_of!(VINPUT), reg) }
}

pub fn pci_write32(reg: u8, val: u32) {
    unsafe { pci_write32_dev(&mut *core::ptr::addr_of_mut!(VINPUT), reg, val) }
}

pub fn mouse_pci_read32(reg: u8) -> u32 {
    unsafe { pci_read32_dev(&*core::ptr::addr_of!(VMOUSE), reg) }
}

pub fn mouse_pci_write32(reg: u8, val: u32) {
    unsafe { pci_write32_dev(&mut *core::ptr::addr_of_mut!(VMOUSE), reg, val) }
}

/// Compute `virtio_input_config` payload (`size` + `u[0..128]`) for `(kind, cfg_select, cfg_subsel)`.
fn build_input_config(kind: InputKind, select: u8, subsel: u8) -> (u8, [u8; 128]) {
    let mut u = [0u8; 128];
    match select {
        VIRTIO_INPUT_CFG_ID_NAME => {
            let name: &[u8] = match kind {
                InputKind::Keyboard => b"Silica Keyboard",
                InputKind::Mouse => b"Silica Mouse",
            };
            u[..name.len()].copy_from_slice(name);
            (name.len() as u8, u)
        }
        VIRTIO_INPUT_CFG_ID_SERIAL => {
            let ser: &[u8] = match kind {
                InputKind::Keyboard => b"HS-KBD-0001",
                InputKind::Mouse => b"HS-MOUSE-0001",
            };
            u[..ser.len()].copy_from_slice(ser);
            (ser.len() as u8, u)
        }
        VIRTIO_INPUT_CFG_ID_DEVIDS => {
            // struct virtio_input_devids { le16 bustype; le16 vendor; le16 product; le16 version; }
            let product = match kind {
                InputKind::Keyboard => 0x0001u16,
                InputKind::Mouse => 0x0002u16,
            };
            u[0..2].copy_from_slice(&0x0006u16.to_le_bytes()); // BUS_VIRTUAL
            u[2..4].copy_from_slice(&0x1AF4u16.to_le_bytes()); // VirtIO vendor
            u[4..6].copy_from_slice(&product.to_le_bytes());
            u[6..8].copy_from_slice(&0x0001u16.to_le_bytes()); // Version 1
            (8, u)
        }
        VIRTIO_INPUT_CFG_PROP_BITS => match kind {
            InputKind::Mouse if subsel == 0 => {
                u[0] = 0x01; // INPUT_PROP_POINTER
                (1, u)
            }
            _ => (0, u),
        },
        VIRTIO_INPUT_CFG_EV_BITS => match kind {
            InputKind::Keyboard => match subsel {
                // EV_KEY: advertise standard keyboard keycodes 1..=127 (16 bytes)
                x if x == EV_KEY as u8 => {
                    for b in &mut u[0..16] {
                        *b = 0xFF;
                    }
                    u[0] = 0xFE; // clear bit 0 (KEY_RESERVED)
                    (16, u)
                }
                // EV_LED: Num/Caps/Scroll lock
                x if x == EV_LED as u8 => {
                    u[0] = 0x07;
                    (1, u)
                }
                // EV_REP: key repeat
                x if x == EV_REP as u8 => {
                    u[0] = 0x03;
                    (1, u)
                }
                _ => (0, u),
            },
            InputKind::Mouse => match subsel {
                // EV_KEY: BTN_LEFT (272), BTN_RIGHT (273), BTN_MIDDLE (274) -> byte 34 bits 0..2
                x if x == EV_KEY as u8 => {
                    u[34] = 0x07;
                    (35, u)
                }
                // EV_REL: REL_X (0), REL_Y (1), REL_WHEEL (8)
                x if x == EV_REL as u8 => {
                    u[0] = 0x03;
                    u[1] = 0x01;
                    (2, u)
                }
                _ => (0, u),
            },
        },
        _ => (0, u),
    }
}

fn mmio_read_dev(s: &mut VirtioInputState, off: u64, size: u8) -> u64 {
    let valid_q = s.queue_select < 2;
    let qidx = (s.queue_select as usize).min(1);
    match off {
        0x0000 => s.device_feature_select as u64,
        0x0004 => {
            let feats = VIRTIO_F_VERSION_1;
            if s.device_feature_select == 0 {
                feats & 0xFFFF_FFFF
            } else if s.device_feature_select == 1 {
                feats >> 32
            } else {
                0
            }
        }
        0x0008 => s.driver_feature_select as u64,
        0x000C => {
            if s.driver_feature_select == 0 {
                s.driver_features & 0xFFFF_FFFF
            } else if s.driver_feature_select == 1 {
                s.driver_features >> 32
            } else {
                0
            }
        }
        0x0010 => 0xFFFF, // msix_config = NO_VECTOR
        0x0012 => 2,      // num_queues = 2 (eventq + statusq)
        0x0014 => s.device_status as u64,
        0x0015 => 0,      // config_generation
        0x0016 => s.queue_select as u64,
        0x0018 => if valid_q { QUEUE_SIZE as u64 } else { 0 },
        0x001A => 0xFFFF, // queue_msix_vector = NO_VECTOR
        0x001C => if valid_q && s.queues[qidx].enabled { 1 } else { 0 },
        0x001E => s.queue_select as u64, // queue_notify_off
        0x0020 => if valid_q { s.queues[qidx].desc_addr & 0xFFFF_FFFF } else { 0 },
        0x0024 => if valid_q { s.queues[qidx].desc_addr >> 32 } else { 0 },
        0x0028 => if valid_q { s.queues[qidx].avail_addr & 0xFFFF_FFFF } else { 0 },
        0x002C => if valid_q { s.queues[qidx].avail_addr >> 32 } else { 0 },
        0x0030 => if valid_q { s.queues[qidx].used_addr & 0xFFFF_FFFF } else { 0 },
        0x0034 => if valid_q { s.queues[qidx].used_addr >> 32 } else { 0 },
        // ISR_CFG (+0x2000): read-and-clear
        0x2000 => {
            let isr = s.isr_status;
            s.isr_status = 0;
            isr as u64
        }
        // DEVICE_CFG (+0x3000..+0x3088): struct virtio_input_config
        0x3000..=0x3087 => {
            let (cfg_size, u) = build_input_config(s.kind, s.cfg_select, s.cfg_subsel);
            let mut raw = [0u8; 136];
            raw[0] = s.cfg_select;
            raw[1] = s.cfg_subsel;
            raw[2] = cfg_size;
            raw[8..136].copy_from_slice(&u);
            let idx = (off - 0x3000) as usize;
            let mut out = 0u64;
            let n = (size as usize).min(8).min(raw.len().saturating_sub(idx));
            for i in 0..n {
                out |= (raw[idx + i] as u64) << (i * 8);
            }
            out
        }
        _ => 0,
    }
}

unsafe fn mmio_write_dev(s: &mut VirtioInputState, off: u64, val: u64, size: u8) {
    let valid_q = s.queue_select < 2;
    let qidx = (s.queue_select as usize).min(1);
    match off {
        0x0000 => s.device_feature_select = val as u32,
        0x0008 => s.driver_feature_select = val as u32,
        0x000C => {
            if s.driver_feature_select == 0 {
                s.driver_features = (s.driver_features & 0xFFFF_FFFF_0000_0000) | (val & 0xFFFF_FFFF);
            } else if s.driver_feature_select == 1 {
                s.driver_features = (s.driver_features & 0x0000_0000_FFFF_FFFF) | ((val & 0xFFFF_FFFF) << 32);
            }
        }
        0x0014 => {
            let st = val as u8;
            if st == 0 {
                s.device_status = 0;
                s.isr_status = 0;
                s.irq_pending = false;
                s.queues = [VirtQueueState::new(), VirtQueueState::new()];
            } else {
                let was_ok = (s.device_status & VIRTIO_STATUS_DRIVER_OK) != 0;
                s.device_status = st;
                if !was_ok && (st & VIRTIO_STATUS_DRIVER_OK) != 0 {
                    let tag = match s.kind {
                        InputKind::Keyboard => "virtio-input",
                        InputKind::Mouse => "virtio-mouse",
                    };
                    let mut com = SerialPort;
                    let _ = writeln!(
                        com,
                        "[{}] DRIVER_OK! eventq(en={},sz={}) statusq(en={},sz={})",
                        tag,
                        u8::from(s.queues[0].enabled),
                        QUEUE_SIZE,
                        u8::from(s.queues[1].enabled),
                        QUEUE_SIZE
                    );
                }
            }
        }
        0x0016 => s.queue_select = val as u16,
        0x001C => {
            if valid_q {
                s.queues[qidx].enabled = (val & 1) != 0;
            }
        }
        0x0020 => if valid_q { s.queues[qidx].desc_addr = (s.queues[qidx].desc_addr & 0xFFFF_FFFF_0000_0000) | (val & 0xFFFF_FFFF); }
        0x0024 => if valid_q { s.queues[qidx].desc_addr = (s.queues[qidx].desc_addr & 0x0000_0000_FFFF_FFFF) | ((val & 0xFFFF_FFFF) << 32); }
        0x0028 => if valid_q { s.queues[qidx].avail_addr = (s.queues[qidx].avail_addr & 0xFFFF_FFFF_0000_0000) | (val & 0xFFFF_FFFF); }
        0x002C => if valid_q { s.queues[qidx].avail_addr = (s.queues[qidx].avail_addr & 0x0000_0000_FFFF_FFFF) | ((val & 0xFFFF_FFFF) << 32); }
        0x0030 => if valid_q { s.queues[qidx].used_addr = (s.queues[qidx].used_addr & 0xFFFF_FFFF_0000_0000) | (val & 0xFFFF_FFFF); }
        0x0034 => if valid_q { s.queues[qidx].used_addr = (s.queues[qidx].used_addr & 0x0000_0000_FFFF_FFFF) | ((val & 0xFFFF_FFFF) << 32); }
        // NOTIFY_CFG (+0x1000..+0x1FFF): consume statusq LED updates if queue 1 notified
        0x1000..=0x1FFF => {
            let q = ((off - 0x1000) / 4) as usize;
            if q == 1 {
                unsafe { drain_status_queue(s) };
            }
        }
        // DEVICE_CFG (+0x3000): select (byte 0) and subsel (byte 1)
        0x3000 => {
            s.cfg_select = (val & 0xFF) as u8;
            if size >= 2 {
                s.cfg_subsel = ((val >> 8) & 0xFF) as u8;
            }
        }
        0x3001 => {
            s.cfg_subsel = (val & 0xFF) as u8;
        }
        _ => {}
    }
}

pub fn mmio_read(off: u64, size: u8) -> u64 {
    unsafe { mmio_read_dev(&mut *core::ptr::addr_of_mut!(VINPUT), off, size) }
}

pub fn mmio_write(off: u64, val: u64, size: u8) {
    unsafe { mmio_write_dev(&mut *core::ptr::addr_of_mut!(VINPUT), off, val, size) }
}

pub fn mouse_mmio_read(off: u64, size: u8) -> u64 {
    unsafe { mmio_read_dev(&mut *core::ptr::addr_of_mut!(VMOUSE), off, size) }
}

pub fn mouse_mmio_write(off: u64, val: u64, size: u8) {
    unsafe { mmio_write_dev(&mut *core::ptr::addr_of_mut!(VMOUSE), off, val, size) }
}

/// Acknowledge any guest-submitted LED status events on statusq (queue 1).
unsafe fn drain_status_queue(s: &mut VirtioInputState) {
    let q = &mut s.queues[1];
    if !q.enabled
        || !valid_guest_phys_range(q.desc_addr, (QUEUE_SIZE as u64) * 16)
        || !valid_guest_phys_range(q.avail_addr, 6 + (QUEUE_SIZE as u64) * 2)
        || !valid_guest_phys_range(q.used_addr, 6 + (QUEUE_SIZE as u64) * 8)
    {
        return;
    }
    let avail_idx = unsafe { read_volatile((q.avail_addr + 2) as *const u16) };
    core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
    let mut completed = false;
    let mut steps = 0usize;
    while q.last_avail_idx != avail_idx && steps < QUEUE_SIZE as usize {
        steps += 1;
        let ring_slot = (q.last_avail_idx % QUEUE_SIZE) as u64;
        let head = unsafe { read_volatile((q.avail_addr + 4 + ring_slot * 2) as *const u16) };
        q.last_avail_idx = q.last_avail_idx.wrapping_add(1);
        if head >= QUEUE_SIZE {
            continue;
        }

        let used_slot = (q.used_idx % QUEUE_SIZE) as u64;
        let used_elem = q.used_addr + 4 + used_slot * 8;
        unsafe {
            write_volatile(used_elem as *mut u32, head as u32);
            write_volatile((used_elem + 4) as *mut u32, 0u32);
        }
        q.used_idx = q.used_idx.wrapping_add(1);
        completed = true;
    }
    if completed {
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        unsafe { write_volatile((q.used_addr + 2) as *mut u16, q.used_idx); }
        s.isr_status |= 1;
        s.irq_pending = true;
    }
}

/// Return the number of available descriptor slots in `eventq` (queue 0).
#[inline]
unsafe fn avail_eventq_slots(s: &VirtioInputState) -> u16 {
    let q = &s.queues[0];
    if !q.enabled || !valid_guest_phys_range(q.avail_addr, 6 + (QUEUE_SIZE as u64) * 2) {
        return 0;
    }
    let avail_idx = unsafe { read_volatile((q.avail_addr + 2) as *const u16) };
    core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
    avail_idx.wrapping_sub(q.last_avail_idx)
}

/// Push a single 8-byte `virtio_input_event` into `eventq` (queue 0).
unsafe fn push_event(s: &mut VirtioInputState, ev_type: u16, code: u16, value: u32) -> bool {
    let q = &mut s.queues[0];
    if !q.enabled
        || !valid_guest_phys_range(q.desc_addr, (QUEUE_SIZE as u64) * 16)
        || !valid_guest_phys_range(q.avail_addr, 6 + (QUEUE_SIZE as u64) * 2)
        || !valid_guest_phys_range(q.used_addr, 6 + (QUEUE_SIZE as u64) * 8)
    {
        return false;
    }
    let avail_idx = unsafe { read_volatile((q.avail_addr + 2) as *const u16) };
    core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
    if q.last_avail_idx == avail_idx {
        return false;
    }
    let ring_slot = (q.last_avail_idx % QUEUE_SIZE) as u64;
    let head = unsafe { read_volatile((q.avail_addr + 4 + ring_slot * 2) as *const u16) };
    if head >= QUEUE_SIZE {
        return false;
    }
    let desc_ptr = q.desc_addr + (head as u64) * 16;
    let buf_pa = unsafe { read_unaligned(desc_ptr as *const u64) };
    let buf_len = unsafe { read_unaligned((desc_ptr + 8) as *const u32) };
    if buf_len < 8 || !valid_guest_phys_range(buf_pa, 8) {
        return false;
    }
    unsafe {
        write_unaligned(buf_pa as *mut u16, ev_type);
        write_unaligned((buf_pa + 2) as *mut u16, code);
        write_unaligned((buf_pa + 4) as *mut u32, value);
    }
    q.last_avail_idx = q.last_avail_idx.wrapping_add(1);

    let used_slot = (q.used_idx % QUEUE_SIZE) as u64;
    let used_elem = q.used_addr + 4 + used_slot * 8;
    unsafe {
        write_volatile(used_elem as *mut u32, head as u32);
        write_volatile((used_elem + 4) as *mut u32, 8u32);
    }
    q.used_idx = q.used_idx.wrapping_add(1);
    core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
    unsafe { write_volatile((q.used_addr + 2) as *mut u16, q.used_idx); }
    s.events_sent += 1;
    true
}

/// Translate IBM PC AT PS/2 Set 1 scancode to Linux evdev `KEY_*` code (matches VirtIO Input spec).
fn ps2_set1_to_evdev(sc: u8, e0: bool) -> u16 {
    if e0 {
        return match sc {
            0x1C => 96,  // KEY_KPENTER
            0x1D => 97,  // KEY_RIGHTCTRL
            0x35 => 98,  // KEY_KPSLASH
            0x38 => 100, // KEY_RIGHTALT
            0x47 => 102, // KEY_HOME
            0x48 => 103, // KEY_UP
            0x49 => 104, // KEY_PAGEUP
            0x4B => 105, // KEY_LEFT
            0x4D => 106, // KEY_RIGHT
            0x4F => 107, // KEY_END
            0x50 => 108, // KEY_DOWN
            0x51 => 109, // KEY_PAGEDOWN
            0x52 => 110, // KEY_INSERT
            0x53 => 111, // KEY_DELETE
            0x5B => 125, // KEY_LEFTMETA (Command)
            0x5C => 126, // KEY_RIGHTMETA (Command)
            _ => 0,
        };
    }
    // PS/2 Set 1 make codes 0x01..=0x58 map 1:1 to Linux evdev KEY_* codes!
    if (0x01..=0x58).contains(&sc) {
        sc as u16
    } else {
        0
    }
}

/// Poll bare-metal x86_64 PS/2 i8042 keyboard & mouse (`0x64`/`0x60`) and inject VirtIO Input events.
/// Returns `(kbd_irq, mouse_irq)` GIC INTIDs that need to be asserted to macOS.
pub fn poll_ps2() -> (Option<u32>, Option<u32>) {
    unsafe {
        let kbd = &mut *core::ptr::addr_of_mut!(VINPUT);
        let mouse = &mut *core::ptr::addr_of_mut!(VMOUSE);
        let kbd_ready = kbd.active && (kbd.device_status & VIRTIO_STATUS_DRIVER_OK) != 0 && kbd.queues[0].enabled;
        let mouse_ready = mouse.active && (mouse.device_status & VIRTIO_STATUS_DRIVER_OK) != 0 && mouse.queues[0].enabled;
        if !PS2_PRESENT {
            return (None, None);
        }
        if !kbd_ready && !mouse_ready {
            // Drain any stale boot-time keystrokes / TrackPoint bytes so the ThinkPad i8042 EC
            // output buffer never stays full and stalls AUX streaming while macOS boots.
            for _ in 0..8 {
                let st = inb(0x64);
                if st == 0xFF || (st & 1) == 0 {
                    break;
                }
                let _ = inb(0x60);
            }
            return (None, None);
        }

        let mut kbd_irq: Option<u32> = None;
        let mut mouse_irq: Option<u32> = None;
        let mut mouse_dx: i32 = 0;
        let mut mouse_dy: i32 = 0;

        // When macOS `AppleVirtIOInputMouse` first reaches DRIVER_OK, flush any stale boot bytes
        // and re-arm AUX data reporting (0xF4) so ThinkPad TrackPoint streaming is guaranteed live.
        if mouse_ready && !PS2_MOUSE_REARMED {
            PS2_MOUSE_REARMED = true;
            mouse.mouse_idx = 0;
            i8042_flush();
            if let Some(ack) = ps2_mouse_cmd_retry(0xF4, 3) {
                PS2_AUX_ACK_EN = ack as u16;
            }
            i8042_flush();
        }
        for _ in 0..32 {
            let status = inb(0x64);
            if status == 0xFF || (status & 1) == 0 {
                break;
            }
            let byte = inb(0x60);
            if (status & 0x20) != 0 {
                // AUX PS/2 Mouse byte
                if !mouse_ready {
                    continue;
                }
                if mouse.mouse_idx == 0 && (byte & 0x08) == 0 {
                    // Resync: PS/2 byte 0 always has bit 3 set
                    continue;
                }
                mouse.mouse_pkt[mouse.mouse_idx] = byte;
                mouse.mouse_idx += 1;
                if mouse.mouse_idx == 3 {
                    mouse.mouse_idx = 0;
                    let flags = mouse.mouse_pkt[0];
                    let b1 = mouse.mouse_pkt[1];
                    let b2 = mouse.mouse_pkt[2];
                    if (flags & 0xC0) == 0 {
                        let dx = if (flags & 0x10) != 0 { (b1 as i32) - 256 } else { b1 as i32 };
                        let dy_ps2 = if (flags & 0x20) != 0 { (b2 as i32) - 256 } else { b2 as i32 };
                        mouse_dx = mouse_dx.saturating_add(dx.saturating_mul(2));
                        mouse_dy = mouse_dy.saturating_add((-dy_ps2).saturating_mul(2));
                    }
                    let btns = flags & 0x07;
                    if btns != mouse.queued_buttons {
                        let next_tail = (mouse.pending_btn_tail + 1) & 15;
                        if next_tail != mouse.pending_btn_head {
                            mouse.pending_btns[mouse.pending_btn_tail] = btns;
                            mouse.pending_btn_tail = next_tail;
                            mouse.queued_buttons = btns;
                        }
                    }
                }
            } else {
                // PS/2 Keyboard byte
                if !kbd_ready {
                    continue;
                }
                if byte == 0xE0 {
                    kbd.e0_prefix = true;
                    continue;
                }
                let e0 = kbd.e0_prefix;
                kbd.e0_prefix = false;
                let released = (byte & 0x80) != 0;
                let code = ps2_set1_to_evdev(byte & 0x7F, e0);
                if code == 0 {
                    continue;
                }
                let val = if released { 0u32 } else { 1u32 };
                let next_tail = (kbd.pending_key_tail + 1) & 31;
                if next_tail != kbd.pending_key_head {
                    kbd.pending_keys[kbd.pending_key_tail] = (code, val);
                    kbd.pending_key_tail = next_tail;
                }
            }
        }

        if kbd_ready {
            while kbd.pending_key_head != kbd.pending_key_tail && avail_eventq_slots(kbd) >= 2 {
                let (code, val) = kbd.pending_keys[kbd.pending_key_head];
                kbd.pending_key_head = (kbd.pending_key_head + 1) & 31;
                let _ = push_event(kbd, EV_KEY, code, val);
                let _ = push_event(kbd, EV_SYN, SYN_REPORT, 0);
                kbd.isr_status |= 1;
                kbd_irq = Some(kbd.gic_intid);
            }
        }

        if mouse_ready {
            mouse.pending_dx = mouse.pending_dx.saturating_add(mouse_dx);
            mouse.pending_dy = mouse.pending_dy.saturating_add(mouse_dy);
            loop {
                let has_btn = mouse.pending_btn_head != mouse.pending_btn_tail;
                let has_rel = mouse.pending_dx != 0 || mouse.pending_dy != 0;
                if !has_btn && !has_rel {
                    break;
                }
                let needed = u16::from(mouse.pending_dx != 0)
                    + u16::from(mouse.pending_dy != 0)
                    + if has_btn { 3 } else { 0 }
                    + 1;
                if avail_eventq_slots(mouse) < needed {
                    break;
                }
                let mut sent = false;
                if mouse.pending_dx != 0 {
                    let dx = mouse.pending_dx.clamp(-127, 127);
                    mouse.pending_dx -= dx;
                    sent |= push_event(mouse, EV_REL, REL_X, dx as u32);
                }
                if mouse.pending_dy != 0 {
                    let dy = mouse.pending_dy.clamp(-127, 127);
                    mouse.pending_dy -= dy;
                    sent |= push_event(mouse, EV_REL, REL_Y, dy as u32);
                }
                if has_btn {
                    let new_btn = mouse.pending_btns[mouse.pending_btn_head];
                    mouse.pending_btn_head = (mouse.pending_btn_head + 1) & 15;
                    let diff = new_btn ^ mouse.mouse_buttons;
                    mouse.mouse_buttons = new_btn;
                    if (diff & 1) != 0 {
                        sent |= push_event(mouse, EV_KEY, BTN_LEFT, u32::from((new_btn & 1) != 0));
                    }
                    if (diff & 2) != 0 {
                        sent |= push_event(mouse, EV_KEY, BTN_RIGHT, u32::from((new_btn & 2) != 0));
                    }
                    if (diff & 4) != 0 {
                        sent |= push_event(mouse, EV_KEY, BTN_MIDDLE, u32::from((new_btn & 4) != 0));
                    }
                }
                if sent {
                    let _ = push_event(mouse, EV_SYN, SYN_REPORT, 0);
                    mouse.isr_status |= 1;
                    mouse_irq = Some(mouse.gic_intid);
                }
            }
        }
        (kbd_irq, mouse_irq)
    }
}

/// Reprint a concise 1-line PS/2 TrackPoint/Keyboard init status right before GUI start.
pub fn log_summary() {
    unsafe {
        let ps2 = *core::ptr::addr_of!(PS2_PRESENT);
        let cfg = *core::ptr::addr_of!(PS2_CFG_BYTE);
        let ack_def = *core::ptr::addr_of!(PS2_AUX_ACK_DEF);
        let ack_en = *core::ptr::addr_of!(PS2_AUX_ACK_EN);
        let kbd_ok = ((*core::ptr::addr_of!(VINPUT)).device_status & VIRTIO_STATUS_DRIVER_OK) != 0;
        let mouse_ok = ((*core::ptr::addr_of!(VMOUSE)).device_status & VIRTIO_STATUS_DRIVER_OK) != 0;
        let mut com = SerialPort;
        let _ = writeln!(
            com,
            "[virtio-input] SUMMARY ps2={} cfg={:#04x} aux_ack=({:#x},{:#x}) kbd_ok={} mouse_ok={}",
            ps2, cfg, ack_def, ack_en, kbd_ok, mouse_ok,
        );
    }
}

/// Raw PS/2 event for the 3-second bare-metal GPU & TrackPoint Fast-Test Mode.
#[derive(Clone, Copy)]
pub enum RawPs2Event {
    Key { scancode: u8, released: bool },
    Mouse { dx: i32, dy: i32, buttons: u8 },
}

/// Poll raw i8042 PS/2 keyboard & TrackPoint events without requiring macOS VirtIO queues.
pub fn poll_raw_ps2() -> Option<RawPs2Event> {
    unsafe {
        if !*core::ptr::addr_of!(PS2_PRESENT) {
            return None;
        }
        let mouse = &mut *core::ptr::addr_of_mut!(VMOUSE);
        for _ in 0..16 {
            let status = inb(0x64);
            if status == 0xFF || (status & 1) == 0 {
                return None;
            }
            let byte = inb(0x60);
            if (status & 0x20) != 0 {
                if mouse.mouse_idx == 0 && (byte & 0x08) == 0 {
                    continue;
                }
                mouse.mouse_pkt[mouse.mouse_idx] = byte;
                mouse.mouse_idx += 1;
                if mouse.mouse_idx == 3 {
                    mouse.mouse_idx = 0;
                    let flags = mouse.mouse_pkt[0];
                    if (flags & 0xC0) == 0 {
                        let b1 = mouse.mouse_pkt[1];
                        let b2 = mouse.mouse_pkt[2];
                        let dx = if (flags & 0x10) != 0 { (b1 as i32) - 256 } else { b1 as i32 };
                        let dy = if (flags & 0x20) != 0 { (b2 as i32) - 256 } else { b2 as i32 };
                        return Some(RawPs2Event::Mouse {
                            dx,
                            dy: -dy,
                            buttons: flags & 0x07,
                        });
                    }
                }
            } else if byte != 0xE0 {
                return Some(RawPs2Event::Key {
                    scancode: byte & 0x7F,
                    released: (byte & 0x80) != 0,
                });
            }
        }
        None
    }
}

/// Trigger an immediate x86_64 hardware reboot (CF9 PCI reset + i8042 pulse fallback).
pub fn hardware_reboot() -> ! {
    unsafe {
        // Intel PCH CF9 full reset
        outb(0x0CF9, 0x02);
        outb(0x0CF9, 0x06);
        // i8042 CPU reset line pulse fallback
        let _ = i8042_wait_write();
        outb(0x64, 0xFE);
        loop {
            core::arch::asm!("cli; hlt", options(nomem, nostack));
        }
    }
}
