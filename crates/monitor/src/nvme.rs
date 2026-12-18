//! Bare-metal Ring 0 x86_64 NVMe 1.4 driver (`no_std`, zero hypervisor).
//! Drives any standard PCIe NVMe SSD (class 0x0108, including real PC NVMe drives
//! and QEMU's `nvme` controller) directly via MMIO + Admin/I/O submission queues.

use core::fmt::Write;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{fence, Ordering};

use crate::pci::{read_config32, write_config32};
use crate::serial::SerialPort;

const QUEUE_DEPTH: usize = 16;
const MAX_BOUNCE_BYTES: usize = 64 * 1024; // 16 x 4 KiB pages per single NVMe PRP command

#[repr(C, align(4096))]
struct BounceBuf([u8; MAX_BOUNCE_BYTES]);

#[repr(C, align(4096))]
struct PrpList([u64; 512]);

#[repr(C, align(4096))]
struct SqPage([[u32; 16]; QUEUE_DEPTH]);

#[repr(C, align(4096))]
struct CqPage([[u32; 4]; QUEUE_DEPTH]);

static mut ADMIN_SQ: SqPage = SqPage([[0; 16]; QUEUE_DEPTH]);
static mut ADMIN_CQ: CqPage = CqPage([[0; 4]; QUEUE_DEPTH]);
static mut IO_SQ: SqPage = SqPage([[0; 16]; QUEUE_DEPTH]);
static mut IO_CQ: CqPage = CqPage([[0; 4]; QUEUE_DEPTH]);
static mut BOUNCE_BUF: BounceBuf = BounceBuf([0; MAX_BOUNCE_BYTES]);
static mut PRP_LIST: PrpList = PrpList([0; 512]);

struct NvmeController {
    ready: bool,
    bar0: u64,
    dstrd: u64,
    nsze: u64,
    sector_size: u32,
    max_xfer_bytes: usize,
    admin_sq_tail: u16,
    admin_cq_head: u16,
    admin_phase: u16,
    io_sq_tail: u16,
    io_cq_head: u16,
    io_phase: u16,
    next_cid: u16,
}

static mut NVME: NvmeController = NvmeController {
    ready: false,
    bar0: 0,
    dstrd: 4,
    nsze: 0,
    sector_size: 512,
    max_xfer_bytes: MAX_BOUNCE_BYTES,
    admin_sq_tail: 0,
    admin_cq_head: 0,
    admin_phase: 1,
    io_sq_tail: 0,
    io_cq_head: 0,
    io_phase: 1,
    next_cid: 1,
};

#[inline]
unsafe fn mmio_r32(base: u64, off: u64) -> u32 {
    unsafe { read_volatile((base + off) as *const u32) }
}

#[inline]
unsafe fn mmio_r64(base: u64, off: u64) -> u64 {
    let lo = unsafe { mmio_r32(base, off) } as u64;
    let hi = unsafe { mmio_r32(base, off + 4) } as u64;
    lo | (hi << 32)
}

#[inline]
unsafe fn mmio_w32(base: u64, off: u64, val: u32) {
    unsafe { write_volatile((base + off) as *mut u32, val) }
}

#[inline]
unsafe fn mmio_w64(base: u64, off: u64, val: u64) {
    unsafe {
        mmio_w32(base, off, val as u32);
        mmio_w32(base, off + 4, (val >> 32) as u32);
    }
}

fn wait_rdy(bar0: u64, expected: bool) -> bool {
    for _ in 0..5_000_000u32 {
        let csts = unsafe { mmio_r32(bar0, 0x1C) };
        if ((csts & 1) != 0) == expected {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

unsafe fn submit_cmd(
    ctrl: &mut NvmeController,
    is_io: bool,
    mut cmd: [u32; 16],
) -> Option<u32> {
    let cid = ctrl.next_cid;
    ctrl.next_cid = ctrl.next_cid.wrapping_add(1).max(1);
    cmd[0] = (cmd[0] & 0xFFFF) | ((cid as u32) << 16);

    let (sq_ptr, cq_ptr, sq_tail, cq_head, phase, qid) = if is_io {
        (
            core::ptr::addr_of_mut!(IO_SQ),
            core::ptr::addr_of_mut!(IO_CQ),
            &mut ctrl.io_sq_tail,
            &mut ctrl.io_cq_head,
            &mut ctrl.io_phase,
            1u64,
        )
    } else {
        (
            core::ptr::addr_of_mut!(ADMIN_SQ),
            core::ptr::addr_of_mut!(ADMIN_CQ),
            &mut ctrl.admin_sq_tail,
            &mut ctrl.admin_cq_head,
            &mut ctrl.admin_phase,
            0u64,
        )
    };

    let tail_idx = *sq_tail as usize;
    unsafe {
        (*sq_ptr).0[tail_idx] = cmd;
    }
    fence(Ordering::SeqCst);

    *sq_tail = (*sq_tail + 1) % (QUEUE_DEPTH as u16);
    let sq_db = 0x1000 + (2 * qid) * ctrl.dstrd;
    unsafe { mmio_w32(ctrl.bar0, sq_db, *sq_tail as u32) };

    // Poll completion queue for matching phase bit
    let head_idx = *cq_head as usize;
    for _ in 0..100_000_000u32 {
        let dw3 = unsafe { read_volatile(&(*cq_ptr).0[head_idx][3]) };
        let cqe_phase = ((dw3 >> 16) & 1) as u16;
        if cqe_phase == *phase {
            fence(Ordering::Acquire);
            let status = (dw3 >> 17) & 0x7FFF;
            let dw0 = unsafe { read_volatile(&(*cq_ptr).0[head_idx][0]) };
            *cq_head = (*cq_head + 1) % (QUEUE_DEPTH as u16);
            if *cq_head == 0 {
                *phase ^= 1;
            }
            let cq_db = 0x1000 + (2 * qid + 1) * ctrl.dstrd;
            unsafe { mmio_w32(ctrl.bar0, cq_db, *cq_head as u32) };
            return if status == 0 { Some(dw0) } else { None };
        }
        core::hint::spin_loop();
    }
    None
}

/// Probe host PCIe buses 0..=64 for an NVMe controller (class 0x0108) and initialize Admin + I/O queues.
pub fn init() -> bool {
    let mut com = SerialPort;
    let ctrl = unsafe { &mut *core::ptr::addr_of_mut!(NVME) };
    if ctrl.ready {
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
                if vendor == 0xFFFF || vendor == 0x0000 {
                    continue;
                }
                let class_reg = read_config32(bus, dev, func, 0x08);
                let base_class = ((class_reg >> 24) & 0xFF) as u8;
                let sub_class = ((class_reg >> 16) & 0xFF) as u8;
                if base_class == 0x01 && sub_class == 0x08 {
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

    // Enable Bus Master + Memory Space, mask legacy INTx (we poll synchronously in Ring 0)
    let cmd_reg = read_config32(bus, dev, func, 0x04);
    write_config32(bus, dev, func, 0x04, (cmd_reg | 0x0406) & !0x0001);

    let bar0_lo = read_config32(bus, dev, func, 0x10);
    let is_64 = ((bar0_lo >> 1) & 3) == 2;
    let bar0_hi = if is_64 { read_config32(bus, dev, func, 0x14) } else { 0 };
    let bar0 = ((bar0_hi as u64) << 32) | ((bar0_lo & !0xF) as u64);
    if bar0 == 0 || bar0 >= 0xFFFF_F000_0000_0000 {
        let _ = writeln!(com, "[nvme] Invalid BAR0={:#x} on {:02x}:{:02x}.{}", bar0, bus, dev, func);
        return false;
    }

    let cap = unsafe { mmio_r64(bar0, 0x00) };
    let dstrd = 4u64 << ((cap >> 32) & 0xF);
    let mpsmin = ((cap >> 48) & 0xF) as u32;

    // Disable controller before configuring Admin queues
    let cc = unsafe { mmio_r32(bar0, 0x14) };
    if (cc & 1) != 0 {
        unsafe { mmio_w32(bar0, 0x14, cc & !1) };
        if !wait_rdy(bar0, false) {
            let _ = writeln!(com, "[nvme] Controller failed to reset (CSTS.RDY stuck 1)");
            return false;
        }
    }

    unsafe {
        (*core::ptr::addr_of_mut!(ADMIN_SQ)).0 = [[0; 16]; QUEUE_DEPTH];
        (*core::ptr::addr_of_mut!(ADMIN_CQ)).0 = [[0; 4]; QUEUE_DEPTH];
        (*core::ptr::addr_of_mut!(IO_SQ)).0 = [[0; 16]; QUEUE_DEPTH];
        (*core::ptr::addr_of_mut!(IO_CQ)).0 = [[0; 4]; QUEUE_DEPTH];
    }

    let asq_pa = core::ptr::addr_of!(ADMIN_SQ) as u64;
    let acq_pa = core::ptr::addr_of!(ADMIN_CQ) as u64;
    let aqa = (((QUEUE_DEPTH - 1) as u32) << 16) | ((QUEUE_DEPTH - 1) as u32);

    unsafe {
        mmio_w32(bar0, 0x24, aqa);
        mmio_w64(bar0, 0x28, asq_pa);
        mmio_w64(bar0, 0x30, acq_pa);
        // CC: IOSQES=6 (64B), IOCQES=4 (16B), MPS=0 (4KB), CSS=0 (NVM), EN=1
        mmio_w32(bar0, 0x14, (4 << 20) | (6 << 16) | 1);
    }

    if !wait_rdy(bar0, true) {
        let _ = writeln!(com, "[nvme] Controller failed to become ready");
        return false;
    }

    ctrl.bar0 = bar0;
    ctrl.dstrd = dstrd;
    ctrl.admin_sq_tail = 0;
    ctrl.admin_cq_head = 0;
    ctrl.admin_phase = 1;
    ctrl.io_sq_tail = 0;
    ctrl.io_cq_head = 0;
    ctrl.io_phase = 1;
    ctrl.next_cid = 1;

    let bounce_pa = core::ptr::addr_of!(BOUNCE_BUF) as u64;

    // Identify Controller (opcode=0x06, nsid=0, cns=1) to check MDTS (byte 77)
    let mut max_xfer_bytes = MAX_BOUNCE_BYTES;
    let mut id_ctrl = [0u32; 16];
    id_ctrl[0] = 0x06;
    id_ctrl[1] = 0;
    id_ctrl[6] = bounce_pa as u32;
    id_ctrl[7] = (bounce_pa >> 32) as u32;
    id_ctrl[10] = 1; // CNS = 1 (Identify Controller)
    if unsafe { submit_cmd(ctrl, false, id_ctrl) }.is_some() {
        let bounce = unsafe { &(*core::ptr::addr_of!(BOUNCE_BUF)).0 };
        let mdts = bounce[77];
        if mdts != 0 {
            let min_page = 4096usize << (mpsmin.min(4) as usize);
            let cap_bytes = min_page.saturating_mul(1usize << (mdts.min(8) as usize));
            max_xfer_bytes = cap_bytes.clamp(4096, MAX_BOUNCE_BYTES);
        }
    }

    // Identify Namespace 1 (opcode=0x06, nsid=1, cns=0)
    let mut id_ns = [0u32; 16];
    id_ns[0] = 0x06;
    id_ns[1] = 1; // NSID 1
    id_ns[6] = bounce_pa as u32;
    id_ns[7] = (bounce_pa >> 32) as u32;
    id_ns[10] = 0; // CNS = 0 (Identify Namespace)
    if unsafe { submit_cmd(ctrl, false, id_ns) }.is_none() {
        let _ = writeln!(com, "[nvme] Identify Namespace 1 failed");
        return false;
    }
    let bounce = unsafe { &(*core::ptr::addr_of!(BOUNCE_BUF)).0 };
    let nsze = u64::from_le_bytes(bounce[0..8].try_into().unwrap());
    let flbas = (bounce[26] & 0x0F) as usize;
    let lbaf_off = 128 + flbas * 4;
    let lbads = bounce[lbaf_off + 2];
    let sector_size = if (9..=12).contains(&lbads) { 1u32 << lbads } else { 512 };

    // Pre-populate PRP_LIST for pages 1..16 of BOUNCE_BUF (static physical addresses)
    unsafe {
        let prp = &mut (*core::ptr::addr_of_mut!(PRP_LIST)).0;
        for i in 0..((MAX_BOUNCE_BYTES / 4096) - 1) {
            prp[i] = bounce_pa + ((i as u64 + 1) * 4096);
        }
    }

    // Create I/O Completion Queue (opcode=0x05, QID=1, QSIZE=QUEUE_DEPTH-1, PC=1)
    let io_cq_pa = core::ptr::addr_of!(IO_CQ) as u64;
    let mut mk_cq = [0u32; 16];
    mk_cq[0] = 0x05;
    mk_cq[6] = io_cq_pa as u32;
    mk_cq[7] = (io_cq_pa >> 32) as u32;
    mk_cq[10] = (((QUEUE_DEPTH - 1) as u32) << 16) | 1;
    mk_cq[11] = 1; // Physically Contiguous (PC=1), polling (IEN=0)
    if unsafe { submit_cmd(ctrl, false, mk_cq) }.is_none() {
        let _ = writeln!(com, "[nvme] Create I/O CQ failed");
        return false;
    }

    // Create I/O Submission Queue (opcode=0x01, QID=1, QSIZE=QUEUE_DEPTH-1, CQID=1, PC=1)
    let io_sq_pa = core::ptr::addr_of!(IO_SQ) as u64;
    let mut mk_sq = [0u32; 16];
    mk_sq[0] = 0x01;
    mk_sq[6] = io_sq_pa as u32;
    mk_sq[7] = (io_sq_pa >> 32) as u32;
    mk_sq[10] = (((QUEUE_DEPTH - 1) as u32) << 16) | 1;
    mk_sq[11] = (1 << 16) | 1; // CQID=1, PC=1
    if unsafe { submit_cmd(ctrl, false, mk_sq) }.is_none() {
        let _ = writeln!(com, "[nvme] Create I/O SQ failed");
        return false;
    }

    ctrl.nsze = nsze;
    ctrl.sector_size = sector_size;
    ctrl.max_xfer_bytes = max_xfer_bytes;
    ctrl.ready = true;

    let _ = writeln!(
        com,
        "[nvme] Bare-metal NVMe {:02x}:{:02x}.{} ready: BAR0={:#x} capacity={} sectors ({} MiB, {}B/sec, max_xfer={}KB)",
        bus,
        dev,
        func,
        bar0,
        nsze,
        (nsze * (sector_size as u64)) / (1024 * 1024),
        sector_size,
        max_xfer_bytes / 1024
    );
    true
}

pub fn is_ready() -> bool {
    unsafe { (*core::ptr::addr_of!(NVME)).ready }
}

pub fn bar0() -> u64 {
    unsafe { (*core::ptr::addr_of!(NVME)).bar0 }
}

pub fn capacity_sectors_512() -> u64 {
    let ctrl = unsafe { &*core::ptr::addr_of!(NVME) };
    if !ctrl.ready {
        return 0;
    }
    (ctrl.nsze * (ctrl.sector_size as u64)) / 512
}

#[inline]
unsafe fn issue_io_bounce(ctrl: &mut NvmeController, opcode: u32, start_lba: u64, n_lbas: u32) -> bool {
    let bounce_pa = core::ptr::addr_of!(BOUNCE_BUF) as u64;
    let prp_list_pa = core::ptr::addr_of!(PRP_LIST) as u64;
    let xfer_bytes = (n_lbas as usize) * (ctrl.sector_size as usize);
    let n_pages = (xfer_bytes + 4095) / 4096;

    let mut cmd = [0u32; 16];
    cmd[0] = opcode;
    cmd[1] = 1; // NSID 1
    cmd[6] = bounce_pa as u32;
    cmd[7] = (bounce_pa >> 32) as u32;
    if n_pages == 2 {
        let p2 = bounce_pa + 4096;
        cmd[8] = p2 as u32;
        cmd[9] = (p2 >> 32) as u32;
    } else if n_pages > 2 {
        cmd[8] = prp_list_pa as u32;
        cmd[9] = (prp_list_pa >> 32) as u32;
    }
    cmd[10] = start_lba as u32;
    cmd[11] = (start_lba >> 32) as u32;
    cmd[12] = n_lbas - 1; // 0-based NLB
    unsafe { submit_cmd(ctrl, true, cmd) }.is_some()
}

/// Read `dst.len()` bytes (must be a multiple of 512) starting at 512-byte LBA `lba_512`.
/// Uses up to 64 KiB PRP multi-sector transfers and handles 4Kn (`sector_size == 4096`) cleanly.
pub fn read_sectors(lba_512: u64, dst: &mut [u8]) -> bool {
    let ctrl = unsafe { &mut *core::ptr::addr_of_mut!(NVME) };
    if !ctrl.ready || dst.is_empty() || (dst.len() & 511) != 0 {
        return false;
    }
    let sec_sz = ctrl.sector_size as usize;
    let max_xfer = ctrl.max_xfer_bytes;
    let mut off = 0usize;
    let mut cur_byte = lba_512 * 512;

    while off < dst.len() {
        let intra = (cur_byte % (sec_sz as u64)) as usize;
        let max_chunk = max_xfer.saturating_sub(intra);
        let chunk = (dst.len() - off).min(max_chunk);
        let start_lba = cur_byte / (sec_sz as u64);
        let n_lbas = ((intra + chunk + sec_sz - 1) / sec_sz) as u32;
        if !unsafe { issue_io_bounce(ctrl, 0x02, start_lba, n_lbas) } {
            return false;
        }
        let bounce = unsafe { &(*core::ptr::addr_of!(BOUNCE_BUF)).0 };
        dst[off..off + chunk].copy_from_slice(&bounce[intra..intra + chunk]);
        off += chunk;
        cur_byte += chunk as u64;
    }
    true
}

/// Coalesced scatter-gather read across multiple guest slices in up to 64 KiB single NVMe commands.
pub fn read_sectors_sg(lba_512: u64, segs: &[(u64, usize)]) -> bool {
    let ctrl = unsafe { &mut *core::ptr::addr_of_mut!(NVME) };
    if !ctrl.ready || segs.is_empty() {
        return false;
    }
    let sec_sz = ctrl.sector_size as usize;
    let max_xfer = ctrl.max_xfer_bytes;
    let total_bytes: usize = segs.iter().map(|&(_, len)| len).sum();
    if total_bytes == 0 || (total_bytes & 511) != 0 {
        return false;
    }

    let mut seg_idx = 0usize;
    let mut seg_off = 0usize;
    let mut done = 0usize;
    let mut cur_byte = lba_512 * 512;

    while done < total_bytes {
        let intra = (cur_byte % (sec_sz as u64)) as usize;
        let max_chunk = max_xfer.saturating_sub(intra);
        let chunk = (total_bytes - done).min(max_chunk);
        let start_lba = cur_byte / (sec_sz as u64);
        let n_lbas = ((intra + chunk + sec_sz - 1) / sec_sz) as u32;
        if !unsafe { issue_io_bounce(ctrl, 0x02, start_lba, n_lbas) } {
            return false;
        }
        let bounce = unsafe { &(*core::ptr::addr_of!(BOUNCE_BUF)).0 };
        let mut src_off = intra;
        let mut rem = chunk;
        while rem > 0 {
            let (addr, len) = segs[seg_idx];
            let take = rem.min(len - seg_off);
            let dst = unsafe { core::slice::from_raw_parts_mut((addr as usize + seg_off) as *mut u8, take) };
            dst.copy_from_slice(&bounce[src_off..src_off + take]);
            src_off += take;
            seg_off += take;
            rem -= take;
            if seg_off == len {
                seg_idx += 1;
                seg_off = 0;
            }
        }
        done += chunk;
        cur_byte += chunk as u64;
    }
    true
}

/// Write `src.len()` bytes (must be a multiple of 512) starting at 512-byte LBA `lba_512`.
/// Uses up to 64 KiB PRP multi-sector transfers and read-modify-write for unaligned 4Kn writes.
pub fn write_sectors(lba_512: u64, src: &[u8]) -> bool {
    let ctrl = unsafe { &mut *core::ptr::addr_of_mut!(NVME) };
    if !ctrl.ready || src.is_empty() || (src.len() & 511) != 0 {
        return false;
    }
    let sec_sz = ctrl.sector_size as usize;
    let max_xfer = ctrl.max_xfer_bytes;
    let mut off = 0usize;
    let mut cur_byte = lba_512 * 512;

    while off < src.len() {
        let intra = (cur_byte % (sec_sz as u64)) as usize;
        let max_chunk = max_xfer.saturating_sub(intra);
        let chunk = (src.len() - off).min(max_chunk);
        let start_lba = cur_byte / (sec_sz as u64);
        let n_lbas = ((intra + chunk + sec_sz - 1) / sec_sz) as u32;
        let aligned_bytes = (n_lbas as usize) * sec_sz;
        if intra != 0 || chunk != aligned_bytes {
            // 4Kn sub-sector write: read-modify-write affected native sectors first
            if !unsafe { issue_io_bounce(ctrl, 0x02, start_lba, n_lbas) } {
                return false;
            }
        }
        let bounce = unsafe { &mut (*core::ptr::addr_of_mut!(BOUNCE_BUF)).0 };
        bounce[intra..intra + chunk].copy_from_slice(&src[off..off + chunk]);
        if !unsafe { issue_io_bounce(ctrl, 0x01, start_lba, n_lbas) } {
            return false;
        }
        off += chunk;
        cur_byte += chunk as u64;
    }
    true
}

/// Coalesced scatter-gather write across multiple guest slices in up to 64 KiB single NVMe commands.
pub fn write_sectors_sg(lba_512: u64, segs: &[(u64, usize)]) -> bool {
    let ctrl = unsafe { &mut *core::ptr::addr_of_mut!(NVME) };
    if !ctrl.ready || segs.is_empty() {
        return false;
    }
    let sec_sz = ctrl.sector_size as usize;
    let max_xfer = ctrl.max_xfer_bytes;
    let total_bytes: usize = segs.iter().map(|&(_, len)| len).sum();
    if total_bytes == 0 || (total_bytes & 511) != 0 {
        return false;
    }

    let mut seg_idx = 0usize;
    let mut seg_off = 0usize;
    let mut done = 0usize;
    let mut cur_byte = lba_512 * 512;

    while done < total_bytes {
        let intra = (cur_byte % (sec_sz as u64)) as usize;
        let max_chunk = max_xfer.saturating_sub(intra);
        let chunk = (total_bytes - done).min(max_chunk);
        let start_lba = cur_byte / (sec_sz as u64);
        let n_lbas = ((intra + chunk + sec_sz - 1) / sec_sz) as u32;
        let aligned_bytes = (n_lbas as usize) * sec_sz;
        if intra != 0 || chunk != aligned_bytes {
            if !unsafe { issue_io_bounce(ctrl, 0x02, start_lba, n_lbas) } {
                return false;
            }
        }
        let bounce = unsafe { &mut (*core::ptr::addr_of_mut!(BOUNCE_BUF)).0 };
        let mut dst_off = intra;
        let mut rem = chunk;
        while rem > 0 {
            let (addr, len) = segs[seg_idx];
            let take = rem.min(len - seg_off);
            let src = unsafe { core::slice::from_raw_parts((addr as usize + seg_off) as *const u8, take) };
            bounce[dst_off..dst_off + take].copy_from_slice(src);
            dst_off += take;
            seg_off += take;
            rem -= take;
            if seg_off == len {
                seg_idx += 1;
                seg_off = 0;
            }
        }
        if !unsafe { issue_io_bounce(ctrl, 0x01, start_lba, n_lbas) } {
            return false;
        }
        done += chunk;
        cur_byte += chunk as u64;
    }
    true
}

/// Flush NVMe volatile write cache (NVM Flush, opcode=0x00).
pub fn flush() -> bool {
    let ctrl = unsafe { &mut *core::ptr::addr_of_mut!(NVME) };
    if !ctrl.ready {
        return false;
    }
    let mut cmd = [0u32; 16];
    cmd[0] = 0x00; // NVM Flush
    cmd[1] = 1; // NSID 1
    unsafe { submit_cmd(ctrl, true, cmd) }.is_some()
}
