//! Paravirtualized Apple GPU (`AppleParavirtGPU` @ `0x3020_0000`) &
//! `AppleParavirtIOSurface` (`0x3021_0000`) MMIO backend.

use crate::serial::SerialPort;
use core::fmt::Write;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const MAX_TASKS: usize = 1024;

static PV_GPU_LOCK: AtomicBool = AtomicBool::new(false);
static SWAP_COUNT: AtomicU32 = AtomicU32::new(0);
static LAST_SWAP_FMT: AtomicU32 = AtomicU32::new(0);
static GUI_WINDOWS_SEEN: AtomicBool = AtomicBool::new(false);
static GIC_INTID: AtomicU32 = AtomicU32::new(49);

struct PvGpuGuard;
impl PvGpuGuard {
    #[inline]
    fn acquire() -> Self {
        while PV_GPU_LOCK
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        Self
    }
}
impl Drop for PvGpuGuard {
    #[inline]
    fn drop(&mut self) {
        PV_GPU_LOCK.store(false, Ordering::Release);
    }
}

struct PvGpuState {
    version: u32,
    fifo_enable: u32,
    fifo_page: u32,
    fifo_write_ptr: u32,
    fifo_read_ptr: u32,
    fifo_size: u32,
    root_page: u32,
    stamp_page: u32,
    ch_irq_status: u32,
    disp_irq_status: u32,
    gic_intid: u32,
    display_ports: u32,
    shared_state_phys: u64,
    hotplug_sent: bool,
    display_powered: bool,
    vch2_seen: bool,
    last_vsync_tsc: u64,
    last_swap_tsc: u64,
    last_irq_set_tsc: u64,
    pending_vch4_stamp: u32,
    cursor_bell_logs: u32,
    gpu_log_count: u32,
    vch_log_count: u32,
    swap_count: u32,
    last_swap_fmt: u32,
    last_swap_nz: usize,
    gui_windows_seen: bool,
    iosurf_log_count: u32,
    iosurf_regs: [u64; 16],
    task_pt_root: [u64; MAX_TASKS],
    task_pt_depth: [u32; MAX_TASKS],
    task_res_table: [u64; MAX_TASKS],
    task_res_heap: [u64; MAX_TASKS],
}

static mut STATE: PvGpuState = PvGpuState {
    version: 0,
    fifo_enable: 0,
    fifo_page: 0,
    fifo_write_ptr: 0,
    fifo_read_ptr: 0,
    fifo_size: 0x4000,
    root_page: 0,
    stamp_page: 0,
    ch_irq_status: 0,
    disp_irq_status: 0,
    gic_intid: 49,
    display_ports: 1,
    shared_state_phys: 0,
    hotplug_sent: false,
    display_powered: false,
    vch2_seen: false,
    last_vsync_tsc: 0,
    last_swap_tsc: 0,
    last_irq_set_tsc: 0,
    pending_vch4_stamp: 0,
    cursor_bell_logs: 0,
    gpu_log_count: 0,
    vch_log_count: 0,
    swap_count: 0,
    last_swap_fmt: 0,
    last_swap_nz: 0,
    gui_windows_seen: false,
    iosurf_log_count: 0,
    iosurf_regs: [0; 16],
    task_pt_root: [0; MAX_TASKS],
    task_pt_depth: [0; MAX_TASKS],
    task_res_table: [0; MAX_TASKS],
    task_res_heap: [0; MAX_TASKS],
};

#[inline]
fn vsync_interval(st: &PvGpuState) -> u64 {
    let hz = crate::cpuid::tsc_hz();
    if st.gui_windows_seen {
        // True 60.0 FPS VSync interval (~16.67 ms) once desktop windows have actually appeared!
        (hz / 60).max(5_000_000)
    } else {
        // ~15 Hz during initial boot bringup so WindowServer advances promptly without starving launchd
        (hz / 15).max(20_000_000)
    }
}

#[inline]
pub fn gui_windows_seen() -> bool {
    GUI_WINDOWS_SEEN.load(Ordering::Acquire)
}

#[inline]
fn rdtsc_now() -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        core::arch::asm!(
            "rdtsc",
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags)
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[inline]
pub fn swap_stats() -> (u32, u32) {
    (
        SWAP_COUNT.load(Ordering::Relaxed),
        LAST_SWAP_FMT.load(Ordering::Relaxed),
    )
}

#[inline]
fn valid_guest_phys(phys: u64) -> bool {
    crate::valid_guest_phys(phys)
}

#[inline]
fn valid_guest_range(phys: u64, len: u64) -> bool {
    crate::valid_guest_range(phys, len)
}

#[inline]
unsafe fn read_fifo_u32(fifo_ring_phys: u64, ring_size: u32, ptr: u32) -> u32 {
    let off = (ptr % ring_size.max(4)) as u64;
    let addr = fifo_ring_phys + off;
    if valid_guest_phys(addr) {
        unsafe { core::ptr::read_volatile(addr as *const u32) }
    } else {
        0
    }
}

#[inline]
unsafe fn read_vch_u32(pt_phys: u64, ring_size: u32, ptr: u32) -> u32 {
    let off = (ptr % ring_size.max(4)) as u64;
    let page_idx = (off >> 14) as usize;
    let page_pg = unsafe { core::ptr::read_volatile((pt_phys as *const u32).add(page_idx)) };
    let addr = if page_pg != 0 {
        ((page_pg as u64) << 14) + (off & 0x3fff)
    } else {
        pt_phys + 0x4000 + off
    };
    if valid_guest_phys(addr) {
        unsafe { core::ptr::read_volatile(addr as *const u32) }
    } else {
        0
    }
}

/// Record the GIC INTID enabled by XNU for `gfx`.
pub fn set_gic_intid(intid: u32) {
    GIC_INTID.store(intid, Ordering::Release);
    let _g = PvGpuGuard::acquire();
    unsafe {
        (*core::ptr::addr_of_mut!(STATE)).gic_intid = intid;
    }
}

/// Return the GIC INTID for `gfx`.
pub fn gic_intid() -> u32 {
    GIC_INTID.load(Ordering::Acquire)
}

/// Returns true while `AppleParavirtGPU` has pending channel/display interrupts.
pub fn is_irq_asserted() -> bool {
    let _g = PvGpuGuard::acquire();
    unsafe {
        let st = &mut *core::ptr::addr_of_mut!(STATE);
        let now = rdtsc_now();
        if st.shared_state_phys != 0 && !st.hotplug_sent {
            let guest_mask = core::ptr::read_volatile((st.shared_state_phys + 0x104) as *const u32);
            if (guest_mask & 0x4) != 0 {
                let cur = core::ptr::read_volatile((st.shared_state_phys + 0x100) as *const u32);
                core::ptr::write_volatile((st.shared_state_phys + 0x100) as *mut u32, cur | 0x4);
                st.disp_irq_status |= 1;
                st.hotplug_sent = true;
                st.last_irq_set_tsc = now;
                crate::idt::schedule_delayed_irq(st.gic_intid, 20);
                let mut com = SerialPort;
                let _ = writeln!(com, "[pv-gpu] Triggered Display[0] hotplug (guest_mask=0x{:x})", guest_mask);
            }
        }
        // Unconditional VSync pacing (never gated on `disp_irq_status == 0`, so a dropped/unacked
        // status bit can never permanently wedge VSync or deferred VCh 4 SWAP stamps!).
        if (st.display_powered || st.vch2_seen || st.pending_vch4_stamp != 0)
            && (st.last_vsync_tsc == 0 || now.wrapping_sub(st.last_vsync_tsc) >= vsync_interval(st))
        {
            st.last_vsync_tsc = now;
            st.disp_irq_status |= 1;
            if st.pending_vch4_stamp != 0 && st.fifo_page != 0 {
                let stamp_phys_ch = ((st.fifo_page as u64) << 14) + 4 * 4;
                if valid_guest_phys(stamp_phys_ch) {
                    core::ptr::write_volatile(stamp_phys_ch as *mut u32, st.pending_vch4_stamp);
                }
                st.pending_vch4_stamp = 0;
                st.last_swap_tsc = now;
                st.ch_irq_status |= 1 << 4;
            }
            st.last_irq_set_tsc = now;
            crate::idt::schedule_delayed_irq(st.gic_intid, 20);
        }
        // Level re-assert if status bits remain unacknowledged past the normal delayed-IRQ window,
        // ensuring lost coalesced INTID 49 edges never stall display/command completion.
        if (st.disp_irq_status != 0 || st.ch_irq_status != 0)
            && now.wrapping_sub(st.last_irq_set_tsc) >= 50_000
        {
            st.last_irq_set_tsc = now;
            return true;
        }
        false
    }
}

/// Read from `AppleParavirtGPU` (`0x3020_0000..0x3021_0000`) or `AppleParavirtIOSurface` (`0x3021_0000..0x3022_0000`).
pub fn mmio_read(full_phys: u64, size: u8) -> u64 {
    let _g = PvGpuGuard::acquire();
    unsafe {
        let st = &mut *core::ptr::addr_of_mut!(STATE);
        if full_phys >= 0x3021_0000 {
            let off = full_phys - 0x3021_0000;
            let val = if (0x1000..0x1080).contains(&off) {
                let idx = ((off - 0x1000) / 8) as usize;
                let raw = st.iosurf_regs[idx];
                if (off & 4) != 0 {
                    raw >> 32
                } else if size <= 4 {
                    raw & 0xFFFF_FFFF
                } else {
                    raw
                }
            } else {
                0
            };
            st.iosurf_log_count += 1;
            if st.iosurf_log_count <= 30 {
                let mut com = SerialPort;
                let _ = writeln!(com, "[pv-iosurf] R off=0x{:x} sz={} -> 0x{:x}", off, size, val);
            }
            return val;
        }

        let off = full_phys - 0x3020_0000;
        let mut unknown = false;
        let val = match off {
            0x1000 => st.fifo_enable as u64,
            0x1004 => st.fifo_size as u64,
            0x1008 => st.fifo_write_ptr as u64,
            0x100c => st.fifo_read_ptr as u64,
            0x1010 => 0x4000,
            0x1014 => {
                let v = st.disp_irq_status as u64;
                st.disp_irq_status = 0;
                v
            }
            0x1018 => {
                let v = st.ch_irq_status as u64;
                st.ch_irq_status = 0;
                v
            }
            0x101c => st.root_page as u64,
            0x102c => 0,
            0x1030 => st.fifo_page as u64,
            0x1034 => st.version as u64,
            0x122c => st.display_ports as u64,
            _ => {
                unknown = true;
                0
            }
        };
        st.gpu_log_count += 1;
        if st.gpu_log_count <= 4 {
            let mut com = SerialPort;
            let _ = writeln!(com, "[pv-gpu] R off=0x{:x} sz={} -> 0x{:x}", off, size, val);
        }
        let _ = unknown;
        val
    }
}

/// Write to `AppleParavirtGPU` (`0x3020_0000..0x3021_0000`) or `AppleParavirtIOSurface` (`0x3021_0000..0x3022_0000`).
pub fn mmio_write(full_phys: u64, size: u8, val: u64) {
    let _g = PvGpuGuard::acquire();
    unsafe {
        let st = &mut *core::ptr::addr_of_mut!(STATE);
        if full_phys >= 0x3021_0000 {
            let off = full_phys - 0x3021_0000;
            if (0x1000..0x1080).contains(&off) {
                let idx = ((off - 0x1000) / 8) as usize;
                if (off & 4) != 0 {
                    st.iosurf_regs[idx] = (st.iosurf_regs[idx] & 0x0000_0000_FFFF_FFFF) | ((val & 0xFFFF_FFFF) << 32);
                } else if size >= 8 {
                    st.iosurf_regs[idx] = val;
                } else {
                    st.iosurf_regs[idx] = (st.iosurf_regs[idx] & 0xFFFF_FFFF_0000_0000) | (val & 0xFFFF_FFFF);
                }
            }
            st.iosurf_log_count += 1;
            if st.iosurf_log_count <= 30 {
                let mut com = SerialPort;
                let _ = writeln!(com, "[pv-iosurf] W off=0x{:x} sz={} val=0x{:x}", off, size, val);
            }
            // IOSurfaceParavirtMapperDevice::do_host_mapping_gated writes cmd_wr to 0x1018
            // and waits on GIC SPI #48 for host completion index at 0x1020!
            let new_wr = st.iosurf_regs[3];
            if (off == 0x1018 || off == 0x101c) && new_wr > st.iosurf_regs[4] {
                let prev_rd = st.iosurf_regs[4];
                st.iosurf_regs[4] = new_wr; // 0x1020 = completed index
                let cmd_ring = st.iosurf_regs[0]; // 0x1000
                let cap = st.iosurf_regs[1].max(1); // 0x1008
                if st.iosurf_log_count <= 30 && valid_guest_phys(cmd_ring) {
                    let idx = prev_rd % cap;
                    let ep = cmd_ring + idx * 16;
                    if valid_guest_phys(ep) {
                        let op = core::ptr::read_volatile(ep as *const u32);
                        let map_id = core::ptr::read_volatile((ep + 4) as *const u32);
                        let desc_pt = st.iosurf_regs[2]; // 0x1010
                        let mut w = 0u32;
                        let mut h = 0u32;
                        let mut fmt = 0u32;
                        let mut spt = 0u64;
                        let pg_idx = (map_id / 32) as usize;
                        let pg_off = ((map_id % 32) as u64) * 512;
                        if pg_idx < 4096 && valid_guest_range(desc_pt, (pg_idx as u64 + 1) * 4) {
                            let pte = core::ptr::read_volatile((desc_pt as *const u32).add(pg_idx));
                            let pg = ((pte >> 2) as u64) << 14;
                            if valid_guest_range(pg + pg_off, 64) {
                                let dp = pg + pg_off;
                                spt = ((core::ptr::read_volatile(dp as *const u32) >> 2) as u64) << 14;
                                fmt = core::ptr::read_volatile((dp + 4) as *const u32);
                                w = (core::ptr::read_volatile((dp + 0x14) as *const u32) >> 8) & 0x00FF_FFFF;
                                h = (core::ptr::read_volatile((dp + 0x18) as *const u32) >> 8) & 0x00FF_FFFF;
                            }
                        }
                        let mut com = SerialPort;
                        let _ = writeln!(
                            com,
                            "[pv-iosurf] CMD #{} op={} map_id={} {}x{} fmt=0x{:08x} spt=0x{:x} -> ack INTID=48",
                            prev_rd, op, map_id, w, h, fmt, spt
                        );
                    }
                }
                crate::idt::schedule_delayed_irq(48, 20);
            }
            return;
        }

        let off = full_phys - 0x3020_0000;
        let is_unknown = !matches!(off, 0x1000 | 0x1004 | 0x1008 | 0x100c | 0x1010 | 0x1014 | 0x1018 | 0x101c | 0x1020 | 0x1028 | 0x102c | 0x1030 | 0x1034 | 0x1200 | 0x1220 | 0x122c);
        st.gpu_log_count += 1;
        if st.gpu_log_count <= 4 {
            let mut com = SerialPort;
            let _ = writeln!(com, "[pv-gpu] W off=0x{:x} sz={} val=0x{:x}", off, size, val);
        }
        let _ = is_unknown;

        match off {
            0x1000 => st.fifo_enable = val as u32,
            0x1004 => {
                if val != 0 {
                    st.fifo_size = val as u32;
                }
            }
            0x1008 => {
                let mut rd = st.fifo_read_ptr;
                let wr = val as u32;
                st.fifo_write_ptr = wr;
                let ring_size = st.fifo_size.max(0x4000);
                let mut last_stamp = 0u32;
                if st.fifo_page != 0 && wr != rd {
                    let fifo_ring_phys = ((st.fifo_page as u64) << 14) + 0x4000;
                    if valid_guest_phys(fifo_ring_phys) {
                        let max_cmds = (ring_size / 12).max(512);
                        let mut count = 0u32;
                        while rd != wr && count < max_cmds {
                            count += 1;
                            let avail = if wr >= rd { wr - rd } else { ring_size - rd + wr };
                            if avail < 12 || avail > ring_size {
                                break;
                            }
                            let w0 = read_fifo_u32(fifo_ring_phys, ring_size, rd);
                            let cmd_len = read_fifo_u32(fifo_ring_phys, ring_size, rd.wrapping_add(4));
                            let signal_stamp = read_fifo_u32(fifo_ring_phys, ring_size, rd.wrapping_add(8));
                            let opid = w0 & 0xffff;
                            let num_barriers = w0 >> 16;
                            let payload_off = 12u32.saturating_add(num_barriers.saturating_mul(8));
                            if cmd_len < 12 || cmd_len > avail || (cmd_len & 3) != 0 {
                                break;
                            }
                            if st.gpu_log_count <= 4 {
                                let words = (cmd_len / 4).min(16);
                                let mut com = SerialPort;
                                let _ = write!(com, "[pv-gpu] FIFO op=0x{:x} (+{}B, b={}):", opid, cmd_len, num_barriers);
                                for i in 0..words {
                                    let _ = write!(com, " {:08x}", read_fifo_u32(fifo_ring_phys, ring_size, rd.wrapping_add(i * 4)));
                                }
                                let _ = writeln!(com);
                            }
                            if opid == 0x38 && cmd_len >= payload_off + 16 {
                                st.stamp_page = read_fifo_u32(fifo_ring_phys, ring_size, rd.wrapping_add(payload_off + 12));
                            } else if opid == 0x30 && cmd_len >= payload_off + 4 {
                                // EnableChannel(ch): clear hdr->status from 0xffff_ffff to 0 so isChannelEnabled() returns true!
                                let ch_id = read_fifo_u32(fifo_ring_phys, ring_size, rd.wrapping_add(payload_off));
                                if ch_id >= 1 && st.root_page != 0 {
                                    let root_phys = (st.root_page as u64) << 14;
                                    let hdr_status = root_phys + 0x400 + ((ch_id - 1) as u64) * 20 + 0x08;
                                    if valid_guest_phys(hdr_status) {
                                        core::ptr::write_volatile(hdr_status as *mut u32, 0);
                                    }
                                }
                            } else if opid == 0x3a && cmd_len >= payload_off + 12 {
                                // AppleParavirtGPU::setupDeviceInfo -> parseDeviceInfo expects (key: u32, val: u32) pairs ending with key=0.
                                // Key definitions verified directly from AppleParavirtGPUMetalIOGPUFamily AppleParavirtDevice methods.
                                let dest_pg = read_fifo_u32(fifo_ring_phys, ring_size, rd.wrapping_add(payload_off + 8));
                                let dest_phys = (dest_pg as u64) << 14;
                                if valid_guest_phys(dest_phys) {
                                    let pairs: [(u32, u32); 40] = [
                                        (0x01, 4),           // MSAASamples (max sample count: supportsSampleCount:1/2/4!)
                                        (0x02, 0),           // D24S8Supported (Apple Silicon = 0)
                                        (0x03, 1024),        // MaxThreadsPerThreadgroupW
                                        (0x04, 1024),        // MaxThreadsPerThreadgroupH
                                        (0x05, 1024),        // MaxThreadsPerThreadgroupD
                                        (0x06, 32768),       // MaxThreadgroupMemoryLength
                                        (0x07, 1),           // IsFramebufferReadSupported
                                        (0x08, 0),           // IsRGB10A2GammaSupported (0 -> prefer standard 32-bit BGRA8888)
                                        (0x09, 1),           // SupportsNativeHardwareFP16
                                        (0x0b, 0x1F),        // PrimtiveTypeSupport (bits 0..4)
                                        (0x0c, 1),           // SupportsMultiplaneTextures
                                        (0x0d, 64),          // LinearTextureAlignment
                                        (0x0e, 1),           // HeapBuffers
                                        (0x0f, 256),         // HeapBufferAlignment
                                        (0x10, 1),           // HeapTextures
                                        (0x11, 1),           // BufferFromIOSurface
                                        (0x12, 0x0002_0007), // MaxMetalShaderVersion = 2.7
                                        (0x13, 1),           // SupportsSharedTextures
                                        (0x14, 2),           // MaxVertexAmplificationCount
                                        (0x15, 1),           // SupportsProgrammableSamplePositions
                                        (0x16, 1),           // RasterizationRateLayerCount
                                        (0x17, 1),           // TileShaders
                                        (0x18, 1),           // ImageBlocks
                                        (0x19, 1),           // RasterOrderGroups
                                        (0x1a, 1),           // MemoryOrderAtomics
                                        (0x1b, 1),           // LargeMRT
                                        (0x1c, 0x7),         // SupportFlags2023 (Apple5 | DynAttrStride | Tex2DMSArray)
                                        (0x1d, 1024),        // MaxTotalComputeThreadsPerThreadgroup
                                        (0x1e, 32768),       // MaxComputeLocalMemorySizes
                                        (0x1f, 32768),       // MaxComputeThreadgroupMemory
                                        (0x20, 16),          // MaxComputeThreadgroupMemoryAlignmentBytes
                                        (0x21, 0xFFC),       // SupportFlags2024 (all except LargeUser/KernelTasks)
                                        (0x22, 8),           // GpuCoreCount
                                        (0x23, 2048),        // MaxTextureLayers
                                        (0x24, 64),          // MaxPredicatedNestingDepth
                                        (0x25, 1007),        // HostGPUFamily = MTLGPUFamilyApple7 (0x3ef)
                                        (0x26, 2),           // ArgumentBuffersTier (Tier 2)
                                        (0x27, 96),          // ArgumentBuffersMaxSamplerCount
                                        (0x28, 64),          // MinimumLinearTextureAlignment
                                        (0x00, 0),           // terminator
                                    ];
                                    for (idx, &(k, v)) in pairs.iter().enumerate() {
                                        let p = (dest_phys + (idx as u64) * 8) as *mut u32;
                                        core::ptr::write_volatile(p, k);
                                        core::ptr::write_volatile(p.add(1), v);
                                    }
                                    let _ = writeln!(SerialPort, "[pv-gpu] Populated DeviceInfo @ 0x{:x} ({} keys, MSAA=4/Apple7/v2.7)", dest_phys, pairs.len() - 1);
                                    crate::intel_xe::log_summary();
                                    crate::virtio_input::log_summary();
                                }
                            }
                            if signal_stamp != 0 {
                                last_stamp = signal_stamp;
                            }
                            rd = (rd + cmd_len) % ring_size;
                        }
                    }
                }
                if st.fifo_page != 0 && last_stamp != 0 {
                    // Channel 0 (ROOT FIFO) always uses stamp index 0
                    let stamp_phys = (st.fifo_page as u64) << 14;
                    if valid_guest_phys(stamp_phys) {
                        core::ptr::write_volatile(stamp_phys as *mut u32, last_stamp);
                    }
                }
                st.ch_irq_status |= 1;
                st.last_irq_set_tsc = rdtsc_now();
                crate::idt::schedule_delayed_irq(st.gic_intid, 50);
                // Advance read pointer only to the descriptors actually consumed (H9 fix)
                st.fifo_read_ptr = rd;
            }
            0x101c => st.root_page = val as u32,
            0x1020 => {
                let ch = val as u32;
                if (1..=64).contains(&ch) && st.root_page != 0 {
                    let root_phys = (st.root_page as u64) << 14;
                    let hdr = root_phys.saturating_add(0x400 + ((ch - 1) as u64) * 20);
                    if valid_guest_range(hdr, 20) {
                        let wr = core::ptr::read_volatile(hdr as *const u32);
                        let mut rd = core::ptr::read_volatile((hdr + 4) as *const u32);
                        let pt_pg = core::ptr::read_volatile((hdr + 0x10) as *const u32);
                        let pt_phys = (pt_pg as u64) << 14;
                        let mut last_stamp = 0u32;
                        let mut saw_swap = false;
                        if valid_guest_range(pt_phys, 1024) && wr != rd {
                            // `[hdr + 0x0c]` is `ch_id` (not page count); derive actual ring page count
                            // from the contiguous non-zero 16 KiB PFN entries in `pt_phys`.
                            let mut num_pages = 0u32;
                            while num_pages < 256 {
                                let pfn = core::ptr::read_volatile((pt_phys as *const u32).add(num_pages as usize));
                                if pfn == 0 {
                                    break;
                                }
                                num_pages += 1;
                            }
                            let ring_size = if num_pages > 0 { num_pages << 14 } else { 0x40000 };
                            let max_cmds = (ring_size / 12).max(512);
                            let mut count = 0u32;
                            let modular = wr < ring_size && rd < ring_size;
                            while rd != wr && count < max_cmds {
                                count += 1;
                                let avail = if modular && wr < rd {
                                    ring_size - rd + wr
                                } else {
                                    wr.wrapping_sub(rd)
                                };
                                if avail < 12 || avail > ring_size {
                                    break;
                                }
                                let w0 = read_vch_u32(pt_phys, ring_size, rd);
                                let cmd_len = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(4));
                                let signal_stamp = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(8));
                                let opid = w0 & 0xffff;
                                let num_barriers = w0 >> 16;
                                let payload_off = 12u32.saturating_add(num_barriers.saturating_mul(8));
                                if cmd_len < 12 || cmd_len > avail || (cmd_len & 3) != 0 {
                                    break;
                                }
                                st.vch_log_count += 1;
                                if st.vch_log_count <= 40 || (ch == 4 && opid != 8) {
                                    let words = (cmd_len / 4).min(16);
                                    let mut com = SerialPort;
                                    let _ = write!(com, "[pv-gpu] VCh {} op=0x{:x} (+{}B, b={}):", ch, opid, cmd_len, num_barriers);
                                    for i in 0..words {
                                        let _ = write!(com, " {:08x}", read_vch_u32(pt_phys, ring_size, rd.wrapping_add(i * 4)));
                                    }
                                    let _ = writeln!(com);
                                }
                                if ch == 2 || ch == 3 || ch == 12 {
                                    st.vch2_seen = true;
                                }
                                // VCh 3 op 0x38: AppleParavirtTask::defineHostTask(task_id<<1, addr_space_size: u64, root_pt_pfn)
                                if ch == 3 && opid == 0x38 && cmd_len >= payload_off + 16 {
                                    let tid = (read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off)) >> 1) as usize;
                                    let root_pfn = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off + 12));
                                    if tid < MAX_TASKS {
                                        st.task_pt_root[tid] = (root_pfn as u64) << 14;
                                        st.task_pt_depth[tid] = 3; // AppleParavirtPageTable uses 3-level 12+12+12 PT (r0 -> lvl1 -> lvl2 -> leaf)
                                    }
                                }
                                // VCh 2 op 0x44: setResourceHeap(task_id, table_gpu_va: u64, heap_gpu_va: u64, table_size, heap_size)
                                if ch == 2 && opid == 0x44 && cmd_len >= payload_off + 20 {
                                    let tid = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off)) as usize;
                                    let tbl_lo = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off + 4)) as u64;
                                    let tbl_hi = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off + 8)) as u64;
                                    let heap_lo = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off + 12)) as u64;
                                    let heap_hi = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off + 16)) as u64;
                                    if tid < MAX_TASKS {
                                        st.task_res_table[tid] = tbl_lo | (tbl_hi << 32);
                                        st.task_res_heap[tid] = heap_lo | (heap_hi << 32);
                                    }
                                }
                                // VCh 1 op 0x43: ExecIndirect3 — execute serialized Metal Blit/Render commands on CPU!
                                if ch == 1 && opid == 0x43 && cmd_len >= payload_off + 28 {
                                    let tid = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off)) as usize;
                                    let num_res = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off + 4));
                                    let cmd_off = payload_off.saturating_add(12).saturating_add(num_res.saturating_mul(8));
                                    if tid < MAX_TASKS && cmd_len >= cmd_off + 16 {
                                        let gpu_va = (read_vch_u32(pt_phys, ring_size, rd.wrapping_add(cmd_off)) as u64)
                                            | ((read_vch_u32(pt_phys, ring_size, rd.wrapping_add(cmd_off + 4)) as u64) << 32);
                                        let csz = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(cmd_off + 8));
                                        crate::metal_sw::exec_indirect(
                                            st.task_pt_root[tid],
                                            st.task_pt_depth[tid],
                                            st.task_res_table[tid],
                                            st.iosurf_regs[2],
                                            gpu_va,
                                            csz,
                                        );
                                    }
                                }
                                // VCh 4 cmd 1: MapDisplaySharedState(port, shared_page)
                                if ch == 4 && opid == 1 && cmd_len >= payload_off + 8 {
                                    let port = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off));
                                    let shared_pg = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off + 4));
                                    let shared_phys = (shared_pg as u64) << 14;
                                    if valid_guest_phys(shared_phys) {
                                        st.shared_state_phys = shared_phys;
                                        core::ptr::write_volatile(shared_phys as *mut u32, 1); // display id/serial
                                        let name = b"SilicaDisplay\0"; // 14 bytes (+0x04..+0x12), before port at +0x12
                                        for (i, &b) in name.iter().enumerate() {
                                            core::ptr::write_volatile((shared_phys + 0x04 + i as u64) as *mut u8, b);
                                        }
                                        let (disp_w, disp_h, disp_scale) = crate::fb::preferred_guest_mode();
                                        let phys_w_mm: u16 = 345;
                                        let phys_h_mm: u16 = ((345u32 * disp_h as u32) / (disp_w as u32).max(1)).clamp(120, 400) as u16;
                                        core::ptr::write_volatile((shared_phys + 0x12) as *mut u16, port as u16); // fSharedState->port == fPort
                                        core::ptr::write_volatile((shared_phys + 0x14) as *mut u16, phys_w_mm); // physical width (mm)
                                        core::ptr::write_volatile((shared_phys + 0x16) as *mut u16, phys_h_mm); // physical height (mm)
                                        core::ptr::write_volatile((shared_phys + 0x24) as *mut u32, (phys_w_mm as f32).to_bits()); // dot pitch phys width
                                        core::ptr::write_volatile((shared_phys + 0x4c) as *mut u16, 0); // originX = 0
                                        core::ptr::write_volatile((shared_phys + 0x4e) as *mut u16, 0); // originY = 0
                                        core::ptr::write_volatile((shared_phys + 0x50) as *mut u8, 1); // scaleFactor = 1
                                        core::ptr::write_volatile((shared_phys + 0x58) as *mut u64, 1); // configEpoch = 1
                                        core::ptr::write_volatile((shared_phys + 0x60) as *mut u32, 1); // online = 1
                                        core::ptr::write_volatile((shared_phys + 0x70) as *mut u32, 0.0f32.to_bits()); // min_luminance
                                        core::ptr::write_volatile((shared_phys + 0x74) as *mut u32, 250.0f32.to_bits()); // max_sdr_luminance
                                        core::ptr::write_volatile((shared_phys + 0x78) as *mut u32, 250.0f32.to_bits()); // max_edr_luminance
                                        core::ptr::write_volatile((shared_phys + 0x200) as *mut u32, 1); // hotplug_seq = 1
                                        core::ptr::write_volatile((shared_phys + 0x208) as *mut u16, 1); // mode_count = 1
                                        core::ptr::write_volatile((shared_phys + 0x210) as *mut u16, disp_w); // width (matches real GOP!)
                                        core::ptr::write_volatile((shared_phys + 0x212) as *mut u16, disp_h); // height (matches real GOP!)
                                        let _ = writeln!(
                                            SerialPort,
                                            "[pv-gpu] Display[0] mode={}x{} (GOP scale={}x)",
                                            disp_w, disp_h, disp_scale
                                        );
                                        core::ptr::write_volatile((shared_phys + 0x214) as *mut u32, 60 << 16); // refresh rate = 60.0 Hz in 16.16 fixed-point
                                        core::ptr::write_volatile((shared_phys + 0x218) as *mut u8, 0x1); // valid SDR (8-bit sRGB)
                                        // sRGB CIE xy chromaticities (red, green, blue, white)
                                        let primaries: [f32; 8] = [0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290];
                                        for (i, &f) in primaries.iter().enumerate() {
                                            core::ptr::write_volatile((shared_phys + 0x2c + (i as u64) * 4) as *mut u32, f.to_bits());
                                        }
                                        core::ptr::write_volatile((shared_phys + 0x100) as *mut u32, 0x4); // event bit 2
                                    }
                                }
                                // VCh 4 cmd 9: do_power_state_change_gated(port, power_on)
                                if ch == 4 && opid == 9 && cmd_len >= payload_off + 8 {
                                    let power = (read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off + 4)) & 0xff) != 0;
                                    st.display_powered = power;
                                    let _ = writeln!(SerialPort, "[pv-gpu] Display[0] power={}", power);
                                }
                                // VCh 4 cmd 8: program_hardware_swap_gated -> blit IOSurface to GOP framebuffer
                                // Payload layout (from 0xfffffe0008cca3d8): +0x00=port, +0x04=swap_id, +0x08=mapping_id(u64)
                                // IOSurfaceDeviceDescriptor layout (from populate_descriptor @ 0xfffffe0008ce8544 & wire_mapping @ 0xfffffe0008ce5390):
                                //   +0x00: pt_pte = (surf_pt_pfn_16k << 2) | pt_type (1=1-level, 3=2-level)
                                //   +0x04: pixel_format FourCC (e.g. 'BGRA'=0x42475241 or 'b3a8'=0x62336138)
                                //   +0x08: base_offset (u32)
                                //   +0x10: alloc_size (u32)
                                //   +0x14: (width << 8) | elem_w_enc
                                //   +0x18: (height << 8) | elem_h_enc
                                //   +0x1c: bytes_per_row (u32)
                                //   +0x20: bytes_per_element (u16)
                                //   +0x24: plane_count (u8)
                                if ch == 4 && opid == 8 && cmd_len >= payload_off + 16 {
                                    saw_swap = true;
                                    let p0 = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off));
                                    let p1 = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off + 4));
                                    let p2 = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off + 8));
                                    let p3 = read_vch_u32(pt_phys, ring_size, rd.wrapping_add(payload_off + 12));
                                    let mapping_id = (p2 as u64) | ((p3 as u64) << 32);
                                    let desc_pt = st.iosurf_regs[2]; // 0x1010 = descriptor page table
                                    st.swap_count += 1;
                                    SWAP_COUNT.store(st.swap_count, Ordering::Relaxed);
                                    // Each v1 IOSurfaceDeviceDescriptor is 512 bytes (32 per 16 KiB page)
                                    let desc_pg_idx = (mapping_id / 32) as usize;
                                    let desc_pg_off = (mapping_id % 32) * 512;
                                    let mut w = 0usize;
                                    let mut h = 0usize;
                                    let mut stride = 0usize;
                                    let mut pixfmt = 0u32;
                                    let mut desc_phys = 0u64;
                                    let mut surf_pt_phys = 0u64;
                                    let mut pt_is_2level = false;
                                    let mut base_offset = 0usize;
                                    if desc_pg_idx < 4096 && valid_guest_range(desc_pt, (desc_pg_idx as u64 + 1) * 4) {
                                        let pte = core::ptr::read_volatile((desc_pt as *const u32).add(desc_pg_idx));
                                        let pg = ((pte >> 2) as u64) << 14;
                                        if valid_guest_range(pg + desc_pg_off, 512) {
                                            desc_phys = pg + desc_pg_off;
                                            let pt_pte = core::ptr::read_volatile(desc_phys as *const u32);
                                            pt_is_2level = (pt_pte & 3) == 3;
                                            surf_pt_phys = ((pt_pte >> 2) as u64) << 14;
                                            pixfmt = core::ptr::read_volatile((desc_phys + 0x04) as *const u32);
                                            base_offset = core::ptr::read_volatile((desc_phys + 0x08) as *const u32) as usize;
                                            let w_field = core::ptr::read_volatile((desc_phys + 0x14) as *const u32);
                                            let h_field = core::ptr::read_volatile((desc_phys + 0x18) as *const u32);
                                            w = (((w_field >> 8) & 0x00FF_FFFF) as usize).min(4096);
                                            h = (((h_field >> 8) & 0x00FF_FFFF) as usize).min(4096);
                                            let bpp = crate::metal_sw::bpp_for_fourcc(pixfmt).max(4);
                                            let raw_bpr = core::ptr::read_volatile((desc_phys + 0x1c) as *const u32) as usize;
                                            stride = if (raw_bpr & 3) == 0 && raw_bpr >= w * bpp && raw_bpr <= 65536 {
                                                raw_bpr
                                            } else {
                                                w * bpp
                                            };
                                        }
                                    }
                                    let (nz, cpx) = if valid_guest_phys(surf_pt_phys) && w > 0 && h > 0 && stride >= w * 4 {
                                        crate::fb::blit_bgra_paged_ex(
                                            surf_pt_phys,
                                            pt_is_2level,
                                            base_offset,
                                            w,
                                            h,
                                            stride,
                                            pixfmt,
                                        )
                                    } else {
                                        (0, 0)
                                    };
                                    let nz_changed = nz.abs_diff(st.last_swap_nz) >= 500;
                                    st.last_swap_nz = nz;
                                    st.last_swap_fmt = pixfmt;
                                    LAST_SWAP_FMT.store(pixfmt, Ordering::Relaxed);
                                    if nz >= 20_000 {
                                        st.gui_windows_seen = true;
                                        GUI_WINDOWS_SEEN.store(true, Ordering::Release);
                                    }
                                    if st.swap_count <= 20 || st.swap_count % 120 == 0 || nz_changed {
                                        let mut com = SerialPort;
                                        let _ = write!(
                                            com,
                                            "[pv-gpu] SWAP #{} port={} swap_id={} map_id={} {}x{} stride={} fmt=0x{:08x} off=0x{:x} l2={} desc=0x{:x} spt=0x{:x} nz={} cpx=0x{:08x}",
                                            st.swap_count, p0, p1, mapping_id, w, h, stride, pixfmt, base_offset, u8::from(pt_is_2level), desc_phys, surf_pt_phys, nz, cpx
                                        );
                                        if st.swap_count <= 3 && valid_guest_phys(desc_phys) {
                                            let _ = write!(com, " d=");
                                            for i in 0..12u64 {
                                                let _ = write!(com, "{:08x} ", core::ptr::read_volatile((desc_phys + i * 4) as *const u32));
                                            }
                                        }
                                        let _ = writeln!(com);
                                    }
                                }
                                if signal_stamp != 0 {
                                    last_stamp = signal_stamp;
                                }
                                rd = if modular {
                                    rd.wrapping_add(cmd_len) % ring_size
                                } else {
                                    rd.wrapping_add(cmd_len)
                                };
                            }
                        }
                        core::ptr::write_volatile((hdr + 4) as *mut u32, rd);
                        let mut defer_irq = false;
                        if st.fifo_page != 0 && last_stamp != 0 {
                            let now = rdtsc_now();
                            if ch == 4 && saw_swap && st.last_swap_tsc != 0 && now.wrapping_sub(st.last_swap_tsc) < vsync_interval(st) {
                                // Back-to-back SWAP: hold completion stamp until the next VSync tick
                                st.pending_vch4_stamp = last_stamp;
                                defer_irq = true;
                            } else {
                                if ch == 4 {
                                    st.pending_vch4_stamp = 0;
                                    if saw_swap {
                                        st.last_swap_tsc = now;
                                    }
                                }
                                // Virtual channel `ch` ONLY updates stamp slot `ch` (never clobber channel 0!)
                                let stamp_phys_ch = ((st.fifo_page as u64) << 14) + (ch as u64) * 4;
                                if valid_guest_phys(stamp_phys_ch) {
                                    core::ptr::write_volatile(stamp_phys_ch as *mut u32, last_stamp);
                                }
                            }
                        }
                        if !defer_irq {
                            st.ch_irq_status |= 1u32.wrapping_shl(ch.min(31));
                            st.last_irq_set_tsc = rdtsc_now();
                            crate::idt::schedule_delayed_irq(st.gic_intid, 50);
                        }
                    } else {
                        st.ch_irq_status |= 1u32.wrapping_shl(ch.min(31));
                        st.last_irq_set_tsc = rdtsc_now();
                        crate::idt::schedule_delayed_irq(st.gic_intid, 50);
                    }
                } else {
                    st.ch_irq_status |= 1u32.wrapping_shl(ch.min(31));
                    st.last_irq_set_tsc = rdtsc_now();
                    crate::idt::schedule_delayed_irq(st.gic_intid, 50);
                }
            }
            0x1220 => {
                // Display[port] doorbell (cursor position/visibility update in SharedState)
                st.cursor_bell_logs += 1;
                if st.cursor_bell_logs <= 8 {
                    let mut com = SerialPort;
                    let _ = writeln!(com, "[pv-gpu] HW cursor doorbell 0x1220 val={:#x} shared={:#x}", val, st.shared_state_phys);
                }
            }
            0x1030 => st.fifo_page = val as u32,
            0x1034 => st.version = val as u32,
            _ => {}
        }
    }
}
