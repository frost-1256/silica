//! Bare-metal x86_64 COM1 (0x3F8) serial driver.

use core::arch::asm;
use core::fmt;

const COM1: u16 = 0x3F8;

#[inline]
unsafe fn outb(port: u16, val: u8) {
    unsafe {
        asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags));
    }
}

#[inline]
unsafe fn inb(port: u16) -> u8 {
    let val: u8;
    unsafe {
        asm!("in al, dx", in("dx") port, out("al") val, options(nomem, nostack, preserves_flags));
    }
    val
}

pub struct SerialPort;

use core::sync::atomic::{AtomicBool, Ordering};

static SERIAL_LOCK: AtomicBool = AtomicBool::new(false);
static SERIAL_PRESENT: AtomicBool = AtomicBool::new(true);

impl SerialPort {
    pub fn init(&mut self) {
        unsafe {
            // Probe 16550A scratchpad register (COM1 + 7) so modern PCs with no physical
            // UART never waste 100k PIO spins per printed byte.
            outb(COM1 + 7, 0x5A);
            let r1 = inb(COM1 + 7);
            outb(COM1 + 7, 0xA5);
            let r2 = inb(COM1 + 7);
            let lsr = inb(COM1 + 5);
            let present = (r1 == 0x5A && r2 == 0xA5) || (lsr != 0x00 && lsr != 0xFF);
            SERIAL_PRESENT.store(present, Ordering::Release);
            if !present {
                return;
            }
            outb(COM1 + 1, 0x00); // Disable interrupts
            outb(COM1 + 3, 0x80); // Enable DLAB
            outb(COM1 + 0, 0x01); // 115200 baud (divisor 1)
            outb(COM1 + 1, 0x00);
            outb(COM1 + 3, 0x03); // 8N1
            outb(COM1 + 2, 0xC7); // Enable FIFO
            outb(COM1 + 4, 0x0B); // IRQs enabled, RTS/DSR set
        }
    }

    #[inline]
    fn write_byte_raw(&self, byte: u8) {
        if SERIAL_PRESENT.load(Ordering::Relaxed) {
            unsafe {
                // Bounded poll so flaky UARTs never hang boot
                for _ in 0..10_000u32 {
                    if (inb(COM1 + 5) & 0x20) != 0 {
                        break;
                    }
                    core::hint::spin_loop();
                }
                outb(COM1, byte);
            }
        }
        crate::fb::write_byte(byte);
    }

    pub fn write_byte(&self, byte: u8) {
        while SERIAL_LOCK
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        self.write_byte_raw(byte);
        SERIAL_LOCK.store(false, Ordering::Release);
    }

    /// Non-blocking read of one byte from PC COM1 (0x3F8) if Data Ready (LSR bit 0) is set.
    pub fn try_read_byte(&self) -> Option<u8> {
        if !SERIAL_PRESENT.load(Ordering::Relaxed) {
            return None;
        }
        unsafe {
            let lsr = inb(COM1 + 5);
            if lsr != 0xFF && (lsr & 0x01) != 0 {
                Some(inb(COM1))
            } else {
                None
            }
        }
    }
}

impl fmt::Write for SerialPort {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        while SERIAL_LOCK
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        for b in s.bytes() {
            if b == b'\n' {
                self.write_byte_raw(b'\r');
            }
            self.write_byte_raw(b);
        }
        SERIAL_LOCK.store(false, Ordering::Release);
        Ok(())
    }
}
