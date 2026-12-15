//! PCI/HDA identity and short DMA-write probe for the M3.3 virtual sound controller.
use super::Serial;
use core::{arch::asm, fmt::Write, ptr, sync::atomic::{compiler_fence, Ordering}};

#[repr(C)]
#[derive(Clone, Copy)]
struct BdlEntry { address: u64, length: u32, flags: u32 }

#[repr(C, align(128))]
struct AlignedBdl([BdlEntry; 8]);
#[repr(C, align(128))]
struct AlignedPcm([u8; DMA_BYTES]);

const DMA_BYTES: usize = 131_072;
const BDL_BYTES: u32 = 16_384;

static mut BDL: AlignedBdl = AlignedBdl([BdlEntry { address: 0, length: 0, flags: 0 }; 8]);
static mut PCM: AlignedPcm = AlignedPcm([0; DMA_BYTES]);

#[derive(Clone, Copy)]
struct AudioDevice {
    base: u64,
    converter: u8,
    mixer: Option<u8>,
    pin: u8,
    rate: aios::audio::HdaCaptureRate,
    cursor: Option<aios::audio::DmaReadCursor>,
}

#[derive(Clone, Copy)]
pub(super) struct CaptureStats { pub peak: u16, pub nonzero_samples: u32 }

static mut DEVICE: Option<AudioDevice> = None;

fn route(codec_vendor: u32) -> Option<(u8, Option<u8>, u8)> {
    match codec_vendor {
        0x1af4_0032 => Some((4, None, 5)),
        0x15ad_1975 => Some((7, Some(36), 24)),
        _ => None,
    }
}

fn config(bus: u8, device: u8, function: u8, register: u8) -> u32 {
    let address = 0x8000_0000u32
        | (u32::from(bus) << 16)
        | (u32::from(device) << 11)
        | (u32::from(function) << 8)
        | u32::from(register & 0xfc);
    let value: u32;
    // SAFETY: ring 0 owns the standard PCI configuration I/O ports during probe.
    unsafe {
        asm!("out dx, eax", in("dx") 0xcf8u16, in("eax") address,
            options(nomem, nostack, preserves_flags));
        asm!("in eax, dx", in("dx") 0xcfcu16, out("eax") value,
            options(nomem, nostack, preserves_flags));
    }
    value
}

fn write_config(bus: u8, device: u8, function: u8, register: u8, value: u32) {
    let address = 0x8000_0000u32
        | (u32::from(bus) << 16)
        | (u32::from(device) << 11)
        | (u32::from(function) << 8)
        | u32::from(register & 0xfc);
    // SAFETY: the guest kernel owns the probed PCI function after firmware exit.
    unsafe {
        asm!("out dx, eax", in("dx") 0xcf8u16, in("eax") address,
            options(nomem, nostack, preserves_flags));
        asm!("out dx, eax", in("dx") 0xcfcu16, in("eax") value,
            options(nomem, nostack, preserves_flags));
    }
}

pub(super) fn mmio_huge_page() -> Option<u64> {
    for bus in 0..=255u8 {
        for device in 0..32u8 {
            for function in 0..8u8 {
                let identity = config(bus, device, function, 0);
                if identity & 0xffff == 0xffff { continue; }
                let class = config(bus, device, function, 8);
                if class >> 16 & 0xffff != 0x0403 { continue; }
                let bar0 = config(bus, device, function, 0x10);
                if bar0 & 1 != 0 { continue; }
                let high = if bar0 & 0x6 == 0x4 {
                    u64::from(config(bus, device, function, 0x14)) << 32
                } else { 0 };
                let base = high | u64::from(bar0 & !0xf);
                if let Ok(page) = aios::audio::hda_mmio_huge_page(base) { return Some(page); }
            }
        }
    }
    None
}

fn mmio16(base: u64, offset: u64) -> u16 {
    // SAFETY: caller validated the HDA BAR lies in the kernel MMIO identity map.
    unsafe { ptr::read_volatile((base + offset) as *const u16) }
}

fn mmio8(base: u64, offset: u64) -> u8 {
    // SAFETY: caller validated the HDA BAR lies in the kernel MMIO identity map.
    unsafe { ptr::read_volatile((base + offset) as *const u8) }
}

fn mmio32(base: u64, offset: u64) -> u32 {
    // SAFETY: caller validated the HDA BAR lies in the kernel MMIO identity map.
    unsafe { ptr::read_volatile((base + offset) as *const u32) }
}

fn write16(base: u64, offset: u64, value: u16) {
    // SAFETY: caller validated the HDA BAR; these are standard immediate-command registers.
    unsafe { ptr::write_volatile((base + offset) as *mut u16, value) }
}

fn write8(base: u64, offset: u64, value: u8) {
    // SAFETY: caller validated the HDA BAR; these are controller ring-control registers.
    unsafe { ptr::write_volatile((base + offset) as *mut u8, value) }
}

fn write32(base: u64, offset: u64, value: u32) {
    // SAFETY: caller validated the HDA BAR; these are standard immediate-command registers.
    unsafe { ptr::write_volatile((base + offset) as *mut u32, value) }
}

fn command(base: u64, word: u32) -> Option<u32> {
    if mmio8(base, 0x4c) & 0x02 != 0 { return None; }
    for _ in 0..100_000 {
        if mmio16(base, 0x68) & 1 == 0 { break; }
        core::hint::spin_loop();
    }
    if mmio16(base, 0x68) & 1 != 0 { return None; }
    write16(base, 0x68, 0x02);
    write32(base, 0x60, word);
    write16(base, 0x68, 0x01);
    for _ in 0..100_000 {
        if mmio16(base, 0x68) & 0x03 == 0x02 {
            let response = mmio32(base, 0x64);
            write16(base, 0x68, 0x02);
            return Some(response);
        }
        core::hint::spin_loop();
    }
    None
}

fn verb(base: u64, node: u8, code: u16, payload: u8) -> Option<u32> {
    command(base, (u32::from(node) << 20) | (u32::from(code) << 8) | u32::from(payload))
}

fn verb16(base: u64, node: u8, code: u8, payload: u16) -> Option<u32> {
    command(base, (u32::from(node) << 20) | (u32::from(code) << 16) | u32::from(payload))
}

fn parameter(base: u64, node: u8, id: u8) -> Option<u32> {
    verb(base, node, 0xf00, id)
}

fn probe_dma(base: u64, codec_vendor: u32, bus: u8, device: u8, function: u8) {
    let Some((converter, mixer, pin)) = route(codec_vendor) else { return; };
    let Some(rates) = parameter(base, converter, 0x0a) else { return; };
    let Ok(rate) = aios::audio::select_capture_rate(rates) else { return; };
    let format = rate.stream_format();
    let bdl_address = ptr::addr_of_mut!(BDL) as u64;
    let pcm_address = ptr::addr_of_mut!(PCM) as u64;
    let Ok(layout) = aios::audio::HdaDmaLayout::new(bdl_address, pcm_address, 8, BDL_BYTES) else {
        let _ = writeln!(Serial, "AIOS M33 AUDIO DMA INVALID ADDRESS");
        return;
    };
    for index in 0..DMA_BYTES {
        // SAFETY: the stopped DMA engine does not own the buffer yet.
        unsafe { ptr::write_volatile((pcm_address as *mut u8).add(index), 0xa5); }
    }
    let pci_command = config(bus, device, function, 4);
    write_config(bus, device, function, 4, pci_command | 0x06);
    for index in 0..8usize {
        let entry = BdlEntry {
            address: layout.descriptor_address(index as u16).unwrap(),
            length: layout.bytes_per_entry(), flags: 0,
        };
        // SAFETY: stream is stopped and only this boot-time probe owns BDL.
        unsafe { ptr::write_volatile(ptr::addr_of_mut!(BDL.0[index]), entry); }
    }
    compiler_fence(Ordering::SeqCst);
    // Reset input stream descriptor zero and wait for both transitions.
    write8(base, 0x80, 1);
    for _ in 0..100_000 { if mmio8(base, 0x80) & 1 != 0 { break; } }
    if mmio8(base, 0x80) & 1 == 0 { return; }
    write8(base, 0x80, 0);
    for _ in 0..100_000 { if mmio8(base, 0x80) & 1 == 0 { break; } }
    if mmio8(base, 0x80) & 1 != 0 { return; }
    write32(base, 0x98, layout.bdl_address() as u32);
    write32(base, 0x9c, (layout.bdl_address() >> 32) as u32);
    write32(base, 0x88, layout.cyclic_bytes());
    write16(base, 0x8c, layout.last_valid_index());
    write16(base, 0x92, format);
    write8(base, 0x82, 0x10); // stream tag 1
    let _ = verb(base, 1, 0x705, 0); // function group D0
    let _ = verb(base, pin, 0x705, 0); // pin D0
    if let Some(mixer) = mixer { let _ = verb(base, mixer, 0x705, 0); }
    let _ = verb(base, converter, 0x705, 0); // converter D0
    let _ = verb(base, pin, 0x707, 0x20); // input enable
    let _ = verb16(base, converter, 0x2, format);
    let _ = verb(base, converter, 0x706, 0x10); // stream 1, channel 0
    compiler_fence(Ordering::SeqCst);
    let before = mmio32(base, 0x84);
    write8(base, 0x80, 0x02); // RUN, no IRQ enabled
    let mut after = before;
    for _ in 0..20_000_000 {
        after = mmio32(base, 0x84);
        if after != before { break; }
        core::hint::spin_loop();
    }
    let status = mmio8(base, 0x83);
    write8(base, 0x80, 0);
    let _ = verb(base, converter, 0x706, 0);
    compiler_fence(Ordering::SeqCst);
    let mut overwritten = 0usize;
    for index in 0..(after as usize).min(4096) {
        // SAFETY: DMA has stopped; compare against the pre-capture sentinel.
        if unsafe { ptr::read_volatile((pcm_address as *const u8).add(index)) } != 0xa5 {
            overwritten += 1;
        }
    }
    let _ = writeln!(Serial,
        "AIOS M33 AUDIO DMA PROBE format={format:#06x} bdl={bdl_address:#x} pcm={pcm_address:#x} before={before} after={after} status={status:#04x} overwritten={overwritten}");
}

/// Start the previously identified virtual input stream. Called only from the
/// Workbench audio syscall on the single-CPU kernel trap path.
pub(super) fn start() -> Result<aios::audio::HdaCaptureRate, aios::audio::AudioError> {
    use aios::audio::{AudioError, DmaReadCursor, HdaDmaLayout};
    // SAFETY: AIOS is single CPU and trap handlers do not nest the audio API.
    let Some(mut device) = (unsafe { ptr::addr_of!(DEVICE).read() }) else {
        return Err(AudioError::UnsupportedFormat);
    };
    if device.cursor.is_some() { return Err(AudioError::AlreadyRecording); }
    let bdl_address = ptr::addr_of_mut!(BDL) as u64;
    let pcm_address = ptr::addr_of_mut!(PCM) as u64;
    let layout = HdaDmaLayout::new(bdl_address, pcm_address, 8, BDL_BYTES)?;
    let base = device.base;
    write8(base, 0x80, 0);
    write8(base, 0x80, 1);
    for _ in 0..100_000 { if mmio8(base, 0x80) & 1 != 0 { break; } }
    if mmio8(base, 0x80) & 1 == 0 { return Err(AudioError::InvalidDma); }
    write8(base, 0x80, 0);
    for _ in 0..100_000 { if mmio8(base, 0x80) & 1 == 0 { break; } }
    if mmio8(base, 0x80) & 1 != 0 { return Err(AudioError::InvalidDma); }
    for index in 0..DMA_BYTES {
        // SAFETY: stream reset is complete and DMA does not own PCM.
        unsafe { ptr::write_volatile((pcm_address as *mut u8).add(index), 0); }
    }
    for index in 0..8usize {
        let entry = BdlEntry { address: layout.descriptor_address(index as u16).unwrap(),
            length: layout.bytes_per_entry(), flags: 0 };
        // SAFETY: stopped stream; static BDL is owned by this driver.
        unsafe { ptr::write_volatile(ptr::addr_of_mut!(BDL.0[index]), entry); }
    }
    compiler_fence(Ordering::SeqCst);
    write32(base, 0x98, layout.bdl_address() as u32);
    write32(base, 0x9c, (layout.bdl_address() >> 32) as u32);
    write32(base, 0x88, layout.cyclic_bytes());
    write16(base, 0x8c, layout.last_valid_index());
    let format = device.rate.stream_format();
    write16(base, 0x92, format);
    write8(base, 0x82, 0x10);
    if verb(base, 1, 0x705, 0).is_none()
        || verb(base, device.pin, 0x705, 0).is_none()
        || (device.mixer.is_some_and(|node| verb(base, node, 0x705, 0).is_none()))
        || verb(base, device.converter, 0x705, 0).is_none()
        || verb(base, device.pin, 0x707, 0x20).is_none()
        || verb16(base, device.converter, 0x2, format).is_none()
        || verb(base, device.converter, 0x706, 0x10).is_none()
    { return Err(AudioError::InvalidDma); }
    let bytes_per_second = match device.rate {
        aios::audio::HdaCaptureRate::Hz16000 => 32_000,
        aios::audio::HdaCaptureRate::Hz48000 => 96_000,
    };
    let wallclock = mmio32(base, 0x30);
    let cursor = DmaReadCursor::new(layout.cyclic_bytes(), bytes_per_second, wallclock)?;
    compiler_fence(Ordering::SeqCst);
    write8(base, 0x80, 0x02);
    device.cursor = Some(cursor);
    // SAFETY: single-CPU trap path is the sole writer of DEVICE.
    unsafe { ptr::addr_of_mut!(DEVICE).write(Some(device)); }
    Ok(device.rate)
}

pub(super) fn read(output: &mut [u8]) -> Result<usize, aios::audio::AudioError> {
    use aios::audio::AudioError;
    if output.len() > 4096 || output.len() & 1 != 0 { return Err(AudioError::InvalidChunk); }
    // SAFETY: single-CPU trap path is the sole writer of DEVICE.
    let Some(mut device) = (unsafe { ptr::addr_of!(DEVICE).read() }) else { return Err(AudioError::NotRecording); };
    let Some(mut cursor) = device.cursor else { return Err(AudioError::NotRecording); };
    let position = mmio32(device.base, 0x84);
    let wallclock = mmio32(device.base, 0x30);
    let available = match cursor.observe(position, wallclock) {
        Ok(bytes) => bytes as usize,
        Err(error) => {
            let _ = writeln!(Serial,
                "AIOS M33 AUDIO READ OBSERVE_FAIL position={position} wallclock={wallclock} unread={} error={error:?}",
                cursor.unread());
            device.cursor = Some(cursor);
            // SAFETY: single-CPU trap path is the sole writer of DEVICE.
            unsafe { ptr::addr_of_mut!(DEVICE).write(Some(device)); }
            return Err(error);
        }
    };
    let count = available.min(output.len());
    let start = cursor.read_position() as usize;
    compiler_fence(Ordering::SeqCst);
    for (index, byte) in output.iter_mut().take(count).enumerate() {
        // SAFETY: cursor validates DMA offset and the PCM array is DMA_BYTES long.
        *byte = unsafe { ptr::read_volatile((ptr::addr_of!(PCM) as *const u8).add((start + index) % DMA_BYTES)) };
    }
    // A wrap during the copy invalidates the whole read. The caller never
    // receives this temporary kernel buffer on error.
    let after_position = mmio32(device.base, 0x84);
    let after_clock = mmio32(device.base, 0x30);
    if let Err(error) = cursor.observe(after_position, after_clock) {
        let _ = writeln!(Serial,
            "AIOS M33 AUDIO READ COPY_FAIL position={after_position} wallclock={after_clock} unread={} error={error:?}",
            cursor.unread());
        device.cursor = Some(cursor);
        // SAFETY: single-CPU trap path is the sole writer of DEVICE.
        unsafe { ptr::addr_of_mut!(DEVICE).write(Some(device)); }
        return Err(error);
    }
    cursor.consume(count as u32)?;
    device.cursor = Some(cursor);
    // SAFETY: single-CPU trap path is the sole writer of DEVICE.
    unsafe { ptr::addr_of_mut!(DEVICE).write(Some(device)); }
    Ok(count)
}

pub(super) fn stop() -> Result<CaptureStats, aios::audio::AudioError> {
    use aios::audio::AudioError;
    // SAFETY: single-CPU trap path is the sole writer of DEVICE.
    let Some(mut device) = (unsafe { ptr::addr_of!(DEVICE).read() }) else { return Err(AudioError::NotRecording); };
    if device.cursor.is_none() { return Err(AudioError::NotRecording); }
    write8(device.base, 0x80, 0);
    let _ = verb(device.base, device.converter, 0x706, 0);
    compiler_fence(Ordering::SeqCst);
    let mut stats = CaptureStats { peak: 0, nonzero_samples: 0 };
    for index in (0..DMA_BYTES).step_by(2) {
        // SAFETY: DMA RUN is cleared; read the bounded static PCM array.
        let lo = unsafe { ptr::read_volatile((ptr::addr_of!(PCM) as *const u8).add(index)) };
        let hi = unsafe { ptr::read_volatile((ptr::addr_of!(PCM) as *const u8).add(index + 1)) };
        let value = i16::from_le_bytes([lo, hi]);
        let magnitude = value.unsigned_abs();
        stats.peak = stats.peak.max(magnitude);
        stats.nonzero_samples += u32::from(value != 0);
    }
    device.cursor = None;
    // SAFETY: DMA is stopped before clearing captured bytes.
    unsafe {
        ptr::addr_of_mut!(DEVICE).write(Some(device));
        for index in 0..DMA_BYTES {
            ptr::write_volatile((ptr::addr_of_mut!(PCM) as *mut u8).add(index), 0);
        }
    }
    Ok(stats)
}

pub(super) fn active() -> bool {
    // SAFETY: single-CPU trap path is the sole writer of DEVICE.
    unsafe { ptr::addr_of!(DEVICE).read() }
        .and_then(|device| device.cursor)
        .is_some_and(|cursor| !cursor.is_fenced())
}

pub(super) fn session_open() -> bool {
    // SAFETY: single-CPU trap path is the sole writer of DEVICE.
    unsafe { ptr::addr_of!(DEVICE).read() }
        .is_some_and(|device| device.cursor.is_some())
}

/// Poll once per APIC tick, including while the desktop waits for keyboard
/// input. This prevents a quiet UI from missing a whole DMA cycle or a 32-bit
/// wall-clock rollover. The IRQ path writes no PCM or codec commands.
pub(super) fn tick() {
    // SAFETY: interrupt gate serializes this single-CPU state with syscalls.
    let Some(mut device) = (unsafe { ptr::addr_of!(DEVICE).read() }) else { return; };
    let Some(mut cursor) = device.cursor else { return; };
    if cursor.is_fenced() { return; }
    let result = cursor.observe(mmio32(device.base, 0x84), mmio32(device.base, 0x30));
    if result.is_err() {
        cursor.fence();
        write8(device.base, 0x80, 0);
        let _ = writeln!(Serial, "AIOS M33 AUDIO DMA FENCED reason={result:?}");
    }
    device.cursor = Some(cursor);
    // SAFETY: interrupt gate serializes this single-CPU state with syscalls.
    unsafe { ptr::addr_of_mut!(DEVICE).write(Some(device)); }
}

fn probe_codec(base: u64, bus: u8, device: u8, function: u8) {
    let corb = mmio16(base, 0x4c) as u8;
    let rirb = mmio16(base, 0x5c) as u8;
    let _ = writeln!(Serial, "AIOS M33 AUDIO COMMAND corbctl={corb:#04x} rirbctl={rirb:#04x} icis={:#06x}",
        mmio16(base, 0x68));
    // Firmware has exited and AIOS owns the controller. Stop its command rings
    // before using the mutually exclusive immediate-command interface.
    if corb & 0x02 != 0 { write8(base, 0x4c, corb & !0x02); }
    if rirb & 0x02 != 0 { write8(base, 0x5c, rirb & !0x02); }
    for _ in 0..100_000 {
        if mmio16(base, 0x4c) as u8 & 0x02 == 0
            && mmio16(base, 0x5c) as u8 & 0x02 == 0 { break; }
        core::hint::spin_loop();
    }
    let Some(vendor) = parameter(base, 0, 0) else {
        let _ = writeln!(Serial, "AIOS M33 AUDIO CODEC QUERY UNAVAILABLE corbctl={:#04x} icis={:#06x}",
            mmio16(base, 0x4c) as u8, mmio16(base, 0x68));
        return;
    };
    let Some(nodes) = parameter(base, 0, 4) else { return; };
    let _ = writeln!(Serial, "AIOS M33 AUDIO CODEC vendor={vendor:#010x} root_nodes={nodes:#010x}");
    let start = (nodes >> 16) as u8;
    let count = (nodes as u8).min(16);
    for fg in start..start.saturating_add(count) {
        let Some(kind) = parameter(base, fg, 5) else { continue; };
        if kind as u8 != 1 { continue; }
        let Some(widgets) = parameter(base, fg, 4) else { continue; };
        let _ = writeln!(Serial, "AIOS M33 AUDIO FUNCTION node={fg} widgets={widgets:#010x}");
        let first = (widgets >> 16) as u8;
        for node in first..first.saturating_add((widgets as u8).min(64)) {
            let Some(caps) = parameter(base, node, 9) else { continue; };
            let widget_type = (caps >> 20) as u8 & 0x0f;
            if (2..=3).contains(&widget_type) {
                let connections = parameter(base, node, 0x0e).unwrap_or(0);
                let first = verb(base, node, 0xf02, 0).unwrap_or(0);
                let _ = writeln!(Serial,
                    "AIOS M33 AUDIO ROUTE node={node} type={widget_type} connections={connections:#010x} first={first:#010x}");
            }
            if widget_type == 1 || widget_type == 4 {
                let _ = writeln!(Serial,
                    "AIOS M33 AUDIO WIDGET node={node} type={widget_type} caps={caps:#010x}");
                if widget_type == 1 {
                    let rates = parameter(base, node, 0x0a).unwrap_or(0);
                    let formats = parameter(base, node, 0x0b).unwrap_or(0);
                    let connections = parameter(base, node, 0x0e).unwrap_or(0);
                    let first = verb(base, node, 0xf02, 0).unwrap_or(0);
                    let _ = writeln!(Serial,
                        "AIOS M33 AUDIO INPUT node={node} rates={rates:#010x} formats={formats:#010x} connections={connections:#010x} first={first:#010x}");
                } else {
                    let pin = parameter(base, node, 0x0c).unwrap_or(0);
                    let default = verb(base, node, 0xf1c, 0).unwrap_or(0);
                    let _ = writeln!(Serial,
                        "AIOS M33 AUDIO PIN node={node} caps={pin:#010x} default={default:#010x}");
                }
            }
        }
    }
    probe_dma(base, vendor, bus, device, function);
    if let Some((converter, mixer, pin)) = route(vendor) {
        if let Some(rates) = parameter(base, converter, 0x0a) {
            if let Ok(rate) = aios::audio::select_capture_rate(rates) {
                // SAFETY: boot probe completes before ring-3 tasks can enter.
                unsafe { ptr::addr_of_mut!(DEVICE).write(Some(AudioDevice {
                    base, converter, mixer, pin, rate, cursor: None,
                })); }
            }
        }
    }
}

pub(super) fn probe() {
    let mut found = 0u32;
    for bus in 0..=255u8 {
        for device in 0..32u8 {
            for function in 0..8u8 {
                let identity = config(bus, device, function, 0);
                if identity == 0xffff_ffff || identity & 0xffff == 0xffff { continue; }
                let class = config(bus, device, function, 8);
                if (class >> 24) as u8 != 0x04 { continue; }
                let bar0 = config(bus, device, function, 0x10);
                let bar1 = config(bus, device, function, 0x14);
                let irq = config(bus, device, function, 0x3c);
                let _ = writeln!(Serial,
                    "AIOS M33 AUDIO PCI bus={bus} device={device} function={function} vendor={:#06x} id={:#06x} class={:#04x} subclass={:#04x} bar0={bar0:#010x} bar1={bar1:#010x} irq={}",
                    identity as u16, (identity >> 16) as u16,
                    (class >> 24) as u8, (class >> 16) as u8, irq as u8);
                found += 1;
                let supported = matches!(identity, 0x2668_8086 | 0x1977_15ad);
                if supported && (class >> 16) as u8 == 0x03 && bar0 & 1 == 0 {
                    let base = u64::from(bar0 & !0xf)
                        | if bar0 & 0x6 == 0x4 { u64::from(bar1) << 32 } else { 0 };
                    if aios::audio::hda_mmio_huge_page(base).is_ok() {
                        // SAFETY: the kernel identity maps this MMIO range uncached;
                        // the HDA controller's global registers are read-only here.
                        let gcap = mmio16(base, 0);
                        let version = mmio16(base, 2);
                        let state = mmio16(base, 0x0e);
                        let _ = writeln!(Serial,
                            "AIOS M33 AUDIO HDA base={base:#x} gcap={gcap:#06x} version={version:#06x} statests={state:#06x}");
                        if state & 1 != 0 { probe_codec(base, bus, device, function); }
                    }
                }
            }
        }
    }
    let _ = writeln!(Serial, "AIOS M33 AUDIO PCI COUNT={found}");
}
