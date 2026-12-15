use aios::audio::{AudioError, CaptureRing, HdaDmaLayout, HdaCaptureRate, PcmFormat,
    AudioSession, DmaReadCursor, Resample48To16, hda_mmio_huge_page, select_capture_rate};

#[test]
fn audio_session_rejects_stale_and_foreign_handles() {
    let mut session = AudioSession::new();
    let first = session.start(0).unwrap();
    assert_eq!(session.start(0), Err(AudioError::AlreadyRecording));
    assert_eq!(session.validate(1, first), Err(AudioError::NotRecording));
    assert_eq!(session.validate(0, first + 1), Err(AudioError::NotRecording));
    assert_eq!(session.stop(0, first), Ok(()));
    assert_eq!(session.validate(0, first), Err(AudioError::NotRecording));
    let second = session.start(0).unwrap();
    assert_ne!(first, second);
    assert_eq!(session.stop(0, first), Err(AudioError::NotRecording));
    assert_eq!(session.stop(0, second), Ok(()));
}

#[test]
fn dma_cursor_tracks_wrap_and_unread_bytes() {
    let mut cursor = DmaReadCursor::new(32_768, 96_000, 100).unwrap();
    assert_eq!(cursor.observe(4096, 1_000_100), Ok(4096));
    assert_eq!(cursor.consume(2048), Ok(()));
    assert_eq!(cursor.observe(1024, 7_001_000), Ok(31_744));
    assert_eq!(cursor.consume(31_746), Err(AudioError::InvalidChunk));
    assert_eq!(cursor.consume(30_720), Ok(()));
}

#[test]
fn dma_cursor_fences_delayed_or_invalid_observation() {
    let mut cursor = DmaReadCursor::new(32_768, 96_000, 0).unwrap();
    assert_eq!(cursor.observe(0, 8_192_000), Err(AudioError::Overrun));
    assert_eq!(cursor.observe(2, 8_192_010), Err(AudioError::Overrun));
    let mut fresh = DmaReadCursor::new(32_768, 96_000, 0).unwrap();
    assert_eq!(fresh.observe(32_768, 10), Ok(0));
    assert_eq!(fresh.observe(3, 10), Err(AudioError::InvalidDma));
    assert_eq!(fresh.observe(2, 10), Ok(2));
}

#[test]
fn dma_cursor_treats_vmware_exact_end_position_as_wrap() {
    let mut cursor = DmaReadCursor::new(32_768, 96_000, 0).unwrap();
    assert_eq!(cursor.observe(32_768, 100), Ok(0));
    assert_eq!(cursor.observe(4096, 1_000_000), Ok(4096));
    assert_eq!(cursor.read_position(), 0);
}

#[test]
fn extended_dma_buffer_gives_vmware_more_than_one_second_of_headroom() {
    let layout = HdaDmaLayout::new(0x0010_0000, 0x0020_0000, 8, 16_384).unwrap();
    assert_eq!(layout.cyclic_bytes(), 131_072);
    let mut cursor = DmaReadCursor::new(layout.cyclic_bytes(), 96_000, 0).unwrap();
    assert_eq!(cursor.observe(96_000, 24_000_000), Ok(96_000));
    assert_eq!(cursor.observe(131_072, 30_000_000), Ok(131_072));
    assert_eq!(cursor.observe(2, 32_769_000), Err(AudioError::Overrun));
}

#[test]
fn capture_reads_ordered_pcm_and_reuses_capacity_after_read() {
    let mut capture = CaptureRing::<8>::new();
    assert_eq!(capture.start(), Ok(()));
    assert_eq!(capture.push(&[1, 0, 2, 0, 3, 0]), Ok(()));
    let mut first = [0; 4];
    assert_eq!(capture.read(&mut first), Ok(4));
    assert_eq!(first, [1, 0, 2, 0]);
    assert_eq!(capture.push(&[4, 0, 5, 0, 6, 0]), Ok(()));
    let mut second = [0; 8];
    assert_eq!(capture.read(&mut second), Ok(8));
    assert_eq!(second, [3, 0, 4, 0, 5, 0, 6, 0]);
}

#[test]
fn overrun_fences_capture_until_explicit_restart() {
    let mut capture = CaptureRing::<8>::new();
    capture.start().unwrap();
    capture.push(&[1, 0, 2, 0, 3, 0]).unwrap();
    assert_eq!(capture.push(&[4, 0, 5, 0]), Err(AudioError::Overrun));
    assert_eq!(capture.read(&mut [0; 8]), Err(AudioError::Overrun));
    assert_eq!(capture.push(&[7, 0]), Err(AudioError::Overrun));
    capture.stop().unwrap();
    capture.start().unwrap();
    assert_eq!(capture.read(&mut [0; 8]), Ok(0));
}

#[test]
fn stop_discards_samples_and_invalid_chunks_do_not_mutate() {
    let mut capture = CaptureRing::<8>::new();
    assert_eq!(capture.read(&mut [0; 2]), Err(AudioError::NotRecording));
    capture.start().unwrap();
    assert_eq!(capture.start(), Err(AudioError::AlreadyRecording));
    assert_eq!(capture.push(&[1]), Err(AudioError::InvalidChunk));
    assert_eq!(capture.read(&mut [0; 1]), Err(AudioError::InvalidChunk));
    capture.push(&[3, 0]).unwrap();
    capture.stop().unwrap();
    assert_eq!(capture.stop(), Err(AudioError::NotRecording));
    capture.start().unwrap();
    assert_eq!(capture.read(&mut [0; 2]), Ok(0));
}

#[test]
fn hda_capture_layout_uses_16khz_mono_pcm_and_aligned_bdl() {
    assert_eq!(PcmFormat::VOICE_HDA.encode(), 0x0210);
    let layout = HdaDmaLayout::new(0x0010_0000, 0x0020_0000, 8, 4096).unwrap();
    assert_eq!(layout.cyclic_bytes(), 32_768);
    assert_eq!(layout.last_valid_index(), 7);
    assert_eq!(layout.descriptor_address(3), Some(0x0020_3000));
    assert_eq!(layout.descriptor_address(8), None);
}

#[test]
fn hda_capture_layout_rejects_unmapped_or_misaligned_dma() {
    assert_eq!(HdaDmaLayout::new(0x0010_0001, 0x0020_0000, 8, 4096), Err(AudioError::InvalidDma));
    assert_eq!(HdaDmaLayout::new(0x0010_0000, 0x0020_0001, 8, 4096), Err(AudioError::InvalidDma));
    assert_eq!(HdaDmaLayout::new(0x0010_0000, 0x0020_0000, 0, 4096), Err(AudioError::InvalidDma));
    assert_eq!(HdaDmaLayout::new(0x0010_0000, 0x0020_0000, 1, 4096), Err(AudioError::InvalidDma));
    assert_eq!(HdaDmaLayout::new(0x0010_0000, 0xffff_f000, 2, 4096), Err(AudioError::InvalidDma));
}

#[test]
fn hda_mmio_mapping_covers_observed_qemu_and_vmware_bars_only() {
    assert_eq!(hda_mmio_huge_page(0x8101_0000), Ok(0x8100_0000));
    assert_eq!(hda_mmio_huge_page(0xffbe_0000), Ok(0xffa0_0000));
    assert_eq!(hda_mmio_huge_page(0x0100_0000), Err(AudioError::InvalidDma));
    assert_eq!(hda_mmio_huge_page(0x1_0000_0000), Err(AudioError::InvalidDma));
}

#[test]
fn capture_rate_selects_supported_hardware_format() {
    assert_eq!(select_capture_rate(0x0002_01fc), Ok(HdaCaptureRate::Hz16000));
    assert_eq!(select_capture_rate(0x000e_0560), Ok(HdaCaptureRate::Hz48000));
    assert_eq!(HdaCaptureRate::Hz16000.stream_format(), 0x0210);
    assert_eq!(HdaCaptureRate::Hz48000.stream_format(), 0x0010);
    assert_eq!(select_capture_rate(0x0000_0044), Err(AudioError::UnsupportedFormat));
}

#[test]
fn resampler_preserves_dc_and_chunk_boundaries() {
    let input = [2000i16; 480];
    let mut whole = [0i16; 160];
    let mut one = Resample48To16::new();
    assert_eq!(one.process(&input, &mut whole), Ok(160));
    assert!(whole[20..].iter().all(|&sample| (sample - 2000).abs() <= 2));

    let mut split = [0i16; 160];
    let mut two = Resample48To16::new();
    assert_eq!(two.process(&input[..127], &mut split[..42]), Ok(42));
    assert_eq!(two.process(&input[127..], &mut split[42..]), Ok(118));
    assert_eq!(whole, split);
}

#[test]
fn resampler_rejects_short_output_without_consuming_input() {
    let input = [1000i16; 30];
    let mut resampler = Resample48To16::new();
    assert_eq!(resampler.process(&input, &mut [0; 9]), Err(AudioError::OutputTooSmall));
    let mut after = [0; 10];
    let mut fresh = [0; 10];
    assert_eq!(resampler.process(&input, &mut after), Ok(10));
    assert_eq!(Resample48To16::new().process(&input, &mut fresh), Ok(10));
    assert_eq!(after, fresh);
}

#[test]
fn resampler_rejects_ten_kilohertz_alias() {
    fn rms(hz: f64) -> f64 {
        let mut input = [0i16; 4800];
        for (n, sample) in input.iter_mut().enumerate() {
            *sample = (10_000.0 * (2.0 * core::f64::consts::PI * hz * n as f64 / 48_000.0).sin()) as i16;
        }
        let mut output = [0i16; 1600];
        assert_eq!(Resample48To16::new().process(&input, &mut output), Ok(1600));
        let tail = &output[20..];
        (tail.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / tail.len() as f64).sqrt()
    }
    assert!(rms(10_000.0) < rms(1_000.0) * 0.05);
}
