use aios::transcription::{FixtureTranscriber, Transcriber, TranscriptError, fixture_pcm16};
use aios::workbench::parse_request;

#[test]
fn manual_guest_cancellation_has_a_ten_second_recording_window() {
    assert_eq!(aios::transcription::MAX_RECORDING_BYTES, 320_000);
}

#[test]
fn fixed_chinese_and_english_samples_enter_same_parser() {
    let provider = FixtureTranscriber;
    for (seed, expected) in [(1, "回显：你好"), (2, "echo:hello"), (3, "审批：你好")] {
        let fixture = fixture_pcm16(seed);
        let transcript = provider.transcribe(&fixture).unwrap();
        assert_eq!(transcript.as_str(), expected);
        let intent = parse_request(transcript.as_bytes()).unwrap();
        assert_eq!(intent.schema_id, "text.v1");
        assert_eq!(intent.requires_approval, seed == 3);
    }
}

#[test]
fn unknown_silent_and_ambiguous_pcm_never_produce_text() {
    let provider = FixtureTranscriber;
    assert_eq!(provider.transcribe(&[0; 640]), Err(TranscriptError::Silence));
    assert_eq!(provider.transcribe(&[0x55; 640]), Err(TranscriptError::Unknown));
    let mut almost = fixture_pcm16(1);
    almost[10] ^= 1;
    assert_eq!(provider.transcribe(&almost), Err(TranscriptError::Unknown));
    assert_eq!(provider.transcribe(&[]), Err(TranscriptError::InvalidLength));
    assert_eq!(provider.transcribe(&[0; 639]), Err(TranscriptError::InvalidLength));
}

#[test]
fn fixture_inside_bounded_recording_is_found_without_false_positive() {
    let mut recording = [0u8; 1920];
    recording[640..1280].copy_from_slice(&fixture_pcm16(2));
    assert_eq!(FixtureTranscriber.transcribe(&recording).unwrap().as_str(), "echo:hello");
    recording[..640].copy_from_slice(&fixture_pcm16(1));
    assert_eq!(FixtureTranscriber.transcribe(&recording), Err(TranscriptError::Ambiguous));
    assert_eq!(FixtureTranscriber.transcribe(&[0; aios::transcription::MAX_RECORDING_BYTES + 2]), Err(TranscriptError::InvalidLength));
}
